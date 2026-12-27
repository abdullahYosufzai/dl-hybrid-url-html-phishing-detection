import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader

from backend.app.config import ARTIFACTS_DIR, DATASETS_DIR, DEFAULT_CONFIG
from backend.app.data import (
    CsvRecord,
    PhishingDataset,
    build_html_vocabulary,
    build_url_vocabulary,
    load_records,
    validate_split_isolation,
)
from backend.app.model import HybridPhishingModel


def print_dataset_summary(
    split_name: str, records: list[CsvRecord], csv_path: Path
) -> None:
    """Print a short overview of one dataset split."""
    class_counts = Counter(record.label for record in records)
    source_counts = Counter(record.source for record in records)
    html_count = sum(bool(record.html) for record in records)
    print(f"\n{split_name}: {csv_path}")
    print(f"  shape: ({len(records)}, 4)")
    print(f"  columns: url, html, label, source")
    print(f"  class distribution: {dict(sorted(class_counts.items()))}")
    print(f"  source distribution: {dict(sorted(source_counts.items()))}")
    print(f"  rows with cleaned HTML: {html_count}/{len(records)}")
    print("  sample rows:")
    for record in records[:2]:
        html_preview = record.html[:100].replace("\n", " ")
        print(
            f"    label={record.label}, source={record.source!r}, "
            f"url={record.url[:100]!r}, html={html_preview!r}"
        )


def build_dataset_summary(
    records_by_split: dict[str, list[CsvRecord]],
) -> dict[str, Any]:
    """Summarize the exact records used for this training and evaluation run."""
    combined_class_counts: Counter[int] = Counter()
    combined_source_counts: Counter[str] = Counter()
    url_length_sum = 0
    max_url_length = 0
    html_text_length_sum = 0
    max_html_text_length = 0
    readable_html_rows = 0
    splits: dict[str, dict[str, Any]] = {}

    for split_name, records in records_by_split.items():
        class_counts = Counter(record.label for record in records)
        source_counts = Counter(record.source for record in records)
        split_readable_html_rows = 0
        for record in records:
            url_length = len(record.url)
            url_length_sum += url_length
            max_url_length = max(max_url_length, url_length)
            if record.html:
                html_length = len(record.html)
                html_text_length_sum += html_length
                max_html_text_length = max(max_html_text_length, html_length)
                readable_html_rows += 1
                split_readable_html_rows += 1

        combined_class_counts.update(class_counts)
        combined_source_counts.update(source_counts)
        splits[split_name] = {
            "rows": len(records),
            "class_distribution": {
                "legitimate": class_counts[0],
                "phishing": class_counts[1],
            },
            "source_distribution": dict(sorted(source_counts.items())),
            "readable_html_rows": split_readable_html_rows,
        }

    total_rows = sum(len(records) for records in records_by_split.values())
    return {
        "total_rows": total_rows,
        "column_count": 4,
        "columns": {
            "url": "text",
            "html": "text",
            "label": "binary integer (0=legitimate, 1=phishing)",
            "source": "category",
        },
        "class_distribution": {
            "legitimate": combined_class_counts[0],
            "phishing": combined_class_counts[1],
        },
        "source_distribution": dict(sorted(combined_source_counts.items())),
        "readable_html_rows": readable_html_rows,
        "url_length": {
            "mean": url_length_sum / total_rows if total_rows else 0.0,
            "max": max_url_length,
        },
        "cleaned_html_text_length": {
            "mean": (
                html_text_length_sum / readable_html_rows
                if readable_html_rows
                else 0.0
            ),
            "max": max_html_text_length,
            "rows_with_text": readable_html_rows,
        },
        "splits": splits,
    }


def create_dataloader(
    records: list[CsvRecord],
    url_vocabulary: dict[str, int],
    html_vocabulary: dict[str, int],
    *,
    batch_size: int,
    url_max_len: int,
    html_max_len: int,
    shuffle: bool,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """Wrap records in a PyTorch dataset and mini-batch loader."""
    dataset = PhishingDataset(
        records,
        url_vocabulary,
        html_vocabulary,
        url_max_len,
        html_max_len,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=generator,
    )


def run_epoch(
    model: HybridPhishingModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, list[float], list[int]]:
    """Train for one epoch or evaluate once when no optimizer is provided."""
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    all_probabilities: list[float] = []
    all_targets: list[int] = []

    with torch.set_grad_enabled(is_training):
        for url_ids, html_ids, has_html, labels in loader:
            url_ids = url_ids.to(device, non_blocking=True)
            html_ids = html_ids.to(device, non_blocking=True)
            has_html = has_html.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_training:
                optimizer.zero_grad(set_to_none=True)
            # The model returns logits; BCEWithLogitsLoss applies the
            # numerically stable sigmoid-and-binary-cross-entropy calculation.
            logits = model(url_ids, html_ids, has_html)
            loss = criterion(logits, labels)
            if is_training:
                loss.backward()
                optimizer.step()

            probabilities = torch.sigmoid(logits)
            predictions = probabilities >= 0.5
            total_loss += loss.item() * labels.size(0)
            total_correct += (predictions == labels.bool()).sum().item()
            total_items += labels.size(0)
            all_probabilities.extend(probabilities.detach().cpu().tolist())
            all_targets.extend(labels.detach().cpu().int().tolist())

    if total_items == 0:
        raise ValueError("Cannot run an epoch with an empty data loader.")
    return (
        total_loss / total_items,
        total_correct / total_items,
        all_probabilities,
        all_targets,
    )


def classification_metrics(
    probabilities: list[float], targets: list[int]
) -> dict[str, Any]:
    """Calculate threshold metrics and AUC for the positive (phishing) class."""
    predictions = [int(probability >= 0.5) for probability in probabilities]
    if len(set(targets)) < 2:
        raise ValueError("AUC is undefined because the evaluation split has one class.")
    matrix = confusion_matrix(targets, predictions, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision": float(precision_score(targets, predictions, zero_division=0)),
        "recall": float(recall_score(targets, predictions, zero_division=0)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "auc": float(roc_auc_score(targets, probabilities)),
        "confusion_matrix": matrix.tolist(),
    }


def save_training_plots(history: dict[str, list[float]]) -> None:
    """Save loss and accuracy curves for later review."""
    epochs = range(1, len(history["train_loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_accuracy"], label="Train")
    axes[1].plot(epochs, history["val_accuracy"], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(ARTIFACTS_DIR / "training_curves.png", dpi=160)
    plt.close(figure)


def main() -> None:
    """Train the hybrid model, select a checkpoint, and evaluate the test set."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_CONFIG.epochs,
        help=f"training epochs (default: {DEFAULT_CONFIG.epochs})",
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    random.seed(DEFAULT_CONFIG.seed)
    torch.manual_seed(DEFAULT_CONFIG.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(DEFAULT_CONFIG.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    split_paths = {
        split: DATASETS_DIR / f"{split}.csv" for split in ("train", "val", "test")
    }
    for path in split_paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Required dataset split was not found: {path}")

    # Load each split with the same HTML preprocessing used by the API.
    records = {
        split: load_records(path, DEFAULT_CONFIG.html_max_chars)
        for split, path in split_paths.items()
    }
    validate_split_isolation(records)
    for split, split_records in records.items():
        print_dataset_summary(split, split_records, split_paths[split])

    # Fit vocabularies on training data only to avoid test-data leakage.
    url_vocabulary = build_url_vocabulary(records["train"])
    html_vocabulary = build_html_vocabulary(
        records["train"],
        DEFAULT_CONFIG.max_html_vocab,
        DEFAULT_CONFIG.min_token_frequency,
    )
    print(
        f"\nVocabulary sizes: URL characters={len(url_vocabulary)}, "
        f"HTML tokens={len(html_vocabulary)}"
    )

    generator = torch.Generator().manual_seed(DEFAULT_CONFIG.seed)
    loaders = {
        split: create_dataloader(
            split_records,
            url_vocabulary,
            html_vocabulary,
            batch_size=DEFAULT_CONFIG.batch_size,
            url_max_len=DEFAULT_CONFIG.url_max_len,
            html_max_len=DEFAULT_CONFIG.html_max_len,
            shuffle=split == "train",
            device=device,
            generator=generator if split == "train" else None,
        )
        for split, split_records in records.items()
    }

    # These layer dimensions define the trained architecture. Keep them
    # aligned with the model implementation and saved checkpoint.
    model_config: dict[str, int | float] = {
        "url_vocab_size": len(url_vocabulary),
        "html_vocab_size": len(html_vocabulary),
        "url_embedding_dim": 48,
        "html_embedding_dim": 96,
        "url_features": 96,
        "html_features": 128,
        "lstm_hidden_size": 96,
        "dropout": 0.35,
    }
    model = HybridPhishingModel(**model_config).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=DEFAULT_CONFIG.learning_rate,
        weight_decay=DEFAULT_CONFIG.weight_decay,
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = ARTIFACTS_DIR / "best_model.pt"
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "val_f1": [],
    }
    best_f1 = -1.0

    # Train, then choose the checkpoint with the best validation F1.
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy, _, _ = run_epoch(
            model, loaders["train"], criterion, device, optimizer
        )
        val_loss, val_accuracy, val_probabilities, val_targets = run_epoch(
            model, loaders["val"], criterion, device
        )
        val_metrics = classification_metrics(val_probabilities, val_targets)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)
        history["val_f1"].append(val_metrics["f1"])

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss={train_loss:.4f}, accuracy={train_accuracy:.4f} | "
            f"val loss={val_loss:.4f}, accuracy={val_accuracy:.4f}, "
            f"F1={val_metrics['f1']:.4f}"
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config,
                    "url_vocabulary": url_vocabulary,
                    "html_vocabulary": html_vocabulary,
                    "url_max_len": DEFAULT_CONFIG.url_max_len,
                    "html_max_chars": DEFAULT_CONFIG.html_max_chars,
                    "html_max_len": DEFAULT_CONFIG.html_max_len,
                    "threshold": 0.5,
                    "best_val_f1": best_f1,
                },
                checkpoint_path,
            )

    save_training_plots(history)
    with (ARTIFACTS_DIR / "training_history.json").open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    # Restore the selected model before making the one-time test evaluation.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, _, test_probabilities, test_targets = run_epoch(
        model, loaders["test"], criterion, device
    )
    test_metrics = classification_metrics(test_probabilities, test_targets)
    test_metrics["loss"] = test_loss
    test_metrics["test_samples"] = len(test_targets)
    test_metrics["dataset_rows"] = {
        split: len(split_records) for split, split_records in records.items()
    }
    with (ARTIFACTS_DIR / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(test_metrics, file, indent=2)
    dataset_summary = build_dataset_summary(records)
    with (ARTIFACTS_DIR / "dataset_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(dataset_summary, file, indent=2)

    print("\nBest validation F1:", f"{best_f1:.4f}")
    print(f"Test samples: {test_metrics['test_samples']:,}")
    print("Test metrics:")
    for metric in ("loss", "accuracy", "precision", "recall", "f1", "auc"):
        print(f"  {metric}: {test_metrics[metric]:.4f}")
    print("  confusion matrix (rows=true [0, 1], columns=predicted [0, 1]):")
    print(f"  {test_metrics['confusion_matrix']}")
    print(f"Saved model and reports under: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
