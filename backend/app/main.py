import csv
import json
import sys
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from .config import ARTIFACTS_DIR, DATASETS_DIR
from .data import clean_html, encode_html, encode_url
from .model import HybridPhishingModel, model_config_from_checkpoint


CHECKPOINT_PATH = ARTIFACTS_DIR / "best_model.pt"
TEST_DATASET_PATH = DATASETS_DIR / "test.csv"
SAMPLE_COUNT_PER_CLASS = 10
SAMPLE_HTML_PREVIEW_LENGTH = 200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Request and response models define the public JSON shape of the API.
class PredictionRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)
    html: str | None = Field(default=None, max_length=1_000_000)

    @field_validator("url")
    @classmethod
    def require_non_whitespace_url(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("URL must not be empty.")
        return value


class PredictionResponse(BaseModel):
    prediction: Literal["Phishing", "Legitimate"]
    phishing_probability_percentage: float
    confidence_message: str
    explanation: str
    html_used: bool


class DatasetSample(BaseModel):
    url: str
    html_preview: str
    html_content: str
    label: Literal[0, 1]
    label_name: Literal["Legitimate", "Phishing"]
    source: str


class DatasetSamplesResponse(BaseModel):
    samples: list[DatasetSample]
    total: int
    class_distribution: dict[str, int]


@lru_cache(maxsize=1)
def load_dataset_samples() -> tuple[DatasetSample, ...]:
    """Load a stable, balanced set of readable examples for the demo UI."""
    if not TEST_DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Test dataset not found at {TEST_DATASET_PATH}."
        )

    csv.field_size_limit(sys.maxsize)
    # Keep a separate list for each class so the returned demo is balanced.
    samples_by_label: dict[int, list[DatasetSample]] = {0: [], 1: []}
    seen_urls: set[str] = set()

    with TEST_DATASET_PATH.open(
        "r", encoding="utf-8", errors="replace", newline=""
    ) as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"{TEST_DATASET_PATH} has no CSV header.")
        required_columns = {"url", "html", "label", "source"}
        missing_columns = required_columns.difference(reader.fieldnames)
        if missing_columns:
            raise ValueError(
                f"{TEST_DATASET_PATH} is missing required columns: "
                f"{', '.join(sorted(missing_columns))}."
            )

        for row_number, row in enumerate(reader, start=2):
            raw_url = (row.get("url") or "").strip()
            raw_label = (row.get("label") or "").strip()
            if not raw_url:
                raise ValueError(
                    f"{TEST_DATASET_PATH}:{row_number} has an empty URL."
                )
            try:
                label = int(raw_label)
            except ValueError as error:
                raise ValueError(
                    f"{TEST_DATASET_PATH}:{row_number} has a non-integer "
                    f"label: {raw_label!r}."
                ) from error
            if label not in samples_by_label:
                raise ValueError(
                    f"{TEST_DATASET_PATH}:{row_number} has an unsupported "
                    f"label: {label}."
                )
            if len(samples_by_label[label]) >= SAMPLE_COUNT_PER_CLASS:
                continue
            if raw_url in seen_urls:
                continue

            raw_html = row.get("html") or ""
            visible_text = clean_html(raw_html, len(raw_html))
            if len(visible_text) < 20:
                continue

            samples_by_label[label].append(
                DatasetSample(
                    url=raw_url,
                    html_preview=visible_text[:SAMPLE_HTML_PREVIEW_LENGTH],
                    html_content=visible_text,
                    label=label,
                    label_name="Phishing" if label == 1 else "Legitimate",
                    source=(row.get("source") or "").strip() or "Unknown",
                )
            )
            seen_urls.add(raw_url)

            if all(
                len(class_samples) == SAMPLE_COUNT_PER_CLASS
                for class_samples in samples_by_label.values()
            ):
                break

    if any(
        len(class_samples) != SAMPLE_COUNT_PER_CLASS
        for class_samples in samples_by_label.values()
    ):
        counts = {
            "Legitimate": len(samples_by_label[0]),
            "Phishing": len(samples_by_label[1]),
        }
        raise ValueError(
            f"Could not load {SAMPLE_COUNT_PER_CLASS} readable unique samples "
            f"per class from {TEST_DATASET_PATH}; found {counts}."
        )

    return tuple(
        sample
        for index in range(SAMPLE_COUNT_PER_CLASS)
        for sample in (samples_by_label[0][index], samples_by_label[1][index])
    )


class Predictor:
    """Load the checkpoint once and use it to classify API requests."""

    def __init__(
        self,
        model: HybridPhishingModel,
        url_vocabulary: dict[str, int],
        html_vocabulary: dict[str, int],
        checkpoint: dict[str, Any],
    ) -> None:
        self.model = model
        self.url_vocabulary = url_vocabulary
        self.html_vocabulary = html_vocabulary
        self.url_max_len = checkpoint["url_max_len"]
        self.html_max_chars = checkpoint["html_max_chars"]
        self.html_max_len = checkpoint["html_max_len"]
        self.threshold = float(checkpoint["threshold"])

    @classmethod
    def load(cls, checkpoint_path: Path) -> "Predictor":
        """Restore the saved architecture, weights, vocabularies, and limits."""
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found at {checkpoint_path}. "
                "Train the model first with "
                "`python -m backend.training.train`."
            )
        checkpoint = torch.load(
            checkpoint_path, map_location=DEVICE, weights_only=True
        )
        model = HybridPhishingModel(**model_config_from_checkpoint(checkpoint))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(DEVICE)
        model.eval()
        return cls(
            model,
            checkpoint["url_vocabulary"],
            checkpoint["html_vocabulary"],
            checkpoint,
        )

    def predict(self, url: str, html: str | None) -> PredictionResponse:
        # Apply the same preprocessing and vocabulary mappings used in training.
        cleaned_html = clean_html(html or "", self.html_max_chars)
        url_tensor = torch.tensor(
            [encode_url(url, self.url_vocabulary, self.url_max_len)],
            dtype=torch.long,
            device=DEVICE,
        )
        html_tensor = torch.tensor(
            [
                encode_html(
                    cleaned_html,
                    self.html_vocabulary,
                    self.html_max_len,
                )
            ],
            dtype=torch.long,
            device=DEVICE,
        )
        has_html = torch.tensor(
            [float(bool(cleaned_html))], dtype=torch.float32, device=DEVICE
        )

        with torch.inference_mode():
            phishing_probability = torch.sigmoid(
                self.model(url_tensor, html_tensor, has_html)
            ).item()

        prediction = "Phishing" if phishing_probability >= self.threshold else "Legitimate"
        distance_from_threshold = abs(phishing_probability - self.threshold)
        if distance_from_threshold >= 0.3:
            confidence_message = "Strong model signal"
        elif distance_from_threshold >= 0.15:
            confidence_message = "Moderate model signal"
        else:
            confidence_message = "Low model signal; the result is near the decision threshold"

        if cleaned_html:
            explanation = (
                "The model assessed the URL and readable text extracted from "
                "the submitted HTML."
            )
        else:
            explanation = (
                "No readable HTML was provided, so this prediction is based "
                "on the URL alone."
            )

        return PredictionResponse(
            prediction=prediction,
            phishing_probability_percentage=round(
                phishing_probability * 100, 1
            ),
            confidence_message=confidence_message,
            explanation=explanation,
            html_used=bool(cleaned_html),
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model at startup so it is reused for every prediction request.
    app.state.predictor = Predictor.load(CHECKPOINT_PATH)
    yield


app = FastAPI(
    title="Hybrid Phishing Detector API",
    description="Classify URLs with the trained URL and HTML PyTorch model.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/project-info")
def get_project_info() -> dict[str, Any]:
    """Return dataset and evaluation summaries from the latest training run."""
    artifact_paths = {
        "dataset": ARTIFACTS_DIR / "dataset_summary.json",
        "metrics": ARTIFACTS_DIR / "test_metrics.json",
        "history": ARTIFACTS_DIR / "training_history.json",
    }
    project_info: dict[str, Any] = {}
    try:
        for section, path in artifact_paths.items():
            with path.open("r", encoding="utf-8") as artifact_file:
                project_info[section] = json.load(artifact_file)
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=503,
            detail=(
                "Project summary artifacts are unavailable or invalid. "
                "Retrain the model to regenerate them."
            ),
        ) from error
    return project_info


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    """Report whether the model loaded successfully."""
    if not hasattr(request.app.state, "predictor"):
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return {"status": "ok"}


@app.get("/samples", response_model=DatasetSamplesResponse)
def get_samples() -> DatasetSamplesResponse:
    """Return balanced examples for the frontend project-details panel."""
    try:
        samples = load_dataset_samples()
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return DatasetSamplesResponse(
        samples=list(samples),
        total=len(samples),
        class_distribution={"legitimate": SAMPLE_COUNT_PER_CLASS, "phishing": SAMPLE_COUNT_PER_CLASS},
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(
    body: PredictionRequest, request: Request
) -> PredictionResponse:
    """Classify a URL and optional user-provided HTML."""
    predictor: Predictor | None = getattr(
        request.app.state, "predictor", None
    )
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return predictor.predict(body.url, body.html)
