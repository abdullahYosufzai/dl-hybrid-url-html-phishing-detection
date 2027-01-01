import csv
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import torch
from bs4 import BeautifulSoup
from torch.utils.data import Dataset


REQUIRED_COLUMNS = {"url", "html", "label", "source"}
HTML_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)

#import re imports Python's built-in Regular Expression (Regex) module.
#The re module is used to search, find, match, extract, and replace patterns in text.

@dataclass(frozen=True)
class CsvRecord:
    """One labelled URL and its associated HTML from a dataset row."""

    url: str
    html: str
    label: int
    source: str


def clean_html(html: str, max_chars: int) -> str:
    """Keep readable page text without running or rendering the HTML."""
    soup = BeautifulSoup(html[:max_chars], "html.parser")
    for element in soup(["script", "style", "noscript", "template"]):
        element.decompose()
    return " ".join(soup.get_text(separator=" ").split())


def tokenize_html(text: str) -> list[str]:
    """Split lowercase text into words and punctuation tokens."""
    return HTML_TOKEN_PATTERN.findall(text.lower())


def load_records(path: Path, max_html_chars: int) -> list[CsvRecord]:
    """Read and validate a CSV split, cleaning HTML as each row is loaded."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found at {path}.")

    csv.field_size_limit(sys.maxsize)
    records: list[CsvRecord] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"{path} is empty or has no CSV header.")
        missing_columns = REQUIRED_COLUMNS.difference(reader.fieldnames)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{path} is missing required columns: {missing}")

        for row_number, row in enumerate(reader, start=2):
            raw_url = row.get("url") or ""
            raw_label = row.get("label") or ""
            if not raw_url.strip():
                raise ValueError(f"{path}:{row_number} has an empty URL.")
            try:
                label = int(raw_label)
            except ValueError as error:
                raise ValueError(
                    f"{path}:{row_number} has a non-integer label: {raw_label!r}"
                ) from error
            if label not in (0, 1):
                raise ValueError(f"{path}:{row_number} has a non-binary label: {label}.")

            records.append(
                CsvRecord(
                    url=raw_url.strip(),
                    html=clean_html(row.get("html") or "", max_html_chars),
                    label=label,
                    source=(row.get("source") or "").strip(),
                )
            )
    if not records:
        raise ValueError(f"{path} contains no data rows.")
    return records


def validate_split_isolation(split_records: Mapping[str, Iterable[CsvRecord]]) -> None:
    """Reject duplicate URLs within or across dataset splits."""
    seen_urls: dict[str, str] = {}
    duplicate_count = 0
    examples: list[str] = []

    for split_name, records in split_records.items():
        for record in records:
            previous_split = seen_urls.get(record.url)
            if previous_split is not None:
                duplicate_count += 1
                if len(examples) < 3:
                    examples.append(
                        f"{record.url!r} ({previous_split}, {split_name})"
                    )
                continue
            seen_urls[record.url] = split_name

    if duplicate_count:
        raise ValueError(
            f"Found {duplicate_count} duplicate URLs within or across dataset "
            f"splits; examples: {', '.join(examples)}."
        )


def build_url_vocabulary(records: Iterable[CsvRecord]) -> dict[str, int]:
    """Create character IDs; reserve 0 for padding and 1 for unknown characters."""
    characters = sorted({character for record in records for character in record.url})
    character_ids = {
        character: index + 2 for index, character in enumerate(characters)
    }
    return {"<pad>": 0, "<unk>": 1, **character_ids}


def build_html_vocabulary(
    records: Iterable[CsvRecord],
    max_size: int,
    min_frequency: int,
) -> dict[str, int]:
    """Create token IDs, keeping frequent training tokens within the size limit."""
    counts: Counter[str] = Counter()
    for record in records:
        counts.update(tokenize_html(record.html))

    frequent_tokens = [
        token
        for token, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        if count >= min_frequency
    ][: max(0, max_size - 2)]
    token_ids = {
        token: index + 2 for index, token in enumerate(frequent_tokens)
    }
    return {"<pad>": 0, "<unk>": 1, **token_ids}


def encode_url(url: str, vocabulary: dict[str, int], max_length: int) -> list[int]:
    """Convert URL characters to IDs, then truncate or pad to a fixed length."""
    ids = [vocabulary.get(character, 1) for character in url[:max_length]]
    return ids + [0] * (max_length - len(ids))


def encode_html(text: str, vocabulary: dict[str, int], max_length: int) -> list[int]:
    """Convert HTML text tokens to IDs, then truncate or pad to a fixed length."""
    tokens = tokenize_html(text)[:max_length]
    ids = [vocabulary.get(token, 1) for token in tokens]
    return ids + [0] * (max_length - len(ids))


class PhishingDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Turn records into the four tensors consumed by the hybrid model."""

    def __init__(
        self,
        records: list[CsvRecord],
        url_vocabulary: dict[str, int],
        html_vocabulary: dict[str, int],
        url_max_len: int,
        html_max_len: int,
    ) -> None:
        self.records = records
        self.url_vocabulary = url_vocabulary
        self.html_vocabulary = html_vocabulary
        self.url_max_len = url_max_len
        self.html_max_len = html_max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        record = self.records[index]
        url_ids = encode_url(record.url, self.url_vocabulary, self.url_max_len)
        html_ids = encode_html(record.html, self.html_vocabulary, self.html_max_len)

        # Return URL IDs, HTML token IDs, HTML availability, and the target label.
        return (
            torch.tensor(url_ids, dtype=torch.long),
            torch.tensor(html_ids, dtype=torch.long),
            torch.tensor(float(bool(record.html)), dtype=torch.float32),
            torch.tensor(float(record.label), dtype=torch.float32),
        )
