from dataclasses import dataclass
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
# Keep dataset and trained-model locations consistent across training and API code.
DATASETS_DIR = BACKEND_DIR / "datasets"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"


@dataclass(frozen=True)
class TrainConfig:
    # Maximum input sizes used by the URL and HTML sequence encoders.
    url_max_len: int = 256
    html_max_chars: int = 20_000
    html_max_len: int = 384
    max_html_vocab: int = 30_000
    min_token_frequency: int = 2

    # Optimization settings for supervised binary classification.
    batch_size: int = 128
    epochs: int = 12
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5

    # Reproducible initialization and training-data shuffling.
    seed: int = 42


DEFAULT_CONFIG = TrainConfig()
