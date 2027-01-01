from dataclasses import dataclass
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
# Keep dataset and trained-model locations consistent across training and API code.
DATASETS_DIR = BACKEND_DIR / "datasets"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"  

# In deep learning, artifacts/ is the folder used to store all outputs produced during training, and best_model.pt is the saved PyTorch file containing the weights of your highest-performing model.
# 1. The artifacts/ Directory
# When you run an experiment, your code generates files that you need to keep for evaluation or deployment. Instead of cluttering your main project folder, you save them in a dedicated artifacts/ directory.
# Common files stored inside artifacts/ include:
# • Model checkpoints: Saved weights (like best_model.pt or last_model.pt).
# • Training logs & metrics: CSV or JSON files tracking loss and accuracy per epoch.
# • Visualizations: Loss curves, confusion matrices, or sample predictions.
# • Preprocessing objects: Fitted scalers, tokenizers, or label encoders needed at inference time.
# 2. best_model.pt
# The .pt (or .pth) extension stands for PyTorch. As a model trains over many epochs, it might peak in performance midway and then start overfitting. To prevent losing that peak performance, you track validation loss or accuracy after every epoch and overwrite best_model.pt only when the model improves.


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
    # \(1e^{-3} = 1 \times 10^{-3}\) = 0.001


    weight_decay: float = 1e-5
    #\(1e^{-5} = 1 \times 10^{-5}\) = 0.00001

    # Reproducible initialization and training-data shuffling.
    seed: int = 42
    
    # 1. Initializing model weights.
    # 2. Shuffling training data.
    # 3. Splitting datasets into training and testing sets.
    # 4. Some random sampling operations.
    # Without a fixed seed, these operations may produce different results every time you run your code.
    # With a fixed seed, you can reproduce the same random sequence, provided the environment and random operations remain consistent.


DEFAULT_CONFIG = TrainConfig()
