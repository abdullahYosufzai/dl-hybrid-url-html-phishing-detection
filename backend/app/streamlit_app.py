from pathlib import Path
from typing import Any

import streamlit as st
import torch

from backend.app.config import ARTIFACTS_DIR
from backend.app.data import clean_html, encode_html, encode_url
from backend.app.model import HybridPhishingModel, model_config_from_checkpoint


CHECKPOINT_PATH = ARTIFACTS_DIR / "best_model.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def load_predictor(
    checkpoint_path: str,
) -> tuple[
    HybridPhishingModel,
    dict[str, int],
    dict[str, int],
    dict[str, Any],
]:
    checkpoint = torch.load(
        Path(checkpoint_path), map_location=DEVICE, weights_only=True
    )
    model = HybridPhishingModel(**model_config_from_checkpoint(checkpoint))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return (
        model,
        checkpoint["url_vocabulary"],
        checkpoint["html_vocabulary"],
        checkpoint,
    )


def main() -> None:
    st.set_page_config(page_title="Hybrid Phishing Detector", page_icon="🛡️")
    st.title("Hybrid Phishing Detector")
    st.write("Analyze a URL and its HTML with the trained URL + content model.")
    st.caption(f"Running on {DEVICE}. Predictions are model estimates, not a guarantee.")

    if not CHECKPOINT_PATH.is_file():
        st.error(
            f"Model checkpoint not found at {CHECKPOINT_PATH}. "
            "Train the model first with `python -m backend.training.train`."
        )
        st.stop()

    model, url_vocabulary, html_vocabulary, checkpoint = load_predictor(
        str(CHECKPOINT_PATH)
    )
    url = st.text_input("URL", placeholder="https://example.com/login")
    html = st.text_area(
        "HTML content (optional)",
        height=240,
        placeholder="<html>...</html>",
    )

    if st.button("Analyze", type="primary"):
        if not url.strip():
            st.error("Enter a URL to get a prediction.")
            return

        cleaned_html = clean_html(html, checkpoint["html_max_chars"])
        url_tensor = torch.tensor(
            [encode_url(url.strip(), url_vocabulary, checkpoint["url_max_len"])],
            dtype=torch.long,
            device=DEVICE,
        )
        html_tensor = torch.tensor(
            [
                encode_html(
                    cleaned_html,
                    html_vocabulary,
                    checkpoint["html_max_len"],
                )
            ],
            dtype=torch.long,
            device=DEVICE,
        )
        has_html = torch.tensor(
            [float(bool(cleaned_html))], dtype=torch.float32, device=DEVICE
        )

        with torch.inference_mode():
            probability = torch.sigmoid(
                model(url_tensor, html_tensor, has_html)
            ).item()

        label = "Phishing" if probability >= checkpoint["threshold"] else "Legitimate"
        st.subheader(label)
        st.metric("Phishing probability", f"{probability:.1%}")
        if not cleaned_html:
            st.info("No readable HTML was provided; this prediction uses the URL branch.")


if __name__ == "__main__":
    main()
