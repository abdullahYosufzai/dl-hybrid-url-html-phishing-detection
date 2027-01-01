from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class HybridPhishingModel(nn.Module):
    """Classify a webpage using URL characters and readable HTML text."""

    def __init__(
        self,
        url_vocab_size: int, #Number of URL tokens
        html_vocab_size: int, #Number of HTML tokens
        url_embedding_dim: int = 48, # URL embedding vector size
        html_embedding_dim: int = 96, #HTML embedding vector size
        url_features: int = 96, #URL extracted feature size
        html_features: int = 128, #HTML extracted feature size
        lstm_hidden_size: int = 96, #Number of LSTM hidden units
        dropout: float = 0.35, #Dropout probability
    ) -> None:
        super().__init__()

        # Embeddings turn discrete input IDs into vectors that the network can learn.
        self.url_embedding = nn.Embedding(
            url_vocab_size, url_embedding_dim, padding_idx=0
        )

        # URL characters are processed by CNN filters that learn local patterns.
        self.url_cnn = nn.Sequential(
            nn.Conv1d(url_embedding_dim, url_features, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(url_features, url_features, kernel_size=5, padding=2),
            nn.ReLU(),
        )

        # HTML tokens use their own embedding and sequence encoder.
        self.html_embedding = nn.Embedding(
            html_vocab_size, html_embedding_dim, padding_idx=0
        )
        self.html_cnn = nn.Conv1d(
            html_embedding_dim, html_features, kernel_size=5, padding=2
        )
        self.html_lstm = nn.LSTM(
            input_size=html_features,
            hidden_size=lstm_hidden_size,
            batch_first=True,
            bidirectional=True,
        )

        # Concatenated features from both branches are classified as one logit.
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(url_features + (2 * lstm_hidden_size) + 1, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        url_ids: torch.Tensor,
        html_ids: torch.Tensor,
        has_html: torch.Tensor,
    ) -> torch.Tensor:
        # URL IDs have shape (batch, characters). Conv1d expects
        # (batch, channels, sequence), so move the embedding dimension.
        url_embeddings = self.url_embedding(url_ids).transpose(1, 2)
        url_sequence = self.url_cnn(url_embeddings)
        url_vector = self.dropout(url_sequence.amax(dim=2))

        # Skip the expensive HTML encoder for samples whose HTML modality is
        # absent; those samples contribute the same zero vector as before.
        html_indices = torch.nonzero(has_html.bool(), as_tuple=True)[0]
        html_vector = self.html_embedding.weight.new_zeros(
            (html_ids.size(0), 2 * self.html_lstm.hidden_size)
        )
        if html_indices.numel():
            available_html_ids = html_ids.index_select(0, html_indices)
            html_lengths = available_html_ids.ne(0).sum(dim=1)
            packed_lengths = html_lengths.clamp(min=1).cpu()

            # The CNN learns local token patterns before the BiLSTM reads context
            # in both directions.
            html_embeddings = self.html_embedding(available_html_ids).transpose(1, 2)
            html_sequence = torch.relu(self.html_cnn(html_embeddings)).transpose(1, 2)
            sequence_mask = (
                torch.arange(
                    available_html_ids.size(1), device=available_html_ids.device
                ).unsqueeze(0)
                < packed_lengths.to(available_html_ids.device).unsqueeze(1)
            )
            html_sequence = html_sequence.masked_fill(
                ~sequence_mask.unsqueeze(2), 0.0
            )

            packed = pack_padded_sequence(
                html_sequence,
                packed_lengths,
                batch_first=True,
                enforce_sorted=False,
            )
            packed_output, _ = self.html_lstm(packed)
            html_output, _ = pad_packed_sequence(
                packed_output,
                batch_first=True,
                total_length=available_html_ids.size(1),
            )
            html_output = html_output.masked_fill(
                ~sequence_mask.unsqueeze(2), -torch.inf
            )
            available_html_vector = html_output.amax(dim=1)
            html_vector = html_vector.index_copy(
                0, html_indices, available_html_vector
            )

        html_vector = self.dropout(html_vector)

        # Late fusion: join the URL vector, HTML vector, and availability flag.
        #squeeze() removes dimensions of size 1 from the tensor, so that the output is a 1D tensor of shape (batch_size,) instead of (batch_size, 1).
        fused = torch.cat((url_vector, html_vector, has_html.unsqueeze(1)), dim=1)
        return self.classifier(fused).squeeze(1)


def model_config_from_checkpoint(checkpoint: dict[str, Any]) -> dict[str, int | float]:
    """Read the exact model settings saved with a trained checkpoint."""
    config = checkpoint.get("model_config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint is missing its model_config.")
    expected_keys = {
        "url_vocab_size",
        "html_vocab_size",
        "url_embedding_dim",
        "html_embedding_dim",
        "url_features",
        "html_features",
        "lstm_hidden_size",
        "dropout",
    }
    if set(config) != expected_keys:
        raise ValueError("Checkpoint has an incomplete or unsupported model_config.")
    return config



#parameter                  Default value	      Purpose
# url_vocab_size	            Required	        Number of URL tokens
# html_vocab_size	            Required	        Number of HTML tokens
# url_embedding_dim	            48	                URL embedding vector size
# html_embedding_dim	        96	                HTML embedding vector size
# url_features	                96	                URL extracted feature size
# html_features	                128	                HTML extracted feature size
# lstm_hidden_size	            96	                Number of LSTM hidden units
# dropout	                    0.35	            Dropout probability