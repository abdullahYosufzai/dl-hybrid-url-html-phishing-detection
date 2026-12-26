import unittest

import torch

from backend.app.model import HybridPhishingModel


class HybridPhishingModelTests(unittest.TestCase):
    def test_missing_html_is_ignored_in_mixed_batch(self) -> None:
        model = HybridPhishingModel(
            url_vocab_size=16,
            html_vocab_size=16,
            url_embedding_dim=4,
            html_embedding_dim=4,
            url_features=4,
            html_features=4,
            lstm_hidden_size=2,
            dropout=0,
        )
        model.eval()
        url_ids = torch.tensor([[2, 3, 0], [4, 5, 0]])
        html_ids = torch.tensor([[0, 0, 0], [6, 7, 0]])
        has_html = torch.tensor([0.0, 1.0])

        with torch.inference_mode():
            baseline = model(url_ids, html_ids, has_html)
            changed_missing_html = html_ids.clone()
            changed_missing_html[0] = torch.tensor([8, 9, 0])
            changed = model(url_ids, changed_missing_html, has_html)

        self.assertTrue(torch.isfinite(baseline).all())
        self.assertTrue(torch.allclose(baseline, changed))


if __name__ == "__main__":
    unittest.main()
