import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from backend.app.main import get_project_info


class ProjectInfoEndpointTests(unittest.TestCase):
    def test_returns_latest_summary_metrics_and_history(self) -> None:
        artifacts = {
            "dataset_summary.json": {"total_rows": 476048},
            "test_metrics.json": {"test_samples": 71406},
            "training_history.json": {"train_loss": [0.08]},
        }
        with tempfile.TemporaryDirectory() as directory:
            artifact_dir = Path(directory)
            for name, content in artifacts.items():
                (artifact_dir / name).write_text(json.dumps(content))

            with patch("backend.app.main.ARTIFACTS_DIR", artifact_dir):
                result = get_project_info()

        self.assertEqual(result["dataset"]["total_rows"], 476048)
        self.assertEqual(result["metrics"]["test_samples"], 71406)
        self.assertEqual(result["history"]["train_loss"], [0.08])

    def test_reports_missing_artifacts_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch("backend.app.main.ARTIFACTS_DIR", Path(directory)):
                with self.assertRaises(HTTPException) as raised:
                    get_project_info()

        self.assertEqual(raised.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
