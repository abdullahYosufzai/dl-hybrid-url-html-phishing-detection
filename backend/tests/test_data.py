import unittest

from backend.app.data import CsvRecord, validate_split_isolation
from backend.training.train import build_dataset_summary


class ValidateSplitIsolationTests(unittest.TestCase):
    def test_accepts_disjoint_urls(self) -> None:
        validate_split_isolation(
            {
                "train": [CsvRecord("https://train.example", "", 0, "test")],
                "val": [CsvRecord("https://val.example", "", 1, "test")],
                "test": [CsvRecord("https://test.example", "", 0, "test")],
            }
        )

    def test_rejects_duplicate_within_a_split(self) -> None:
        records = CsvRecord("https://duplicate.example", "", 0, "test")
        with self.assertRaisesRegex(ValueError, "duplicate URLs"):
            validate_split_isolation({"train": [records, records]})

    def test_rejects_url_shared_across_splits(self) -> None:
        record = CsvRecord("https://shared.example", "", 0, "test")
        with self.assertRaisesRegex(ValueError, "train, test"):
            validate_split_isolation(
                {"train": [record], "test": [record]}
            )


class DatasetSummaryTests(unittest.TestCase):
    def test_summarizes_class_sources_and_html_coverage(self) -> None:
        summary = build_dataset_summary(
            {
                "train": [
                    CsvRecord("https://a.example", "visible words", 0, "SourceA"),
                    CsvRecord("https://b.example", "", 1, "SourceB"),
                ],
                "val": [
                    CsvRecord("https://c.example/path", "text", 1, "SourceA"),
                ],
                "test": [],
            }
        )

        self.assertEqual(summary["total_rows"], 3)
        self.assertEqual(
            summary["class_distribution"], {"legitimate": 1, "phishing": 2}
        )
        self.assertEqual(summary["readable_html_rows"], 2)
        self.assertEqual(summary["splits"]["train"]["rows"], 2)
        self.assertEqual(summary["splits"]["train"]["readable_html_rows"], 1)
        self.assertAlmostEqual(summary["url_length"]["mean"], 56 / 3)
        self.assertEqual(summary["cleaned_html_text_length"]["max"], 13)


if __name__ == "__main__":
    unittest.main()
