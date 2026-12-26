import unittest

from backend.app.data import CsvRecord, validate_split_isolation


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


if __name__ == "__main__":
    unittest.main()
