import unittest
import pandas as pd


class CleaningChecks(unittest.TestCase):
    def test_missing_target_keeps_original_keys(self):
        data = pd.DataFrame({
            "key": ["A", "B", "C"],
            "target": [1, None, 0],
        })
        cleaned = data.loc[data["target"].notna()]
        self.assertEqual(cleaned["key"].tolist(), ["A", "C"])

    def test_detects_duplicate(self):
        data = pd.DataFrame({
            "key": ["A", "A", "B"],
            "target": [1, 1, 0],
        })
        self.assertEqual(int(data.duplicated().sum()), 1)

    def test_detects_incorrect_numeric_type(self):
        data = pd.DataFrame({
            "age": ["45", "unknown", "60"],
        })
        converted = pd.to_numeric(data["age"], errors="coerce")
        invalid = converted.isna() & data["age"].notna()
        self.assertEqual(invalid.tolist(), [False, True, False])


if __name__ == "__main__":
    unittest.main()