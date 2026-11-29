import runpy
import unittest
from pathlib import Path
import pandas as pd

MODULE = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'src/data_cleaning/prepare_cardio.py'))

class PreparationTests(unittest.TestCase):
    def fixture(self):
        rows = []
        for i in range(60):
            rows.append([str(i), str(15000+i), '1', '165', '65', '120', '80', '1', '1', '0', '0', '1', str(i%2)])
        return pd.DataFrame(rows, columns=MODULE['RAW'], dtype='string')

    def test_missing_target_invalid_type_and_duplicate_audited(self):
        raw = self.fixture()
        raw.loc[0, 'cardio'] = pd.NA
        raw.loc[1, 'age'] = 'unknown'
        raw.loc[3, MODULE['RAW'][1:]] = raw.loc[2, MODULE['RAW'][1:]].values
        kept, audit = MODULE['clean_rows'](raw)
        self.assertEqual(len(kept), 57)
        reasons = '|'.join(audit.reason)
        for reason in ['missing_target', 'invalid_numeric_age', 'duplicate_non_id_record']:
            self.assertIn(reason, reasons)

    def test_group_split_repeatable_and_order_independent(self):
        raw = self.fixture()
        raw.loc[1, MODULE['RAW'][1:-1]] = raw.loc[0, MODULE['RAW'][1:-1]].values
        a, _ = MODULE['clean_rows'](raw)
        b, _ = MODULE['clean_rows'](raw.sample(frac=1, random_state=9))
        first = MODULE['make_manifest'](a)
        pd.testing.assert_frame_equal(first, MODULE['make_manifest'](b))
        self.assertEqual(first.groupby('group_key').assignment.nunique().max(), 1)
        self.assertEqual(first.record_key.nunique(), len(a))
        self.assertEqual(set(first.assignment), {'training', 'validation', 'test'})

if __name__ == '__main__':
    unittest.main()
