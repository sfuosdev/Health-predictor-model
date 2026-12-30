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
    
    def test_split_version_matches_seed(self):
        cleaned, _ = MODULE["clean_rows"](self.fixture())

        for seed in [42, 7]:
            with self.subTest(seed=seed):
                manifest = MODULE["make_manifest"](cleaned, seed=seed)
                self.assertEqual(
                    manifest["split_version"].unique().tolist(),
                    [f"cardio-v1-seed{seed}"],
                )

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

    def assert_excluded(self, changes, expected_reason):
        raw = self.fixture().iloc[:2].copy()
        for column, value in changes.items():
            raw.loc[0, column] = value
        kept, audit = MODULE['clean_rows'](raw)
        self.assertEqual(kept.id.tolist(), ['1'])
        self.assertEqual(audit.record_key.tolist(), ['cardio-0'])
        self.assertIn(expected_reason, audit.iloc[0].reason.split('|'))

    def test_invalid_categorical_codes(self):
        for column, value in [('gender', '0'), ('gender', '3'),
                              ('cholesterol', '0'), ('cholesterol', '4'),
                              ('gluc', '0'), ('gluc', '4'),
                              ('smoke', '-1'), ('smoke', '2'),
                              ('alco', '-1'), ('alco', '2'),
                              ('active', '-1'), ('active', '2'),
                              ('cardio', '-1'), ('cardio', '2')]:
            with self.subTest(column=column, value=value):
                self.assert_excluded({column: value}, f'invalid_code_{column}')

    def test_noninteger_values_in_integer_fields(self):
        for column in ['age', 'gender', 'height', 'ap_hi', 'ap_lo',
                       'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'cardio']:
            with self.subTest(column=column):
                self.assert_excluded({column: '1.5'}, f'noninteger_{column}')

    def test_nonfinite_numeric_values(self):
        for column in ['age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo',
                       'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'cardio']:
            for value in ['NaN', 'inf', '-inf']:
                with self.subTest(column=column, value=value):
                    self.assert_excluded({column: value}, f'invalid_numeric_{column}')

    def test_missing_required_predictors(self):
        for column in ['age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo',
                       'cholesterol', 'gluc', 'smoke', 'alco', 'active']:
            for value in [pd.NA, '', '   ', '?']:
                with self.subTest(column=column, value=value):
                    self.assert_excluded({column: value}, f'missing_{column}')

    def test_nonpositive_measurements(self):
        for column in ['age', 'height', 'weight', 'ap_hi', 'ap_lo']:
            for value in ['0', '-1']:
                with self.subTest(column=column, value=value):
                    self.assert_excluded({column: value}, f'nonpositive_{column}')

    def test_invalid_blood_pressure_relationships(self):
        for systolic, diastolic in [('80', '80'), ('79', '80')]:
            with self.subTest(systolic=systolic, diastolic=diastolic):
                self.assert_excluded({'ap_hi': systolic, 'ap_lo': diastolic},
                                     'systolic_not_above_diastolic')

    def test_bp_guardrail_for_either_pressure(self):
        for changes in [{'ap_hi': '1001'}, {'ap_lo': '1001'}]:
            with self.subTest(changes=changes):
                self.assert_excluded(changes, 'bp_over_1000_review_rule')

    def test_bp_guardrail_boundary_and_valid_fractional_weight(self):
        # 1000 is allowed by the implemented rule; this is not a clinical range.
        for systolic in ['999', '1000']:
            with self.subTest(systolic=systolic):
                raw = self.fixture().iloc[:1].copy()
                raw.loc[0, 'ap_hi'] = systolic
                raw.loc[0, 'weight'] = '65.5'
                kept, audit = MODULE['clean_rows'](raw)
                self.assertEqual(kept.id.tolist(), ['0'])
                self.assertEqual(float(kept.iloc[0].weight), 65.5)
                self.assertTrue(audit.empty)
        # Diastolic 1000 requires systolic >1000, so another rule excludes it.
        self.assert_excluded({'ap_hi': '1001', 'ap_lo': '1000'},
                             'bp_over_1000_review_rule')
        raw = self.fixture().iloc[:1].copy()
        raw.loc[0, ['ap_hi', 'ap_lo']] = ['1001', '1000']
        _, audit = MODULE['clean_rows'](raw)
        self.assertEqual(audit.iloc[0].reason, 'bp_over_1000_review_rule')

    def test_missing_source_ids_raise_value_error(self):
        for value in [pd.NA, '', '   ']:
            with self.subTest(value=value):
                raw = self.fixture().iloc[:2].copy()
                raw.loc[0, 'id'] = value
                with self.assertRaisesRegex(ValueError, 'Source IDs must be present and unique'):
                    MODULE['clean_rows'](raw)

    def test_duplicate_source_ids_raise_value_error(self):
        for value in ['0', ' 0 ']:
            with self.subTest(value=value):
                raw = self.fixture().iloc[:2].copy()
                raw.loc[1, 'id'] = value
                with self.assertRaisesRegex(ValueError, 'Source IDs must be present and unique'):
                    MODULE['clean_rows'](raw)

if __name__ == '__main__':
    unittest.main()
