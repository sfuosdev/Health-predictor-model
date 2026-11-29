# Cardio preparation — draft for review

Use the original uploaded cardio_train.csv (semicolon-separated). Do not edit the raw file.

From the Health-predictor-model repository root, install dependencies and run:

    python3 -m pip install -r requirements-cardio.txt
    python3 -m unittest discover -s tests -v
    python3 src/data_cleaning/prepare_cardio.py --input /path/to/cardio_train.csv

The preparation script is src/data_cleaning/prepare_cardio.py and its tests are tests/test_prepare_cardio.py. Review the generated data files before adding them to Git.

Outputs in data/processed:
- development.csv: training and validation records, with assignment column.
- test.csv: reserved final scoring records; do not use for model selection.
- split_manifest.csv: stable record key, profile group, partition, assignment, version.
- excluded_rows.csv: excluded record keys and all applicable reasons.
- input_schema.json and example_request.json: eleven prediction inputs; target and identifiers excluded. Example is synthetic.
- preparation_summary.json: input checksum, counts, seed, and limitations.

Raw 70,000; retained 68,694; excluded 1,306. Training 48,084; validation 6,870; test 13,740. The near 50/50 ratio is target class balance, not a supplied train/test split. Proposed proportions are approximately 70/10/20 with seed 42; both models must use the same manifest. This is a project choice, not an algorithm-specific requirement.

Rules: trim strings; require numeric measurements and valid categorical codes; exclude missing target or required numeric fields, nonfinite/invalid numbers, noninteger integer fields, nonpositive age/height/weight/pressures, systolic pressure <= diastolic pressure, and pressure >1,000. The last rule is a draft magnitude/unit-error guardrail, not a clinical cutoff. Exact duplicate records excluding ID retain the lexicographically first source ID; removed keys are audited. A record can have multiple reasons, so reason counts do not add to excluded count. No imputation, scaling, outlier fitting, or learned feature selection occurs here. These belong in model pipelines fitted on training only.

Age_years = age in days /365.25, with fractional years preserved. Original gender codes 1/2 are kept as Sex. Confirm source code meanings before adding display labels. cardio remains the target, allowed labels 0/1; confirm target description in source documentation before release.

Identical predictor profiles (even with conflicting labels) share a group. No verified patient identifier exists in this file: IDs identify records, not established unique patients. Therefore patient separation cannot be guaranteed from this file alone. No official test split or dates were supplied. Do not claim temporal validation. Positive extreme heights/weights are flagged in the summary and retained pending review; review those before approving final outputs. Missing predictors currently cause exclusion; document any team decision to retain them instead.

The original upload is pinned by SHA-256 in the summary; its upstream release version is unverified. Requirements pin the versions used for this run. Rerunning the same bytes/rules/environment reproduces outputs. A changed input checksum or manifest aborts if the destination already contains outputs; use a new version directory for changed rules/data. Existing external authoritative manifests must be integrated rather than overwritten; this draft generates the first manifest because none was supplied.

Before handoff: agree the cleaning bounds and missing-input rule, confirm source metadata and patient limitations, review flagged extremes, and publish schema/example to Hendrick, Shahar, Elliot, and Destiny. Share development file plus split version with both model owners together; Shahar uses test only after model choice is recorded. Issue #19 remains in progress until review and repository integration finish.
