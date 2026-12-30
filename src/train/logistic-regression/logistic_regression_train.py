import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Resolve paths relative to the repo root so saving works regardless of where you run the script.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "hendrick-custodio"
    / "cleaned_dataset.csv"
)
RESULTS_DIR = PROJECT_ROOT / "results" / "logistic_regression"

# Canonical 11-feature schema shared across the team (excluding target `cardio` and any ID column).
NUMERICAL_FEATURES = ["age_years", "height", "weight", "ap_hi", "ap_lo"]
NOMINAL_FEATURES = ["sex"]
ORDINAL_FEATURES = ["cholesterol", "glucose"]
BINARY_FEATURES = ["smoking", "alcohol", "physical_activity"]
FEATURE_COLUMNS = (
    NUMERICAL_FEATURES
    + NOMINAL_FEATURES
    + ORDINAL_FEATURES
    + BINARY_FEATURES
)
TARGET_COLUMN = "cardio"
SPLIT_COLUMN = "split"
SEED = 0

# Allowed enum categories for sanity-checking the dataset (does not block training).
EXPECTED_ENUMS = {
    "alcohol": {0, 1},
    "cholesterol": {1, 2, 3},
    "glucose": {1, 2, 3},
    "physical_activity": {0, 1},
    "sex": {1, 2},
    "smoking": {0, 1},
}


def validate_enums(df: pd.DataFrame) -> dict[str, list]:
    """Check categorical columns for values outside the expected schema enums."""
    unexpected = {}
    for col, allowed in EXPECTED_ENUMS.items():
        observed = {v for v in df[col].dropna().tolist()}
        extra = sorted(observed - allowed)
        if extra:
            unexpected[col] = extra
    return unexpected


def build_pipeline() -> Pipeline:
    """Bundle preprocessing and LogisticRegression so raw schema inputs stay together."""
    preprocessor = ColumnTransformer(
        transformers=[
            # Median imputation resists outliers; scaling helps linear models converge.
            (
                "numerical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                NUMERICAL_FEATURES,
            ),
            # One-hot encode nominal sex so it is not treated as an ordered number.
            (
                "nominal",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]),
                NOMINAL_FEATURES,
            ),
            # Ordinal categories keep their 1/2/3 order; impute missing values with the mode.
            (
                "ordinal",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]),
                ORDINAL_FEATURES,
            ),
            # Binary flags (0/1) only need mode imputation.
            (
                "binary",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]),
                BINARY_FEATURES,
            ),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", LogisticRegression(random_state=SEED, max_iter=1000)),
    ])


def resolve_splits(df: pd.DataFrame):
    """Use the dataset's fixed train/val/test split if present; otherwise fall back to 70/10/20."""
    if SPLIT_COLUMN in df.columns:
        train_df = df[df[SPLIT_COLUMN] == "train"]
        val_df = df[df[SPLIT_COLUMN].isin(["val", "validation", "dev"])]
        test_df = df[df[SPLIT_COLUMN] == "test"]
        if not train_df.empty and not val_df.empty and not test_df.empty:
            return (
                train_df[FEATURE_COLUMNS],
                val_df[FEATURE_COLUMNS],
                test_df[FEATURE_COLUMNS],
                train_df[TARGET_COLUMN],
                val_df[TARGET_COLUMN],
                test_df[TARGET_COLUMN],
                f"column:{SPLIT_COLUMN}",
                False,
            )

    # Stratified dry-run split: 70% train, 10% validation, 20% test (never tune on test).
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(2 / 3), random_state=SEED, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test, "local_70_10_20_dry_run", True


def main() -> None:
    # Load dataset and fail early if the finalized schema columns are missing.
    df = pd.read_csv(DATA_PATH)
    df = df.rename(columns={
        "age": "age_years",
        "gender": "sex",
        "gluc": "glucose",
        "smoke": "smoking",
        "alco": "alcohol",
        "active": "physical_activity",
    })
    missing_cols = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required schema columns: {missing_cols}")

    unexpected_enums = validate_enums(df)
    X_train, X_val, X_test, y_train, y_val, y_test, split_version, is_dry_run = resolve_splits(df)

    # Fit preprocessing and the classifier on training rows only to prevent data leakage.
    model = build_pipeline()
    model.fit(X_train, y_train)

    # Score validation for the benchmark scorecard; log test separately as a dry run.
    class_labels = model.named_steps["classifier"].classes_.tolist()
    val_preds = model.predict(X_val)
    test_preds = model.predict(X_test)

    val_macro_f1 = float(f1_score(y_val, val_preds, average="macro"))
    test_macro_f1 = float(f1_score(y_test, test_preds, average="macro"))
    val_cm = confusion_matrix(y_val, val_preds, labels=class_labels)
    test_cm = confusion_matrix(y_test, test_preds, labels=class_labels)

    # Save the full pipeline so teammates can call .predict() directly on schema rows.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = RESULTS_DIR / "model.joblib"
    scorecard_path = RESULTS_DIR / "validation.json"
    dry_run_path = RESULTS_DIR / "dry_run_test.json"
    joblib.dump(model, model_path)

    script_rel = Path(__file__).resolve().relative_to(PROJECT_ROOT).as_posix()
    dataset_rel = DATA_PATH.relative_to(PROJECT_ROOT).as_posix()
    repro_cmd = f"python {script_rel}"

    scorecard = {
        "dataset": dataset_rel,
        "schema_version": "cardio_11_features_v1",
        "feature_columns": FEATURE_COLUMNS,
        "split_version": split_version,
        "is_dry_run": is_dry_run,
        "unexpected_enum_values": unexpected_enums,
        "split_counts": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "class_labels": class_labels,
        "macro_f1": val_macro_f1,
        "confusion_matrix": val_cm.tolist(),
        "reproduction_command": repro_cmd,
    }
    scorecard_path.write_text(json.dumps(scorecard, indent=4))

    dry_run_report = {
        "dataset": dataset_rel,
        "schema_version": "cardio_11_features_v1",
        "split_version": split_version,
        "evaluation_split": "test_dry_run_only",
        "note": "Logged separately from validation.json; do not use for model selection.",
        "unexpected_enum_values": unexpected_enums,
        "test_rows": int(len(X_test)),
        "class_labels": class_labels,
        "test_macro_f1": test_macro_f1,
        "test_confusion_matrix": test_cm.tolist(),
        "reproduction_command": repro_cmd,
    }
    dry_run_path.write_text(json.dumps(dry_run_report, indent=4))

    # Smoke-test reloading the saved artifact on one validation row.
    loaded_model = joblib.load(model_path)
    test_prediction = loaded_model.predict(X_val.iloc[:1])[0]

    # Print the full benchmark summary, formatted confusion matrix, and saved paths.
    print("\n" + "=" * 48)
    print("       LOGISTIC REGRESSION RESULTS")
    print("=" * 48)
    print(f"\nSplit Version:     {split_version} (dry_run={is_dry_run})")
    print(
        f"Split Counts:      train={len(X_train)}, val={len(X_val)}, test={len(X_test)}"
    )
    print(f"Val Macro-F1:      {val_macro_f1:.4f}")
    print(f"Test Macro-F1:     {test_macro_f1:.4f} (dry run)")
    if unexpected_enums:
        print(f"Enum Warnings:     {unexpected_enums}")

    print("\nValidation Confusion Matrix:")
    print("                 Predicted")
    header = "                 " + "  ".join(f"{label:>6}" for label in class_labels)
    print(header)
    for label, row in zip(class_labels, val_cm):
        cells = "  ".join(f"{value:6}" for value in row)
        print(f"Actual {str(label):<7} {cells}")

    print("\nExample Prediction:")
    print(f"Predicted class:   {test_prediction}")
    print(f"Actual class:      {y_val.iloc[0]}")

    print("\nModel Artifacts:")
    print(f"Saved pipeline:    {model_path}")
    print(f"Val scorecard:     {scorecard_path}")
    print(f"Test dry-run log:  {dry_run_path}")
    print("=" * 48)


if __name__ == "__main__":
    main()