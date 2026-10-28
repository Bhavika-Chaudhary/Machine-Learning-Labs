
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

# This file is inside lab04/src/.
# Therefore, ROOT points to the lab04 directory.
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

EXPECTED_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]

NUMERIC = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]

CATEGORICAL = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

RANGES = {
    "age": (17, 90),
    "hours-per-week": (1, 99),
    "capital-gain": (0, 99999),
    "capital-loss": (0, 4356),
}


# ============================================================
# 2. DATA INGESTION
# ============================================================

def load_raw_data() -> pd.DataFrame:
    """Load the original Adult dataset without cleaning its values."""

    dataset = fetch_openml(
        name="adult",
        version=2,
        as_frame=True,
    )

    X = dataset.data.copy()
    y = dataset.target.copy()

    # Standardize column names only.
    X.columns = [
        str(column).strip().lower().replace("_", "-")
        for column in X.columns
    ]

    y = y.rename("income")

    data = X.copy()
    data["income"] = y

    return data[EXPECTED_COLUMNS]


# ============================================================
# 3. DATA VALIDATION
# ============================================================

def validate_raw_data(data: pd.DataFrame) -> dict:
    """Validate the raw data and report violations."""

    report = {
        "row_count": int(len(data)),
        "column_count": int(data.shape[1]),
        "expected_row_count": 48842,
        "expected_column_count": 15,
        "row_count_matches_expected": len(data) == 48842,
        "column_count_matches_expected": data.shape[1] == 15,
        "columns_match_expected": list(data.columns) == EXPECTED_COLUMNS,
        "dtype_summary": {
            column: str(data[column].dtype)
            for column in data.columns
        },
        "null_counts": {
            column: int(data[column].isna().sum())
            for column in data.columns
        },
        "question_mark_counts": {
            column: int(
                data[column]
                .astype("string")
                .str.strip()
                .eq("?")
                .sum()
            )
            for column in data.columns
        },
        "range_violations": {},
        "exact_duplicate_rows": int(data.duplicated().sum()),
        "income_values": sorted(
            data["income"].dropna().astype(str).unique().tolist()
        ),
    }

    for column, (lower, upper) in RANGES.items():
        values = pd.to_numeric(data[column], errors="coerce")

        invalid = values.notna() & ~values.between(lower, upper)

        report["range_violations"][column] = {
            "minimum": (
                float(values.min())
                if values.notna().any()
                else None
            ),
            "maximum": (
                float(values.max())
                if values.notna().any()
                else None
            ),
            "allowed_range": [lower, upper],
            "violation_count": int(invalid.sum()),
            "sample_row_indices": [
                int(index) for index in data.index[invalid][:20]
            ],
        }

    labels = set(data["income"].dropna().astype(str).str.strip())

    report["unexpected_income_labels"] = sorted(
        labels - {"<=50K", ">50K", "<=50K.", ">50K."}
    )

    return report


# ============================================================
# 4. CLEANING AFTER THE TRAIN/TEST SPLIT
# ============================================================

def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Convert missing markers and numeric columns to compatible types.

    This function does not fit an imputer or calculate statistics.
    It can therefore be applied after splitting the raw dataset.
    """

    data = data.copy()

    for column in CATEGORICAL:
        data[column] = (
            data[column]
            .astype(object)
            .apply(
                lambda value: (
                    value.strip()
                    if isinstance(value, str)
                    else np.nan
                )
            )
            .replace("?", np.nan)
        )

    for column in NUMERIC:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    return data


def prepare_labels(labels: pd.Series) -> pd.Series:
    """Convert income labels to binary values."""

    normalized = (
        labels.astype("string")
        .str.strip()
        .str.rstrip(".")
    )

    return normalized.map({
        "<=50K": 0,
        ">50K": 1,
    })


# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

class AdultFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add the two derived features required by the lab."""

    def __init__(self, add_derived=True):
        self.add_derived = add_derived

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = X.copy()

        if self.add_derived:
            # Capital gain minus capital loss.
            result["capital-net"] = (
                result["capital-gain"]
                - result["capital-loss"]
            )

            # Hours worked per week divided by age minus 16.
            denominator = result["age"] - 16
            denominator = denominator.replace(0, np.nan)

            result["hours-per-age"] = (
                result["hours-per-week"] / denominator
            )

            result["hours-per-age"] = (
                result["hours-per-age"]
                .replace([np.inf, -np.inf], np.nan)
            )

        return result


# ============================================================
# 6. TRAIN-ONLY OUTLIER CLIPPING
# ============================================================

class TrainQuantileClipper(BaseEstimator, TransformerMixin):
    """Learn clipping thresholds from training data only."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        self.lower_ = X[self.columns].quantile(0.01)
        self.upper_ = X[self.columns].quantile(0.99)

        return self

    def transform(self, X):
        result = X.copy()

        result[self.columns] = result[self.columns].clip(
            lower=self.lower_,
            upper=self.upper_,
            axis=1,
        )

        return result


# ============================================================
# 7. PREPROCESSING PIPELINE
# ============================================================

def make_preprocessor(add_derived: bool) -> Pipeline:
    """Build a leakage-free preprocessing pipeline."""

    numeric_columns = NUMERIC.copy()

    if add_derived:
        numeric_columns += [
            "capital-net",
            "hours-per-age",
        ]

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore"),
        ),
    ])

    column_transformer = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            numeric_columns,
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL,
        ),
    ])

    return Pipeline([
        (
            "engineer",
            AdultFeatureEngineer(add_derived=add_derived),
        ),
        (
            "clip",
            TrainQuantileClipper(columns=NUMERIC),
        ),
        (
            "preprocessor",
            column_transformer,
        ),
    ])


# ============================================================
# 8. LABEL-QUALITY CHECK
# ============================================================

def audit_conflicting_labels(raw: pd.DataFrame) -> int:
    """
    Find identical feature combinations associated with
    conflicting income labels.
    """

    feature_columns = [
        column
        for column in raw.columns
        if column != "income"
    ]

    # Grouping uses the original features, including '?' markers.
    # Different income labels within one feature group indicate conflict.
    conflicts = (
        raw.groupby(
            feature_columns,
            dropna=False,
            observed=True,
        )["income"]
        .nunique(dropna=False)
        .gt(1)
    )

    return int(conflicts.sum())


# ============================================================
# 9. MAIN PIPELINE
# ============================================================

def main():

    # --------------------------------------------------------
    # A. Ingestion
    # --------------------------------------------------------

    print("Loading UCI Adult from OpenML...")

    raw = load_raw_data()

    print(
        f"Ingested rows={len(raw)}, "
        f"columns={raw.shape[1]} "
        "(expected 48842 x 15)"
    )

    # Save validation findings before cleaning.
    validation = validate_raw_data(raw)

    (RESULTS / "validation_report.json").write_text(
        json.dumps(validation, indent=2),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # B. Split BEFORE cleaning and fitting transformations
    # --------------------------------------------------------

    labels = prepare_labels(raw["income"])

    valid_labels = labels.notna()

    # The Adult dataset is expected to have valid target labels.
    # If any are invalid, report them instead of silently dropping them.
    if not valid_labels.all():
        invalid_count = int((~valid_labels).sum())

        raise ValueError(
            f"Found {invalid_count} invalid income labels. "
            "Inspect validation_report.json before proceeding."
        )

    X_raw = raw.drop(columns=["income"])
    y = labels.astype(int)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=0.30,
        random_state=SEED,
        stratify=y,
    )

    print(f"Training rows before deduplication: {len(X_train_raw)}")
    print(f"Test rows: {len(X_test_raw)}")

    # --------------------------------------------------------
    # C. Clean the split data
    # --------------------------------------------------------

    X_train = prepare_features(X_train_raw)
    X_test = prepare_features(X_test_raw)

    # Drop exact duplicate training rows, including the label.
    # Do not deduplicate the test set.
    training_data = X_train.copy()
    training_data["_target"] = y_train

    rows_before = len(training_data)

    training_data = training_data.drop_duplicates()

    duplicates_removed = rows_before - len(training_data)

    y_train = training_data.pop("_target")
    X_train = training_data

    print(
        f"Exact duplicate training rows removed: "
        f"{duplicates_removed}"
    )

    # --------------------------------------------------------
    # D. Prepare the 50-row manual audit sample
    # --------------------------------------------------------

    audit_size = min(50, len(raw))

    audit_sample = raw.sample(
        n=audit_size,
        random_state=SEED,
    )

    audit_sample.to_csv(
        RESULTS / "manual_audit_sample_50.csv",
        index=False,
    )

    conflicting_groups = audit_conflicting_labels(raw)

    # --------------------------------------------------------
    # E. Compare models with and without derived features
    # --------------------------------------------------------

    metrics = {}
    fitted_with_features = None

    for add_derived in (False, True):

        print(
            "\nTraining Logistic Regression: "
            + (
                "with derived features"
                if add_derived
                else "without derived features"
            )
        )

        preprocessing = make_preprocessor(
            add_derived=add_derived,
        )

        model = Pipeline([
            ("prep", preprocessing),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1500,
                    random_state=SEED,
                ),
            ),
        ])

        # All learned preprocessing is fitted on training data.
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        key = (
            "with_derived_features"
            if add_derived
            else "without_derived_features"
        )

        metrics[key] = {
            "accuracy": float(
                accuracy_score(y_test, predictions)
            ),
            "f1": float(
                f1_score(y_test, predictions)
            ),
            "classification_report": classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0,
            ),
        }

        print(f"Accuracy: {metrics[key]['accuracy']:.4f}")
        print(f"F1 score: {metrics[key]['f1']:.4f}")

        if add_derived:
            fitted_with_features = model.named_steps["prep"]

    # --------------------------------------------------------
    # F. Save the fitted preprocessor
    # --------------------------------------------------------

    joblib.dump(
        fitted_with_features,
        RESULTS / "preprocessor.joblib",
    )

    # --------------------------------------------------------
    # G. Process training data and calculate SHA256
    # --------------------------------------------------------

    processed = fitted_with_features.transform(X_train)

    if hasattr(processed, "tocsr"):
        processed_df = pd.DataFrame.sparse.from_spmatrix(
            processed
        )
    else:
        processed_df = pd.DataFrame(processed)

    processed_path = RESULTS / "processed_train.csv"

    processed_df.to_csv(
        processed_path,
        index=False,
    )

    sha256 = hashlib.sha256(
        processed_path.read_bytes()
    ).hexdigest()

    # --------------------------------------------------------
    # H. Save reproducibility configuration
    # --------------------------------------------------------

    config = {
        "dataset": {
            "name": "UCI Adult via OpenML",
            "openml_name": "adult",
            "version": 2,
        },
        "random_seed": SEED,
        "expected_raw_shape": [48842, 15],
        "split": {
            "test_size": 0.30,
            "stratified": True,
            "random_state": SEED,
            "performed_before_cleaning": True,
        },
        "missing_marker": "?",
        "imputation": {
            "numeric": "median",
            "categorical": "most_frequent",
            "fit_on": "training data only",
        },
        "outlier_clipping": {
            "quantiles": [0.01, 0.99],
            "fit_on": "training data only",
        },
        "duplicates": {
            "policy": "drop exact duplicates from training only",
            "training_rows_removed": int(duplicates_removed),
            "test_set_deduplicated": False,
        },
        "derived_features": {
            "capital-net": "capital-gain - capital-loss",
            "hours-per-age": "hours-per-week / (age - 16)",
        },
        "label_quality": {
            "conflicting_duplicate_feature_groups": (
                conflicting_groups
            ),
            "manual_audit_sample_size": audit_size,
            "manual_audit_file": "results/manual_audit_sample_50.csv",
            "manual_audit_completed": False,
        },
        "metrics": metrics,
        "processed_training_file": "results/processed_train.csv",
        "processed_training_sha256": sha256,
    }

    (RESULTS / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # I. Write report.md in the lab04 root directory
    # --------------------------------------------------------

    report_lines = [
        "# Lab 4: Data Pipeline and Quality",
        "",
        "## 1. Problem definition",
        "",
        "The objective is to predict whether annual income exceeds "
        "$50,000 using 14 features from the UCI Adult dataset.",
        "",
        "The output is binary income classification. Accuracy and "
        "F1 score are used for evaluation. The pipeline must be "
        "reproducible and avoid data leakage.",
        "",
        "## 2. Data ingestion",
        "",
        f"- Raw row count: {len(raw)}",
        f"- Raw column count: {raw.shape[1]}",
        f"- Expected shape: 48,842 rows x 15 columns",
        "- Raw values are preserved during ingestion.",
        "",
        "## 3. Validation",
        "",
        f"- Column schema matches: "
        f"{validation['columns_match_expected']}",
        f"- Exact duplicate raw rows: "
        f"{validation['exact_duplicate_rows']}",
        f"- Null counts: "
        f"`{json.dumps(validation['null_counts'])}`",
        f"- Question-mark counts: "
        f"`{json.dumps(validation['question_mark_counts'])}`",
        f"- Range violations: "
        f"`{json.dumps(validation['range_violations'])}`",
        "",
        "Full validation details are stored in "
        "`results/validation_report.json`.",
        "",
        "## 4. Cleaning and transformation",
        "",
        "- A stratified 70/30 train/test split was performed "
        "before cleaning.",
        "- Numeric missing values are imputed using training "
        "medians.",
        "- Categorical missing values are imputed using the "
        "training most-frequent value.",
        "- Numeric clipping thresholds use the 1st and 99th "
        "percentiles calculated from training data.",
        "- Exact duplicate training rows were removed; the test "
        "set was not deduplicated.",
        f"- Training rows removed as duplicates: "
        f"{duplicates_removed}",
        "",
        "## 5. Feature engineering and model evaluation",
        "",
    ]

    for key, result in metrics.items():
        report_lines.extend([
            f"### {key.replace('_', ' ').title()}",
            "",
            f"- Accuracy: {result['accuracy']:.4f}",
            f"- F1 score: {result['f1']:.4f}",
            "",
        ])

    report_lines.extend([
        "## 6. Label-quality check",
        "",
        f"- Duplicate feature groups with conflicting income "
        f"labels: {conflicting_groups}",
        f"- Random sample size: {audit_size}",
        "- Sample file: `results/manual_audit_sample_50.csv`",
        "- Manual inspection against the official data dictionary "
        "is still required. Record impossible values and findings "
        "before submitting.",
        "",
        "## 7. Reproducibility",
        "",
        f"- Processed training SHA256: `{sha256}`",
        "- Configuration: `results/config.yaml`",
        "- Fitted preprocessor: `results/preprocessor.joblib`",
        "- Processed training data: `results/processed_train.csv`",
        "- Validation report: `results/validation_report.json`",
        "",
        "## Data card",
        "",
        "### Source",
        "UCI Adult / Census Income dataset, retrieved using "
        "`fetch_openml(name='adult', version=2, as_frame=True)`.",
        "",
        "### Intended use",
        "Educational binary income classification and pipeline "
        "experimentation. This model is not suitable for making "
        "real hiring, credit, or other high-impact decisions.",
        "",
        "### Size",
        "Expected raw dataset size: 48,842 rows and 15 columns.",
        "",
        "### License",
        "Verify and record the current license or terms from the "
        "official dataset source before redistribution.",
        "",
        "### Known biases",
        "The dataset reflects historical US Census data and may "
        "not represent current populations or other countries. "
        "Historical income labels and demographic attributes may "
        "introduce bias. Accuracy and F1 alone do not establish "
        "fairness.",
        "",
        "### Privacy concerns",
        "The dataset contains demographic and socioeconomic "
        "attributes. Do not attempt to identify individuals or "
        "use this educational model for consequential decisions.",
        "",
        "### Reproducibility",
        "Run `python src/run_lab04.py` from the lab04 directory. "
        "Generated artifacts are saved under `results/`.",
        "",
    ])

    (ROOT / "report.md").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # J. Print generated artifacts
    # --------------------------------------------------------

    print("\nPipeline completed.")

    print("\nGenerated files:")

    for path in sorted(RESULTS.iterdir()):
        print(f" - {path.relative_to(ROOT)}")

    print(" - report.md")

    print("\nProcessed training SHA256:")
    print(sha256)

    print(
        "\nIMPORTANT: Inspect all 50 rows in "
        "results/manual_audit_sample_50.csv against the "
        "official Adult data dictionary. Complete and document "
        "the manual audit before submitting."
    )


if __name__ == "__main__":
    main()
