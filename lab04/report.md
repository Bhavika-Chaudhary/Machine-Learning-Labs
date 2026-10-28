# Lab 4: Data Pipeline and Quality

## 1. Problem definition

The objective is to predict whether annual income exceeds $50,000 using 14 features from the UCI Adult dataset.

The output is binary income classification. Accuracy and F1 score are used for evaluation. The pipeline must be reproducible and avoid data leakage.

## 2. Data ingestion

- Raw row count: 48842
- Raw column count: 15
- Expected shape: 48,842 rows x 15 columns
- Raw values are preserved during ingestion.

## 3. Validation

- Column schema matches: True
- Exact duplicate raw rows: 52
- Null counts: `{"age": 0, "workclass": 2799, "fnlwgt": 0, "education": 0, "education-num": 0, "marital-status": 0, "occupation": 2809, "relationship": 0, "race": 0, "sex": 0, "capital-gain": 0, "capital-loss": 0, "hours-per-week": 0, "native-country": 857, "income": 0}`
- Question-mark counts: `{"age": 0, "workclass": 0, "fnlwgt": 0, "education": 0, "education-num": 0, "marital-status": 0, "occupation": 0, "relationship": 0, "race": 0, "sex": 0, "capital-gain": 0, "capital-loss": 0, "hours-per-week": 0, "native-country": 0, "income": 0}`
- Range violations: `{"age": {"minimum": 17.0, "maximum": 90.0, "allowed_range": [17, 90], "violation_count": 0, "sample_row_indices": []}, "hours-per-week": {"minimum": 1.0, "maximum": 99.0, "allowed_range": [1, 99], "violation_count": 0, "sample_row_indices": []}, "capital-gain": {"minimum": 0.0, "maximum": 99999.0, "allowed_range": [0, 99999], "violation_count": 0, "sample_row_indices": []}, "capital-loss": {"minimum": 0.0, "maximum": 4356.0, "allowed_range": [0, 4356], "violation_count": 0, "sample_row_indices": []}}`

Full validation details are stored in `results/validation_report.json`.

## 4. Cleaning and transformation

- A stratified 70/30 train/test split was performed before cleaning.
- Numeric missing values are imputed using training medians.
- Categorical missing values are imputed using the training most-frequent value.
- Numeric clipping thresholds use the 1st and 99th percentiles calculated from training data.
- Exact duplicate training rows were removed; the test set was not deduplicated.
- Training rows removed as duplicates: 24

## 5. Feature engineering and model evaluation

### Without Derived Features

- Accuracy: 0.8540
- F1 score: 0.6601

### With Derived Features

- Accuracy: 0.8575
- F1 score: 0.6690

## 6. Label-quality check

- Duplicate feature groups with conflicting income labels: 5
- Random sample size: 50
- Sample file: `results/manual_audit_sample_50.csv`
- Manual inspection against the official data dictionary is still required. Record impossible values and findings before submitting.

## 7. Reproducibility

- Processed training SHA256: `07d60b2f3e9a1accd6c21c2487878f87ada4b7139a60730d86b0c3c6b9b2699d`
- Configuration: `results/config.yaml`
- Fitted preprocessor: `results/preprocessor.joblib`
- Processed training data: `results/processed_train.csv`
- Validation report: `results/validation_report.json`

## Data card

### Source
UCI Adult / Census Income dataset, retrieved using `fetch_openml(name='adult', version=2, as_frame=True)`.

### Intended use
Educational binary income classification and pipeline experimentation. This model is not suitable for making real hiring, credit, or other high-impact decisions.

### Size
Expected raw dataset size: 48,842 rows and 15 columns.

### License
Verify and record the current license or terms from the official dataset source before redistribution.

### Known biases
The dataset reflects historical US Census data and may not represent current populations or other countries. Historical income labels and demographic attributes may introduce bias. Accuracy and F1 alone do not establish fairness.

### Privacy concerns
The dataset contains demographic and socioeconomic attributes. Do not attempt to identify individuals or use this educational model for consequential decisions.

### Reproducibility
Run `python src/run_lab04.py` from the lab04 directory. Generated artifacts are saved under `results/`.
