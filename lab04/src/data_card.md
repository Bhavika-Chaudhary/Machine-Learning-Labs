# Data Card — UCI Adult Income Dataset

## 1. Data Source

The dataset is the UCI Adult (Census Income) dataset, retrieved using:

`fetch_openml(name="adult", version=2, as_frame=True)`

It contains demographic and employment-related information used to predict income classification.

## 2. Purpose and Intended Use

The purpose of this dataset is to develop and evaluate a reproducible machine learning pipeline for binary income classification.

The target variable is `income`, indicating whether an individual's income exceeds $50,000 per year.

The dataset is used for educational purposes, data-quality validation, feature engineering, and Logistic Regression evaluation.

## 3. Dataset Size and Structure

- Expected number of rows: 48,842
- Expected number of columns: 15
- Input features: 14
- Target variable: `income`
- Data types: numerical and categorical

The actual dimensions and any discrepancies are documented in `results/validation_report.json`.

## 4. License

The dataset was retrieved through OpenML. Before redistributing the dataset, verify the applicable license and usage terms on the original dataset source and its OpenML record.

Record the verified license here before submitting the final data card.

## 5. Data Processing

The pipeline performs the following operations:

- Validates the raw dataset's schema, ranges, missing-value markers, and duplicates.
- Treats `?` as a missing-value marker during preprocessing.
- Splits the data into training and test sets using a stratified 70/30 split.
- Fits numerical median imputation and categorical most-frequent imputation using training data only.
- Learns numeric clipping thresholds from the 1st and 99th percentiles of the training data.
- Removes exact duplicate rows from the training set only.
- Engineers `capital_net` and `hours_per_age` features.
- Evaluates Logistic Regression using accuracy and F1 score.
- Computes a SHA256 hash of the processed training dataset.

The configuration and generated results are stored in the `results/` directory.

## 6. Known Biases and Limitations

- The dataset reflects historical US Census data and may not represent current populations.
- The data may not generalize to other countries, economic conditions, or demographic groups.
- Income classification depends on a fixed threshold and historical data collection practices.
- Demographic attributes, including race and sex, may expose or reproduce historical inequalities.
- Missing values and data-quality issues can affect model performance.
- Accuracy and F1 score alone do not establish fairness or suitability for real-world decisions.

## 7. Privacy and Ethical Concerns

The dataset contains demographic and socioeconomic information. Although it is publicly available, it should be handled responsibly.

The resulting model is intended for educational experimentation and should not be used to make real hiring, credit, or other high-impact decisions.

No attempt should be made to identify individuals represented in the data.

## 8. Reproducibility

The pipeline is executed from the `lab04` directory using:

`python src/run_lab04.py`

The pipeline generates validation results, model evaluation metrics, preprocessing artifacts, a configuration file, and a SHA256 hash.

A random sample of 50 rows is saved for manual inspection against the dataset's data dictionary. The manual audit must be completed and documented separately before submission.
