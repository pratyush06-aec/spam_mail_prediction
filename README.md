# Spam Mail Prediction

An experimental Python notebook-style spam-mail classification project. The repository loads an email corpus from a CSV file, separates text from target metadata, and creates a reproducible 90/10 train-test split.

> **Project status:** `main.py` is currently a development in progress. It does not yet create a TF-IDF matrix, train a classifier, calculate metrics, save a model, or provide an inference/prediction interface.

## Table of Contents

- [Repository Overview](#repository-overview)
- [Project Status](#project-status)
- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [Application Data Flow](#application-data-flow)
- [Source Code Walkthrough](#source-code-walkthrough)
- [Dependencies](#dependencies)
- [Environment Setup](#environment-setup)
- [Running the Project](#running-the-project)
- [Reproducing the Train-Test Split](#reproducing-the-train-test-split)
- [Intended Machine Learning Pipeline](#intended-machine-learning-pipeline)
- [Implementation Notes and Known Limitations](#implementation-notes-and-known-limitations)
- [Testing and Validation](#testing-and-validation)
- [Development Roadmap](#development-roadmap)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## Repository Overview

| Item | Details |
|---|---|
| Language | Python |
| Primary entry point | `main.py` |
| Dataset | `spam_mails.csv` |
| Dependency manifest | `requirements.txt` |
| Main task | Binary classification of email text |
| Positive class | Spam (`label_num = 1`) |
| Negative class | Ham/non-spam (`label_num = 0`) |
| Learning approach | Logistic regression (intended) |
| Text representation | TF-IDF (intended) |
| Test ratio | 10% |
| Split seed | `2` |

The repository is currently a small single-script prototype rather than a packaged library or web application. It has no command-line arguments, API, saved model, test suite, configuration file, or notebook.

## Project Status

The implemented portion of the program:

1. Imports the required Python libraries.
2. Reads `spam_mails.csv` from an absolute Windows path.
3. Removes the row identifier and both label columns from the feature set.
4. Uses `label_num` as the target.
5. Creates training and test partitions with a fixed random seed.

The `TfidfVectorizer`, model initialization, fitting, evaluation, and predictive system described in comments are not implemented.

No metrics or final model accuracy can currently be reported from repository output because no model is trained.

## Repository Structure

```text
spam_mail_prediction/
|-- main.py             # Dataset loading and partial preprocessing/splitting pipeline
|-- requirements.txt    # Pinned Python dependencies
|-- spam_mails.csv      # Email text and labels
|-- .venv/              # Local Windows virtual environment, not source code
`-- README.md           # Project documentation
```

### `main.py`

This is the only application source file. At 34 lines, it contains imports, commented exploration statements, data preparation, train-test splitting, and unfinished pipeline comments.

### `requirements.txt`

Contains exact package pins. These versions include data-processing, numerical, visualization, machine-learning, and transitive-support packages.

### `spam_mails.csv`

The 5.5 MB CSV dataset contains 5,171 records and four columns:

| Column | Meaning |
|---|---|
| `Unnamed: 0` | Row/index identifier carried over from the source dataset |
| `label` | Human-readable class name: `ham` or `spam` |
| `text` | Email subject and message body |
| `label_num` | Machine-readable target: `0` for ham and `1` for spam |

The source/provenance and license of the CSV are not recorded in the repository.

### `.venv`

The repository contains a local virtual environment created with Python 3.13.7. It is platform-specific and normally should not be committed to source control.

## Dataset

### Dataset dimensions

- Rows: **5,171**
- Columns: **4**
- Missing values: **0** in every column
- Fully duplicate rows: **0** according to a pandas row-level duplicate check
- Duplicate `text` values: **178**

### Class distribution

| Label | `label_num` | Records | Share |
|---|---:|---:|---:|
| Ham | 0 | 3,672 | 71.01% |
| Spam | 1 | 1,499 | 28.99% |

The dataset is moderately imbalanced. Ham is roughly 2.45 times as frequent as spam. Accuracy alone is therefore not a complete quality measure; precision, recall, F1 score, false positives, and false negatives should be reported.

### Text characteristics

Measurements of the `text` column are:

| Characteristic | Minimum | Median | Mean | Maximum |
|---|---:|---:|---:|---:|
| Character count | 11 | 540 | 1,048.39 | 32,258 |
| Whitespace-delimited word count | 1 | 121 | 227.78 | 8,862 |

Messages vary substantially in length, and the `Subject:` prefix is present in many examples. Text cleaning can affect subject/body structure and should be benchmarked before deployment.

### Example rows

The CSV begins with ham emails whose text includes the subject and body:

```text
605,ham,"Subject: enron methanol ; meter # : 988291
this is a follow up to the note i gave you on monday..."

2349,ham,"Subject: hpl nom for january 9 , 2001
( see attached file : hplnol 09 . xls )..."
```

The first column is not part of an email and should remain excluded as a feature.

## Application Data Flow

```text
spam_mails.csv
      |
      v
pd.read_csv(...)
      |
      +--> x = text column only
      |
      `--> y = label_num column
                  |
                  v
          train_test_split(...)
                  |
       +----------+----------+
       |                     |
       v                     v
x_train / y_train      x_test / y_test
(90%, 4,653)           (10%, 518)
       |
       v
[Not implemented] TF-IDF vectorizer
       |
       v
[Not implemented] Logistic regression
       |
       v
[Not implemented] Evaluation and prediction
```

## Source Code Walkthrough

### Imports

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
from sklearn.feature_extraction.text import TfidfVectorizer
```

Package roles:

- `pandas` reads and manipulates tabular data.
- `numpy` is available for numerical operations.
- `matplotlib.pyplot` and `seaborn` are available for plotting and EDA.
- `train_test_split` creates the training and test partitions.
- `LogisticRegression` is the intended classifier.
- `metrics` is intended for accuracy and classification reports.
- `TfidfVectorizer` is intended to convert email text into numeric TF-IDF features.

Some of these packages are imported but not yet executed. That is not a runtime error.

### Dataset loading

```python
dataframe = pd.read_csv("D:\\spam_mail_prediction\\spam_mails.csv")
```

The path is hard-coded for `D:\spam_mail_prediction`. The script can fail on another Windows location or on macOS/Linux unless the path is changed or made relative.

### Feature and target selection

```python
x = dataframe.drop(["Unnamed: 0", "label_num", "label"], axis=1)
y = dataframe["label_num"]
```

The feature set is a one-column pandas DataFrame containing `text`. The target is an integer Series:

- `0` = ham
- `1` = spam

The separate textual `label` column is excluded because it duplicates the numeric target.

### Train-test split

```python
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.1,
    random_state=2
)
```

This allocates:

| Partition | Features | Percentage |
|---|---:|---:|
| Training | 4,653 | 90% |
| Test | 518 | 10% |

Training class counts:

- Ham: 3,315
- Spam: 1,338

Test class counts:

- Ham: 357
- Spam: 161

The split is reproducible for the same pandas/sklearn version and input order. The code does **not** use `stratify=y`, so class proportions in both partitions are a result of random sampling, not guaranteed exact proportional representation.

### Commented diagnostics

The script contains commented examples for inspecting the dataset:

- `head()` / `tail()` preview
- `isnull().sum()` per-column missing-value counts
- Overall missing-value count
- Dataset shape
- Descriptive statistics
- Dataset information
- Feature and target preview
- Target class counts
- Training and test shapes

These statements are disabled and do not create console output during normal execution.

## Dependencies

Exact pins in `requirements.txt`:

| Package | Pinned version | Purpose |
|---|---:|---|
| cloudpickle | 3.1.3 | Object serialization |
| contourpy | 1.4.0 | Plot contours used by visualization stack |
| cycler | 0.12.1 | Matplotlib style cycling |
| fonttools | 4.69.1 | Font processing |
| joblib | 1.6.0 | Parallelism and estimator persistence |
| kiwisolver | 1.5.1 | Layout constraint solver |
| matplotlib | 3.11.2 | Plotting |
| narwhals | 2.29.0 | Dataframe compatibility layer |
| numpy | 2.5.5 | Numerical arrays |
| packaging | 26.4 | Package version handling |
| pandas | 3.1.1 | CSV and dataframe operations |
| pillow | 13.0.0 | Image support for plotting |
| pyparsing | 3.3.3 | Parsing utilities |
| scikit-learn | 1.9.1 | Splitting, TF-IDF, model, and metrics |
| scipy | 1.18.1 | Scientific and sparse matrix support |
| seaborn | 0.13.2 | Statistical visualization |
| threadpoolctl | 3.8.0 | Native thread control |
| tzdata | 2026.6 | Time-zone data |

The local `.venv` is configured for Python 3.13.7. The packages in `requirements.txt` are exact pins, so a package index or operating system incompatible with these builds may require an updated dependency strategy.

## Environment Setup

### Prerequisites

- Python 3.13 or a compatible Python version
- Windows PowerShell or Command Prompt
- Internet access only if dependencies must be downloaded
- Approximately 20 MB plus environment overhead

### Option 1: use the existing virtual environment

From the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

If PowerShell blocks activation, temporarily allow it for the current process:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Alternatively, invoke the environment without activation:

```powershell
.\.venv\Scripts\python.exe main.py
```

### Option 2: create a clean virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

To install package dependencies with the system Python instead:

```powershell
python -m pip install -r requirements.txt
python main.py
```

## Running the Project

Run from the repository root:

```powershell
python main.py
```

At present, the script exits successfully after the split operation and normally produces no console output because all diagnostic `print(...)` statements are commented.

If you run the script outside `D:\spam_mail_prediction`, the dataset load can still work with the current absolute path because it targets `D:\spam_mail_prediction\spam_mails.csv`. Moving the repository requires updating the path. A portable replacement is:

```python
from pathlib import Path

data_path = Path(__file__).resolve().parent / "spam_mails.csv"
dataframe = pd.read_csv(data_path)
```

## Reproducing the Train-Test Split

Example:

```python
import pandas as pd
from sklearn.model_selection import train_test_split

dataframe = pd.read_csv("D:\\spam_mail_prediction\\spam_mails.csv")
x = dataframe.drop(["Unnamed: 0", "label_num", "label"], axis=1)
y = dataframe["label_num"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.1,
    random_state=2
)

print(x_train.shape)
print(x_test.shape)
print(y_train.value_counts().to_dict())
print(y_test.value_counts().to_dict())
```

Expected shapes:

- `x_train`: `(4653, 1)`
- `x_test`: `(518, 1)`
- `y_train`: `(4653,)`
- `y_test`: `(518,)`

## Intended Machine Learning Pipeline

The final implementation should fit preprocessing only on training data to avoid test-set leakage.

1. Extract a one-dimensional text input:

   ```python
   x_train_text = x_train["text"]
   x_test_text = x_test["text"]
   ```

2. Configure and fit a TF-IDF vectorizer on training text:

   ```python
   vectorizer = TfidfVectorizer(
       lowercase=True,
       stop_words="english",
       max_features=None
   )
   x_train_tfidf = vectorizer.fit_transform(x_train_text)
   x_test_tfidf = vectorizer.transform(x_test_text)
   ```

3. Initialize the logistic regression classifier:

   ```python
   model = LogisticRegression(max_iter=1000)
   model.fit(x_train_tfidf, y_train)
   ```

4. Generate test predictions:

   ```python
   predictions = model.predict(x_test_tfidf)
   ```

5. Evaluate the model with multiple measures:

   ```python
   from sklearn.metrics import (
       accuracy_score,
       classification_report,
       confusion_matrix,
       f1_score,
       precision_score,
       recall_score,
       roc_auc_score
   )

   print("Accuracy:", accuracy_score(y_test, predictions))
   print("Precision:", precision_score(y_test, predictions))
   print("Recall:", recall_score(y_test, predictions))
   print("F1:", f1_score(y_test, predictions))
   print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
   print(classification_report(y_test, predictions, target_names=["ham", "spam"]))
   ```

### Prediction interface design

A complete project should expose a prediction function that:

1. Accepts a raw email subject/body string.
2. Applies the same TF-IDF vectorizer fitted during training.
3. Calls `model.predict(...)`.
4. Maps `0` to `ham` and `1` to `spam`.
5. Optionally calls `predict_proba(...)` to report class confidence.

Example contract:

```python
def predict_spam(email_text: str) -> tuple[str, float]:
    ...
```

The vectorizer and classifier must be saved together or versioned together. A deployed classifier otherwise cannot safely reproduce training-time text features.

## Implementation Notes and Known Limitations

### Absolute Windows path

The CSV location is embedded in `main.py`. It is not portable and should be replaced with a path relative to `__main__`.

### Data leakage and duplicate rows

There are 178 duplicate text values. The split is random and does not explicitly prevent identical text values from appearing on both sides. A robust implementation should deduplicate or group by duplicate text before splitting.

### No stratified split

Because `stratify=y` is absent, the test partition is not guaranteed to preserve the 71/29 class ratio. Adding it improves consistency.

### TF-IDF shape

The current feature DataFrame has shape `(n_rows, 1)`. Some implementations pass `x_train` directly to `TfidfVectorizer`; this should instead pass the `text` Series, for example `x_train["text"]`, unless a dataframe adapter is used.

### No text preprocessing

There is no lowercase conversion, HTML removal, URL normalization, punctuation handling, stop-word decision, subject/body extraction, or token-count limit. TF-IDF defaults can provide a reasonable baseline, but such choices require controlled experiments.

### No model persistence

The project does not save:

- `TfidfVectorizer`
- `LogisticRegression`
- Package/model versions
- Class mapping
- Evaluation metrics

Persistence is normally handled with `joblib` or `pickle`, with an existing artifact reloaded for future predictions.

### No CLI or application interface

There is no input prompt, FastAPI/Flask service, GUI, or batch CSV prediction command.

### Limited metadata

The repository does not declare a license, data source, dataset license, author, release version, or evaluation baseline.

### Visualization imports

`numpy`, `matplotlib`, and `seaborn` are prepared but unused in the current script. They can support:

- EDA plots
- Label proportions
- Message-length distributions
- Confusion matrices
- Feature frequency charts

### Security and abuse considerations

A spam classifier can suppress legitimate mail if used in an automated setting. Spam/ham decisions should not be based on accuracy alone. Predictions should be:

- Reviewed for false-positive impact
- Monitored for concept drift
- Evaluated on recent, representative mail
- Kept separate from sender, privacy, or legal decisions
- Never used to execute links or attachments

## Testing and Validation

The repository has no automated test suite. Before production use, add tests for:

1. Dataset loading and required columns.
2. Exact class values and target consistency.
3. Missing and duplicate text handling.
4. 90/10 or a stratified split.
5. No test-data leakage in vectorizer fitting.
6. Known ham and spam examples.
7. Confusion matrix, precision, recall, F1, and AUC.
8. Portable path resolution.
9. Saving/loading the vectorizer and model.
10. Empty, non-string, and extremely long input text.

A minimal smoke check for the current code:

```powershell
python -c "import main"
```

This should successfully load the CSV and complete the split without training or printing output.

## Development Roadmap

A suggested implementation sequence:

- [ ] Replace the absolute CSV path with `Path(__file__)`.
- [ ] Define portable constants for paths and random seed.
- [ ] Add data validation for columns, labels, and null values.
- [ ] Remove or document duplicate text rows.
- [ ] Use a stratified split.
- [ ] Extract `x_train["text"]` and `x_test["text"]`.
- [ ] Configure and fit TF-IDF on training text.
- [ ] Train logistic regression.
- [ ] Report accuracy, precision, recall, F1, ROC-AUC, and confusion matrix.
- [ ] Add cross-validation and compare alternative classifiers.
- [ ] Test text-cleaning and stop-word strategies.
- [ ] Add unit tests and a baseline result.
- [ ] Persist the vectorizer and model with version metadata.
- [ ] Add a CLI or API for raw email predictions.
- [ ] Add logging and dataset/model drift monitoring.
- [ ] Document dataset provenance and license.
- [ ] Add an appropriate `.gitignore` and avoid committing `.venv`.

## Troubleshooting

### `ModuleNotFoundError`

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Use the virtual environment explicitly if the system Python has different packages:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### `FileNotFoundError: spam_mails.csv`

The script uses an absolute path. Confirm the file exists at:

```text
D:\spam_mail_prediction\spam_mails.csv
```

For a relocated checkout, change the path or use the `Path(__file__)` approach described above.

### `ExecutionPolicy` activation error

Invoke Python directly through `.venv\Scripts\python.exe`, or apply the process-scoped PowerShell policy described in setup.

### TF-IDF receives the wrong shape

Pass a 1-D pandas Series:

```python
x_train["text"]
```

Do not pass `x_train` as a whole if it remains a two-dimensional dataframe; convert or index the text column first.

### Package version install failure

Create a separate environment with a compatible Python version and, if necessary, let pip resolve compatible package versions. The exact pins are suitable for the recorded local environment but may not support every Python build or operating system.

### Silent execution

This behavior is expected in the current repository. The diagnostic and result print statements are commented out. Uncomment them or add explicit logging to inspect the pipeline.

## License

No license file or license statement is included in this repository. Use of the source code and `spam_mails.csv` should not be assumed to permit redistribution or commercial use until the owners add explicit licensing information.
