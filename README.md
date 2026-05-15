# Seizure Prediction Using Machine Learning

## Semester Major Assignment — How Preprocessing, Regularisation & Model Complexity Affect Generalisation

---

# 📋 Project Overview

This project investigates how preprocessing choices, model complexity, and regularisation strategies affect generalisation performance in epileptic seizure prediction tasks using EEG (electroencephalogram) data.

We use two publicly available EEG datasets, design two distinct preprocessing pipelines, train a Logistic Regression baseline model, and systematically compare regularisation methods and class imbalance handling techniques.

---

# 📁 Project Files

```text
📦 Seizure Prediction Project
┣ 📓 Seizure_Prediction_Assignment.ipynb
┃   ┗ Main code (run this in Google Colab)
┣ 📄 Seizure_Prediction_Report.pdf
┃   ┗ Research report (paste screenshots inside)
┣ 📊 Seizure_Prediction_Presentation.pptx
┃   ┗ Presentation slides (25 slides)
┣ 📂 datasets/
┃   ┣ 📄 Epileptic Seizure Recognition.csv
┃   ┃   ┗ Dataset 1 (download separately)
┃   ┗ 📄 EEG Eye State.arff
┃       ┗ Dataset 2 (download separately)
┗ 📖 README.md
```

---

# 📊 Datasets

## Dataset 1 — Epileptic Seizure Recognition

| Property | Value |
|---|---|
| Source | UCI / Kaggle |
| Samples | 11,500 |
| Features | 178 EEG time-series amplitudes |
| Format | CSV |
| Class Balance | 20% Seizure / 80% Non-Seizure (imbalanced) |
| Task | Binary classification: Seizure (1) vs Non-Seizure (0) |

---

## Dataset 2 — EEG Eye State

| Property | Value |
|---|---|
| Source | UCI Repository |
| Samples | 14,980 |
| Features | 14 EEG channel readings |
| Channels | AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4 |
| Format | ARFF (Weka format) |
| Class Balance | 55% Eyes Open / 45% Eyes Closed (near-balanced) |
| Task | Binary classification: Eye Open (0) vs Eye Closed (1) |

> ⚠️ **Note:** The EEG Eye State file is in `.arff` format, not `.csv`.  
> The notebook handles this automatically using `scipy.io.arff`.

---

# 🚀 How to Run

## Step 1 — Open Google Colab

Go to:

https://colab.research.google.com

Upload:

- `Seizure_Prediction_Assignment.ipynb`

---

## Step 2 — Upload the Datasets

In the Colab sidebar, click the **Files** icon and upload:

- `Epileptic Seizure Recognition.csv`
- `EEG Eye State.arff`

> ⚠️ Make sure the filenames match exactly.

---

## Step 3 — Run All Cells

Go to:

```text
Runtime → Run all
```

or press:

```text
Ctrl + F9
```

The notebook runs top-to-bottom automatically.

Each section contains:

- Heading cells
- Code cells
- Final summary cells

---

## Step 4 — Screenshot the Plots

After running the notebook:

1. Take screenshots of the generated figures
2. Paste them into:
   - `Seizure_Prediction_Report.pdf`

at the marked placeholders.

---

# 🔧 Requirements

All required packages are available in Google Colab by default.

The notebook installs one extra package automatically:

```python
!pip install imbalanced-learn
```

Used for:

- SMOTE
- Random undersampling

---

## Packages Used

| Package | Purpose |
|---|---|
| pandas, numpy | Data loading and manipulation |
| matplotlib, seaborn | Plotting and visualisation |
| scikit-learn | Models, preprocessing, metrics |
| imbalanced-learn | SMOTE and undersampling |
| scipy | Loading the `.arff` EEG file |

---

# 🏗️ Project Structure

## Section 1 — Dataset Collection

- Loads both datasets
- Converts multi-class labels to binary
- Decodes ARFF byte-string labels
- Displays class distributions and justification tables

---

## Section 2 — Preprocessing Pipelines

Two distinct preprocessing pipelines are applied to both datasets.

---

### Pipeline A — Preserves Original Features

```text
StandardScaler
→ Clip Outliers (±3σ)
→ SelectKBest (ANOVA F-test)
```

---

### Pipeline B — Transforms Feature Space

```text
Statistical Feature Extraction
→ MinMaxScaler
→ PCA
```

---

## Research Insight

The ordering of preprocessing steps affects model performance.

Normalising before feature selection ensures the ANOVA F-test evaluates features on equal footing.

---

# 📈 Baseline Model — Logistic Regression

## Logistic Regression Formula

\[
P(y=1|x)=\frac{1}{1+e^{-(\beta_0+\beta^T x)}}
\]

The model is trained on all four combinations:

- 2 datasets
- 2 preprocessing pipelines

---

## Evaluation Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Overall correctness |
| F1-Score | Harmonic mean of precision and recall |
| PR-AUC | Most important metric for imbalanced datasets |

---

# 📉 Overfitting & Underfitting

Three intentional scenarios are tested on the seizure dataset.

| Scenario | C Value | Features | Expected Result |
|---|---|---|---|
| Underfitting | 0.001 | 5 | Both train & validation F1 low |
| Good Fit | 1.0 | 30 | Train ≈ Validation |
| Overfitting | 1000 | 178 | High train F1, lower validation F1 |

Learning curves are plotted for all three scenarios.

---

# 🛡️ Regularisation Study

## Methods Compared

| Method | Penalty | Key Property |
|---|---|---|
| L1 (Lasso) | λ × Σ\|wⱼ\| | Produces sparse models |
| L2 (Ridge) | (λ/2) × Σwⱼ² | Stable coefficient shrinkage |
| Elastic Net | α·L1 + (1-α)·L2 | Combines sparsity + stability |

Sparsity (% of zero coefficients) is compared across both datasets.

---

# ⚖️ Class Imbalance Handling

Three imbalance handling techniques are applied to the seizure dataset.

| Technique | How It Works | Risk |
|---|---|---|
| SMOTE | Generates synthetic minority samples | May amplify noise |
| Undersampling | Removes majority class samples | Can discard useful data |
| Class Weighting | Penalises minority errors more heavily | Safest approach |

Precision vs Recall tradeoffs are analysed for each method.

---

# 📊 Comparative Analysis

The project answers four major research questions:

### 1. Does preprocessing order affect results?

✅ Yes

### 2. Which regularisation generalises best across datasets?

✅ Elastic Net

### 3. Does Elastic Net always outperform L1/L2?

✅ Not always

### 4. How does imbalance handling interact with regularisation?

✅ SMOTE + Elastic Net performed best

---

# 🏆 Key Results

| Finding | Answer |
|---|---|
| Best preprocessing pipeline | Pipeline A |
| Best regulariser | Elastic Net |
| Best imbalance technique | SMOTE / Class Weighting |
| Best overall combination | SMOTE + Elastic Net |
| Most important metric | PR-AUC |

---

# 📐 Model Configuration

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    penalty='elasticnet',
    C=1.0,
    l1_ratio=0.5,
    solver='saga',
    max_iter=2000,
    random_state=42
)
```

---

## Solver Used

```text
SAGA
```

Supports:

- L1
- L2
- Elastic Net

---

# 📂 Report & Presentation

## Report — `Seizure_Prediction_Report.pdf`

Includes:

- Abstract
- Methodology
- Results tables
- Comparative analysis
- Conclusion
- References

Contains:

- 13 figure placeholders
- Caption sections for screenshots

---

## Presentation — `Seizure_Prediction_Presentation.pptx`

Contains:

- 25 presentation slides
- Editable PowerPoint charts
- Dark/light themed visualisations
- Icon cards and data visualisations

---

# 🔑 Glossary

| Term | Meaning |
|---|---|
| EEG | Electroencephalogram — recording of brain electrical activity |
| PR-AUC | Area Under the Precision-Recall Curve |
| SMOTE | Synthetic Minority Over-sampling Technique |
| Sparsity | Percentage of model weights equal to zero |
| Regularisation | Penalty added to prevent overfitting |
| C | Inverse regularisation strength in sklearn |
| ARFF | Attribute-Relation File Format used by Weka |

---

# 👤 Author

| Field | Value |
|---|---|
| Name | Zulkifal Khan |
| Course | Machine Learning / Data Science |
| Semester | 6th Semester |

---

# 📚 References

1. Andrzejak, R.G. et al. (2001).  
   *Epileptic Seizure Recognition Dataset.* Physical Review E.

2. Roesler, O. (2013).  
   *EEG Eye State Dataset.* UCI Machine Learning Repository.

---

# 🛠️ Built With

- Python
- scikit-learn
- imbalanced-learn
- Google Colab
