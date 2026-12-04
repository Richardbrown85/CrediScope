# CrediScope

**Clear decisions. Clear reasons.**

CrediScope is an explainable credit-risk assessment prototype developed for **COM300 Applied Artificial Intelligence** at University Centre Peterborough. It estimates whether a loan applicant may default within 24 months and presents the result alongside technical and plain-English explanations.

**Purpose:** Educational decision support, not automated loan approval or refusal. The project uses synthetic data and is **not suitable for real lending decisions** without substantial additional validation and governance.

## Project Objectives

- Predict `default_within_24m` from an applicant record.
- Display a predicted probability of default and a higher-risk or lower-risk assessment.
- Explain individual predictions using SHAP.
- Present separate **Technical Notice** and **Applicant Notice** explanations.
- Examine model errors, subgroup fairness, proxy features and responsible-AI limitations.
- Support human review rather than replace lending decision-makers.

## Dataset

The supplied `data/creditsense_applications.csv` contains **6,000 synthetic UK loan applications**, with 25 candidate features, an application identifier and the binary target `default_within_24m`.

| Target | Applications | Proportion |
|---|---:|---:|
| `0` — Did not default | 4,467 | 74.45% |
| `1` — Defaulted within 24 months | 1,533 | 25.55% |

The dataset contains missing values in `savings_balance_gbp` and `years_at_current_address`. Genuine structural zeros, such as zero job tenure for unemployed applicants, are retained.

The final predictive model uses **20 input features**. `application_id` is excluded because it is an identifier rather than a meaningful predictor. Age, sex, marital status, residency status and housing status are excluded from the final model's inputs and used separately for fairness analysis. `region` remains an input and is recognised as a potential proxy-risk feature.

## Machine-Learning Approach

**Logistic Regression** was evaluated as an interpretable baseline. **Random Forest** was selected for the application because it detected a greater proportion of default cases in the project's evaluation, although it also produced more false positives.

The saved application model uses:

- `RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)`
- A default classification probability threshold of **0.50**
- A stratified **80/20 training/test split**, using `random_state=42`

The training data contains 4,800 records; the held-out test data contains 1,200. The separate recall criterion of 50% was adopted retrospectively during baseline exploration, rather than being defined before modelling.

### Final saved model — held-out test performance

| Metric | Result |
|---|---:|
| Accuracy | 0.787 |
| Precision (default class) | 0.581 |
| Recall (default class) | 0.593 |
| F1-score (default class) | 0.587 |
| ROC-AUC | 0.820 |

Confusion matrix (rows: actual non-default/default; columns: predicted non-default/default):

```text
[[762 131]
 [125 182]]
```

The model correctly identified 182 actual defaults but missed 125; 131 non-default applicants were incorrectly classified as higher risk. These errors matter for both lenders and applicants.

## Preprocessing and Feature Engineering

The saved scikit-learn pipeline carries out feature engineering and preprocessing as part of the model workflow, keeping fitted imputation and encoding within the training process.

Two features are added in `src/preprocessing.py`:

- **Debt-to-income ratio:** `existing_debt_gbp / annual_income_gbp`
- **Expense-to-income ratio:** `(monthly_expenses_gbp * 12) / annual_income_gbp`

Numerical features use median imputation. Categorical features use most-frequent imputation and `OneHotEncoder(handle_unknown="ignore")`. Feature scaling is not required for the Random Forest model. The categorical choices presented by the application are aligned with the fitted encoder.

## Random Forest Experiments

The separate notebook, `notebooks/CrediScope_Random_Forest_Experiments.ipynb`, investigates the model configuration using **three-fold stratified cross-validation on the training data**. The experiments examine:

1. Number of trees: 100, 200 and 300.
2. Maximum tree depth: 10, 20 and unrestricted.
3. Minimum samples per leaf: 1, 5 and 10.
4. Combined depth and leaf-size configurations.
5. Classification thresholds: 0.40, 0.45, 0.50, 0.55 and 0.60.

### Selected experimental findings

- Increasing tree count had relatively little effect on performance.
- Restricting tree depth or increasing minimum leaf size generally improved recall but reduced precision.
- On training-data out-of-fold predictions, the **0.45 threshold** achieved the highest tested F1-score (0.622), compared with 0.610 at the original 0.50 threshold.
- A combined configuration of **200 trees, maximum depth 20 and minimum leaf size 5** was selected using training cross-validation for a final held-out comparison at threshold 0.50.

| Held-out test metric | Original model | Experimental model |
|---|---:|---:|
| Accuracy | 0.787 | 0.762 |
| Precision | 0.581 | 0.528 |
| Recall | 0.593 | 0.674 |
| F1-score | 0.587 | 0.592 |
| ROC-AUC | 0.820 | 0.823 |
| False positives | 131 | 185 |
| False negatives | 125 | 100 |

The experimental model detected 25 additional genuine defaults but incorrectly flagged 54 additional non-default applicants. Its improvements in F1-score and ROC-AUC were small. **The original saved production model was retained**, and no further tuning was performed using these held-out results. The threshold experiment used out-of-fold training predictions, so its scores should not be directly compared with held-out test-set scores as if they used the same evaluation method.

## Explainability and Notices

CrediScope uses **SHAP** to explain individual Random Forest predictions. The interface displays five influential transformed features and whether they pushed predicted default risk higher or lower relative to the model baseline.

The application also provides two audience-specific summaries:

- **Technical Notice:** A concise assessment of predicted risk and contributing factors for a reviewer.
- **Applicant Notice:** Plain-English wording explaining the assessment without exposing raw SHAP values or model internals.

The interface makes clear that an assessment is **not a final lending decision** and requires human review. SHAP describes model contributions; it does **not** establish what caused a real applicant to default. These prototype notices are not substitutes for validated, legally compliant adverse-action letters.

## Responsible AI and Limitations

The project considers false positives and false negatives, subgroup performance, protected characteristics, proxy variables such as region, explanation limitations and the possibility of data leakage. Excluding protected attributes from direct inputs does not by itself guarantee fairness.

The dataset is synthetic, so observed model performance and fairness cannot be assumed to generalise to real borrowers. Some subgroup estimates involve small sample sizes. A production system would need representative data, independent fairness validation, privacy and security controls, monitoring for data and performance drift, human oversight, and legal and regulatory review. A separate model card documents the prototype's intended use, results and limitations.

## Project Structure

```text
CrediScope/
├── app/
│   ├── flask_app.py
│   ├── static/
│   └── templates/
├── data/
│   ├── creditsense_applications.csv
│   └── creditsense_data_dictionary.csv
├── models/
│   └── crediscope_random_forest.joblib
├── notebooks/
│   ├── CrediScope_Analysis.ipynb
│   └── CrediScope_Random_Forest_Experiments.ipynb
├── src/
│   └── preprocessing.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation — Windows

The project was successfully cloned, installed and tested on a second Windows computer using **Python 3.12.10** and a project virtual environment. Use a compatible Python installation and the dependencies declared in `requirements.txt`.

Clone the repository:

```powershell
git clone https://github.com/Richardbrown85/CrediScope.git
cd CrediScope
```

Create and activate a virtual environment in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run the Flask Application

From the **repository root**, with the virtual environment activated:

```powershell
python app/flask_app.py
```

Open <http://127.0.0.1:5000> in a browser while Flask is running.

Use the form to enter a fictional applicant record, run the assessment and review the predicted probability, the SHAP factors, the Technical Notice and the Applicant Notice. Stop the application with **Ctrl+C** in the terminal.

## Run the Notebooks

Open either notebook in VS Code with the Python and Jupyter extensions, selecting the project's `.venv` interpreter as the kernel:

- `notebooks/CrediScope_Analysis.ipynb` — original analysis, model evaluation and responsible-AI work.
- `notebooks/CrediScope_Random_Forest_Experiments.ipynb` — reproducible hyperparameter and threshold experiments.

Use **Restart Kernel → Run All** to reproduce the calculations. The original analysis notebook was executed successfully on the second computer following installation. The experiments notebook reuses the saved model configuration and training-only cross-validation; it does **not** replace the production model.

## Reproducibility

The repository contains the dataset, model artifact, feature-engineering code, notebooks, Flask application and dependencies required for the prototype. The Flask application and original analysis notebook were tested after a fresh clone onto a second Windows machine.

If dependencies change, verify the updated setup on a fresh environment before submission. The saved `.joblib` file should be loaded only from a trusted source.

## Project Status

- Model development, evaluation and SHAP explainability completed.
- Fairness and responsible-AI analysis documented.
- Five Random Forest experiments and final held-out comparison completed.
- Original production model retained and tested.
- Flask interface with Technical and Applicant Notices tested locally.
- Technical report updated; screen recording and final submission checks remain to be completed.

**CrediScope is an educational prototype, not a production credit-decision system.**
