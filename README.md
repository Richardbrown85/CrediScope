# CrediScope

**Clear decisions. Clear reasons.**

CrediScope is a machine-learning project I developed for **COM300 Applied Artificial Intelligence** at University Centre Peterborough. It predicts whether someone applying for a loan is likely to default within 24 months. It also explains what influenced the prediction, so a person can review the result.

**Important:** CrediScope is a university prototype. It uses made-up (synthetic) data and is **not ready to approve or refuse real loans**. It would need more testing and checks before it could be used for real lending.

## What the Project Does

- Predicts `default_within_24m` from the details entered for a loan applicant.
- Shows the estimated chance of default and whether the applicant is marked higher or lower risk.
- Uses SHAP to explain what affected an individual prediction.
- Gives a **Technical Notice** for a reviewer and an **Applicant Notice** in simpler English.
- Looks at incorrect predictions, fairness, possible bias and the limits of the model.
- Helps people make decisions. It does not make the final lending decision.

## Dataset

I used `data/creditsense_applications.csv`. It contains **6,000 synthetic UK loan applications**, 25 possible input features, an application ID and the result I wanted the model to predict: `default_within_24m`.

| Target | Applications | Proportion |
|---|---:|---:|
| `0` — Did not default | 4,467 | 74.45% |
| `1` — Defaulted within 24 months | 1,533 | 25.55% |

Some values are missing from `savings_balance_gbp` and `years_at_current_address`. I also kept real zero values, such as no time in a job for somebody who is unemployed. These are not missing values.

The final model uses **20 input features**. I left out `application_id` because an ID does not tell us about loan risk. I also left out age, sex, marital status, residency status and housing status from the prediction inputs. I kept them separately so I could check fairness. The model still uses `region`, which could indirectly relate to protected characteristics and cause bias.

## Choosing the Machine-Learning Model

I first tested **Logistic Regression** because it is a simpler model and gave me something to compare against. I then tested **Random Forest**. I chose Random Forest because it found more of the applicants who actually defaulted, although it also incorrectly marked more people as higher risk.

The saved model uses:

- `RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)`
- A classification threshold of **0.50**
- An **80/20 train/test split**, with similar proportions of defaults in each set and `random_state=42`

I trained the model using 4,800 applications and kept 1,200 separate for testing. I used 50% recall as a minimum target after looking at the first baseline results. **This target was decided during the work, not before I started modelling.**

### Results for the Saved Model

These are the results from the separate test data:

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

The model correctly found 182 people who defaulted, but missed 125. It also wrongly marked 131 people who did not default as higher risk. This shows why it is important to check mistakes as well as overall accuracy.

## Preparing the Data

I used a scikit-learn pipeline to prepare the data before making predictions. This includes creating two extra features and dealing with missing values. The pipeline learns how to fill missing values and encode categories from the training data, which helps avoid data leakage.

The two extra features are created in `src/preprocessing.py`:

- **Debt-to-income ratio:** `existing_debt_gbp / annual_income_gbp`
- **Expense-to-income ratio:** `(monthly_expenses_gbp * 12) / annual_income_gbp`

For missing numbers, I used median imputation. For missing categories, I used the most common value. I used `OneHotEncoder(handle_unknown="ignore")` to turn categories into values the model can work with. Random Forest does not need feature scaling. The application gets its category choices from the fitted encoder so they match the model.

## Random Forest Experiments

I carried out five experiments in `notebooks/CrediScope_Random_Forest_Experiments.ipynb`. I used **three-fold stratified cross-validation on the training data**, rather than using the test data to choose the model settings.

1. **Number of trees:** 100, 200 and 300.
2. **Maximum depth:** 10, 20 and no limit.
3. **Minimum samples in a leaf:** 1, 5 and 10.
4. **Combined settings:** different depth and leaf-size settings together.
5. **Prediction threshold:** 0.40, 0.45, 0.50, 0.55 and 0.60.

### What I Found

- Changing the number of trees did not make much difference.
- Limiting tree depth or using more samples in a leaf generally found more real defaults, but also reduced precision.
- In the training-data out-of-fold results, a threshold of **0.45** gave the best tested F1-score of **0.622**, compared with **0.610** at 0.50.
- I chose a test configuration with **200 trees, maximum depth 20 and minimum leaf size 5** using training cross-validation. I then compared it with the original model using the held-out test data at threshold 0.50.

| Held-out test metric | Original model | Experimental model |
|---|---:|---:|
| Accuracy | 0.787 | 0.762 |
| Precision | 0.581 | 0.528 |
| Recall | 0.593 | 0.674 |
| F1-score | 0.587 | 0.592 |
| ROC-AUC | 0.820 | 0.823 |
| False positives | 131 | 185 |
| False negatives | 125 | 100 |

The experimental model found 25 more people who really defaulted. However, it also incorrectly flagged 54 more people who did not default. The difference in F1-score and ROC-AUC was small, so **I kept the original saved model** and did not make further changes based on the test results.

The threshold experiment used out-of-fold predictions from the training data. Its results cannot be directly compared with the held-out test results because they were calculated in different ways.

## Explaining the Predictions

CrediScope uses **SHAP** to show which details influenced a particular prediction. It shows five important factors and whether each one pushed the predicted risk up or down compared with the model's starting point.

There are two types of explanation:

- **Technical Notice:** Gives a reviewer the risk result and the main factors behind it.
- **Applicant Notice:** Explains the assessment in plain English without showing raw SHAP numbers or technical feature names.

Neither notice is a final decision about a loan. A person would still need to review the assessment. SHAP helps explain how the model worked, but it does **not** prove what caused someone to default. These notices are examples for the prototype, not legally approved loan refusal letters.

## Fairness and Limitations

A prediction can be wrong. A **false positive** means someone who did not default was marked higher risk. A **false negative** means the model missed someone who did default. Both can have consequences.

I also looked at differences in results between applicant groups. I did not use protected characteristics directly to make predictions, but that does not guarantee fairness. Other details, such as `region`, may still indirectly relate to them. Some groups were small, which makes the fairness results less reliable.

Because the dataset is synthetic, the results do not tell us for certain how the model would perform on real borrowers. A real system would need testing on suitable real data, independent fairness checks, data protection and security, monitoring for changes over time, legal and regulatory checks, and human oversight. The model card below explains what this prototype can and cannot be used for.

## Model Card

This is a short record of what my model does, how well it performed and where it should not be used. I have included it in the README so these details are easy to find.

### Model Details

| Item | Details |
|---|---|
| Model | Random Forest with 200 trees and balanced class weights |
| What it predicts | Whether an applicant may default within 24 months (`default_within_24m`) |
| Data used | 6,000 synthetic UK loan applications |
| Training and testing | 4,800 training records and 1,200 held-out test records |
| Default threshold | 0.50 |
| Saved model | `models/crediscope_random_forest.joblib` |
| Application | Local Flask application with SHAP explanations and two notices |

### What the Model Is For

I built CrediScope for my university project to help show how machine learning could support a person reviewing credit risk. It **does not approve or refuse loans**. It is not ready for real applicants or live lending decisions.

### How Well It Worked

On the held-out test data, the model achieved **78.7% accuracy**, **58.1% precision**, **59.3% recall**, **0.587 F1-score** and **0.820 ROC-AUC**. It found **182** actual defaults but missed **125**. It also incorrectly marked **131** non-defaulting applicants as higher risk. These are results from synthetic test data, not evidence of how it would perform on real customers.

I used a minimum recall target of 50% when reviewing the model, but I chose that target **after** looking at the baseline results. It was not a target set before development.

### Explanations and Human Review

The application uses SHAP to show five factors that pushed an individual prediction higher or lower. The Technical Notice gives the reviewer more detail, while the Applicant Notice explains the result in clearer language. SHAP shows how the model reached a result; it does not prove what caused somebody to default. A person still needs to review the assessment, and the notices are not approved loan-refusal letters.

### Fairness and Limitations

I excluded age, sex, marital status, residency status and housing status from the model's prediction inputs, but used them for fairness checks. This does not remove every risk of bias. For example, `region` could still act as a proxy. Some groups in the data were small, so their results are less reliable. The model can also be confidently wrong, and the training data is synthetic.

### What Would Be Needed Before Real Use

Before using anything like CrediScope for real lending, it would need testing on representative real data, independent fairness checks, privacy and security reviews, legal and regulatory checks, a process for people to challenge decisions, and ongoing monitoring. Human reviewers would need to remain responsible for the final decision.

## Project Files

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

## How to Install It on Windows

I tested the project on a second Windows computer using a fresh download of the GitHub repository, **Python 3.12.10** and a virtual environment. You will need a compatible Python version and the packages listed in `requirements.txt`.

First, open PowerShell and clone the repository:

```powershell
git clone https://github.com/Richardbrown85/CrediScope.git
cd CrediScope
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the packages:

```powershell
python -m pip install -r requirements.txt
```

## How to Run CrediScope

From the **main project folder**, with the virtual environment active, run:

```powershell
python app/flask_app.py
```

While Flask is running, open <http://127.0.0.1:5000> in a browser.

Enter a fictional applicant's details and run an assessment. The application shows the predicted risk, default probability, SHAP factors, Technical Notice and Applicant Notice.

To stop the application, press **Ctrl+C** in the terminal.

## How to Run the Notebooks

Open the notebooks in VS Code with the Python and Jupyter extensions. Choose the project's `.venv` interpreter as the notebook kernel.

- `notebooks/CrediScope_Analysis.ipynb` — the original data analysis, model evaluation and responsible-AI work.
- `notebooks/CrediScope_Random_Forest_Experiments.ipynb` — the five experiments with model settings and classification thresholds.

Choose **Restart Kernel → Run All** to run the notebook from the beginning. I tested the original analysis notebook on the second Windows computer. The experiments notebook uses training-only cross-validation and the saved model settings. It does **not** replace the model used by the application.

## Reproducing the Project

The GitHub repository includes the data, saved model, preprocessing code, notebooks, Flask application, required packages and setup instructions. I tested the Flask application and the original analysis notebook after cloning the project onto another Windows computer.

If `requirements.txt` changes, the installation should be checked again in a fresh environment before submission. Only load the saved `.joblib` model from a source you trust.

**CrediScope is a university project to support human decisions. It must not be used to make real lending decisions on its own.**
