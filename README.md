# Machine Learning Internship Projects

Projects completed as part of a Machine Learning Internship at **Pratinik Infotech** (May 2026 – July 2026). The internship was self-paced and project-based, so each project below was built independently, end to end.

Since real company/customer data wasn't provided, all three projects use simulated datasets that are designed to mimic real-world data patterns (including realistic noise, class imbalance, and overlapping classes) rather than clean, artificially perfect data.

---

## Project 1: Predictive Maintenance for Industrial Equipment
**Folder:** `project1-predictive-maintenance/`

Predicts whether industrial equipment is likely to fail soon, based on sensor readings (temperature, vibration, pressure, runtime hours), so maintenance can be scheduled proactively instead of reactively.

- **Model:** Random Forest Classifier
- **Result:** ~86.5% accuracy
- **Key output:** Feature importance ranking to identify which sensors matter most for predicting failure

## Project 2: Fraud Detection in Credit Card Transactions
**Folder:** `project2-fraud-detection/`

Detects fraudulent credit card transactions in a realistically imbalanced dataset (~2% fraud rate), where fraud and genuine transaction patterns deliberately overlap — similar to real-world fraud data.

- **Model:** Random Forest Classifier (class-weight balanced)
- **Result:** ~74% precision, ~77% recall, ROC-AUC ~0.94
- **Key output:** Confusion matrix, ROC curve, and an honest discussion of the precision/recall trade-off

## Project 3: NLP for Customer Support Ticket Classification
**Folder:** `project3-nlp-customer-support/`

Classifies customer support tickets into categories (Billing, Technical, Account, General) to enable automated routing and faster response times.

- **Model:** TF-IDF + Logistic Regression
- **Result:** ~82% accuracy
- **Key output:** Error analysis on misclassified tickets — most errors happen on genuinely ambiguous tickets that blend two categories

---

## How to Run

Each project is a self-contained Jupyter notebook.

```bash
git clone https://github.com/Vidisha-del/ml-internship-projects.git
cd ml-internship-projects
pip install -r requirements.txt
```

Then open any `.ipynb` file in Jupyter, VS Code, or Google Colab and run all cells.

## Requirements
See `requirements.txt` — mainly `numpy`, `pandas`, `matplotlib`, `seaborn`, and `scikit-learn`.

## Notes
- All datasets are synthetic/simulated, generated within each notebook (no external files needed).
- Results are intentionally not "perfect" — some noise and class overlap were built into the data on purpose, since real-world data is never perfectly clean, and I wanted the metrics to reflect realistic model performance rather than an inflated accuracy score.
