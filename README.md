# Heart Disease Prediction

**A compact, easy-to-follow project that explores, models and predicts the presence of heart disease using classical ML models (logistic regression, KNN, SVM, Decision Tree, Random Forest, XGBoost, etc.).**

---

## Table of Contents

* [Project Overview](#project-overview)
* [Dataset](#dataset)
* [Objective](#objective)
* [Notebook walkthrough](#notebook-walkthrough)
* [Preprocessing & feature notes](#preprocessing--feature-notes)
* [Models studied](#models-studied)
* [Evaluation & results (summary)](#evaluation--results-summary)
* [How to run (Colab / Local)](#how-to-run-colab--local)
* [Dependencies](#dependencies)
* [Files in this repo](#files-in-this-repo)
* [Further improvements & notes](#further-improvements--notes)
* [License](#license)

---

## Project Overview

This project demonstrates an end-to-end pipeline for predicting heart disease from a tabular clinical dataset. It covers data loading, exploratory data analysis (visualization of relationships such as age vs. max heart rate), preprocessing, training several machine learning models, hyperparameter tuning, and model comparison.

The notebook version of this project contains plots, confusion matrices, classification reports, and a comparison table summarizing training and testing performance for each model.

---

## Dataset

* **File :** `heart.csv` (the notebook loads `heart.csv`).
* **Rows:** 303 (Cleveland-style heart disease dataset — the notebook uses the dataset with 303 observations).
* **Columns / features used:**

  * `age` — age in years
  * `sex` — sex (male/female encoded as 1/0)
  * `cp` — chest pain type
  * `trestbps` — resting blood pressure
  * `chol` — serum cholesterol in mg/dl
  * `fbs` — fasting blood sugar > 120 mg/dl (1 = true; 0 = false)
  * `restecg` — resting electrocardiographic results
  * `thalach` — maximum heart rate achieved
  * `exang` — exercise-induced angina (1 = yes; 0 = no)
  * `oldpeak` — ST depression induced by exercise relative to rest
  * `slope` — the slope of the peak exercise ST segment
  * `ca` — number of major vessels colored by fluoroscopy
  * `thal` — thalassemia (categorical)
  * `target` — target variable (used as binary here: presence vs absence of heart disease)

> Note: The notebook converts or treats `target` as a binary label (disease / no disease) for modeling and visualization.

---

## Objective

Build and compare classical ML classifiers to detect/predict the presence of heart disease and identify the best-performing model(s) using standard metrics (accuracy, confusion matrix, classification report). Optionally tune model hyperparameters using grid search / cross-validation.

---

## Notebook walkthrough

The notebook is organized into the following logical sections:

1. **Import libraries** — `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`, etc.
2. **Load the data** — read `heart.csv` into a DataFrame and show head/info.
3. **Exploratory Data Analysis (EDA)** —

   * Univariate plots (histograms, value counts)
   * Bivariate plots (e.g., Age vs Max Heart Rate split by disease/no disease)
   * Correlation heatmap to identify relationships and potential collinearity
4. **Preprocessing** — handle missing values (if any), encode categorical variables, scale features where needed and split into training & test sets (the notebook uses a 70/30 split: 212 training samples, 91 test samples).
5. **Modeling** — train multiple models and evaluate:

   * Logistic Regression
   * K-Nearest Neighbors (KNN)
   * Support Vector Machine (SVM)
   * Decision Tree
   * Random Forest
   * XGBoost
6. **Evaluation & comparison** — compute accuracy, display confusion matrices and classification reports, then present a comparison table of training vs testing accuracy for the models.
7. **Hyperparameter tuning** — GridSearchCV (or similar) applied to selected models to improve performance.
8. **Final notes / conclusions** — short conclusions about which models worked best and next steps.

---

## Preprocessing & feature notes

* The notebook demonstrates typical preprocessing steps: missing-value checks, categorical encoding (for `cp`, `thal`, etc.), and feature scaling where appropriate (particularly for distance-based models such as KNN and kernel methods such as SVM).
* The dataset is relatively small (303 rows); be cautious about overfitting — ensemble methods (Random Forest / XGBoost) often show high training accuracy, so always check test set performance and cross-validation.

---

## Models studied

The notebook trains and assesses several models. A helper function is included to calculate accuracy and to display classification reports and confusion matrices for each model.

**Models included:** Logistic Regression, KNN, SVM, Decision Tree, Random Forest, XGBoost.

The notebook creates a consolidated comparison table summarizing training and testing accuracy for each model so you can easily see which model generalized best on the held-out test set.

---

## Evaluation & results (summary)

* A model comparison table is created in the notebook showing training and testing accuracies for every model. Ensemble methods (Random Forest and XGBoost) are strong candidates for best performance on this dataset; Decision Tree is competitive but may overfit without tuning.
* The notebook provides confusion matrices and classification reports (precision, recall, f1-score) for deeper insight beyond raw accuracy.

> For precise numeric results and the full comparison table, please open the notebook (or the exported PDF) — the values and the full matrix/report are recorded there.

---

## How to run (Colab / Local)

### Run in Google Colab (recommended for reproducibility)

1. Upload `heart.csv` to the Colab session (or place the file in the same GitHub repo and open the notebook from there).
2. Open the notebook (`Heart_Disease_Prediction.ipynb`) in Colab and run cells sequentially.

### Run locally

1. Make sure you have Python 3.8+.
2. Create and activate a virtual environment (recommended):

```bash
python -m venv venv
source venv/bin/activate   # macOS / Linux
venv\Scripts\activate    # Windows
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Start Jupyter and open the notebook:

```bash
jupyter notebook
# then open Heart_Disease_Prediction.ipynb in the browser
```

---

## Suggested requirements.txt

```
numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
joblib
jupyter
pillow
pytesseract  # only needed for OCR or PDF-to-text workflows (optional)
```

---

## Files in this project (what to expect)

* `Heart_Disease_Prediction.ipynb` — main notebook (the uploaded PDF is an exported copy of this notebook).
* `heart.csv` — dataset used by the notebook (place in same directory as the notebook).
* `README.md` — (this file).
* Optional: saved model artifacts (e.g. `best_model.pkl`) if exported by the notebook.

---

## Further improvements & next steps

* Add **cross-validation (k-fold)** for more robust performance estimates.
* Try **feature selection** (recursive feature elimination or tree-based importance) and observe effect on generalization.
* Explore **calibration** of probabilistic outputs (if using probabilities for clinical decision support).
* Investigate **interpretability tools** (SHAP, LIME) to explain model predictions.
* Consider cost-sensitive learning or alternative metrics (ROC-AUC, precision-recall) if class imbalance is present.

---

## License

This project is provided under the **MIT License** — feel free to reuse and adapt for learning and research.

---
