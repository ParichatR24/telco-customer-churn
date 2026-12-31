# Telco Customer Churn Prediction

## Executive Summary
Customer attrition (churn) represents a critical revenue risk in the telecommunications sector, where customer acquisition costs substantially exceed retention costs. This repository contains an end-to-end machine learning pipeline designed to predict customer churn and identify its primary behavioral and contractual drivers. By combining supervised classification algorithms with SHapley Additive exPlanations (SHAP), this project translates predictive modeling outputs into actionable customer retention strategies.

## Dataset Description
* **Source:** IBM Telco Customer Churn Dataset
* **Dimensions:** 7,043 observations across 21 attributes
* **Target Variable:** `Churn` (Binary: `1` = Churned, `0` = Retained)
* **Class Distribution:** 73.5% Retained (`0`) vs. 26.5% Churned (`1`)

The dataset comprises customer demographic information, account tenure, contract specifications, payment methods, subscribed telecommunication services (phone, internet, security, and streaming), and billing amounts (`MonthlyCharges`, `TotalCharges`).

## Methodology

### 1. Data Cleaning and Exploratory Data Analysis (EDA)
* Removed the non-predictive `customerID` column.
* Converted `TotalCharges` from string to numeric format; imputed missing values (resulting from zero-tenure accounts) using the feature median.
* Encoded the target variable `Churn` into binary values (`0` and `1`).
* Conducted univariate and bivariate analyses to examine churn patterns across contract types and customer tenure.

### 2. Data Preprocessing and Class Imbalance Mitigation
* **Feature Encoding:** Applied One-Hot Encoding (`drop_first=True`) to categorical variables to prevent multicollinearity.
* **Data Partitioning:** Executed a stratified 80/20 train-test split (`random_state=42`) to maintain the original class distribution in both subsets.
* **Feature Scaling:** Standardized continuous numerical variables (`tenure`, `MonthlyCharges`, `TotalCharges`) using `StandardScaler`, fitted strictly on the training set.
* **Resampling:** Addressed class imbalance by applying SMOTE (Synthetic Minority Over-sampling Technique) exclusively to the training set to prevent data leakage:
  * Training set before SMOTE: `{0: 4,139, 1: 1,495}`
  * Training set after SMOTE: `{0: 4,139, 1: 4,139}`

### 3. Model Training and Evaluation
Three classification algorithms were trained and benchmarked:
* **Logistic Regression** (Linear Baseline)
* **Random Forest Classifier** (Bagging Ensemble)
* **XGBoost Classifier** (Gradient Boosting Ensemble)

Given the class imbalance and the asymmetric business cost of misclassification, evaluation prioritized **Recall** and **ROC-AUC** over standard Accuracy. Failing to identify an at-risk customer (False Negative) leads to direct revenue loss, whereas contacting a retained customer (False Positive) incurs minimal promotional cost.

### 4. Model Explainability
Applied `shap.TreeExplainer` to the trained XGBoost model to quantify the marginal contribution of each feature to individual churn predictions, ensuring transparency for business stakeholders.

## Results and Key Findings

### Exploratory Data Analysis
* **Contract Structure:** Customers on month-to-month contracts exhibit a substantially higher churn rate than those committed to one-year or two-year agreements.
* **Customer Tenure:** Churned customers have a significantly lower median tenure (approximately 10 months) compared to retained customers (approximately 38 months), indicating heightened attrition risk during the early customer lifecycle.

![Exploratory Data Analysis](images/eda_churn_analysis.png)

### Model Performance Comparison

| Model | Recall | Precision | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.7567** | 0.5340 | 0.6261 | **0.8391** |
| **Logistic Regression** | 0.7460 | **0.5376** | 0.6249 | 0.8353 |
| **XGBoost** | 0.7513 | 0.5373 | **0.6265** | 0.8351 |

* **Random Forest** achieved the highest overall discriminatory power (**ROC-AUC: 0.8391**) and **Recall (0.7567)**, successfully identifying over 75% of churning customers.
* **XGBoost** achieved the highest **F1-Score (0.6265)**, offering a strong balance between Precision and Recall.

### Feature Importance and Model Interpretability (SHAP)
SHAP analysis reveals the primary drivers of customer churn:
1. **Contract Type:** Long-term contracts (one-year and two-year) strongly decrease churn probability, whereas month-to-month flexibility increases attrition risk.
2. **Tenure:** Longer account tenure consistently reduces the likelihood of churn.
3. **Internet Service & Charges:** Fiber optic subscribers and customers with higher `MonthlyCharges` demonstrate elevated churn risk.
4. **Value-Added Services:** Lack of `TechSupport` and `OnlineSecurity` correlates with higher churn propensity.

![SHAP Summary Plot](images/shap_summary_plot.png)

## Business Recommendations
1. **Contract Migration Incentives:** Target high-risk month-to-month customers (especially those with tenure under 12 months) with structured discounts or loyalty benefits to encourage migration to annual contracts.
2. **Early Lifecycle Onboarding:** Implement proactive customer engagement and service quality check-ins during the first 6 to 10 months of subscription to mitigate early-stage attrition.
3. **Service Bundling:** Bundle `TechSupport` and `OnlineSecurity` into Fiber Optic packages at promotional rates to increase switching costs and improve perceived service value.

## Repository Structure
```text
telco-customer-churn/
├── images/
│   ├── eda_churn_analysis.png
│   └── shap_summary_plot.png
├── telco_customer_churn.ipynb
└── README.md
