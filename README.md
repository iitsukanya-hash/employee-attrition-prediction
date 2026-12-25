# Employee Attrition Prediction & Risk Scoring System

An end-to-end machine learning project that predicts employee attrition risk, identifies important factors influencing employee turnover, and provides an interactive dashboard for HR analytics.

## Project Overview

Employee attrition can affect organizational productivity, recruitment costs, and workforce stability. This project develops a machine learning-based system to predict employee attrition and classify employees into different risk categories.

The application also provides employee-level predictions, model explainability using SHAP, and a What-if Simulator to explore how changes in employee-related factors may influence predicted attrition risk.

## Key Features

- **Exploratory Data Analysis (EDA):** Analysis of employee characteristics, attrition patterns, categorical distributions, and correlations.
- **Data Preprocessing:** Handling missing values, data cleaning, categorical encoding, and preparation of model-ready data.
- **Feature Engineering:** Creation and transformation of relevant features to improve model performance.
- **Feature Selection:** Multiple feature selection approaches were explored to identify relevant
predictors and reduce unnecessary features.
The project includes:
Feature Selection: Initial feature relevance analysis.
RFECV (Recursive Feature Elimination with Cross-Validation):
Iteratively removes less important features and uses cross-validation
to identify a suitable feature subset.
Feature Ablation: Evaluates the contribution of features by comparing model performance with and without selected features.
- **Model Development:** Training and comparison of multiple machine learning classification algorithms.
- **Model Evaluation:** Evaluation using accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices.
- **Employee Risk Scoring:** Generation of attrition risk scores and classification into Low, Medium, and High risk categories.
- **SHAP Explainability:** Understanding the contribution of individual features to model predictions.
- **What-if Simulator:** Exploring how changes in employee attributes affect predicted attrition risk.
- **Interactive Streamlit Dashboard:** Visualizing employee risk distribution, key risk indicators, and department-level analytics.
- **New Employee Prediction:** Entering a new employee profile and generating an individual risk prediction.

## Project Structure

```text
employee_attrition_prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── best_attrition_model.pkl
│
├── notebooks/
│   ├── EDA.ipynb
│   └── model_development.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── feature_selection.py
│   ├── rfecv_selection.py
│   ├── feature_ablation.py
│   ├── evaluate.py
│   ├── explainability.py
│   ├── risk_scoring.py
│   └── train.py
│
├── app.py
├── requirements.txt
└── README.md
```

*Note: The project structure above reflects the current working structure. Include `requirements.txt` and any additional files before pushing the final repository.*

## Machine Learning Workflow

1. **Data Understanding:** Explore the dataset and understand employee-related attributes and attrition distribution.
2. **Data Preprocessing:** Clean the data and prepare numerical and categorical features.
3. **Feature Engineering:** Transform and construct relevant predictive features.
4. **Feature Selection:** Identify useful predictors and reduce unnecessary features.
5. **Model Training:** Train and compare classification models.
6. **Model Evaluation:** Compare model performance using multiple evaluation metrics.
7. **Risk Scoring:** Generate employee-level attrition risk scores.
8. **Explainability:** Use SHAP to interpret global and individual predictions.
9. **Deployment:** Integrate the trained model into an interactive Streamlit application.

## Dashboard Modules

### 1. Dashboard
- Total employee count
- High-, medium-, and low-risk employee counts
- Average predicted attrition risk
- Employee attrition risk distribution
- Predicted risk by overtime
- Predicted risk by job satisfaction
- Department-wise risk analysis

### 2. Employees
Explore employee-level information and predicted risk categories.

### 3. New Employee
Enter employee details to generate an individual attrition prediction and risk score.

### 4. Risk Analysis
Analyze employee attrition risk patterns and identify groups that may require attention.

### 5. SHAP Explainability
Understand the factors contributing to an individual employee's predicted attrition risk.

### 6. What-if Simulator
Modify selected employee attributes and observe how the predicted risk changes.

## Technologies Used

| Category | Tools |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib |
| Machine Learning | Scikit-learn |
| Imbalanced Data Handling | Imbalanced-learn |
| Model Explainability | SHAP |
| Model Persistence | Joblib |
| Dashboard | Streamlit |
| Development Environment | VS Code, Jupyter Notebook |
| Version Control | Git and GitHub |

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd employee_attrition_prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Research and Analytical Focus

This project focuses on applying machine learning to employee attrition prediction while emphasizing model interpretability and practical HR decision support.

Rather than limiting the analysis to a binary attrition prediction, the system translates model outputs into employee-level risk scores and risk categories. SHAP-based explanations help interpret the contribution of employee attributes to individual predictions, while the What-if Simulator provides an interactive way to examine potential changes in predicted risk.

The system is intended to support data-driven workforce analysis. Predictions should be treated as decision-support information rather than definitive judgments about individual employees.

## Future Improvements

- Model monitoring and periodic retraining.
- Improved calibration of predicted probabilities.
- Fairness and bias evaluation across employee groups.
- Integration with live HR information systems.
- Automated reporting for HR teams.

## Author

**Sukanya Saha**

GitHub: https://github.com/iitsukanya-hash

Portfolio: https://sukanya-portfolio-rust.vercel.app/

---
