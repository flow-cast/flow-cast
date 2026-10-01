# FlowCast  a  AI-Based Personal Financial Risk and Cash-Flow Forecasting

**CS57600 — Machine Learning, Fall 2026**

**Team Members**

- Pushan Verma — verma310@purdue.edu
- Dakshesh Gandhe — gandd01@purdue.edu

## 1. Project Overview

This project aims to develop a machine-learning-based system that analyzes historical financial transaction data to understand spending behavior, forecast future expenses, detect unusual spending patterns, and identify potential cash-flow risks.

### Overall Workflow

```text
Bank / CSV Data
       |
       v
Data Processing
       |
       +--------------------+
       |                    |
       v                    v
Transaction           Feature
Categorization         Engineering
       |                    |
       +---------+----------+
                 |
                 v
            ML Models
       +---------+---------+
       |         |         |
       v         v         v
  Category   Forecasting  Anomaly
    Model       Model     Detection
       |         |         |
       +---------+---------+
                 |
                 v
            Risk Engine
                 |
                 v
            AI Advisor
                 |
                 v
          React Dashboard
```

## 2. Problem Statement

People often have difficulty understanding how their current spending behavior may affect their future financial situation. Large amounts of transaction data can make it difficult to identify spending patterns, recurring expenses, unusual transactions, and possible future cash-flow problems.

**Research question:** Can machine-learning and deep-learning techniques use historical financial transaction data to forecast future expenses and identify potential cash-flow risks?

The project focuses on three supporting tasks:

1. **Transaction Categorization** — determine what type of expense or income a transaction represents.
2. **Expense Forecasting** — estimate future spending based on historical financial behavior.
3. **Anomaly Detection** — identify transactions or spending patterns that are unusual compared with normal behavior.

## 3. Objectives

- Collect and prepare suitable financial transaction data.
- Understand financial spending patterns through exploratory data analysis.
- Categorize transactions into meaningful financial categories.
- Forecast future expenses using historical transaction patterns.
- Detect unusual or unexpected spending behavior.
- Combine model outputs to identify potential cash-flow risks.
- Present results through an understandable dashboard.
- Compare appropriate machine-learning and deep-learning approaches.

## 4. Dataset

The project will use publicly available financial transaction data containing information such as transaction dates, descriptions, amounts, and categories.

| Attribute         | Details                                                         |
| ----------------- | --------------------------------------------------------------- |
| Dataset Name      | **To be finalized**                                       |
| Source            | **Public dataset / source to be finalized**               |
| Number of Samples | **To be determined**                                      |
| Features          | Transaction date, description, amount, category, etc.           |
| Target(s)         | Category / future expense / anomaly indicator depending on task |
| Data Type         | Financial transaction records                                   |

### Dataset Selection Criteria

The final dataset should contain sufficient historical records, transaction dates and amounts, useful descriptions or categories, and enough information to analyze spending patterns over time.

> The final dataset and statistics will be added after dataset selection and initial inspection.

## 5. Exploratory Data Analysis (EDA)

EDA will be used to understand the structure and behavior of the financial data. Planned analysis includes:

- Dataset size and feature inspection.
- Missing-value and duplicate analysis.
- Transaction amount distributions.
- Spending by category.
- Monthly and weekly spending trends.
- Income versus expenses.
- Recurring transaction patterns.
- Correlation analysis where applicable.
- Identification of unusual spending patterns.

Planned visualizations include monthly spending trends, category-wise spending, income versus expenses, transaction distributions, forecast-versus-actual spending, and anomaly visualizations.

## 6. Data Preprocessing

Planned preprocessing steps include:

1. Remove or handle duplicate transactions.
2. Handle missing values.
3. Clean transaction descriptions.
4. Convert dates into useful time-based features.
5. Standardize numerical amounts where required.
6. Encode categorical variables.
7. Create time-based and spending-related features.
8. Aggregate transactions when required for forecasting.
9. Prepare task-specific features and targets.
10. Split data appropriately for training and testing.

For forecasting, chronological splits will be used where appropriate to avoid using future information during training.

## 7. Feature Engineering

Potential features include:

- Transaction amount and category.
- Day of week and month.
- Number of transactions per period.
- Average transaction amount.
- Monthly income and expenses.
- Category-wise spending.
- Previous-period spending.
- Recurring expense indicators.
- Spending changes compared with previous periods.

Final features will depend on the selected dataset and task.

## 8. Machine Learning Approach

### 8.1 Transaction Categorization

This classification task will categorize transactions into groups such as Groceries, Transportation, Housing, Entertainment, Shopping, Income, Subscriptions, and Utilities.

Possible approaches include Logistic Regression, Decision Tree/Random Forest, XGBoost, and neural-network or NLP-based models.

### 8.2 Expense Forecasting

This component will estimate future expenses from historical spending patterns. Possible approaches include Linear Regression, Random Forest/XGBoost, LSTM, GRU, and Transformer-based time-series approaches.

### 8.3 Anomaly Detection

This component will identify transactions or spending patterns that differ significantly from normal behavior. Possible approaches include Isolation Forest, One-Class SVM, and Autoencoders.

Specific model selection will be finalized after dataset exploration and initial experiments.

## 9. Model Training

The general training process will be:

```text
Prepared Data
     |
     v
Feature Engineering
     |
     v
Train / Validation / Test Data
     |
     v
Baseline Model
     |
     v
Model Training
     |
     v
Hyperparameter Tuning
     |
     v
Final Evaluation
```

Cross-validation and hyperparameter tuning will be used where appropriate. Time-series forecasting will preserve chronological order when required.

## 10. Model Evaluation

### Classification

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### Forecasting / Regression

- MAE
- MSE
- RMSE
- R²

### Anomaly Detection

Depending on the availability of labels:

- Precision
- Recall
- F1-score
- Confusion Matrix
- Qualitative analysis when ground-truth labels are unavailable

## 11. Results

Results will be populated after experimentation.

### Classification Results

| Model                         | Accuracy | Precision | Recall | F1-Score |
| ----------------------------- | -------: | --------: | -----: | -------: |
| Logistic Regression           |      TBD |       TBD |    TBD |      TBD |
| Decision Tree / Random Forest |      TBD |       TBD |    TBD |      TBD |
| XGBoost                       |      TBD |       TBD |    TBD |      TBD |
| Deep Learning / NLP Model     |      TBD |       TBD |    TBD |      TBD |

### Forecasting Results

| Model       | MAE | RMSE | R² |
| ----------- | --: | ---: | --: |
| Baseline    | TBD |  TBD | TBD |
| XGBoost     | TBD |  TBD | TBD |
| LSTM / GRU  | TBD |  TBD | TBD |
| Transformer | TBD |  TBD | TBD |

## 12. Risk Engine

The Risk Engine will combine outputs from the forecasting, categorization, and anomaly-detection components to identify potential cash-flow risks. For example, projected expenses, expected income, recurring expenses, and unusual spending signals can be considered together to generate understandable financial insights.

## 13. AI Advisor

An AI-based explanation layer may be used to present model outputs in natural language. It can explain spending trends, forecasted expenses, unusual transactions, and potential cash-flow concerns. Numerical predictions will come from the trained ML models; the AI layer will primarily explain those results.

## 14. Dashboard

A React-based dashboard is planned to display:

- Current financial summary.
- Spending by category.
- Historical spending trends.
- Future expense forecasts.
- Unusual transactions.
- Potential cash-flow risks.
- AI-generated explanations.

**Planned technologies:** React, TypeScript, Tailwind CSS, and Recharts.

## 15. Project Milestones

### Phase 1 — Dataset Preparation

Identify the final dataset, download and inspect it, and clean/preprocess the data.

### Phase 2 — Exploratory Data Analysis

Analyze spending patterns, categories, trends, and potential anomalies.

### Phase 3 — Feature Engineering

Create time-based, transaction-based, and spending-based features.

### Phase 4 — Baseline Models

Develop simple baseline models and establish performance benchmarks.

### Phase 5 — ML / Deep Learning Models

Train categorization, forecasting, and anomaly-detection models and compare approaches.

### Phase 6 — Evaluation & Analysis

Evaluate models, compare results, analyze errors, and investigate overfitting/underfitting where applicable.

### Phase 7 — System Integration

Combine model outputs, develop the risk-analysis layer, build the dashboard, and integrate AI explanations if feasible.

### Phase 8 — Final Presentation & Report

Prepare visualizations, document methodology and findings, and complete the presentation and final report.

> The project plan is tentative and may be adjusted based on dataset availability, experimental results, and project progress.

## 16. Project Structure

```text
financial-risk-forecasting/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_transaction_categorization.ipynb
│   ├── 05_expense_forecasting.ipynb
│   ├── 06_anomaly_detection.ipynb
│   └── 07_model_comparison.ipynb
│
├── src/
│   ├── preprocessing/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   └── utils/
│
├── models/
│   └── saved_models/
│
├── results/
│   ├── figures/
│   ├── metrics/
│   └── reports/
│
├── dashboard/
│   └── react-app/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 17. Technologies Used

**Machine Learning:** Python, Pandas, NumPy, Scikit-learn, XGBoost
**Deep Learning:** PyTorch, Hugging Face Transformers (if required)
**Visualization:** Matplotlib, Seaborn, Recharts
**Development:** Jupyter Notebook / Google Colab, Git, GitHub
**Dashboard:** React, TypeScript, Tailwind CSS

## 18. Installation & Setup

```bash
git clone <repository-url>
cd financial-risk-forecasting
python -m venv venv
source venv/bin/activate
# Windows: venv\\Scripts\\activate
pip install -r requirements.txt
```

## 19. How to Run

Run the notebooks in this order:

```text
01_data_collection
        ↓
02_eda
        ↓
03_preprocessing
        ↓
04_transaction_categorization
        ↓
05_expense_forecasting
        ↓
06_anomaly_detection
        ↓
07_model_comparison
```

Dashboard:

```bash
cd dashboard/react-app
npm install
npm run dev
```

The exact execution process will be updated after the final implementation is established.

## 20. Reproducibility & Data Privacy

- Keep raw and processed datasets separate.
- Record dataset sources and versions.
- Keep preprocessing steps in code.
- Record model parameters and evaluation metrics.
- Save trained models where appropriate.
- Document dependencies in `requirements.txt`.
- Do not commit personally identifiable or sensitive financial information to the repository.

## 21. Limitations

- Public datasets may not fully represent real-world personal financial behavior.
- Transaction categories may be incomplete or noisy.
- Historical behavior does not guarantee future spending behavior.
- Forecasting accuracy depends on the amount and quality of historical data.
- Anomaly detection can be difficult to evaluate without labeled anomalies.
- The system is an academic ML project and should not be treated as professional financial advice.

## 22. Future Work

- Test additional forecasting architectures.
- Improve transaction categorization with advanced NLP models.
- Incorporate additional financial data sources.
- Improve anomaly detection using labeled datasets.
- Add personalized financial goals.
- Improve model explainability.
- Deploy the system as a complete web application.
- Evaluate the system with real-world data under appropriate privacy and security controls.

## 23. Contributors

**Pushan Verma** — Purdue University Fort Wayne — verma310@purdue.edu
**Dakshesh Gandhe** — Purdue University Fort Wayne — gandd01@purdue.edu

## 24. Academic Context

**CS57600 — Machine Learning, Fall 2026**

The project direction, dataset, models, and implementation details may be refined as the project progresses.
