# Customer Risk Prioritization System

## Project Overview
The Customer Risk Prioritization System predicts which customers are likely to churn and identifies those who should 
be prioritized for interventions. Retaining customers is critical, as churned customers represent significant losses. 
This system evaluates multiple models and compares **decision frontiers** (recall vs intervention rate) to guide business decisions.

## Data
- Source: Banking Churn Behaviour Dataset from https://www.opendatabay.com/data/financial/f28fe390-523d-4c78-b18f-dcd478f461da?utm
- Features:  
  - Numerical: Age, Balance, CreditScore, EstimatedSalary, NumOfProducts, Tenure 
  - Binary: HasCrCard, IsActiveMember 
  - Categorical: Geography, Gender (Male/Female)  
- Target: Exited (1 = churned, 0 = retained)  
- Data split: Train/Test = 80/20, stratified on target to preserve class distribution

## Methodology

### Preprocessing
- `ColumnTransformer` pipeline:
  - `StandardScaler` for numerical features  
  - `OneHotEncoder(handle_unknown="ignore")` for categorical features  
  - Binary features passed through unchanged  
- Ensures no data leakage between train/test sets

### Models
- Logistic Regression (LR)  
- Decision Tree (DT)  
- Random Forest (RF)

### Model Evaluation
- Metric: Precision and Recall at different intervention rates
- Top-k selection: only the top rate fraction of predicted probabilities are flagged for intervention  
- Decision frontiers: Recall vs Intervention Rate curves, Precision vs Intervention Rate curves

## Results

### Decision Frontiers
[Recall vs Intervention Rate per model](outputs/figures/recall_vs_intervention_per_model.png)
[Precision vs Intervention Rate per model](outputs/figures/precision_vs_intervention_per_model.png)

Observations:
- Recall
    - Random Forest achieves higher recall at moderate to high intervention rates
    - Decision Tree achieves recall similar to Random Forest at low intervention rates 
    - Logistic Regression is the least competitive model

- Precision
    - Random Forest achieves higher precision at just about every intervention rate
    - Decision Tree achieves similar results to Random Forest albeit moderately lower
    - Logistic Regression become more competitve towards higher rates of intervention but at lower
      rate is significantly behind the other two models


### Precision & Recall Table
| Intervention Rate (%)   |   LR Precision (%) |   LR Recall (%) |   DT Precision (%) |   DT Recall (%) |   RF Precision (%) |   RF Recall (%) |
|:------------------------|-------------------:|----------------:|-------------------:|----------------:|-------------------:|----------------:|
| 5%                      |               63.2 |            15.5 |               88   |            21.6 |               91.2 |            22.4 |
| 10%                     |               54.8 |            26.9 |               76   |            37.3 |               80.8 |            39.7 |
| 15%                     |               54.4 |            40.1 |               66.7 |            49.1 |               70.4 |            51.9 |
| 20%                     |               51.6 |            50.7 |               58.2 |            57.2 |               62.6 |            61.5 |
| 25%                     |               47.5 |            58.3 |               52.3 |            64.2 |               56.2 |            69   |
| 30%                     |               43.3 |            63.9 |               47.5 |            69.9 |               50.9 |            75   |

## Business Implications
- Optimal intervention depends on company resources and cost of churn.  
- Decision frontier allows choosing an intervention threshold based on recall vs intervention rate tradeoff and/or precision vs intervention rate tradeoff.  
- Example: targeting top 20% at-risk customers recovers ~50–60% of churn while limiting interventions.

## How to Run

### Clone repository
```bash
git clone https://github.com/your-username/customer-risk-prioritization.git
cd customer-risk-prioritization
