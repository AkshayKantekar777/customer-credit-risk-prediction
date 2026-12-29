# Customer Credit Risk Prediction

Predicts whether a loan applicant is a good or bad credit risk, with a Streamlit web app.

## What is in this project
- `Finance_Risk_Project.ipynb`: data exploration, SQL analysis, model training and SHAP explanations
- `APP.py`: Streamlit app that uses the trained XGBoost model
- `german_credit_data.csv`: dataset (1,000 rows; rows with missing values are dropped before modelling)
- `*.pkl`: saved model and label encoders

## Results (test set of 105 rows)
| Model | Accuracy | ROC-AUC |
|---|---|---|
| XGBoost | 0.75 | 0.80 |
| Random Forest | 0.73 | 0.78 |
| Extra Trees | 0.65 | 0.72 |
| Decision Tree | 0.64 | 0.69 |

## How to run (Python 3.12)
```bash
pip install -r requirements.txt
streamlit run APP.py
```
