# Customer Lifetime Value Prediction using Machine Learning

## Introduction
Customer Lifetime Value (LTV) is an important business metric used to estimate the total revenue a customer can generate during their relationship with a company. This project predicts customer lifetime value using machine learning techniques and customer purchase behavior analysis.

## Objective
- Predict customer lifetime value (LTV)
- Perform customer segmentation
- Analyze customer purchasing behavior
- Help businesses improve marketing and retention strategies

## Dataset
Dataset Used: UCI Online Retail Dataset

The dataset contains:
- Customer transaction records
- Invoice details
- Product purchases
- Quantity and pricing information
- Customer IDs and purchase dates

## Tools & Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost

## Machine Learning Models Used
- Ridge Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

## Feature Engineering
RFM Analysis was used:
- Recency
- Frequency
- Monetary Value

Additional features:
- Average Order Value
- Unique Products Purchased
- Customer Active Span

## Model Performance
Best Model Results:
- MAE: £3.68
- RMSE: £15.83

## Customer Segmentation
Customers were segmented into:
- High Value Customers
- Mid Value Customers
- Low Value Customers

## Visualizations

### Main Dashboard
![Dashboard](images/00_main_dashboard.png)

### RFM Distribution
![RFM](images/01_rfm_distributions.png)

### Model Comparison
![Model Comparison](images/06_model_comparison.png)

### Actual vs Predicted
![Actual vs Predicted](images/07_actual_vs_predicted.png)

### Feature Importance
![Feature Importance](images/08_feature_importance.png)

### Customer Segments
![Customer Segments](images/09_customer_segments.png)

## Files Included
- customer_ltv_prediction.py
- ltv_predictions.csv
- Customer_LTV_Report.pdf
- requirements.txt

## How to Run

Install dependencies:
```bash
pip install -r requirements.txt
```

Run the project:
```bash
python customer_ltv_prediction.py
```

## Conclusion
This project demonstrates how machine learning can accurately predict Customer Lifetime Value using customer transaction data and RFM feature engineering. The model helps businesses identify valuable customers and improve customer retention strategies.

## Author
Vinay Raj V  
Data Analyst Internship Project  
Elevate Labs
