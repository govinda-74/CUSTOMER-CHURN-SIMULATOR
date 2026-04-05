# Customer Churn & Retention Strategy Simulator
 ## Project Overview

- Customer churn is one of the biggest challenges for subscription-based businesses. While many models predict churn, they often fail to answer the most important business question:  
Which customers should we actually try to retain?

  - This project goes beyond churn prediction and builds a data-driven retention decision system by combining:

    - Customer behavior analysis (EDA)
    -  Machine Learning (Churn Prediction)
    - Customer Lifetime Value (CLV)
    - Business-driven prioritization

## Objectives
  - Identify key drivers of customer churn
  - Predict churn probability using machine learning
  - Quantify customer value using CLV
  - Estimate financial impact of churn
  - Prioritize customers for retention based on expected revenue loss 

## IBM Telco Customer Churn Dataset — Overview

  | tenure | MonthlyCharges | TotalCharges | Churn |
| ------ | -------------: | -----------: | :---- |
| 1      |          29.85 |        29.85 | No    |
| 34     |          56.95 |      1889.50 | No    |
| 2      |          53.85 |       108.15 | Yes   |
| 45     |          42.30 |      2000.20 | No    |
| 5      |          70.15 |       350.75 | Yes   |
| 12     |          99.65 |      1200.50 | No    |
| 22     |          89.10 |      1800.30 | No    |
| 8      |          65.20 |       500.40 | Yes   |
| 30     |          75.50 |      2200.60 | No    |
| 60     |         110.25 |      6600.80 | No    |


 ### Basic Info
  -  ~7,000 customers
  - ~20+ features
  - Target variable: Churn (Yes / No)
   
      1.  Basic Customer Information
       - gender → Male / Female
       - SeniorCitizen → 0 (No), 1 (Yes)
       - Partner → Has partner?
       - Dependents → Has dependents?
      
      2. Account Information

       - How long and how they use the service
       - tenure → Number of months with company
       - Contract → Month-to-month / 1 year / 2 year
       - PaperlessBilling → Yes / No
       - PaymentMethod → Credit card, bank transfer, etc.

      3. Services Used
        - What services the customer has
          - PhoneService
          - InternetService (DSL / Fiber / No)
          - OnlineSecurity
          - StreamingTV
          - TechSupport

        - These help you understand customer behavior
      4. Financial Information 
         - MonthlyCharges → Monthly bill
         - TotalCharges → Total amount paid
         - VERY important for: Revenue analysis and CLV calculation

## Exploratory Data Analysis (EDA)

 ### Objective
 The goal of this analysis is to identify the key drivers of customer churn and quantify their business impact. The analysis focuses on understanding customer behavior, pricing sensitivity, service usage, and revenue contribution.

 ### 1.Churn Distribution
  - Approximately 26% of customers churn, indicating a significant business problem.
  - The dataset is moderately imbalanced, with a majority of customers retained.
  
  ![Churn Distribution](dashboard/EDA/churn_distribution.png)

 ### 2.Contract Type vs Churn
  - Month-to-month customers show the highest churn (~43%)
  - Long-term contracts significantly reduce churn:
  - One-year: ~11%
  - Two-year: ~3%

 - Insight: Lack of long-term commitment is a major driver of churn. 
  
  ![contract_churn](dashboard\EDA\contract_churn_percentage.png)

 ### 3.Tenure vs churn 
  
  - Customers with low tenure (<12 months) exhibit significantly higher churn.
  - Long-term customers are highly stable and rarely leave.

 - Insight: The first few months are critical for customer retention.
 
 ![Tenure_churn](dashboard\EDA\Tenure_charges_churn.png)

 ### 4.Monthly Charges vs Churn
  - Customers with higher monthly charges are more likely to churn.
  - Pricing plays a significant role in customer retention.

 - Insight: Price sensitivity is a key churn driver.

  ![monthly_charges](dashboard\EDA\monthly_charges_vs_churn.png)
 
 ### 5.Internet Service vs Churn
  - Fiber optic users have the highest churn (~42%)
  - DSL users show moderate churn (~19%)
  - Customers without internet services show very low churn (~7%)

 - Insight: Premium service users are more sensitive to price and service quality.
 
 ![InternetService_churn](dashboard\EDA\InternetService_churn.png)
 
 ### 6.Tech Support vs Churn
  - Customers without tech support:
  - ~42% churn rate (very high)
  - Customers with tech support:
  - ~15% churn rate (significantly lower)

 - Insight: Access to technical support is a critical retention factor.
   
  ![TechSupport_churn](dashboard\EDA\TechSupport_churn.png)

  ### 7.Correlation Analysis
 - Strong correlation between tenure and TotalCharges (0.83).
 - Moderate correlation between MonthlyCharges and TotalCharges (0.65).
 - Weak correlation between tenure and MonthlyCharges.

 Insight: Customer value is driven more by retention duration than pricing alone.
 
 ![Correlation](dashboard\EDA\correlation.png)

 ### 8.Customer Lifetime Value (CLV)
  - CLV distribution is right-skewed:
  - Majority of customers have low CLV
  - A small group contributes significantly to total revenue

 - Insight: A small percentage of customers generate a large portion of revenue (Pareto effect).
  
  ![CLV_distribution](dashboard\EDA\clv_distribution.png)

  ### 9.Churn Rate by CLV Segment
   - High-value customers have the lowest churn rate (~16.5%), indicating strong loyalty      among customers contributing the most revenue.
   - Low-value customers exhibit the highest churn (~39%), suggesting early disengagement or lack of commitment.
   - Churn decreases consistently as customer value increases.

  - Insight: Even a small churn rate among high-value customers can lead to significant financial loss.

  ![CLV_segment](dashboard\EDA\CLV_segment.png)

  ### 10. Customer Retention Segmentation
   - The majority of customers fall into the "Others" category, representing low-risk or less critical segments.
   - A significant number of customers are classified as "High Value - Safe", indicating strong retention among high-revenue customers.
   - The "High Value - At Risk" segment is relatively small in size but represents the most critical business risk.

  -  Insight: Although High Value - At Risk customers are fewer in number, they contribute the largest share of potential revenue loss.

  ![Customer_retention](dashboard\EDA\customer_retention.png)

## Machine Learning Models

 I trained and compared three models:
  - Logistic Regression
  - Random Forest
  - XGBoost

   ### Model comparison

| Model               | Threshold | Accuracy | Precision | Recall | F1 Score |
| ------------------- | --------: | -------: | --------: | -----: | -------: |
| Logistic Regression |       0.4 |    0.783 |     0.578 |  0.684 |    0.627 |
| XGBoost             |       0.4 |    0.781 |     0.577 |  0.658 |    0.615 |
| Random Forest       |       0.4 |    0.775 |     0.569 |  0.631 |    0.598 |

  ### Final model choice

 - Logistic Regression with threshold = 0.4 was selected because it achieved the best recall and F1 score. 

  ### Threshold Tuning

   - Instead of using the default threshold of 0.5, I lowered it to 0.4.

   - Why?

   - Because in churn prediction:
     - missing a churn customer can cause revenue loss
     - higher recall is more valuable than a small increase in precision

  ### Expected Loss Framework

     - The most important business metric in this project is:
     - Expected Loss = Churn Probability × CLV
     - This shifts the analysis from:
     - “Who might churn?”
     - to
     - “Who will cost the business the most if they churn?”

  ### Top Customers to Save

   - The table below shows the top 10 customers ranked by **expected revenue loss**.

| tenure | MonthlyCharges | CLV | Churn Probability | Expected Loss |
|-------:|---------------:|----:|------------------:|--------------:|
| 63 | 103.50 | 6520.50 | 0.49 | 3206.80 |
| 53 | 103.85 | 5504.05 | 0.55 | 3029.99 |
| 60 | 105.90 | 6354.00 | 0.47 | 3005.43 |
| 66 | 105.20 | 6943.20 | 0.43 | 2964.26 |
| 53 | 101.90 | 5400.70 | 0.54 | 2903.36 |
| 47 | 106.40 | 5000.80 | 0.56 | 2787.76 |
| 57 | 100.60 | 5734.20 | 0.48 | 2775.77 |
| 65 | 108.80 | 7072.00 | 0.39 | 2748.67 |
| 47 | 106.35 | 4998.45 | 0.54 | 2715.45 |
| 61 | 114.10 | 6960.10 | 0.38 | 2676.27 |

   - Insight

     - These customers have high tenure and high monthly charges
     - They generate high lifetime value (CLV)
     - Even moderate churn probability leads to high financial risk
     - These are the most critical customers for retention.
     - These are not necessarily the customers with the highest churn probability.
     - They are the customers with the highest financial risk.