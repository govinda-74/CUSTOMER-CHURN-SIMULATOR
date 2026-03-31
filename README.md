# IBM Telco Customer Churn Dataset — Overview

- This dataset represents a telecom company trying to understand:

  -  Why customers leave (churn)
  -  How to retain them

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