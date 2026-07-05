import pandas as pd
import numpy as np

np.random.seed(42)
n = 7043

customer_id = [f'CUST-{10000+i}' for i in range(n)]
gender = np.random.choice(['Male', 'Female'], n)
senior_citizen = np.random.choice([0, 1], n, p=[0.84, 0.16])
partner = np.random.choice(['Yes', 'No'], n, p=[0.48, 0.52])
dependents = np.random.choice(['Yes', 'No'], n, p=[0.3, 0.7])
tenure = np.random.randint(0, 73, n)
phone_service = np.random.choice(['Yes', 'No'], n, p=[0.9, 0.1])
multiple_lines = np.random.choice(['Yes', 'No', 'No phone service'], n, p=[0.42, 0.48, 0.1])
internet_service = np.random.choice(['DSL', 'Fiber optic', 'No'], n, p=[0.34, 0.44, 0.22])
online_security = np.random.choice(['Yes', 'No', 'No internet service'], n, p=[0.29, 0.49, 0.22])
online_backup = np.random.choice(['Yes', 'No', 'No internet service'], n, p=[0.34, 0.44, 0.22])
device_protection = np.random.choice(['Yes', 'No', 'No internet service'], n, p=[0.34, 0.44, 0.22])
tech_support = np.random.choice(['Yes', 'No', 'No internet service'], n, p=[0.29, 0.49, 0.22])
streaming_tv = np.random.choice(['Yes', 'No', 'No internet service'], n, p=[0.38, 0.4, 0.22])
streaming_movies = np.random.choice(['Yes', 'No', 'No internet service'], n, p=[0.39, 0.39, 0.22])
contract = np.random.choice(['Month-to-month', 'One year', 'Two year'], n, p=[0.55, 0.21, 0.24])
paperless_billing = np.random.choice(['Yes', 'No'], n, p=[0.59, 0.41])
payment_method = np.random.choice(
    ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
    n, p=[0.34, 0.23, 0.22, 0.21]
)

monthly_charges = np.round(np.random.uniform(18.25, 118.75, n), 2)
total_charges = np.round(monthly_charges * tenure + np.random.uniform(-20, 20, n), 2)
total_charges = np.clip(total_charges, 0, None)

# Churn probability driven by realistic risk factors
churn_score = (
    (contract == 'Month-to-month') * 0.35
    + (internet_service == 'Fiber optic') * 0.15
    + (tenure < 12) * 0.25
    + (online_security == 'No') * 0.10
    + (tech_support == 'No') * 0.10
    + (payment_method == 'Electronic check') * 0.12
    + (senior_citizen == 1) * 0.08
    + (paperless_billing == 'Yes') * 0.05
    - (contract == 'Two year') * 0.30
    - (tenure > 48) * 0.20
    - (partner == 'Yes') * 0.05
)
churn_prob = 1 / (1 + np.exp(-(churn_score * 4 - 2.75)))
churn = (np.random.random(n) < churn_prob).astype(int)
churn_label = np.where(churn == 1, 'Yes', 'No')

df = pd.DataFrame({
    'customerID': customer_id,
    'gender': gender,
    'SeniorCitizen': senior_citizen,
    'Partner': partner,
    'Dependents': dependents,
    'tenure': tenure,
    'PhoneService': phone_service,
    'MultipleLines': multiple_lines,
    'InternetService': internet_service,
    'OnlineSecurity': online_security,
    'OnlineBackup': online_backup,
    'DeviceProtection': device_protection,
    'TechSupport': tech_support,
    'StreamingTV': streaming_tv,
    'StreamingMovies': streaming_movies,
    'Contract': contract,
    'PaperlessBilling': paperless_billing,
    'PaymentMethod': payment_method,
    'MonthlyCharges': monthly_charges,
    'TotalCharges': total_charges,
    'Churn': churn_label
})

# Inject realistic messiness: missing values + duplicates (for the "cleaning" story in the resume)
missing_idx = np.random.choice(df.index, 300, replace=False)
df.loc[missing_idx, 'TotalCharges'] = np.nan
dup_rows = df.sample(15, random_state=1)
df = pd.concat([df, dup_rows], ignore_index=True)

df.to_csv('/home/claude/churn_project/telecom_churn.csv', index=False)
print(df.shape)
print(df['Churn'].value_counts(normalize=True))
