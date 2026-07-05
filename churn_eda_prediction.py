import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, roc_curve, classification_report,
                              confusion_matrix, accuracy_score)

sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 110
OUT = '/home/claude/churn_project'

# ---------------- Load & clean ----------------
df = pd.read_csv(f'{OUT}/telecom_churn.csv')
print('Raw shape:', df.shape)

before = df.shape[0]
df = df.drop_duplicates(subset='customerID', keep='first')
print(f'Removed {before - df.shape[0]} duplicate rows')

missing_before = df['TotalCharges'].isna().sum()
df['TotalCharges'] = df['TotalCharges'].fillna(df['MonthlyCharges'] * df['tenure'])
print(f'Filled {missing_before} missing TotalCharges values')

df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

churn_rate = df['Churn'].mean()
print(f'Overall churn rate: {churn_rate:.2%}')

# ---------------- EDA visuals ----------------

# 1. Churn distribution
fig, ax = plt.subplots(figsize=(5, 4))
counts = df['Churn'].value_counts().sort_index()
ax.bar(['Retained', 'Churned'], counts.values, color=['#2563EB', '#DC2626'])
ax.set_title(f'Customer Churn Distribution (Churn Rate: {churn_rate:.1%})')
ax.set_ylabel('Number of Customers')
for i, v in enumerate(counts.values):
    ax.text(i, v + 30, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/01_churn_distribution.png')
plt.close()

# 2. Churn by contract type
fig, ax = plt.subplots(figsize=(6, 4))
contract_churn = df.groupby('Contract')['Churn'].mean().sort_values(ascending=False) * 100
contract_churn.plot(kind='bar', color='#DC2626', ax=ax)
ax.set_title('Churn Rate by Contract Type')
ax.set_ylabel('Churn Rate (%)')
ax.set_xlabel('')
plt.xticks(rotation=0)
for i, v in enumerate(contract_churn.values):
    ax.text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/02_churn_by_contract.png')
plt.close()

# 3. Tenure distribution by churn
fig, ax = plt.subplots(figsize=(6, 4))
sns.kdeplot(data=df, x='tenure', hue='Churn', fill=True, common_norm=False,
            palette={0: '#2563EB', 1: '#DC2626'}, ax=ax)
ax.set_title('Customer Tenure Distribution by Churn Status')
ax.set_xlabel('Tenure (months)')
plt.tight_layout()
plt.savefig(f'{OUT}/03_tenure_distribution.png')
plt.close()

# 4. Correlation heatmap (numeric + encoded key categoricals)
corr_df = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']].copy()
corr_df['SeniorCitizen'] = (df['SeniorCitizen'] == 'Yes').astype(int)
corr_df['Month-to-month'] = (df['Contract'] == 'Month-to-month').astype(int)
corr_df['Fiber optic'] = (df['InternetService'] == 'Fiber optic').astype(int)
corr_df['Electronic check'] = (df['PaymentMethod'] == 'Electronic check').astype(int)

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(corr_df.corr(), annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax)
ax.set_title('Correlation Matrix — Key Churn Drivers')
plt.tight_layout()
plt.savefig(f'{OUT}/04_correlation_matrix.png')
plt.close()

# 5. Monthly charges by churn
fig, ax = plt.subplots(figsize=(6, 4))
sns.boxplot(data=df, x='Churn', y='MonthlyCharges', hue='Churn',
            palette={0: '#2563EB', 1: '#DC2626'}, legend=False, ax=ax)
ax.set_xticks([0, 1])
ax.set_xticklabels(['Retained', 'Churned'])
ax.set_title('Monthly Charges by Churn Status')
plt.tight_layout()
plt.savefig(f'{OUT}/05_monthly_charges_boxplot.png')
plt.close()

print('EDA charts saved.')

# ---------------- Feature engineering ----------------
model_df = df.drop(columns=['customerID']).copy()
cat_cols = model_df.select_dtypes(include='object').columns.tolist()
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    model_df[col] = le.fit_transform(model_df[col])
    le_dict[col] = le

X = model_df.drop(columns=['Churn'])
y = model_df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------- Logistic Regression ----------------
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)
log_pred = log_reg.predict(X_test_scaled)
log_proba = log_reg.predict_proba(X_test_scaled)[:, 1]
log_auc = roc_auc_score(y_test, log_proba)
log_acc = accuracy_score(y_test, log_pred)

# ---------------- Random Forest ----------------
rf = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, class_weight='balanced')
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:, 1]
rf_auc = roc_auc_score(y_test, rf_proba)
rf_acc = accuracy_score(y_test, rf_pred)

print(f'\nLogistic Regression -> Accuracy: {log_acc:.4f}, ROC-AUC: {log_auc:.4f}')
print(f'Random Forest       -> Accuracy: {rf_acc:.4f}, ROC-AUC: {rf_auc:.4f}')

# 6. ROC curve comparison
fig, ax = plt.subplots(figsize=(6, 5))
for name, proba, auc in [('Logistic Regression', log_proba, log_auc), ('Random Forest', rf_proba, rf_auc)]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, label=f'{name} (AUC = {auc:.4f})')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve — Model Comparison')
ax.legend()
plt.tight_layout()
plt.savefig(f'{OUT}/06_roc_curve.png')
plt.close()

# 7. Feature importance (Random Forest)
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
fig, ax = plt.subplots(figsize=(7, 5))
importances.sort_values().plot(kind='barh', color='#2563EB', ax=ax)
ax.set_title('Top 10 Churn Drivers — Random Forest Feature Importance')
ax.set_xlabel('Importance')
plt.tight_layout()
plt.savefig(f'{OUT}/07_feature_importance.png')
plt.close()

# 8. Confusion matrix (best model = Random Forest)
cm = confusion_matrix(y_test, rf_pred)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Retained', 'Churned'], yticklabels=['Retained', 'Churned'], ax=ax)
ax.set_title('Confusion Matrix — Random Forest')
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
plt.tight_layout()
plt.savefig(f'{OUT}/08_confusion_matrix.png')
plt.close()

print('Model charts saved.')

# ---------------- Save cleaned data + predictions ----------------
df.to_csv(f'{OUT}/telecom_churn_cleaned.csv', index=False)

results = X_test.copy()
results['Actual_Churn'] = y_test.values
results['RF_Predicted_Churn'] = rf_pred
results['RF_Churn_Probability'] = np.round(rf_proba, 4)
results.to_csv(f'{OUT}/model_predictions.csv', index=False)

metrics_summary = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest'],
    'Accuracy': [log_acc, rf_acc],
    'ROC_AUC': [log_auc, rf_auc]
})
metrics_summary.to_csv(f'{OUT}/model_metrics.csv', index=False)
print(metrics_summary)

print('\nDone. All artifacts saved to', OUT)
