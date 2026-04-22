import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


df = pd.read_csv('historical_data 2.csv')
df['duration'] = (pd.to_datetime(df['actual_delivery_time']) - pd.to_datetime(df['created_at'])).dt.total_seconds()
df['is_late'] = (df['duration'] > 3000).astype(int)


X = df[['estimated_store_to_consumer_driving_duration']].dropna().sample(1000, random_state=42)
y = df.loc[X.index, 'is_late']


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


log_reg = LogisticRegression()
log_reg.fit(X_scaled, y)


X_test = np.linspace(X_scaled.min(), X_scaled.max(), 300).reshape(-1, 1)

probs = log_reg.predict_proba(X_test)[:, 1]


plt.figure(figsize=(10, 6))
plt.scatter(X_scaled, y, alpha=0.3, color='gray', label='Actual Deliveries')
plt.plot(X_test, probs, color='red', linewidth=3, label='Probability of Being Late')

plt.axhline(y=0.5, color='black', linestyle='--', alpha=0.5)
plt.title("Logistic Regression: Probability of Late Delivery", fontsize=14)
plt.xlabel("Driving Duration (Scaled)", fontsize=12)
plt.ylabel("Probability (0.0 to 1.0)", fontsize=12)
plt.legend()
plt.grid(alpha=0.2)
plt.show()


print(f"Intercept: {log_reg.intercept_[0]:.4f}")
print(f"Coefficient (Weight of Driving Time): {log_reg.coef_[0][0]:.4f}")