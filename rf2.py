import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

print(" Growing the Advanced Random Forest (100 Trees)...")


df = pd.read_csv('historical_data 2.csv')
df['delivery_duration'] = (pd.to_datetime(df['actual_delivery_time']) - pd.to_datetime(df['created_at'])).dt.total_seconds()


df = df[(df['delivery_duration'] > 0) & (df['delivery_duration'] <= 7200)]


features = [
    'total_items', 
    'subtotal', 
    'total_onshift_dashers', 
    'total_outstanding_orders', 
    'estimated_store_to_consumer_driving_duration'
]

df_clean = df[features + ['delivery_duration']].dropna().sample(20000, random_state=42)

X = df_clean[features]
y = df_clean['delivery_duration']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


rf_model = RandomForestRegressor(n_estimators=100, max_features='sqrt', random_state=42)
rf_model.fit(X_train, y_train)


plt.figure(figsize=(16, 7))


plt.subplot(1, 2, 1)
importances = pd.Series(rf_model.feature_importances_, index=features)
importances.sort_values().plot(kind='barh', color='darkgreen', edgecolor='black')
plt.title("Random Forest: Feature Importance", fontsize=14)
plt.xlabel("Importance Score (How much each factor helps)", fontsize=12)


plt.subplot(1, 2, 2)
y_pred = rf_model.predict(X_test)
plt.scatter(y_test, y_pred, alpha=0.2, color='purple')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--r', linewidth=2)
plt.title("Random Forest: Actual vs. Predicted Time", fontsize=14)
plt.xlabel("Actual Seconds", fontsize=12)
plt.ylabel("Predicted Seconds", fontsize=12)

plt.tight_layout(pad=3.0)
plt.show()


print(f"\n Accuracy (R2 Score): {r2_score(y_test, y_pred):.4f}")
print(f" Average Error: {mean_absolute_error(y_test, y_pred)/60:.2f} minutes")