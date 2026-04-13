import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.dpi'] = 100  

def print_header(text):
    print(f"\n{'='*50}\n{text.center(50)}\n{'='*50}")

print_header("DOORDASH DELIVERY PREDICTOR 1.0")


try:
    df = pd.read_csv('historical_data 2.csv')
    print(f"✅ Dataset Loaded: {df.shape[0]:,} rows found.")
except:
    print("❌ ERROR: Could not find 'historical_data.csv'. Make sure it's in the same folder!")
    exit()


df['created_at'] = pd.to_datetime(df['created_at'])
df['actual_delivery_time'] = pd.to_datetime(df['actual_delivery_time'])
df['delivery_duration'] = (df['actual_delivery_time'] - df['created_at']).dt.total_seconds()

key_cols = ['delivery_duration', 'total_items', 'subtotal', 'total_onshift_dashers', 
            'total_outstanding_orders', 'estimated_store_to_consumer_driving_duration']

df_clean = df[key_cols].dropna()
df_clean = df_clean[(df_clean['delivery_duration'] > 0) & (df_clean['delivery_duration'] <= 7200)]


X = df_clean.drop('delivery_duration', axis=1)
y = df_clean['delivery_duration']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)


mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print_header("MODEL PERFORMANCE METRICS")
print(f"📊 Accuracy (R² Score):   {r2:.4f}")
print(f"⏱️  Avg. Error (MAE):      {mae/60:.2f} minutes")
print(f"📈 Test Samples Used:     {len(X_test):,}")


plt.figure(figsize=(10, 7))
sns.heatmap(df_clean.corr(), annot=True, cmap='magma', fmt=".2f", linewidths=0.5)
plt.title("How different factors relate to Delivery Time", fontsize=14, pad=20)
print("\n🖼️  Opening Visualization 1: Feature Heatmap...")
plt.show()


plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.1, color='#3498db', s=10)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='#e74c3c', lw=2, linestyle='--')
plt.xlabel("Actual Delivery Time (s)", fontsize=12)
plt.ylabel("Model's Prediction (s)", fontsize=12)
plt.title("Actual vs. Predicted Delivery Times\n(Closer to the red line = Better!)", fontsize=14)
print("🖼️  Opening Visualization 2: Accuracy Check...")
plt.show()

print_header("PROJECT COMPLETE")