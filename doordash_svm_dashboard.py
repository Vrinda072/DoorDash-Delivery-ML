import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import seaborn as sns

print(" Initializing SVM Analysis Dashboard...")


df = pd.read_csv('historical_data 2.csv')
df['delivery_duration'] = (pd.to_datetime(df['actual_delivery_time']) - pd.to_datetime(df['created_at'])).dt.total_seconds()
df['is_late'] = (df['delivery_duration'] > df['delivery_duration'].median()).astype(int)


features = ['subtotal', 'estimated_store_to_consumer_driving_duration', 'total_items']
df_logic = df[features + ['is_late']].dropna().sample(1000, random_state=42) 

X = df_logic[features].values
y = df_logic['is_late'].values


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


model = SVC(kernel='linear', C=1.0)
model.fit(X_scaled, y)


plt.figure(figsize=(16, 8)) 

# -- PLOT 1
plt.subplot(1, 2, 1) 

ax = plt.gca()
xx, yy = np.meshgrid(np.linspace(-3, 3, 50), np.linspace(-3, 3, 50))

Z = model.decision_function(np.c_[xx.ravel(), yy.ravel(), np.zeros(xx.ravel().shape)])
Z = Z.reshape(xx.shape)

ax.contour(xx, yy, Z, colors='k', levels=[-1, 0, 1], alpha=0.5, linestyles=['--', '-', '--'])

scatter = ax.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, cmap='coolwarm', edgecolors='k', s=50, alpha=0.7)
plt.title("SVM Logic: Decision Boundary and Margins\n(Subtotal vs. Driving Duration)", fontsize=14)
plt.xlabel("Subtotal (Scaled)", fontsize=12)
plt.ylabel("Driving Duration (Scaled)", fontsize=12)

ax.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1], s=120,
           linewidth=1.5, facecolors='none', edgecolors='black', label='Support Vectors')

plt.legend(*scatter.legend_elements(), title="Status (0=OnTime, 1=Late)", fontsize=10, title_fontsize=11)


#  PLOT 2: 
plt.subplot(1, 2, 2) 


coefs = pd.Series(model.coef_[0], index=features)

coefs_abs = coefs.abs().sort_values(ascending=True)


coefs_abs.plot(kind='barh', color='#4CAF50', edgecolor='black')
plt.title("SVM Analysis: What Causes Delays?", fontsize=14)
plt.xlabel("Absolute Importance (SVM Weight)", fontsize=12)
plt.ylabel("Delivery Features", fontsize=12)
plt.grid(axis='x', linestyle='--', alpha=0.7)


plt.tight_layout(pad=4.0)
plt.suptitle("Support Vector Machine (SVM) Delivery Status Dashboard", fontsize=18, fontweight='bold', y=1.02)
plt.show()

print("\n Done! The SVM Analysis Dashboard should now be visible.")