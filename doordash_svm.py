import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC 
from sklearn.model_selection import train_test_split

print(" Building Logic-Focused SVM...")


df = pd.read_csv('historical_data 2.csv')
df['delivery_duration'] = (pd.to_datetime(df['actual_delivery_time']) - pd.to_datetime(df['created_at'])).dt.total_seconds()
df['is_late'] = (df['delivery_duration'] > df['delivery_duration'].median()).astype(int)


features = ['subtotal', 'estimated_store_to_consumer_driving_duration']
df_logic = df[features + ['is_late']].dropna().sample(500, random_state=42) 
X = df_logic[features].values
y = df_logic['is_late'].values


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


model = SVC(kernel='linear', C=1.0)
model.fit(X_scaled, y)

plt.figure(figsize=(10, 7))


ax = plt.gca()
xlim = ax.get_xlim()
ylim = ax.get_ylim()
xx, yy = np.meshgrid(np.linspace(-3, 3, 50), np.linspace(-3, 3, 50))
Z = model.decision_function(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)


ax.contour(xx, yy, Z, colors='k', levels=[-1, 0, 1], alpha=0.5, linestyles=['--', '-', '--'])


scatter = ax.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, cmap='coolwarm', edgecolors='k', s=40)
plt.title("SVM Logic: Finding the Decision Boundary\n(Solid line = Boundary | Dashed = Margins)")
plt.xlabel("Subtotal (Scaled)")
plt.ylabel("Driving Duration (Scaled)")


ax.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1], s=100,
           linewidth=1, facecolors='none', edgecolors='black', label='Support Vectors')

plt.legend(*scatter.legend_elements(), title="Status (0=OnTime, 1=Late)")
plt.show()

print(" Look at the graph. The points inside the circles are your Support Vectors.")