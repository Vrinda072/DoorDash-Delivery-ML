import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from matplotlib.colors import ListedColormap


df = pd.read_csv('historical_data 2.csv')
df['duration'] = (pd.to_datetime(df['actual_delivery_time']) - pd.to_datetime(df['created_at'])).dt.total_seconds()
df['is_late'] = (df['duration'] > 3000).astype(int)


features = ['subtotal', 'estimated_store_to_consumer_driving_duration']
df_clean = df[features + ['is_late']].dropna().sample(500, random_state=42)

X = df_clean[features].values
y = df_clean['is_late'].values


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


k = 5
clf = KNeighborsClassifier(n_neighbors=k)
clf.fit(X_scaled, y)


h = .02  
x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))


Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)


plt.figure(figsize=(10, 7))
cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA']) 
cmap_bold = ['#FF0000', '#00FF00'] 

plt.pcolormesh(xx, yy, Z, cmap=cmap_light)


sns.scatterplot(x=X_scaled[:, 0], y=X_scaled[:, 1], hue=df_clean['is_late'],
                palette=cmap_bold, edgecolor="black", alpha=0.8)

plt.title(f"KNN Decision Boundaries (k={k})")
plt.xlabel("Subtotal (Scaled)")
plt.ylabel("Driving Duration (Scaled)")
plt.legend(title="Is Late?", labels=["On-Time", "Late"])
plt.show()