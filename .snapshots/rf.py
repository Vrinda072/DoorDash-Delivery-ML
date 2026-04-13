import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn import tree 


df = pd.read_csv('historical_data 2.csv')
df['delivery_duration'] = (pd.to_datetime(df['actual_delivery_time']) - pd.to_datetime(df['created_at'])).dt.total_seconds()
df = df.dropna(subset=['delivery_duration', 'total_items', 'subtotal']).sample(500)


X = df[['total_items', 'subtotal']]
y = df['delivery_duration']


rf = RandomForestRegressor(n_estimators=10, max_depth=3, random_state=42)
rf.fit(X, y)


plt.figure(figsize=(15,8))
tree.plot_tree(rf.estimators_[0], feature_names=['Items', 'Subtotal'], filled=True, rounded=True)
plt.title("The Logic: One Decision Tree inside the Forest")
plt.show()