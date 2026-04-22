import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


st.set_page_config(page_title="DoorDash Analytics", layout="wide")


st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    </style>
    """, unsafe_allow_html=True)

st.title("DoorDash Delivery Intelligence")
st.markdown("---")


@st.cache_data
def load_data():
    df = pd.read_csv('historical_data 2.csv')
    df['duration'] = (pd.to_datetime(df['actual_delivery_time']) - pd.to_datetime(df['created_at'])).dt.total_seconds()
    df['is_late'] = (df['duration'] > 3000).astype(int)
    features = ['total_items', 'subtotal', 'estimated_store_to_consumer_driving_duration']
    return df[features + ['is_late']].dropna().sample(2000), features

df, features = load_data()


st.sidebar.title("Configuration")
st.sidebar.markdown("Adjust model parameters below.")
model_type = st.sidebar.selectbox("Predictive Algorithm", ["Logistic Regression", "KNN", "Random Forest", "SVM"])
test_size = st.sidebar.slider("Validation Split", 0.1, 0.5, 0.2)


X = df[features]
y = df['is_late']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

if model_type == "Logistic Regression":
    model = LogisticRegression()
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
elif model_type == "KNN":
    k = st.sidebar.slider("Neighbors (K)", 1, 15, 5)
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
elif model_type == "Random Forest":
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
elif model_type == "SVM":
    model = SVC(probability=True)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)


st.subheader("Statistical Performance")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy Score", f"{accuracy_score(y_test, y_pred):.2%}")
m2.metric("Precision Score", f"{precision_score(y_test, y_pred, zero_division=0):.2%}")
m3.metric("Recall Score", f"{recall_score(y_test, y_pred, zero_division=0):.2%}")
m4.metric("F1 Metric", f"{f1_score(y_test, y_pred, zero_division=0):.2%}")

st.markdown("---")


col_left, col_right = st.columns([1, 1])

with col_left:
    st.markdown("### Classification Accuracy")
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Greys', cbar=False)
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    st.pyplot(fig)

with col_right:
    st.markdown("### Simulation Tool")
    st.info("Input hypothetical order parameters to test the model.")
    val_items = st.number_input("Items Count", value=2)
    val_sub = st.number_input("Order Subtotal", value=25.0)
    val_drive = st.number_input("Driving Seconds", value=1200)
    
    input_vals = np.array([[val_items, val_sub, val_drive]])
    if model_type != "Random Forest":
        input_vals = scaler.transform(input_vals)
    
    pred = model.predict(input_vals)
    if pred[0] == 1:
        st.warning("Prediction: Projected Delivery Latency")
    else:
        st.success("Prediction: Projected On-Time Delivery")