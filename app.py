
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
import os

file_path = "synthetic_ilkal_dataset.csv"

if not os.path.exists(file_path):
    st.error("Dataset not found.")
    st.stop()

df = pd.read_csv(file_path)
model = joblib.load("model.pkl")
reg = joblib.load("regression.pkl")

st.set_page_config(layout="wide")

st.sidebar.title("Navigate")
page = st.sidebar.radio("Go to", [
    "Overview","Descriptive Analysis","Diagnostic Analysis",
    "Customer Clustering","Classification","Association Rules",
    "Spend Regression","Predict New Customers"
])

if page=="Overview":
    st.title("Overview")
    st.metric("Customers", len(df))
    st.metric("Avg Spend", int(df["Spend"].mean()))
    st.metric("Conversion Rate", round(df["Purchase"].mean()*100,2))
    st.plotly_chart(px.pie(df, names="Product"))

elif page=="Descriptive Analysis":
    st.plotly_chart(px.histogram(df, x="Age"))
    st.plotly_chart(px.box(df, x="Income", y="Spend"))

elif page=="Diagnostic Analysis":
    st.plotly_chart(px.imshow(df.corr(numeric_only=True), text_auto=True))

elif page=="Classification":
    X = pd.get_dummies(df.drop("Purchase", axis=1))
    y = df["Purchase"]
    preds = model.predict(X)
    probs = model.predict_proba(X)[:,1]

    st.write("Accuracy:", accuracy_score(y,preds))
    st.write("Precision:", precision_score(y,preds))
    st.write("Recall:", recall_score(y,preds))
    st.write("F1:", f1_score(y,preds))

    fpr,tpr,_ = roc_curve(y,probs)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr,y=tpr))
    st.plotly_chart(fig)

elif page=="Association Rules":
    st.dataframe(pd.read_csv("association_rules.csv"))

elif page=="Spend Regression":
    X = pd.get_dummies(df.drop("Spend", axis=1))
    preds = reg.predict(X)
    st.plotly_chart(px.scatter(x=preds,y=df["Spend"]))

elif page=="Predict New Customers":
    file = st.file_uploader("Upload CSV")
    if file:
        new = pd.read_csv(file)
        new_enc = pd.get_dummies(new)
        preds = model.predict(new_enc)
        probs = model.predict_proba(new_enc)[:,1]
        new["Purchase_Prob"] = probs
        st.dataframe(new)
