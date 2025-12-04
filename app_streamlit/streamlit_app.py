import streamlit as st
import pandas as pd

st.title("Credit Card Fraud Detection — Setup Test")

st.write("If you can see this, your environment is correctly set up!")

uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)
    st.write("Preview of uploaded data:")
    st.dataframe(df)