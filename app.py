
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Community Health Insights AI",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Community Health Insights AI")
st.write("An educational community health data analytics dashboard.")

# Upload dataset
uploaded_file = st.file_uploader(
    "Upload your community health CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Records", len(df))

    with col2:
        st.metric("Average Age", round(df["Age"].mean(), 1))

    with col3:
        st.metric("Average BMI", round(df["BMI"].mean(), 1))

    st.subheader("Health Data")

    st.dataframe(df, use_container_width=True)

    st.subheader("BMI Distribution")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["BMI"], bins=20)
    ax.set_xlabel("BMI")
    ax.set_ylabel("Number of Records")
    ax.set_title("BMI Distribution")

    st.pyplot(fig)

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)

    st.download_button(
        "Download Dataset",
        df.to_csv(index=False),
        "community_health_report.csv",
        "text/csv"
    )

else:
    st.info("Please upload your community_health_data.csv file.")

st.caption("Educational prototype using synthetic data. Not for medical diagnosis.")
