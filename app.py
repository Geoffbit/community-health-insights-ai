
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


# PAGE CONFIGURATION
st.set_page_config(
    page_title="Community Health Insights AI",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Community Health Insights AI")
st.write(
    "An educational community health data analytics dashboard."
)


# UPLOAD DATASET
uploaded_file = st.file_uploader(
    "Upload your community health CSV file",
    type=["csv"]
)


if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    required_columns = [
        "Age",
        "BMI",
        "Systolic_BP",
        "Glucose",
        "Activity_Days",
        "Sleep_Hours"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:

        st.error(
            f"Your dataset is missing these columns: {missing_columns}"
        )

    else:

        st.success("Dataset uploaded successfully!")

        # DATASET OVERVIEW
        st.subheader("Dataset Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Records", len(df))

        with col2:
            st.metric(
                "Average Age",
                round(df["Age"].mean(), 1)
            )

        with col3:
            st.metric(
                "Average BMI",
                round(df["BMI"].mean(), 1)
            )

        # DISPLAY DATA
        st.subheader("Health Data")

        st.dataframe(
            df,
            use_container_width=True
        )

        # BMI DISTRIBUTION
        st.subheader("BMI Distribution")

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.hist(df["BMI"].dropna(), bins=20)

        ax.set_xlabel("BMI")
        ax.set_ylabel("Number of Records")
        ax.set_title("BMI Distribution")

        st.pyplot(fig)
        plt.close(fig)

        # CORRELATION HEATMAP
        st.subheader("Correlation Heatmap")

        fig, ax = plt.subplots(figsize=(9, 6))

        sns.heatmap(
            df.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm",
            ax=ax
        )

        st.pyplot(fig)
        plt.close(fig)

        # =================================
        # UNSUPERVISED MACHINE LEARNING
        # K-MEANS CLUSTERING
        # =================================

        st.subheader(
            "Machine Learning: Health Data Clustering"
        )

        features = df.select_dtypes(
            include="number"
        ).columns.tolist()

        features = [
            col for col in features if col != "Cluster"
        ]

        if len(features) >= 2 and len(df) >= 3:

            ml_data = df[features].dropna()

            if len(ml_data) >= 3:

                scaler = StandardScaler()

                X_scaled = scaler.fit_transform(ml_data)

                scores = {}

                # TEST DIFFERENT CLUSTER NUMBERS
                for k in range(
                    2,
                    min(7, len(X_scaled))
                ):

                    test_model = KMeans(
                        n_clusters=k,
                        random_state=42,
                        n_init=10
                    )

                    test_labels = test_model.fit_predict(
                        X_scaled
                    )

                    # Calculate score only when
                    # at least two clusters are produced
                    if len(set(test_labels)) >= 2:

                        score = silhouette_score(
                            X_scaled,
                            test_labels
                        )

                        scores[k] = score

                if scores:

                    # SELECT BEST CLUSTER NUMBER
                    best_k = max(
                        scores,
                        key=scores.get
                    )

                    # TRAIN FINAL K-MEANS MODEL
                    kmeans = KMeans(
                        n_clusters=best_k,
                        random_state=42,
                        n_init=10
                    )

                    clusters = kmeans.fit_predict(
                        X_scaled
                    )

                    # CLUSTER OPTIMIZATION
                    st.subheader("Cluster Optimization")

                    score_table = pd.DataFrame(
                        list(scores.items()),
                        columns=[
                            "Number of Clusters",
                            "Silhouette Score"
                        ]
                    )

                    st.dataframe(
                        score_table,
                        use_container_width=True
                    )

                    st.success(
                        f"Best number of clusters: {best_k}"
                    )

                    # DISPLAY RESULTS
                    result = df.loc[
                        ml_data.index
                    ].copy()

                    result["Cluster"] = clusters

                    st.success(
                        "Machine learning clustering completed!"
                    )

                    st.write(
                        f"Records grouped into {best_k} clusters."
                    )

                    st.dataframe(
                        result,
                        use_container_width=True
                    )

                    # VISUALIZE CLUSTERS
                    x_feature = (
                        "BMI" if "BMI" in features
                        else features[0]
                    )

                    y_feature = (
                        "Systolic_BP"
                        if "Systolic_BP" in features
                        else features[1]
                    )

                    fig, ax = plt.subplots(
                        figsize=(8, 5)
                    )

                    scatter = ax.scatter(
                        ml_data[x_feature],
                        ml_data[y_feature],
                        c=clusters,
                        cmap="viridis"
                    )

                    ax.set_xlabel(x_feature)
                    ax.set_ylabel(y_feature)

                    ax.set_title(
                        "K-Means Health Data Clusters"
                    )

                    fig.colorbar(
                        scatter,
                        ax=ax,
                        label="Cluster"
                    )

                    st.pyplot(fig)
                    plt.close(fig)

                    # CLUSTER CHARACTERISTICS
                    st.subheader(
                        "Cluster Characteristics"
                    )

                    summary = (
                        result.groupby("Cluster")[features]
                        .mean()
                        .round(2)
                    )

                    st.dataframe(
                        summary,
                        use_container_width=True
                    )

                    # MODEL EVALUATION
                    final_score = silhouette_score(
                        X_scaled,
                        clusters
                    )

                    st.metric(
                        "Silhouette Score",
                        round(final_score, 3)
                    )

                    st.caption(
                        "Clustering identifies similarities in "
                        "synthetic data. It does not diagnose "
                        "disease or establish medical risk."
                    )

                else:

                    st.warning(
                        "The clustering algorithm could not "
                        "identify suitable groups in this dataset."
                    )

            else:

                st.warning(
                    "Not enough complete records for clustering."
                )

        else:

            st.warning(
                "At least two numerical columns and "
                "three records are required."
            )

        # =================================
        # SUPERVISED MACHINE LEARNING
        # LOGISTIC REGRESSION
        # =================================

        st.subheader("Activity Classification Model")

        ml_supervised = df.dropna(
            subset=[
                "Age",
                "BMI",
                "Systolic_BP",
                "Glucose",
                "Sleep_Hours",
                "Activity_Days"
            ]
        ).copy()

        # CREATE ACTIVITY TARGET
        ml_supervised["Activity_Level"] = (
            ml_supervised["Activity_Days"] >= 4
        ).astype(int)

        # SELECT INPUT FEATURES
        X = ml_supervised[
            [
                "Age",
                "BMI",
                "Systolic_BP",
                "Glucose",
                "Sleep_Hours"
            ]
        ]

        y = ml_supervised["Activity_Level"]

        st.write(
            "Target: 0 = Low activity (0–3 days/week), "
            "1 = High activity (4–7 days/week)."
        )

        # CHECK THAT BOTH CLASSES EXIST
        class_counts = y.value_counts()

        if (
            len(class_counts) == 2
            and class_counts.min() >= 2
            and len(ml_supervised) >= 10
        ):

            # SPLIT DATA INTO TRAINING AND TESTING SETS
            X_train, X_test, y_train, y_test = (
                train_test_split(
                    X,
                    y,
                    test_size=0.2,
                    random_state=42,
                    stratify=y
                )
            )

            # STANDARDIZE INPUT FEATURES
            scaler = StandardScaler()

            X_train_scaled = scaler.fit_transform(
                X_train
            )

            X_test_scaled = scaler.transform(
                X_test
            )

            # TRAIN LOGISTIC REGRESSION MODEL
            classifier = LogisticRegression(
                random_state=42,
                max_iter=1000
            )

            classifier.fit(
                X_train_scaled,
                y_train
            )

            # GENERATE PREDICTIONS
            predictions = classifier.predict(
                X_test_scaled
            )

            # EVALUATE MODEL
            accuracy = accuracy_score(
                y_test,
                predictions
            )

            st.subheader("Model Performance")

            st.metric(
                "Test Accuracy",
                f"{accuracy * 100:.1f}%"
            )

            # CLASSIFICATION REPORT
            st.write("Classification Report")

            report = classification_report(
                y_test,
                predictions,
                target_names=[
                    "Low Activity",
                    "High Activity"
                ],
                output_dict=True,
                zero_division=0
            )

            st.dataframe(
                pd.DataFrame(report).transpose().round(3)
            )

            # CONFUSION MATRIX
            st.subheader("Confusion Matrix")

            cm = confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1]
            )

            fig, ax = plt.subplots(
                figsize=(6, 4)
            )

            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["Low", "High"],
                yticklabels=["Low", "High"],
                ax=ax
            )

            ax.set_xlabel("Predicted Activity")
            ax.set_ylabel("Actual Activity")

            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                "Educational classification using synthetic data. "
                "Not a validated health or clinical prediction model."
            )

        else:

            st.warning(
                "The classification model needs at least 10 "
                "complete records and at least two records "
                "in each activity category."
            )

        # DOWNLOAD DATASET
        st.download_button(
            "Download Dataset",
            df.to_csv(index=False),
            "community_health_report.csv",
            "text/csv"
        )

else:

    st.info(
        "Please upload your community_health_data.csv file."
    )


# FINAL DISCLAIMER
st.caption(
    "Educational prototype using synthetic data. "
    "Not for medical diagnosis."
)
