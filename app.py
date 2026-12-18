
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    silhouette_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Community Health Insights AI",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Community Health Insights AI")

st.write(
    "An educational community health data analytics dashboard."
)


# =====================================
# DATASET UPLOAD
# =====================================

uploaded_file = st.file_uploader(
    "Upload your community health CSV file",
    type=["csv"]
)


if uploaded_file is not None:

    try:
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
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:

            st.error(
                f"Missing required columns: {missing_columns}"
            )

        elif df.empty:

            st.error("The uploaded dataset is empty.")

        else:

            # =====================================
            # DATASET OVERVIEW
            # =====================================

            st.success("Dataset uploaded successfully!")

            st.subheader("Dataset Overview")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Total Records",
                    len(df)
                )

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

            # =====================================
            # DISPLAY DATA
            # =====================================

            st.subheader("Health Data")

            st.dataframe(
                df,
                use_container_width=True
            )

            # =====================================
            # BMI DISTRIBUTION
            # =====================================

            st.subheader("BMI Distribution")

            fig, ax = plt.subplots(figsize=(8, 4))

            ax.hist(
                df["BMI"].dropna(),
                bins=20
            )

            ax.set_xlabel("BMI")
            ax.set_ylabel("Number of Records")
            ax.set_title("BMI Distribution")

            st.pyplot(fig)
            plt.close(fig)

            # =====================================
            # CORRELATION HEATMAP
            # =====================================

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

            # =====================================
            # UNSUPERVISED MACHINE LEARNING
            # K-MEANS CLUSTERING
            # =====================================

            st.header("Machine Learning: Clustering")

            st.subheader("K-Means Health Data Clustering")

            features = df.select_dtypes(
                include="number"
            ).columns.tolist()

            features = [
                col for col in features
                if col not in ["Cluster", "Activity_Level"]
            ]

            if len(features) >= 2:

                ml_data = df[features].dropna()

                if len(ml_data) >= 3:

                    scaler = StandardScaler()

                    X_scaled = scaler.fit_transform(
                        ml_data
                    )

                    scores = {}

                    for k in range(
                        2,
                        min(7, len(X_scaled))
                    ):

                        model = KMeans(
                            n_clusters=k,
                            random_state=42,
                            n_init=10
                        )

                        labels = model.fit_predict(
                            X_scaled
                        )

                        if len(set(labels)) >= 2:

                            score = silhouette_score(
                                X_scaled,
                                labels
                            )

                            scores[k] = score

                    if scores:

                        best_k = max(
                            scores,
                            key=scores.get
                        )

                        kmeans = KMeans(
                            n_clusters=best_k,
                            random_state=42,
                            n_init=10
                        )

                        clusters = kmeans.fit_predict(
                            X_scaled
                        )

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

                        result = df.loc[
                            ml_data.index
                        ].copy()

                        result["Cluster"] = clusters

                        st.write(
                            f"Records grouped into {best_k} clusters."
                        )

                        st.dataframe(
                            result,
                            use_container_width=True
                        )

                        # CLUSTER VISUALIZATION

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

                        st.subheader("Cluster Characteristics")

                        summary = (
                            result.groupby("Cluster")[features]
                            .mean()
                            .round(2)
                        )

                        st.dataframe(
                            summary,
                            use_container_width=True
                        )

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
                            "Unable to identify suitable clusters."
                        )

                else:

                    st.warning(
                        "Not enough complete records for clustering."
                    )

            else:

                st.warning(
                    "At least two numerical features are required."
                )

            # =====================================
            # SUPERVISED MACHINE LEARNING
            # ACTIVITY CLASSIFICATION
            # =====================================

            st.header("Machine Learning: Activity Classification")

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

            ml_supervised["Activity_Level"] = (
                ml_supervised["Activity_Days"] >= 4
            ).astype(int)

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

            class_counts = y.value_counts()

            if (
                len(class_counts) == 2
                and class_counts.min() >= 2
                and len(ml_supervised) >= 10
            ):

                # =====================================
                # TRAIN AND TEST SPLIT
                # =====================================

                X_train, X_test, y_train, y_test = (
                    train_test_split(
                        X,
                        y,
                        test_size=0.2,
                        random_state=42,
                        stratify=y
                    )
                )

                # =====================================
                # LOGISTIC REGRESSION
                # =====================================

                st.subheader("Logistic Regression")

                scaler = StandardScaler()

                X_train_scaled = scaler.fit_transform(
                    X_train
                )

                X_test_scaled = scaler.transform(
                    X_test
                )

                logistic_model = LogisticRegression(
                    random_state=42,
                    max_iter=1000
                )

                logistic_model.fit(
                    X_train_scaled,
                    y_train
                )

                logistic_predictions = (
                    logistic_model.predict(X_test_scaled)
                )

                logistic_accuracy = accuracy_score(
                    y_test,
                    logistic_predictions
                )

                st.metric(
                    "Logistic Regression Test Accuracy",
                    f"{logistic_accuracy * 100:.1f}%"
                )

                # LOGISTIC REGRESSION REPORT

                st.write(
                    "Logistic Regression Classification Report"
                )

                logistic_report = classification_report(
                    y_test,
                    logistic_predictions,
                    target_names=[
                        "Low Activity",
                        "High Activity"
                    ],
                    output_dict=True,
                    zero_division=0
                )

                st.dataframe(
                    pd.DataFrame(
                        logistic_report
                    ).transpose().round(3)
                )

                # LOGISTIC REGRESSION CONFUSION MATRIX

                st.subheader(
                    "Logistic Regression Confusion Matrix"
                )

                logistic_cm = confusion_matrix(
                    y_test,
                    logistic_predictions,
                    labels=[0, 1]
                )

                fig, ax = plt.subplots(
                    figsize=(6, 4)
                )

                sns.heatmap(
                    logistic_cm,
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

                # =====================================
                # RANDOM FOREST CLASSIFIER
                # =====================================

                st.subheader("Random Forest Classifier")

                rf_model = RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    class_weight="balanced"
                )

                rf_model.fit(
                    X_train,
                    y_train
                )

                rf_predictions = rf_model.predict(
                    X_test
                )

                rf_accuracy = accuracy_score(
                    y_test,
                    rf_predictions
                )

                st.metric(
                    "Random Forest Test Accuracy",
                    f"{rf_accuracy * 100:.1f}%"
                )

                # RANDOM FOREST REPORT

                st.write(
                    "Random Forest Classification Report"
                )

                rf_report = classification_report(
                    y_test,
                    rf_predictions,
                    target_names=[
                        "Low Activity",
                        "High Activity"
                    ],
                    output_dict=True,
                    zero_division=0
                )

                st.dataframe(
                    pd.DataFrame(
                        rf_report
                    ).transpose().round(3)
                )

                # RANDOM FOREST CONFUSION MATRIX

                st.subheader(
                    "Random Forest Confusion Matrix"
                )

                rf_cm = confusion_matrix(
                    y_test,
                    rf_predictions,
                    labels=[0, 1]
                )

                fig, ax = plt.subplots(
                    figsize=(6, 4)
                )

                sns.heatmap(
                    rf_cm,
                    annot=True,
                    fmt="d",
                    cmap="Greens",
                    xticklabels=["Low", "High"],
                    yticklabels=["Low", "High"],
                    ax=ax
                )

                ax.set_xlabel("Predicted Activity")
                ax.set_ylabel("Actual Activity")

                st.pyplot(fig)
                plt.close(fig)

                # =====================================
                # MODEL COMPARISON
                # =====================================

                st.subheader("Model Performance Comparison")

                comparison = pd.DataFrame({
                    "Model": [
                        "Logistic Regression",
                        "Random Forest"
                    ],
                    "Accuracy (%)": [
                        logistic_accuracy * 100,
                        rf_accuracy * 100
                    ]
                })

                st.dataframe(
                    comparison.round(2),
                    use_container_width=True
                )

                fig, ax = plt.subplots(
                    figsize=(8, 4)
                )

                ax.bar(
                    comparison["Model"],
                    comparison["Accuracy (%)"]
                )

                ax.set_ylabel("Accuracy (%)")
                ax.set_title("Model Accuracy Comparison")
                ax.set_ylim(0, 100)

                st.pyplot(fig)
                plt.close(fig)

                # FEATURE IMPORTANCE

                st.subheader("Random Forest Feature Importance")

                importance = pd.DataFrame({
                    "Feature": X.columns,
                    "Importance": rf_model.feature_importances_
                }).sort_values(
                    by="Importance",
                    ascending=False
                )

                st.dataframe(
                    importance.round(3),
                    use_container_width=True
                )

                fig, ax = plt.subplots(
                    figsize=(8, 4)
                )

                ax.barh(
                    importance["Feature"],
                    importance["Importance"]
                )

                ax.set_xlabel("Importance")
                ax.set_title("Feature Importance")

                ax.invert_yaxis()

                st.pyplot(fig)
                plt.close(fig)

                st.caption(
                    "Both classifiers are educational demonstrations "
                    "using synthetic data. Their results are not "
                    "validated health predictions."
                )

            else:

                st.warning(
                    "The classification model needs at least 10 "
                    "complete records and at least two records "
                    "in each activity category."
                )

            # =====================================
            # DOWNLOAD DATASET
            # =====================================

            st.download_button(
                "Download Dataset",
                df.to_csv(index=False),
                "community_health_report.csv",
                "text/csv"
            )

    except Exception as e:

        st.error(
            f"An error occurred while processing the dataset: {e}"
        )

else:

    st.info(
        "Please upload your community_health_data_updated.csv file."
    )


# =====================================
# FINAL DISCLAIMER
# =====================================

st.caption(
    "Educational prototype using synthetic data. "
    "Not for medical diagnosis."
)
