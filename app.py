
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.metrics import (
    silhouette_score,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    make_scorer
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

            ax.hist(df["BMI"].dropna(), bins=20)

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

                    cluster_scaler = StandardScaler()

                    X_scaled = cluster_scaler.fit_transform(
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

                        labels = model.fit_predict(X_scaled)

                        if len(set(labels)) >= 2:

                            score = silhouette_score(
                                X_scaled,
                                labels
                            )

                            scores[k] = score

                    if scores:

                        best_k = max(scores, key=scores.get)

                        kmeans = KMeans(
                            n_clusters=best_k,
                            random_state=42,
                            n_init=10
                        )

                        clusters = kmeans.fit_predict(X_scaled)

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

                        result = df.loc[ml_data.index].copy()
                        result["Cluster"] = clusters

                        st.dataframe(
                            result,
                            use_container_width=True
                        )

                        # Cluster visualization

                        x_feature = (
                            "BMI" if "BMI" in features
                            else features[0]
                        )

                        y_feature = (
                            "Systolic_BP"
                            if "Systolic_BP" in features
                            else features[1]
                        )

                        fig, ax = plt.subplots(figsize=(8, 5))

                        scatter = ax.scatter(
                            ml_data[x_feature],
                            ml_data[y_feature],
                            c=clusters,
                            cmap="viridis"
                        )

                        ax.set_xlabel(x_feature)
                        ax.set_ylabel(y_feature)
                        ax.set_title("K-Means Health Data Clusters")

                        fig.colorbar(
                            scatter,
                            ax=ax,
                            label="Cluster"
                        )

                        st.pyplot(fig)
                        plt.close(fig)

                        # Cluster characteristics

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

            # Create target variable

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

            # Require sufficient records for 5-fold CV
            if (
                len(class_counts) == 2
                and class_counts.min() >= 7
                and len(ml_supervised) >= 30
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
                # DEFINE THREE MODELS
                # =====================================

                logistic_model = Pipeline([
                    ("scaler", StandardScaler()),
                    ("classifier", LogisticRegression(
                        random_state=42,
                        max_iter=1000
                    ))
                ])

                rf_model = RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    class_weight="balanced"
                )

                dummy_model = DummyClassifier(
                    strategy="most_frequent"
                )

                models = {
                    "Dummy Baseline": dummy_model,
                    "Logistic Regression": logistic_model,
                    "Random Forest": rf_model
                }

                # =====================================
                # TRAIN AND TEST MODELS
                # =====================================

                st.subheader("Model Performance")

                predictions = {}
                evaluation_results = []

                for name, model in models.items():

                    model.fit(X_train, y_train)

                    pred = model.predict(X_test)

                    predictions[name] = pred

                    acc = accuracy_score(y_test, pred)

                    balanced_acc = balanced_accuracy_score(
                        y_test,
                        pred
                    )

                    evaluation_results.append({
                        "Model": name,
                        "Accuracy (%)": round(acc * 100, 2),
                        "Balanced Accuracy (%)": round(
                            balanced_acc * 100, 2
                        )
                    })

                comparison = pd.DataFrame(
                    evaluation_results
                )

                st.dataframe(
                    comparison,
                    use_container_width=True
                )

                # =====================================
                # ACCURACY COMPARISON CHART
                # =====================================

                st.subheader("Model Accuracy Comparison")

                fig, ax = plt.subplots(figsize=(9, 4))

                ax.bar(
                    comparison["Model"],
                    comparison["Accuracy (%)"]
                )

                ax.set_ylabel("Accuracy (%)")
                ax.set_ylim(0, 100)
                ax.set_title("Test Accuracy Comparison")

                plt.xticks(rotation=15)

                st.pyplot(fig)
                plt.close(fig)

                # =====================================
                # CLASSIFICATION REPORTS
                # =====================================

                for name in [
                    "Logistic Regression",
                    "Random Forest"
                ]:

                    st.subheader(
                        f"{name} Classification Report"
                    )

                    report = classification_report(
                        y_test,
                        predictions[name],
                        target_names=[
                            "Low Activity",
                            "High Activity"
                        ],
                        output_dict=True,
                        zero_division=0
                    )

                    st.dataframe(
                        pd.DataFrame(report)
                        .transpose()
                        .round(3)
                    )

                # =====================================
                # CONFUSION MATRICES
                # =====================================

                for name in [
                    "Logistic Regression",
                    "Random Forest"
                ]:

                    st.subheader(
                        f"{name} Confusion Matrix"
                    )

                    cm = confusion_matrix(
                        y_test,
                        predictions[name],
                        labels=[0, 1]
                    )

                    fig, ax = plt.subplots(figsize=(6, 4))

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

                # =====================================
                # 5-FOLD CROSS-VALIDATION
                # =====================================

                st.header("Cross-Validation")

                st.write(
                    "Each model is evaluated across five "
                    "training-data folds."
                )

                cv_results = []

                scoring = {
                    "accuracy": "accuracy",
                    "balanced_accuracy": make_scorer(
                        balanced_accuracy_score
                    )
                }

                for name, model in models.items():

                    cv_scores = cross_validate(
                        model,
                        X_train,
                        y_train,
                        cv=5,
                        scoring=scoring,
                        return_train_score=False
                    )

                    acc_scores = (
                        cv_scores["test_accuracy"] * 100
                    )

                    balanced_scores = (
                        cv_scores["test_balanced_accuracy"] * 100
                    )

                    cv_results.append({
                        "Model": name,
                        "Mean Accuracy (%)": round(
                            acc_scores.mean(), 2
                        ),
                        "Accuracy Std (%)": round(
                            acc_scores.std(), 2
                        ),
                        "Mean Balanced Accuracy (%)": round(
                            balanced_scores.mean(), 2
                        )
                    })

                cv_table = pd.DataFrame(cv_results)

                st.dataframe(
                    cv_table,
                    use_container_width=True
                )

                st.caption(
                    "Cross-validation uses training data only. "
                    "The held-out test set is kept separate."
                )

                # =====================================
                # RANDOM FOREST FEATURE IMPORTANCE
                # =====================================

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

                fig, ax = plt.subplots(figsize=(8, 4))

                ax.barh(
                    importance["Feature"],
                    importance["Importance"]
                )

                ax.set_xlabel("Importance")
                ax.set_title("Random Forest Feature Importance")
                ax.invert_yaxis()

                st.pyplot(fig)
                plt.close(fig)

                st.caption(
                    "These models are educational demonstrations "
                    "using synthetic data. They are not validated "
                    "health or clinical prediction systems."
                )

            else:

                st.warning(
                    "The classification and 5-fold cross-validation "
                    "require at least 30 complete records and at "
                    "least 7 records in each activity category."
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
