Future Improvements

- [ ] Test the application with ethically sourced, real-world anonymized health datasets.
- [ ] Explore additional machine-learning algorithms.
- [ ] Improve model performance through feature engineering and hyperparameter tuning.
- [ ] Add interactive filters for exploring health indicators.
- [ ] Improve data quality checks and missing-value handling.
- [ ] Investigate explainable AI techniques to make model predictions easier to interpret.
- [ ] Explore responsible applications of AI in community health research.

Project Status

Current stage: Educational prototype.

This project is under active development as part of my journey into biomedical data science and artificial intelligence.
Community Health Insights AI 🏥

## 🚀 Live Demo

Try Community Health Insights AI here:

[Launch the Live Application](https://community-health-insights-ai.streamlit.app)
An educational machine-learning and community health data analytics dashboard built with Python and Streamlit.

1. Project Overview

Community Health Insights AI explores how data analytics and machine learning can be applied to community health datasets.

The application allows users to upload health-related CSV datasets, explore patterns, visualize relationships between variables, and experiment with machine-learning algorithms.

Important: This is an educational prototype using synthetic data. It is not designed or validated for medical diagnosis or clinical decision-making.

2. Project Objectives

- Explore community health datasets.
- Visualize distributions and relationships between variables.
- Apply unsupervised machine learning to identify data clusters.
- Demonstrate supervised machine-learning classification.
- Compare different classification algorithms.
- Evaluate model performance using appropriate metrics.

3. Technologies Used

- Python
- Streamlit
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

4. Dataset

The demonstration dataset contains 500 synthetically generated records with six variables:

Feature| Description
Age| Age in years
BMI| Body Mass Index
Systolic_BP| Systolic blood pressure
Glucose| Simulated glucose measurement
Activity_Days| Physical activity days per week
Sleep_Hours| Daily sleep duration

The dataset is simulated and does not contain real patient records.

5. Machine Learning Methods

Unsupervised Learning: K-Means

K-Means clustering groups records based on similarities across numerical features.

The application evaluates different cluster numbers using the Silhouette Score.

Observed demonstration score: 0.15.

This indicates weak separation between the resulting clusters.

Supervised Learning: Logistic Regression

A binary classification model predicts activity categories:

- 0: Low activity (0–3 days per week)
- 1: High activity (4–7 days per week)

The target is generated from Activity_Days. The model uses Age, BMI, Systolic_BP, Glucose and Sleep_Hours as input features.

Ensemble Learning: Random Forest

Random Forest is implemented as a second classification algorithm for comparison.

Baseline: Dummy Classifier

A Dummy Classifier provides a simple reference point against which the machine-learning models can be evaluated.

6. Model Evaluation

The models were evaluated using a held-out test dataset and five-fold cross-validation on the training data.

Test-set results

Model| Test Accuracy
Dummy Classifier| 50.0%
Logistic Regression| 62.0%
Random Forest| 51.0%

Five-fold cross-validation results

Model| Mean Accuracy| Balanced Accuracy
Dummy Classifier| 50.25%| 50.00%
Logistic Regression| 59.75%| 59.74%
Random Forest| 55.75%| 55.71%

Logistic Regression performed best among the three models in this experiment.

These results are preliminary and specific to the synthetic dataset and evaluation procedure. They do not establish real-world predictive performance.

7. Dashboard Features

- CSV dataset upload
- Dataset overview and summary statistics
- BMI distribution visualization
- Correlation heatmap
- K-Means clustering
- Cluster optimization and evaluation
- Logistic Regression classification
- Random Forest classification
- Dummy Classifier baseline
- Classification reports
- Confusion matrices
- Five-fold cross-validation
- Feature importance visualization
- Dataset download

8. Installation

Clone the repository:

git clone https://github.com/Geoffbit/community-health-insights-ai.git
cd community-health-insights-ai

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py

9. Limitations

- The dataset is synthetic, not collected from a real community.
- Simulated relationships do not establish biological or clinical relationships.
- The activity classification target is derived from Activity_Days.
- Model performance is modest and requires further investigation.
- The application is not clinically validated.

10. Future Improvements

- Evaluate the application using appropriately governed real-world community health datasets.
- Explore additional machine-learning algorithms.
- Improve model validation and generalization.
- Add more community health indicators.
- Develop responsible and interpretable AI approaches for public health research.

11. Author

Geoffrey Bitrus

Biochemistry graduate interested in applying artificial intelligence, machine learning and data science to biomedical research and community health challenges.

---

Project status: Educational prototype | Under development

Disclaimer: This application is for educational and research experimentation only. It must not be used for medical diagnosis, treatment decisions or clinical risk assessment.

Machine Learning Methodology

1. Dataset Preparation

The project uses a synthetic dataset of 500 records generated with Python and NumPy. It contains six variables:

- Age
- Body Mass Index (BMI)
- Systolic Blood Pressure
- Glucose
- Physical Activity Days per Week
- Sleep Hours

The dataset was created for educational experimentation and does not contain real patient records.

2. Data Exploration and Clustering

Exploratory data analysis was performed using Pandas, Matplotlib, and Seaborn.

K-Means clustering was applied to explore possible groupings within the dataset. Features were standardized using StandardScaler before clustering.

The observed silhouette score was 0.15, indicating weak separation between clusters.

3. Classification Models

Three classification approaches were compared:

- Dummy Classifier: Established a baseline using the most frequent class.
- Logistic Regression: Used as a supervised learning model.
- Random Forest: Used to compare performance with an ensemble-based model.

The target variable, "Activity_Level", was derived from "Activity_Days":

- 0 = Low activity (fewer than 4 days per week).
- 1 = High activity (4 or more days per week).

The input features were Age, BMI, Systolic_BP, Glucose, and Sleep_Hours.

4. Model Evaluation

The dataset was divided into training and testing sets using an 80:20 split. Model performance was assessed using accuracy, balanced accuracy, classification reports, confusion matrices, and five-fold cross-validation.

Logistic Regression achieved the strongest results among the tested models, with a test accuracy of 62% and mean cross-validation accuracy of 59.75%.

5. Interpretation and Limitations

The results demonstrate a practical machine-learning workflow, rather than a validated health prediction system.

Because the dataset is synthetic and the target is derived from physical activity data, the results cannot establish real-world clinical performance, medical risk, or causal relationships.

