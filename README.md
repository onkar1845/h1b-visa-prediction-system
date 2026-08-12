                                   H1B Visa Approval Prediction System

1. Overview
This project predicts H1B visa approval outcomes using Machine Learning techniques and provides predictions through a Streamlit web application.

2. Features
- Data Cleaning & Preprocessing
- Exploratory Data Analysis (EDA)
- Handling Class Imbalance using SMOTE
- Logistic Regression
- Random Forest
- Gradient Boosting
- Streamlit Deployment

3. Technologies Used
- Python
- Pandas
- NumPy
- Scikit-Learn
- Imbalanced-Learn
- Streamlit
- Matplotlib
- Seaborn

4. Dataset
H1B LCA Disclosure Data (2020–2024)

5. Project Structure

visa_prediction_project/
├── app/
│ └── app.py
├── data/
│ └── h1b.csv
├── models/
│ ├── visa_model.pkl
│ ├── scaler.pkl
│ └── features.json
├── src/
│ └── data_preprocessing.py
├── requirements.txt
└── README.md

6. Run Application

bash
streamlit run app/app.py