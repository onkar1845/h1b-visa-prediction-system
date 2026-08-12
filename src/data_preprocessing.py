import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE

import pickle
import json

#Load Dataset

df=pd.read_csv("../data/h1b.csv", nrows=500000)

print("\n First 5 rows")
print(df.head())

print("Missing Data")
print(df.info())

print("Dataset Information")
print(df.describe())

print(df.shape)

df= df[
    [
        'CASE_STATUS',  # target (Output)
        'JOB_TITLE',
        'EMPLOYER_STATE',
        'WORKSITE_STATE',
        'PREVAILING_WAGE',
        'FULL_TIME_POSITION'
    ]
]


print(df.shape)
print(df.head())

print(df.isnull().sum()) #missing value

df = df[df['CASE_STATUS'].isin(['Certified', 'Denied'])]

df['CASE_STATUS'] = df['CASE_STATUS'].map({
    'Certified': 1,
    'Denied': 0
})

print(df['CASE_STATUS'].unique())
print(df.shape)

# EDA

sns.countplot(x='CASE_STATUS', data=df)
plt.title("Visa Approval Distribution")
plt.savefig("plot.png")
plt.close()

# Salary vs Approval

sns.boxplot(x='CASE_STATUS', y='PREVAILING_WAGE',data= df ) 
plt.title("Salary vs Approval")
plt.savefig("plot.png")
plt.close()

#Job Title vs Approval

top_jobs = df['JOB_TITLE'].value_counts().head(10).index

sns.countplot(y='JOB_TITLE', hue='CASE_STATUS',
              data=df[df['JOB_TITLE'].isin(top_jobs)])
plt.title("Top Job Roles vs Visa Status")
plt.savefig("plot.png")
plt.close()

#Location vs Approval
top_states = df['WORKSITE_STATE'].value_counts().head(10).index
sns.countplot(x='WORKSITE_STATE', hue='CASE_STATUS', data=df[df['WORKSITE_STATE'].isin(top_states)])
plt.xticks(rotation=30)
plt.title("Location vs Visa Status")
plt.savefig("plot.png")
plt.close()

#Correlation

plt.figure(figsize=(8,5))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.savefig("plot.png")
plt.close()

# Handle missing values properly
df = df.dropna()

print("After cleaning:", df.shape)

print(df.isnull().sum())

# Feature Encoding and Model Building

# Convert Y/N to 1/0
df['FULL_TIME_POSITION'] = df['FULL_TIME_POSITION'].map({'Y': 1, 'N': 0})

# Top jobs
top_jobs = df['JOB_TITLE'].value_counts().head(10).index
df = df[df['JOB_TITLE'].isin(top_jobs)]

# Top worksite states
top_states = df['WORKSITE_STATE'].value_counts().head(10).index
df = df[df['WORKSITE_STATE'].isin(top_states)]

# Top employer states
top_emp_states = df['EMPLOYER_STATE'].value_counts().head(10).index
df = df[df['EMPLOYER_STATE'].isin(top_emp_states)]

print("After filtering:", df.shape)


#One-Hot Encoding
# Convert categorical columns to numeric
df = pd.get_dummies(df, columns=['JOB_TITLE', 'EMPLOYER_STATE', 'WORKSITE_STATE'], drop_first=True)

#Define X and y
# Features (input)
X = df.drop('CASE_STATUS', axis=1)

# Target (output)
y = df['CASE_STATUS']

print("X shape:", X.shape)
print("y shape:", y.shape)

#Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

smote = SMOTE(random_state=42)

X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("Before SMOTE:", y_train.value_counts())
print("After SMOTE:", y_train_res.value_counts())



#Scaling

scaler = StandardScaler()

X_train_res = scaler.fit_transform(X_train_res)
X_test = scaler.transform(X_test)

#Logistic Regression

model = LogisticRegression(class_weight='balanced', max_iter=1000, solver='lbfgs')

model.fit(X_train_res, y_train_res)

y_pred = model.predict(X_test)

print("Logistic Regression")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

rf_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)

rf_model.fit(X_train_res, y_train_res)

y_pred_rf = rf_model.predict(X_test)

print("Random Forest")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
print("\nClassification Report:\n", classification_report(y_test, y_pred_rf))

gb_model = GradientBoostingClassifier()

gb_model.fit(X_train_res, y_train_res)

y_pred_gb = gb_model.predict(X_test)

print("Gradient Boosting")
print("Accuracy:", accuracy_score(y_test, y_pred_gb))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_gb))
print("\nClassification Report:\n", classification_report(y_test, y_pred_gb))


#Step 6 Model Saving

import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

model_path = os.path.join(BASE_DIR, 'models', 'visa_model.pkl')
scaler_path = os.path.join(BASE_DIR, 'models', 'scaler.pkl')

# Create folder if not exists
os.makedirs(os.path.join(BASE_DIR, 'models'), exist_ok=True)

# Save model
with open(model_path, 'wb') as f:
    pickle.dump(model, f)

# Save scaler
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)

print("Model Saved Successfully")   

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

feature_path = os.path.join(BASE_DIR, 'models', 'features.json')

with open(feature_path, 'w') as f:
    json.dump(list(X.columns), f)

print("Feature names saved")

print("Reached saving section 🚀")