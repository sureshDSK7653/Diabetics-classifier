import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import recall_score
from sklearn.metrics import precision_score
from sklearn.metrics import f1_score
import joblib





diabetes_data = pd.read_csv('data/diabetes.csv')

print(diabetes_data.head())
print(diabetes_data.shape)
print(diabetes_data.describe())
print(diabetes_data.info())

diabetes_data['Outcome'].hist()

print(diabetes_data["Outcome"].value_counts())

print(diabetes_data.corr(numeric_only=True)["Outcome"])

diabetes_data['Glucose'] = diabetes_data['Glucose'].replace(0, np.nan)
diabetes_data['Glucose'] = diabetes_data['Glucose'].fillna(diabetes_data['Glucose'].median())

diabetes_data['BloodPressure'] = diabetes_data['BloodPressure'].replace(0, np.nan)
diabetes_data['BloodPressure'] = diabetes_data['BloodPressure'].fillna(diabetes_data['BloodPressure'].median())

diabetes_data['SkinThickness'] = diabetes_data['SkinThickness'].replace(0, np.nan)
diabetes_data['SkinThickness'] = diabetes_data['SkinThickness'].fillna(diabetes_data['SkinThickness'].median())

diabetes_data['Insulin'] = diabetes_data['Insulin'].replace(0, np.nan)
diabetes_data['Insulin'] = diabetes_data['Insulin'].fillna(diabetes_data['Insulin'].median())

diabetes_data['BMI'] = diabetes_data['BMI'].replace(0, np.nan)
diabetes_data['BMI'] = diabetes_data['BMI'].fillna(diabetes_data['BMI'].median())


diabetes_data.isnull().sum()

X = diabetes_data[["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age"]]
y = diabetes_data["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(predictions[:10])

accuracy = accuracy_score(y_test, predictions)
print(accuracy)

cm = confusion_matrix(y_test, predictions)
print(cm)

recall = recall_score(y_test, predictions)
print(recall)

precision = precision_score(y_test, predictions)
print(precision)

f1 = f1_score(y_test, predictions)
print(f1)

joblib.dump(model, "models/student_model.pkl")

loaded_model = joblib.load("models/student_model.pkl")