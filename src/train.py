import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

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