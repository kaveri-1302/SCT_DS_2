# ==========================================
# TITANIC DATASET - EXPLORATORY DATA ANALYSIS
# ==========================================

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Optional: for better-looking plots
sns.set(style="whitegrid")

# ===============================
# 1. Load the Datasets
# ===============================
gender_df = pd.read_csv(r"c:\Users\Vamshi\Desktop\projectsin\task02\gender_submission.csv")
train_df = pd.read_csv(r"C:\Users\Vamshi\Desktop\projectsin\task02\train.csv")
test_df  = pd.read_csv(r"c:\Users\Vamshi\Desktop\projectsin\task02\test.csv")

# Use the training dataset for EDA (contains the 'Survived' column)
df = train_df.copy()

# ===============================
# 2. Basic Information
# ===============================
print("🔹 First 5 Rows of the Dataset:")
print(df.head())

print("\n🔹 Dataset Info:")
print(df.info())

print("\n🔹 Summary Statistics:")
print(df.describe())

print("\n🔹 Missing Values Before Cleaning:")
print(df.isnull().sum())

# ===============================
# 3. Data Cleaning
# ===============================
# Fill missing Age with mean
df['Age'] = df['Age'].fillna(df['Age'].mean())

# Fill missing Embarked with mode
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Fill missing Fare (if any)
df['Fare'] = df['Fare'].fillna(df['Fare'].mean())

# Drop Cabin (too many missing values)
if 'Cabin' in df.columns:
    df.drop('Cabin', axis=1, inplace=True)

print("\n✅ Missing values handled successfully!")
print(df.isnull().sum())

# ===============================
# 4. Univariate Analysis
# ===============================

plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df, palette='Set2')
plt.title('Survival Count')
plt.show()

plt.figure(figsize=(6,4))
sns.histplot(df['Age'], bins=20, kde=True, color='skyblue')
plt.title('Age Distribution')
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', data=df, palette='viridis')
plt.title('Passenger Class Distribution')
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x='Sex', data=df, palette='pastel')
plt.title('Gender Distribution')
plt.show()

# ===============================
# 5. Bivariate Analysis
# ===============================
plt.figure(figsize=(6,4))
sns.barplot(x='Sex', y='Survived', data=df, palette='coolwarm')
plt.title('Survival Rate by Gender')
plt.show()

plt.figure(figsize=(6,4))
sns.barplot(x='Pclass', y='Survived', data=df, palette='muted')
plt.title('Survival Rate by Passenger Class')
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x='Survived', y='Age', data=df, palette='Set3')
plt.title('Age vs Survival')
plt.show()

plt.figure(figsize=(6,4))
sns.barplot(x='Embarked', y='Survived', data=df, palette='flare')
plt.title('Survival Rate by Port of Embarkation')
plt.show()

# ===============================
# 6. Correlation Analysis
# ===============================
plt.figure(figsize=(8,6))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap='coolwarm', linewidths=0.5, fmt=".2f")
plt.title('Correlation Heatmap')
plt.show()

# ===============================
# 7. Insights / Observations
# ===============================
print("\n📊 Key Insights:")
print("- Females had a significantly higher survival rate than males.")
print("- Passengers in 1st class had better chances of survival.")
print("- Younger passengers tended to survive more often.")
print("- Passengers embarked from 'C' had slightly higher survival rates.")

print("\n✅ EDA Completed Successfully!")
