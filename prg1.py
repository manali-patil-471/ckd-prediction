import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Set the plot style (optional)
plt.style.use('fivethirtyeight')
# Read the CSV file
df = pd.read_csv("dataset/chronic_kidney_disease.csv")

# Display first 5 rows
print(df.head())
# Rename columns by removing spaces and replacing special characters
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_').str.replace('(', '').str.replace(')', '')
print(df.columns)
# Shape of dataset
print("Shape:", df.shape)

# Info about data types and nulls
print(df.info())

# Count total missing values per column
print("Missing Values:\n", df.isnull().sum())
# Replace '?' with NaN
df.replace('?', np.nan, inplace=True)

# Convert all columns to numeric where possible
df = df.apply(pd.to_numeric, errors='ignore')

# Fill missing values
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])  # Fill with most frequent value
    else:
        df[col] = df[col].fillna(df[col].median())  # Fill with median

# Verify
print("Missing values after cleaning:\n", df.isnull().sum())
# Get all categorical columns
cat_cols = set(df.select_dtypes(include='object').columns)
print("Categorical columns:\n", cat_cols)

# Count unique values in each categorical column
for col in cat_cols:
    print(f"{col}: {Counter(df[col])}")
# Example: if 'rc' or 'wc' have too many values, remove them
cat_cols.remove('rc')
cat_cols.remove('wc')
# Apply Label Encoding
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

# Confirm change
print(df.head())
# Get numerical columns
num_cols = df.select_dtypes(include=['float64', 'int64']).columns
print("Numerical columns:\n", num_cols)
# Add them back to numerical if needed
df['rc'] = pd.to_numeric(df['rc'], errors='coerce')
df['wc'] = pd.to_numeric(df['wc'], errors='coerce')

# Fill missing values in them too
df.fillna({'rc': df['rc'].median(), 'wc': df['wc'].median()}, inplace=True)

# -------- Activity 1: Descriptive Statistical Analysis --------
print("Descriptive statistics for numerical columns:")
print(df.describe())

print("\nDescriptive statistics for categorical columns:")
print(df.describe(include=['object']))

# -------- Activity 2: Visual Analysis --------

# 2.1 Univariate Analysis
# Distribution plot for 'age'
plt.figure(figsize=(8,5))
sns.histplot(df['age'], kde=True)
plt.title('Distribution of Age')
plt.show()

# Count plot for the target variable (replace 'class' with actual target column name)
plt.figure(figsize=(6,4))
sns.countplot(x='class', data=df)
plt.title('Target Class Count')
plt.show()

# 2.2 Bivariate Analysis
# Example: Age vs Blood Pressure
plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x='age', y='bp')  # Replace 'bp' with actual column if different
plt.title('Age vs Blood Pressure')
plt.show()

# 2.3 Multivariate Analysis: Age vs all continuous columns
continuous_cols = ['bp', 'bgr', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc']
for col in continuous_cols:
    if col in df.columns:
        plt.figure(figsize=(8,5))
        sns.scatterplot(data=df, x='age', y=col)
        plt.title(f'Age vs {col}')
        plt.show()

# Correlation Heatmap
plt.figure(figsize=(12,10))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# Count of target classes again
sns.countplot(x='class', data=df)
plt.title('Target Class Distribution')
plt.show()

# -------- Scaling the Data --------
# Drop rows with missing values (you can also impute them)
df_clean = df.dropna()

# Separate features and target
X = df_clean.drop('class', axis=1)  # Replace 'class' with your actual target column
y = df_clean['class']

# Only keep numeric columns for scaling
X_numeric = X.select_dtypes(include=['int64', 'float64'])

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_numeric)

# Convert back to DataFrame
X_scaled_df = pd.DataFrame(X_scaled, columns=X_numeric.columns)

# -------- Train-Test Split --------
X_train, X_test, y_train, y_test = train_test_split(X_scaled_df, y, test_size=0.2, random_state=42)

print("\nTrain and Test data shapes:")
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"y_train: {y_train.shape}, y_test: {y_test.shape}")
