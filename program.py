# ------- Imports --------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from keras.models import Sequential, load_model
from keras.layers import Dense
# ------- Load Data --------
plt.style.use('fivethirtyeight')
df = pd.read_csv("dataset/chronic_kidney_disease.csv")
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_').str.replace('(', '').str.replace(')', '')
# Initial checks
print("Shape:", df.shape)
print(df.info())
print("Missing values:\n", df.isnull().sum())
# Replace '?' with NaN (if any remain)
df.replace('?', np.nan, inplace=True)

# Convert numeric columns
df = df.apply(pd.to_numeric, errors='ignore')

# Fill missing values
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].median())

print("Missing values after cleaning:\n", df.isnull().sum())
# Categorical encoding
cat_cols = set(df.select_dtypes(include='object').columns)
cat_cols.discard('rc')
cat_cols.discard('wc')
cat_cols.discard('classification')  # don't encode target yet

le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

# Convert 'rc' and 'wc' to numeric
df['rc'] = pd.to_numeric(df['rc'], errors='coerce')
df['wc'] = pd.to_numeric(df['wc'], errors='coerce')
df.fillna({'rc': df['rc'].median(), 'wc': df['wc'].median()}, inplace=True)

# Encode the target column
# Clean and map classification column properly
df['classification'] = df['classification'].astype(str).str.strip().str.lower()
df['classification'] = df['classification'].map({'ckd': 1, 'notckd': 0})

# Drop rows where classification could not be mapped (NaNs remain)
df = df[df['classification'].notna()]

# ------- Descriptive Statistics --------
print("Descriptive statistics (numerical):\n", df.describe())
# Univariate
plt.figure(figsize=(8,5))
sns.histplot(df['age'], kde=True)
plt.title('Distribution of Age')
plt.show()
plt.figure(figsize=(6,4))
sns.countplot(x='classification', data=df)
plt.title('Target Class Count')
plt.show()
# Bivariate
plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x='age', y='bp')
plt.title('Age vs Blood Pressure')
plt.show()
# Multivariate
continuous_cols = ['bp', 'bgr', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc']
for col in continuous_cols:
    if col in df.columns:
        plt.figure(figsize=(8,5))
        sns.scatterplot(data=df, x='age', y=col)
        plt.title(f'Age vs {col}')
        plt.show()
from keras.layers import Input

# Define Features and Target
X = df.drop('classification', axis=1)
y = df['classification']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Scaling
sc = StandardScaler()
X_train_scaled = sc.fit_transform(X_train)
X_test_scaled = sc.transform(X_test)

ann = Sequential()
ann.add(Input(shape=(X_train.shape[1],)))
ann.add(Dense(units=16, activation='relu'))
ann.add(Dense(units=8, activation='relu'))
ann.add(Dense(units=1, activation='sigmoid'))


# Compile and train the model
ann.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
assert not np.isnan(X_train_scaled).any(), "NaNs in training input"
assert not np.isinf(X_train_scaled).any(), "Infs in training input"
from keras.callbacks import EarlyStopping

early_stop = EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)

ann.fit(X_train_scaled, y_train, epochs=100, batch_size=8, verbose=1, callbacks=[early_stop])

# Check for NaNs in weights
for i, layer in enumerate(ann.layers):
    weights = layer.get_weights()
    for j, w in enumerate(weights):
        if np.isnan(w).any():
            print(f"NaNs found in layer {i} weight {j}")



ann.save('ann_mmodel.keras', save_format='keras')




from keras.models import load_model
ann = load_model('ann_mmodel.keras')

def predict_exit(sample_value):
    # sample_value is a 1D array-like input (not Series)
    sample_df = pd.DataFrame([sample_value], columns=X_train.columns)
    sample_scaled = sc.transform(sample_df)
    prediction = ann.predict(sample_scaled, verbose=0)[0][0]
    return prediction


sample_input = X_test.iloc[[0]]  # DataFrame format
sample_scaled = sc.transform(sample_input)
pred = ann.predict(sample_scaled, verbose=0)[0][0]
print("Predicted probability:", pred)
print("Predicted class:", int(pred > 0.5))



# ------- Decision Tree --------
from sklearn.tree import DecisionTreeClassifier

def decisionTree(X_train, X_test, y_train, y_test):
    dt = DecisionTreeClassifier()
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)
    
    print("\nDecision Tree Results:")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

decisionTree(X_train, X_test, y_train, y_test)

from sklearn.linear_model import LogisticRegression

def logisticRegression(X_train, X_test, y_train, y_test):
    lr = LogisticRegression(max_iter=200)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    
    print("\nLogistic Regression Results:")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

logisticRegression(X_train_scaled, X_test_scaled, y_train, y_test)

from sklearn.ensemble import RandomForestClassifier

def randomForest(X_train, X_test, y_train, y_test):
    rf = RandomForestClassifier()
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    
    print("\nRandom Forest Results:")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

randomForest(X_train_scaled, X_test_scaled, y_train, y_test)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"\n{name} Results:")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    return {
        'Model': name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1 Score': f1
    }

results = []

# Logistic Regression (on unscaled)
results.append(evaluate_model("Logistic Regression", LogisticRegression(max_iter=200), X_train, X_test, y_train, y_test))

# Random Forest (on unscaled)
results.append(evaluate_model("Random Forest", RandomForestClassifier(), X_train, X_test, y_train, y_test))

# Decision Tree (on unscaled)
results.append(evaluate_model("Decision Tree", DecisionTreeClassifier(), X_train, X_test, y_train, y_test))

# ANN (on scaled)
y_pred_ann = (ann.predict(X_test_scaled) > 0.5).astype("int32")
results.append({
    'Model': 'ANN',
    'Accuracy': accuracy_score(y_test, y_pred_ann),
    'Precision': precision_score(y_test, y_pred_ann, average='weighted'),
    'Recall': recall_score(y_test, y_pred_ann, average='weighted'),
    'F1 Score': f1_score(y_test, y_pred_ann, average='weighted')
})

results_df = pd.DataFrame(results)

# Display table
print(results_df)

# Bar plot
results_df.set_index('Model').plot(kind='bar', figsize=(10,6))
plt.title("Model Comparison")
plt.ylabel("Score")
plt.ylim(0.8, 1.05)
plt.grid(axis='y')
plt.xticks(rotation=45)
plt.show()