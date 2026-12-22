
# ============================================
# CodeAlpha Data Science Internship
# Task 1: Iris Flower Classification
# ============================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------
# 1. Load Dataset
# --------------------------------------------

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target
df["species_name"] = df["species"].map(
    dict(enumerate(iris.target_names))
)

print("First 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# --------------------------------------------
# 2. Exploratory Data Analysis
# --------------------------------------------

# Species Distribution
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="species_name"
)

plt.title("Distribution of Iris Species")
plt.xlabel("Species")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("species_distribution.png")
plt.show()

# Pairplot
sns.pairplot(
    df,
    hue="species_name",
    vars=iris.feature_names
)

plt.savefig("pairplot.png")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10, 6))

sns.heatmap(
    df[iris.feature_names].corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

# --------------------------------------------
# 3. Data Preprocessing
# --------------------------------------------

X = df[iris.feature_names]
y = df["species"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --------------------------------------------
# 4. Train Machine Learning Model
# --------------------------------------------

model = LogisticRegression(
    max_iter=200
)

model.fit(X_train_scaled, y_train)

print("\nModel Training Completed!")

# --------------------------------------------
# 5. Model Prediction
# --------------------------------------------

y_pred = model.predict(X_test_scaled)

# --------------------------------------------
# 6. Model Evaluation
# --------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(f"{accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )
)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# --------------------------------------------
# 7. Predict New Flower
# --------------------------------------------

sample = np.array([[5.1, 3.5, 1.4, 0.2]])

sample_scaled = scaler.transform(sample)

prediction = model.predict(sample_scaled)

predicted_species = iris.target_names[prediction[0]]

print("\nNew Flower Prediction:")
print(f"Predicted Species: {predicted_species}")

print("\nProject Completed Successfully!")
