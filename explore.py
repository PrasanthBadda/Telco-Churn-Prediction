from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. LOAD AND CLEAN DATASET
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "dataset" / "data.csv"
MODEL_PATH = PROJECT_DIR / "churn_model.pkl"

# Load the dataset
df = pd.read_csv(DATA_PATH)

# Convert TotalCharges to numeric.
# Blank values become NaN, then are replaced with 0 as in our earlier cleaning.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)


# ============================================================
# 2. SEPARATE FEATURES AND TARGET
# ============================================================

# customerID is an identifier, not a useful predictive feature.
# TenureGroup was created during EDA and was not included in our earlier model.
X = df.drop(columns=["Churn", "customerID", "TenureGroup"], errors="ignore")
y = df["Churn"]


# ============================================================
# 3. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("\nTraining target:", y_train.shape)
print("Testing target:", y_test.shape)

print("\nTraining churn distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting churn distribution:")
print(y_test.value_counts(normalize=True) * 100)


# ============================================================
# 4. DEFINE PREPROCESSING
# ============================================================

# Scale continuous numerical columns.
scaled_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

# Keep this existing binary feature as 0/1.
binary_cols = ["SeniorCitizen"]

# Automatically identify the remaining text/categorical columns.
categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("scaled", StandardScaler(), scaled_cols),
        ("binary", "passthrough", binary_cols),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_cols,
        ),
    ]
)

print("\nScaled columns:", scaled_cols)
print("Binary columns:", binary_cols)
print("Categorical columns:", categorical_cols)


# ============================================================
# 5. CREATE COMPLETE PIPELINE AND TRAIN MODEL
# ============================================================

# The pipeline keeps preprocessing and Logistic Regression together.
# Calling fit() learns preprocessing values and trains the classifier.
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000)),
    ]
)

# Fit using the ORIGINAL training data. The pipeline preprocesses it internally.
model.fit(X_train, y_train)

print("\nModel training completed!")


# ============================================================
# 6. MAKE PREDICTIONS
# ============================================================

y_pred = model.predict(X_test)

print("\nFirst 10 predictions:")
print(y_pred[:10])


# ============================================================
# 7. EVALUATE MODEL
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ============================================================
# 8. SAVE COMPLETE PIPELINE
# ============================================================

# Save BOTH the fitted preprocessing steps and the trained model.
joblib.dump(model, MODEL_PATH)

print("\nTrained model and preprocessing pipeline saved successfully!")
print("Saved file:", MODEL_PATH)
