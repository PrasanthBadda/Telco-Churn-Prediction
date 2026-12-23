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




# ============================================================
# 9. DECISION TREE CLASSIFIER
# ============================================================

from sklearn.tree import DecisionTreeClassifier


# ============================================================
# 10. CREATE DECISION TREE PIPELINE
# ============================================================

# Reuse the same preprocessing approach used for Logistic Regression.
# This ensures both models receive the same input features.

decision_tree_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            DecisionTreeClassifier(
                random_state=42
            )
        ),
    ]
)


# ============================================================
# 11. TRAIN DECISION TREE MODEL
# ============================================================

# Train using the original training data.
# The pipeline automatically applies preprocessing before training.

decision_tree_model.fit(X_train, y_train)

print("\nDecision Tree training completed!")


# ============================================================
# 12. MAKE PREDICTIONS
# ============================================================

decision_tree_predictions = decision_tree_model.predict(X_test)

print("\nFirst 10 Decision Tree predictions:")
print(decision_tree_predictions[:10])


# ============================================================
# 13. EVALUATE DECISION TREE MODEL
# ============================================================

decision_tree_accuracy = accuracy_score(
    y_test,
    decision_tree_predictions
)

print("\nDecision Tree Accuracy:", decision_tree_accuracy)

print("\nDecision Tree Classification Report:")
print(
    classification_report(
        y_test,
        decision_tree_predictions
    )
)

print("\nDecision Tree Confusion Matrix:")
print(
    confusion_matrix(
        y_test,
        decision_tree_predictions
    )
)


# ============================================================
# 14. SAVE DECISION TREE MODEL
# ============================================================

# Save the complete pipeline separately.
# This will NOT overwrite our Logistic Regression model.

DECISION_TREE_MODEL_PATH = PROJECT_DIR / "decision_tree_model.pkl"

joblib.dump(
    decision_tree_model,
    DECISION_TREE_MODEL_PATH
)

print("\nDecision Tree model and preprocessing pipeline saved successfully!")
print("Saved file:", DECISION_TREE_MODEL_PATH)




# ============================================================
# 15. DECISION TREE HYPERPARAMETER TUNING
# ============================================================

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import f1_score, make_scorer


# Define the hyperparameter combinations to experiment with.

param_grid = {
    "classifier__max_depth": [3, 5, 7, 10, None],
    "classifier__min_samples_split": [2, 10, 20],
    "classifier__min_samples_leaf": [1, 5, 10],
}


# Use F1-score for the churn class (Yes) to select the best model.

f1_scorer = make_scorer(
    f1_score,
    pos_label="Yes"
)


# Configure 5-fold stratified cross-validation.

cross_validation = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Create Grid Search.

grid_search = GridSearchCV(
    estimator=decision_tree_model,
    param_grid=param_grid,
    scoring=f1_scorer,
    cv=cross_validation,
    n_jobs=-1,
    verbose=1
)


# ============================================================
# 16. TRAIN AND FIND THE BEST HYPERPARAMETERS
# ============================================================

print("\nStarting Decision Tree hyperparameter tuning...")

grid_search.fit(X_train, y_train)

print("\nHyperparameter tuning completed!")

print("\nBest Hyperparameters:")
print(grid_search.best_params_)

print("\nBest Cross-Validation F1-Score:")
print(grid_search.best_score_)


# ============================================================
# 17. EVALUATE THE BEST TUNED MODEL
# ============================================================

best_decision_tree_model = grid_search.best_estimator_

tuned_predictions = best_decision_tree_model.predict(X_test)

tuned_accuracy = accuracy_score(
    y_test,
    tuned_predictions
)

tuned_f1 = f1_score(
    y_test,
    tuned_predictions,
    pos_label="Yes"
)

print("\nTuned Decision Tree Accuracy:", tuned_accuracy)

print("\nTuned Decision Tree F1-Score:", tuned_f1)

print("\nTuned Decision Tree Classification Report:")
print(
    classification_report(
        y_test,
        tuned_predictions
    )
)

print("\nTuned Decision Tree Confusion Matrix:")
print(
    confusion_matrix(
        y_test,
        tuned_predictions
    )
)


# ============================================================
# 18. SAVE THE TUNED DECISION TREE MODEL
# ============================================================

# Save separately so the baseline Decision Tree remains unchanged.

TUNED_MODEL_PATH = PROJECT_DIR / "decision_tree_tuned_model.pkl"

joblib.dump(
    best_decision_tree_model,
    TUNED_MODEL_PATH
)

print("\nTuned Decision Tree model saved successfully!")
print("Saved file:", TUNED_MODEL_PATH)







# ============================================================
# 19. DECISION TREE WITH BALANCED CLASS WEIGHTS
# ============================================================

balanced_decision_tree_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            DecisionTreeClassifier(
                max_depth=7,
                min_samples_split=2,
                min_samples_leaf=1,
                class_weight="balanced",
                random_state=42
            )
        ),
    ]
)


# ============================================================
# 20. TRAIN BALANCED DECISION TREE
# ============================================================

print("\nTraining balanced Decision Tree model...")

balanced_decision_tree_model.fit(X_train, y_train)

print("\nBalanced Decision Tree training completed!")


# ============================================================
# 21. MAKE PREDICTIONS
# ============================================================

balanced_predictions = balanced_decision_tree_model.predict(X_test)


# ============================================================
# 22. EVALUATE BALANCED DECISION TREE
# ============================================================

balanced_accuracy = accuracy_score(
    y_test,
    balanced_predictions
)

balanced_f1 = f1_score(
    y_test,
    balanced_predictions,
    pos_label="Yes"
)

print("\nBalanced Decision Tree Accuracy:", balanced_accuracy)

print("\nBalanced Decision Tree F1-Score:", balanced_f1)

print("\nBalanced Decision Tree Classification Report:")
print(
    classification_report(
        y_test,
        balanced_predictions
    )
)

print("\nBalanced Decision Tree Confusion Matrix:")
print(
    confusion_matrix(
        y_test,
        balanced_predictions
    )
)


# ============================================================
# 23. SAVE BALANCED DECISION TREE MODEL
# ============================================================

BALANCED_MODEL_PATH = PROJECT_DIR / "decision_tree_balanced_model.pkl"

joblib.dump(
    balanced_decision_tree_model,
    BALANCED_MODEL_PATH
)

print("\nBalanced Decision Tree model saved successfully!")
print("Saved file:", BALANCED_MODEL_PATH)
