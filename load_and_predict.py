
import joblib
import pandas as pd

# 1. Load the saved model and preprocessing pipeline
model = joblib.load("churn_model.pkl")

print("Trained model loaded successfully!")

# 2. Create sample customer data
customer = pd.DataFrame([{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.35,
    "TotalCharges": 844.2
}])

# 3. Make a prediction
prediction = model.predict(customer)

# 4. Get churn probability
probability = model.predict_proba(customer)

print("\nPrediction:", prediction[0])
print("Churn probability:", round(probability[0][1] * 100, 2), "%")
