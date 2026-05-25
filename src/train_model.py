import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# Load the processed training and testing data
train_data = pd.read_csv("dataset/train_processed.csv")
test_data = pd.read_csv("dataset/test_processed.csv")

print("Processed data loaded successfully.")
print("Training data shape:", train_data.shape)
print("Testing data shape:", test_data.shape)


# Separate input features and output target
# X means input data
# y means result/output
X_train = train_data.drop("target", axis=1)
y_train = train_data["target"]

X_test = test_data.drop("target", axis=1)
y_test = test_data["target"]


# Create Random Forest model
# Random Forest is a strong machine learning algorithm
# that uses many decision trees together.
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


print("Model training started...")


# Train the model
model.fit(X_train, y_train)


print("Model training completed.")


# Test the model
y_pred = model.predict(X_test)


# Check accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)


# Show detailed performance report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Show confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# Save the trained model
joblib.dump(model, "models/ids_model.pkl")


# Save the feature column names
joblib.dump(list(X_train.columns), "models/feature_names.pkl")


print("\nModel saved successfully inside the models folder.")