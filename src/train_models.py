import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


# Load processed dataset
train_data = pd.read_csv("dataset/train_processed.csv")
test_data = pd.read_csv("dataset/test_processed.csv")

print("Processed dataset loaded successfully.")
print("Training data shape:", train_data.shape)
print("Testing data shape:", test_data.shape)


# Separate input features and target output
X_train = train_data.drop("target", axis=1)
y_train = train_data["target"]

X_test = test_data.drop("target", axis=1)
y_test = test_data["target"]


# Save feature names for future prediction
feature_names = list(X_train.columns)
joblib.dump(feature_names, "models/feature_names.pkl")


# Scale the input features
# StandardScaler helps algorithms like Logistic Regression and KNN
# because it brings all feature values into a similar range.
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, "models/scaler.pkl")

print("\nFeature scaling completed successfully.")


# Create machine learning models
models = {
    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=3000,
        random_state=42
    ),

    "K-Nearest Neighbors": KNeighborsClassifier(
        n_neighbors=5
    )
}


# Store all model results
model_results = {}

best_model_name = ""
best_model = None
best_accuracy = 0


print("\nModel training started...\n")


# Train and test each model
for model_name, model in models.items():

    print("Training:", model_name)

    # Train model using scaled training data
    model.fit(X_train_scaled, y_train)

    # Predict using scaled testing data
    y_pred = model.predict(X_test_scaled)

    # Calculate performance values
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)

    # Save results
    model_results[model_name] = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": matrix
    }

    # Save each trained model separately
    file_name = model_name.lower().replace(" ", "_").replace("-", "") + "_model.pkl"
    joblib.dump(model, "models/" + file_name)

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")
    print("Confusion Matrix:")
    print(matrix)
    print("-" * 50)

    # Select best model based on accuracy
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model_name = model_name
        best_model = model


# Save best model and final results
joblib.dump(best_model, "models/best_model.pkl")
joblib.dump(best_model_name, "models/best_model_name.pkl")
joblib.dump(model_results, "models/model_results.pkl")


print("\nAll models trained successfully.")
print("Best Model:", best_model_name)
print("Best Accuracy:", round(best_accuracy * 100, 2), "%")

print("\nFiles saved inside models folder:")
print("- best_model.pkl")
print("- best_model_name.pkl")
print("- model_results.pkl")
print("- feature_names.pkl")
print("- scaler.pkl")