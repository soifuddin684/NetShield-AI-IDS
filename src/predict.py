import pandas as pd
import joblib


# Load saved model, feature names, and scaler
model = joblib.load("models/best_model.pkl")
feature_names = joblib.load("models/feature_names.pkl")
scaler = joblib.load("models/scaler.pkl")
best_model_name = joblib.load("models/best_model_name.pkl")


def predict_traffic(input_data):
    """
    This function takes one network traffic record,
    prepares it like training data, scales it,
    and predicts whether it is normal or attack traffic.
    """

    data = pd.DataFrame([input_data])

    # Convert text values into numeric columns
    data = pd.get_dummies(data)

    # Add missing columns
    for column in feature_names:
        if column not in data.columns:
            data[column] = 0

    # Keep columns in the same order as training data
    data = data[feature_names]

    # Apply the same scaling used during training
    data_scaled = scaler.transform(data)

    # Make prediction
    prediction = model.predict(data_scaled)

    if prediction[0] == 0:
        return "Normal Traffic"
    else:
        return "Attack Traffic"


if __name__ == "__main__":

    sample_data = {
        "duration": 0,
        "protocol_type": "tcp",
        "service": "http",
        "flag": "SF",
        "src_bytes": 181,
        "dst_bytes": 5450,
        "land": 0,
        "wrong_fragment": 0,
        "urgent": 0,
        "hot": 0,
        "num_failed_logins": 0,
        "logged_in": 1,
        "num_compromised": 0,
        "root_shell": 0,
        "su_attempted": 0,
        "num_root": 0,
        "num_file_creations": 0,
        "num_shells": 0,
        "num_access_files": 0,
        "num_outbound_cmds": 0,
        "is_host_login": 0,
        "is_guest_login": 0,
        "count": 8,
        "srv_count": 8,
        "serror_rate": 0.0,
        "srv_serror_rate": 0.0,
        "rerror_rate": 0.0,
        "srv_rerror_rate": 0.0,
        "same_srv_rate": 1.0,
        "diff_srv_rate": 0.0,
        "srv_diff_host_rate": 0.0,
        "dst_host_count": 9,
        "dst_host_srv_count": 9,
        "dst_host_same_srv_rate": 1.0,
        "dst_host_diff_srv_rate": 0.0,
        "dst_host_same_src_port_rate": 0.11,
        "dst_host_srv_diff_host_rate": 0.0,
        "dst_host_serror_rate": 0.0,
        "dst_host_srv_serror_rate": 0.0,
        "dst_host_rerror_rate": 0.0,
        "dst_host_srv_rerror_rate": 0.0
    }

    result = predict_traffic(sample_data)

    print("Best Model Used:", best_model_name)
    print("Prediction Result:", result)