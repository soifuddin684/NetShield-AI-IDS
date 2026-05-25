# NetShield AI: Machine Learning Based Intrusion Detection System

NetShield AI is a final-year major capstone project that uses machine learning algorithms to detect malicious network traffic. The system analyzes network traffic features and classifies them as either normal traffic or malicious traffic.

## Project Overview

Intrusion Detection Systems are important cybersecurity tools used to monitor network activity and identify suspicious behavior. This project applies supervised machine learning techniques to detect possible intrusions using the NSL-KDD dataset.

The system provides a professional web-based dashboard where users can perform single traffic analysis, batch CSV traffic analysis, view model performance, and download detection reports.

## Features

- Network traffic classification
- Normal and malicious traffic detection
- Machine learning based prediction
- Multiple algorithm comparison
- Automatic best model selection
- Feature scaling using StandardScaler
- Single traffic record detection
- Batch CSV traffic detection
- Model evaluation dashboard
- Accuracy, precision, recall, and F1-score comparison
- Confusion matrix visualization
- Downloadable detection report
- Premium Streamlit dashboard interface

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Joblib
- NSL-KDD Dataset

## Machine Learning Algorithms Used

- Decision Tree
- Random Forest
- Logistic Regression
- K-Nearest Neighbors

## Dataset

The project uses the NSL-KDD dataset, which is a benchmark dataset for intrusion detection research. It contains network traffic records labeled as normal or attack traffic.

## Project Workflow

1. Load NSL-KDD dataset
2. Assign dataset column names
3. Convert attack labels into binary classes
4. Encode categorical features
5. Apply StandardScaler for feature scaling
6. Train multiple machine learning models
7. Evaluate models using performance metrics
8. Select the best performing model
9. Save trained model files
10. Build web-based IDS dashboard
11. Perform single and batch traffic detection

## Performance Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Project Structure

```text
IDS-ML-Project/
│
├── dataset/
│   ├── KDDTrain+.TXT
│   ├── KDDTest+.TXT
│   ├── train_processed.csv
│   ├── test_processed.csv
│   └── sample_traffic.csv
│
├── models/
│   ├── best_model.pkl
│   ├── best_model_name.pkl
│   ├── feature_names.pkl
│   ├── scaler.pkl
│   └── model_results.pkl
│
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│   ├── train_models.py
│   ├── predict.py
│   ├── create_sample_csv.py
│   └── app.py
│
├── assets/
│   └── screenshots/
│
├── report/
│
├── requirements.txt
└── README.md