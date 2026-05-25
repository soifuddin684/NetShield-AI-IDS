import pandas as pd


# These are the column names of the NSL-KDD dataset.
# The dataset does not already contain column names,
# so we have to add them manually.
columns = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "attack", "level"
]


# File locations
train_file = "dataset/KDDTrain+.TXT"
test_file = "dataset/KDDTest+.TXT"


# Load train and test data
train_data = pd.read_csv(train_file, names=columns)
test_data = pd.read_csv(test_file, names=columns)

print("Dataset loaded successfully.")
print("Training data shape:", train_data.shape)
print("Testing data shape:", test_data.shape)


# Convert attack names into simple binary output.
# normal traffic = 0
# attack traffic = 1
train_data["target"] = train_data["attack"].apply(lambda value: 0 if value == "normal" else 1)
test_data["target"] = test_data["attack"].apply(lambda value: 0 if value == "normal" else 1)


# Remove columns that are not needed for training.
# attack column is removed because we already created target.
# level column is also not needed for this project.
train_data = train_data.drop(["attack", "level"], axis=1)
test_data = test_data.drop(["attack", "level"], axis=1)


# Machine learning models need numeric values.
# So we convert text columns like protocol_type, service, and flag into numbers.
train_data = pd.get_dummies(train_data)
test_data = pd.get_dummies(test_data)


# Sometimes train and test data may have different columns
# after converting text values into numbers.
# This line makes both datasets have the same columns.
train_data, test_data = train_data.align(test_data, join="left", axis=1, fill_value=0)


# Save the processed files
train_data.to_csv("dataset/train_processed.csv", index=False)
test_data.to_csv("dataset/test_processed.csv", index=False)

print("Data preprocessing completed successfully.")
print("Processed files saved inside the dataset folder.")