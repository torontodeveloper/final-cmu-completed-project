from sklearn.model_selection import train_test_split
import json

with open("labeled_jobs.json", "r") as file:
    json_data = json.load(file)
    labels = [job["label"] for job in json_data]
    train_data, holdout_data = train_test_split(
        json_data, test_size=0.3, random_state=42, stratify=labels
    )
    labels = [job["label"] for job in holdout_data]

    validation_data, test_data = train_test_split(
        holdout_data, test_size=0.5, random_state=42, stratify=labels
    )

with open("train_data.json", "w") as file:
    json.dump(train_data, file)
with open("validation_data.json", "w") as file:
    json.dump(validation_data, file)
with open("test_data.json", "w") as file:
    json.dump(test_data, file)
