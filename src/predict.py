import json

import joblib

from src.config import MODEL_FILE, SEGMENT_NAMES_FILE
from src.preprocessing import features_from_inputs
from src.segments import action_for

# Load the trained segmentation model and its segment names
model = joblib.load(MODEL_FILE)
with open(SEGMENT_NAMES_FILE) as file:
    segment_names = {int(k): v for k, v in json.load(file).items()}


def predict_segment(customer):
    """
    customer: dict with recency_days, frequency, monetary, tenure_days,
    return_rate. Returns the segment name and the recommended action.
    """
    features = features_from_inputs(customer)
    cluster = int(model.predict(features)[0])
    name = segment_names[cluster]
    return {"segment": name, "action": action_for(name)}


if __name__ == "__main__":

    examples = {
        "Frequent recent buyer": {
            "recency_days": 7, "frequency": 25, "monetary": 9000,
            "tenure_days": 650, "return_rate": 0.01,
        },
        "Joined last month": {
            "recency_days": 10, "frequency": 1, "monetary": 250,
            "tenure_days": 30, "return_rate": 0.0,
        },
        "Not seen for a year": {
            "recency_days": 380, "frequency": 2, "monetary": 300,
            "tenure_days": 600, "return_rate": 0.0,
        },
        "Returns a lot": {
            "recency_days": 200, "frequency": 4, "monetary": 900,
            "tenure_days": 500, "return_rate": 0.25,
        },
    }

    for label, customer in examples.items():
        result = predict_segment(customer)
        print(f"{label:<24} -> {result['segment']}")
        print(f"{'':<24}    {result['action']}")
