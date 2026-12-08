from pathlib import Path

import joblib
import pandas as pd
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "artifacts" / "titanic_nn.pt"
PREP_PATH = BASE_DIR / "artifacts" / "prep.joblib"

NUM_COLS = ["age", "sibsp", "parch", "fare", "pclass"]
CAT_COLS = ["sex", "embarked"]


def build_model():
    return nn.Sequential(
        nn.Linear(10, 16),
        nn.ReLU(),
        nn.Dropout(0.0),
        nn.Linear(16, 1),
    )


class Predictor:
    def __init__(self, model_path, prep_path):
        self.prep = joblib.load(prep_path)
        self.model = build_model()
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    def predict_proba(self, rows):
        df = pd.DataFrame(rows)
        df[NUM_COLS] = df[NUM_COLS].astype(float)
        df[CAT_COLS] = df[CAT_COLS].astype(object)
        x = self.prep.transform(df)
        x_t = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            probs = torch.sigmoid(self.model(x_t))
        return probs.squeeze(1).tolist()
