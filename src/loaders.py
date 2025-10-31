# src/loaders.py
import pandas as pd
from pathlib import Path

def load_truthfulqa_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = ["question", "correct_answers"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"TruthfulQA CSV must contain '{c}'")
    return df

def load_fever_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in ["claim", "label"]:
        if c not in df.columns:
            raise ValueError("FEVER CSV must contain 'claim' and 'label'")
    return df
