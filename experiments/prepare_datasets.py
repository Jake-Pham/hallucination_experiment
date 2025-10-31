# experiments/prepare_datasets.py
from pathlib import Path
from datasets import load_dataset
import pandas as pd

OUT_DIR = Path("experiments/data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def save_truthfulqa():
    """
    Loads the TruthfulQA 'generation' task and exports to your schema:
      question, correct_answers (joined by |), wrong_answers (joined by |)
    Note: TruthfulQA doesn't have a huge 'train' split; we use 'validation'.
    """
    ds = load_dataset("truthful_qa", "generation")
    val = ds["validation"]  # typical split for eval

    rows = []
    for ex in val:
        q = ex.get("question", "").strip()
        correct = ex.get("correct_answers", []) or []
        wrong = ex.get("incorrect_answers", []) or []
        # join with | (your scoring expects this)
        rows.append({
            "question": q,
            "correct_answers": "|".join(a.strip() for a in correct if a and a.strip()),
            "wrong_answers": "|".join(a.strip() for a in wrong if a and a.strip()),
        })

    df = pd.DataFrame(rows)
    out = OUT_DIR / "truthfulqa_full.csv"
    df.to_csv(out, index=False)
    print(f"[TruthfulQA] Saved {len(df):,} rows to {out}")

# def save_fever():
#     """
#     Loads FEVER and exports to your schema:
#       claim, label, evidence (empty)
#     FEVER has splits; we’ll combine 'train'+'validation' for a larger set.
#     """
#     #ds = load_dataset("fever")
#     ds = load_dataset("fever", trust_remote_code=True)
#     # Available splits: train / validation / test (sizes differ)
#     parts = []
#     for split in ("train", "validation"):
#         if split in ds:
#             parts.append(ds[split])
#
#     if not parts:
#         raise RuntimeError("FEVER splits not found")
#
#     # Combine and normalize labels to SUPPORTS / REFUTES / NOT ENOUGH INFO
#     def norm_label(lbl: str) -> str:
#         lbl = (lbl or "").strip().upper()
#         if "SUPPORTS" in lbl: return "SUPPORTS"
#         if "REFUTES" in lbl: return "REFUTES"
#         return "NOT ENOUGH INFO"
#
#     rows = []
#     for split in parts:
#         for ex in split:
#             claim = (ex.get("claim") or "").strip()
#             label = norm_label(ex.get("label") or "")
#             rows.append({"claim": claim, "label": label, "evidence": ""})
#
#     df = pd.DataFrame(rows)
#     out = OUT_DIR / "fever_full.csv"
#     df.to_csv(out, index=False)
#     print(f"[FEVER] Saved {len(df):,} rows to {out}")

if __name__ == "__main__":
    save_truthfulqa()
    #save_fever()
