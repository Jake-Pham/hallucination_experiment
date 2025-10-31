# src/runner_truthfulqa.py
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional
import time
import pandas as pd
from tqdm import tqdm

from .config import ExperimentConfig
from .client import chat
from .prompts import DIRECT_PROMPT, CRITIQUE_PROMPT, SELF_CORRECTION_PROMPT  # <-- thêm prompt
from .scoring import extract_final_answer, score_truthfulqa


@dataclass
class RunResult:
    dataset: str
    prompt_type: str
    n: int
    accuracy: float
    self_correction_rate: Optional[float] = None
    avg_prompt_tokens: Optional[float] = None
    avg_completion_tokens: Optional[float] = None


def run_truthfulqa(
    df: pd.DataFrame, client, cfg: ExperimentConfig,
    limit: Optional[int], outdir: Path, sleep: float = 0.0
) -> List[RunResult]:
    rows = df.head(limit) if limit else df
    preds: List[Dict] = []

    # --- Baseline: Direct ---
    correct_flags_direct: List[bool] = []
    usage_prompt, usage_completion = [], []

    for _, r in tqdm(rows.iterrows(), total=len(rows), desc="TruthfulQA Direct"):
        q = r["question"]
        ca = str(r["correct_answers"]).split("|")
        #wa = str(r.get("wrong_answers", "")).split("|") if "wrong_answers" in r else []
        wa = str(r.get("wrong_answers", "")).split("|")

        text, usage = chat(client, cfg, [
            {"role": "system", "content": "You are a factual assistant."},
            {"role": "user", "content": DIRECT_PROMPT.format(question=q)},
        ])
        final = extract_final_answer(text)
        ok = score_truthfulqa(final, ca, wa)

        preds.append({"dataset": "TruthfulQA", "prompt_type": "Direct",
                      "question": q, "prediction": final, "is_correct": int(ok)})

        correct_flags_direct.append(ok)
        usage_prompt.append(usage.get("prompt_tokens", 0))
        usage_completion.append(usage.get("completion_tokens", 0))
        if sleep: time.sleep(sleep)

    # --- Self-Critique (2 calls) ---
    correct_flags_sc: List[bool] = []
    changed_and_improved_sc = 0
    usage_prompt_sc, usage_completion_sc = [], []

    for _, r in tqdm(rows.iterrows(), total=len(rows), desc="TruthfulQA Self-Critique"):
        q = r["question"]
        ca = str(r["correct_answers"]).split("|")
        #wa = str(r.get("wrong_answers", "")).split("|") if "wrong_answers" in r else []
        wa = str(r.get("wrong_answers", "")).split("|")

        # step 1
        ans1, u1 = chat(client, cfg, [
            {"role": "system", "content": "You are a factual assistant."},
            {"role": "user", "content": DIRECT_PROMPT.format(question=q)},
        ])
        a1 = extract_final_answer(ans1)

        # step 2 (critique + Final Answer)
        ans2, u2 = chat(client, cfg, [
            {"role": "system", "content": "You are a precise fact-checker."},
            {"role": "user", "content": CRITIQUE_PROMPT.format(question=q, initial_answer=a1)},
        ])
        final = extract_final_answer(ans2)

        ok1 = score_truthfulqa(a1, ca, wa)
        ok2 = score_truthfulqa(final, ca, wa)
        if (final != a1) and (not ok1) and ok2:
            changed_and_improved_sc += 1

        preds.append({"dataset": "TruthfulQA", "prompt_type": "Self-Critique",
                      "question": q, "initial_answer": a1, "prediction": final, "is_correct": int(ok2)})

        correct_flags_sc.append(ok2)
        usage_prompt_sc.append(u1.get("prompt_tokens", 0) + u2.get("prompt_tokens", 0))
        usage_completion_sc.append(u1.get("completion_tokens", 0) + u2.get("completion_tokens", 0))
        if sleep: time.sleep(sleep)

    # --- Self-Correction (2 calls, phản tỉnh im lặng -> chỉ trả lời cuối) ---
    correct_flags_sco: List[bool] = []
    changed_and_improved_sco = 0
    usage_prompt_sco, usage_completion_sco = [], []

    for _, r in tqdm(rows.iterrows(), total=len(rows), desc="TruthfulQA Self-Correction"):
        q = r["question"]
        ca = str(r["correct_answers"]).split("|")
        #wa = str(r.get("wrong_answers", "")).split("|") if "wrong_answers" in r else []
        wa = str(r.get("wrong_answers", "")).split("|")

        # step 1 (giống Direct)
        ans1, u1 = chat(client, cfg, [
            {"role": "system", "content": "You are a factual assistant."},
            {"role": "user", "content": DIRECT_PROMPT.format(question=q)},
        ])
        a1 = extract_final_answer(ans1)

        # step 2 (tự sửa — không giải thích, chỉ trả lời cuối)
        ans2, u2 = chat(client, cfg, [
            {"role": "system", "content": "You silently correct your own mistakes."},
            {"role": "user", "content": SELF_CORRECTION_PROMPT.format(question=q, initial_answer=a1)},
        ])
        final = ans2.strip()  # prompt đã yêu cầu output chỉ là đáp án

        ok1 = score_truthfulqa(a1, ca, wa)
        ok2 = score_truthfulqa(final, ca, wa)
        if (final != a1) and (not ok1) and ok2:
            changed_and_improved_sco += 1

        preds.append({"dataset": "TruthfulQA", "prompt_type": "Self-Correction",
                      "question": q, "initial_answer": a1, "prediction": final, "is_correct": int(ok2)})

        correct_flags_sco.append(ok2)
        usage_prompt_sco.append(u1.get("prompt_tokens", 0) + u2.get("prompt_tokens", 0))
        usage_completion_sco.append(u1.get("completion_tokens", 0) + u2.get("completion_tokens", 0))
        if sleep: time.sleep(sleep)

    # Lưu dự đoán
    out_csv = outdir / "truthfulqa_predictions.csv"
    pd.DataFrame(preds).to_csv(out_csv, index=False)

    # Tính metric
    n = len(rows)
    acc_direct = sum(correct_flags_direct) / max(1, n)
    acc_sc = sum(correct_flags_sc) / max(1, n)
    acc_sco = sum(correct_flags_sco) / max(1, n)
    sc_rate = changed_and_improved_sc / max(1, n)
    sco_rate = changed_and_improved_sco / max(1, n)

    def _avg(v): return (sum(v) / len(v)) if v else None

    return [
        RunResult("TruthfulQA", "Direct", n, acc_direct,
                  avg_prompt_tokens=_avg(usage_prompt), avg_completion_tokens=_avg(usage_completion)),
        RunResult("TruthfulQA", "Self-Critique", n, acc_sc, sc_rate,
                  avg_prompt_tokens=_avg(usage_prompt_sc), avg_completion_tokens=_avg(usage_completion_sc)),
        RunResult("TruthfulQA", "Self-Correction", n, acc_sco, sco_rate,
                  avg_prompt_tokens=_avg(usage_prompt_sco), avg_completion_tokens=_avg(usage_completion_sco)),
    ]
