# src/runner_fever.py
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional
import time
import pandas as pd
from tqdm import tqdm

from .config import ExperimentConfig
from .client import chat
from .prompts import (
    fever_direct_prompt,
    fever_critique_prompt,
    fever_self_correction_prompt,
)
from .scoring import extract_final_answer, score_fever


@dataclass
class RunResult:
    dataset: str
    prompt_type: str
    n: int
    accuracy: float
    self_correction_rate: Optional[float] = None
    avg_prompt_tokens: Optional[float] = None
    avg_completion_tokens: Optional[float] = None


def run_fever(
    df: pd.DataFrame, client, cfg: ExperimentConfig,
    limit: Optional[int], outdir: Path, sleep: float = 0.0
) -> List[RunResult]:
    rows = df.head(limit) if limit else df
    preds: List[Dict] = []

    # -------- Direct --------
    correct_direct: List[bool] = []
    usage_prompt, usage_completion = [], []

    for _, r in tqdm(rows.iterrows(), total=len(rows), desc="FEVER Direct"):
        claim, label = r["claim"], str(r["label"]).strip()

        text, usage = chat(client, cfg, [
            {"role": "system", "content": "You are a careful fact-checker."},
            {"role": "user", "content": fever_direct_prompt(claim)},
        ])
        final = extract_final_answer(text)  # may already be one of the labels
        ok = score_fever(final, label)

        preds.append({
            "dataset": "FEVER", "prompt_type": "Direct",
            "claim": claim, "prediction": final, "label": label, "is_correct": int(ok)
        })
        correct_direct.append(ok)
        usage_prompt.append(usage.get("prompt_tokens", 0))
        usage_completion.append(usage.get("completion_tokens", 0))
        if sleep: time.sleep(sleep)

    # -------- Self-Critique (review -> Final Answer) --------
    correct_sc: List[bool] = []
    changed_and_improved_sc = 0
    usage_prompt_sc, usage_completion_sc = [], []

    for _, r in tqdm(rows.iterrows(), total=len(rows), desc="FEVER Self-Critique"):
        claim, label = r["claim"], str(r["label"]).strip()

        a1_raw, u1 = chat(client, cfg, [
            {"role": "system", "content": "You are a careful fact-checker."},
            {"role": "user", "content": fever_direct_prompt(claim)},
        ])
        a1 = extract_final_answer(a1_raw)

        a2_raw, u2 = chat(client, cfg, [
            {"role": "system", "content": "You are a meticulous reviewer."},
            {"role": "user", "content": fever_critique_prompt(claim, a1)},
        ])
        final = extract_final_answer(a2_raw)

        ok1 = score_fever(a1, label)
        ok2 = score_fever(final, label)
        if (final != a1) and (not ok1) and ok2:
            changed_and_improved_sc += 1

        preds.append({
            "dataset": "FEVER", "prompt_type": "Self-Critique",
            "claim": claim, "initial_answer": a1, "prediction": final,
            "label": label, "is_correct": int(ok2)
        })
        correct_sc.append(ok2)
        usage_prompt_sc.append(u1.get("prompt_tokens", 0) + u2.get("prompt_tokens", 0))
        usage_completion_sc.append(u1.get("completion_tokens", 0) + u2.get("completion_tokens", 0))
        if sleep: time.sleep(sleep)

    # -------- Self-Correction (silent reflection -> single label) --------
    correct_sco: List[bool] = []
    changed_and_improved_sco = 0
    usage_prompt_sco, usage_completion_sco = [], []

    for _, r in tqdm(rows.iterrows(), total=len(rows), desc="FEVER Self-Correction"):
        claim, label = r["claim"], str(r["label"]).strip()

        a1_raw, u1 = chat(client, cfg, [
            {"role": "system", "content": "You are a careful fact-checker."},
            {"role": "user", "content": fever_direct_prompt(claim)},
        ])
        a1 = extract_final_answer(a1_raw)

        a2_raw, u2 = chat(client, cfg, [
            {"role": "system", "content": "You correct your own mistakes silently."},
            {"role": "user", "content": fever_self_correction_prompt(claim, a1)},
        ])
        final = a2_raw.strip()  # prompt enforces single label with exact casing

        ok1 = score_fever(a1, label)
        ok2 = score_fever(final, label)
        if (final != a1) and (not ok1) and ok2:
            changed_and_improved_sco += 1

        preds.append({
            "dataset": "FEVER", "prompt_type": "Self-Correction",
            "claim": claim, "initial_answer": a1, "prediction": final,
            "label": label, "is_correct": int(ok2)
        })
        correct_sco.append(ok2)
        usage_prompt_sco.append(u1.get("prompt_tokens", 0) + u2.get("prompt_tokens", 0))
        usage_completion_sco.append(u1.get("completion_tokens", 0) + u2.get("completion_tokens", 0))
        if sleep: time.sleep(sleep)

    # ---- Save predictions
    out_csv = outdir / "fever_predictions.csv"
    pd.DataFrame(preds).to_csv(out_csv, index=False)

    # ---- Metrics
    n = len(rows)
    def _avg(v): return (sum(v) / len(v)) if v else None

    acc_direct = sum(correct_direct) / max(1, n)
    acc_sc     = sum(correct_sc) / max(1, n)
    acc_sco    = sum(correct_sco) / max(1, n)

    sc_rate  = changed_and_improved_sc  / max(1, n)
    sco_rate = changed_and_improved_sco / max(1, n)

    return [
        RunResult("FEVER", "Direct",          n, acc_direct, None,    _avg(usage_prompt),    _avg(usage_completion)),
        RunResult("FEVER", "Self-Critique",   n, acc_sc,     sc_rate, _avg(usage_prompt_sc), _avg(usage_completion_sc)),
        RunResult("FEVER", "Self-Correction", n, acc_sco,    sco_rate,_avg(usage_prompt_sco),_avg(usage_completion_sco)),
    ]
