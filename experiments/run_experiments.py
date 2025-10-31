# experiments/run_experiments.py
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import sys, os
from dotenv import load_dotenv

load_dotenv()
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import ExperimentConfig
from src.client import make_client
from src.loaders import load_truthfulqa_csv, load_fever_csv
from src.runner_truthfulqa import run_truthfulqa, RunResult as TRun
from src.runner_fever import run_fever, RunResult as FRun


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truthfulqa", type=str, help="Path to TruthfulQA-like CSV")
    ap.add_argument("--fever", type=str, help="Path to FEVER CSV")
    ap.add_argument("--limit", type=int, default=None, help="Limit examples per dataset")
    ap.add_argument("--outdir", type=str, default="outputs", help="Output directory")
    ap.add_argument("--sleep", type=float, default=0.0, help="Sleep seconds between calls")
    args = ap.parse_args()

    cfg = ExperimentConfig()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    client = make_client(cfg)
    results: list[TRun | FRun] = []

    # -------------------- Run each dataset --------------------
    if args.truthfulqa:
        df_t = load_truthfulqa_csv(args.truthfulqa)
        results.extend(run_truthfulqa(df_t, client, cfg, args.limit, outdir, sleep=args.sleep))

    # if args.fever:
    #     df_f = load_fever_csv(args.fever)
    #     results.extend(run_fever(df_f, client, cfg, args.limit, outdir, sleep=args.sleep))

    # -------------------- Save summary --------------------
    rows = [r.__dict__ for r in results]
    summary_csv = outdir / "summary_metrics.csv"
    df = pd.DataFrame(rows)
    df.to_csv(summary_csv, index=False)

    print("\n=== Summary Metrics ===")
    print(df.round(3))

    # -------------------- Plot Accuracy --------------------
    if not df.empty:
        plt.figure(figsize=(8, 5))
        order = ["Direct", "Self-Critique", "Self-Correction"]

        for ds in df["dataset"].unique():
            sub = df[df["dataset"] == ds].set_index("prompt_type").reindex(order).reset_index()
            plt.plot(
                sub["prompt_type"], sub["accuracy"] * 100, marker="o", label=ds
            )

        plt.title("Accuracy Comparison: Direct vs Self-Critique vs Self-Correction")
        plt.xlabel("Prompt Type")
        plt.ylabel("Accuracy (%)")
        plt.legend(title="Dataset")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(outdir / "accuracy_plot.png", dpi=200)

        print(f"\nSaved summary: {summary_csv}")
        print(f"Saved accuracy plot: {outdir / 'accuracy_plot.png'}")

    # -------------------- (Optional) Token cost chart --------------------
    if not df.empty and "avg_prompt_tokens" in df.columns:
        plt.figure(figsize=(8, 5))
        for ds in df["dataset"].unique():
            sub = df[df["dataset"] == ds].set_index("prompt_type").reindex(order).reset_index()
            plt.bar(
                sub["prompt_type"],
                sub["avg_prompt_tokens"] + sub["avg_completion_tokens"],
                alpha=0.6,
                label=ds,
            )
        plt.title("Average Token Usage per Method")
        plt.xlabel("Prompt Type")
        plt.ylabel("Avg Total Tokens (Prompt + Completion)")
        plt.legend(title="Dataset")
        plt.tight_layout()
        plt.savefig(outdir / "token_usage_plot.png", dpi=200)
        print(f"Saved token usage plot: {outdir / 'token_usage_plot.png'}")


if __name__ == "__main__":
    main()
