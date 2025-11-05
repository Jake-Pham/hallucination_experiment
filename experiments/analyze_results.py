# experiments/analyze_results.py
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import textwrap
import matplotlib.pyplot as plt

def read_preds(paths):
    frames = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            print(f"[warn] predictions file not found: {p}")
            continue
        df = pd.read_csv(p, dtype=str).fillna("")
        # normalize common columns
        if "dataset" not in df.columns:
            # infer from filename
            if "truthfulqa" in p.name.lower():
                df["dataset"] = "TruthfulQA"
            elif "fever" in p.name.lower():
                df["dataset"] = "FEVER"
            else:
                df["dataset"] = "Unknown"
        if "prompt_type" not in df.columns:
            print(f"[warn] prompt_type missing in {p}; skipping")
            continue
        # is_correct to int
        if "is_correct" in df.columns:
            df["is_correct"] = df["is_correct"].apply(lambda x: int(str(x).strip() == "1"))
        else:
            df["is_correct"] = np.nan
        # unifying text key
        if "question" in df.columns:
            df["item_text"] = df["question"]
        elif "claim" in df.columns:
            df["item_text"] = df["claim"]
        else:
            df["item_text"] = ""
        frames.append(df)
    if not frames:
        raise SystemExit("No valid prediction files were found.")
    return pd.concat(frames, ignore_index=True)

def safe_rate(num, den):
    num = int(num)
    den = int(den)
    return (num / den) if den > 0 else 0.0

def compute_accuracy(df):
    acc = (
        df.groupby(["dataset", "prompt_type"])["is_correct"]
          .agg(["mean", "count", "sum"])
          .reset_index()
          .rename(columns={"mean":"accuracy","count":"n","sum":"n_correct"})
    )
    acc["accuracy"] = (acc["accuracy"] * 100).round(2)
    return acc

def build_transition_matrix(df):
    """
    Build transitions w.r.t Direct:
    Direct=0/1 vs Method=0/1 for each dataset and method in {Self-Critique, Self-Correction}
    """
    out_rows = []
    for ds, gds in df.groupby("dataset"):
        # pivot by item_text and prompt_type
        pivot = gds.pivot_table(index="item_text", columns="prompt_type", values="is_correct", aggfunc="first")
        if "Direct" not in pivot.columns:
            continue
        direct = pivot["Direct"]

        for method in ["Self-Critique", "Self-Correction"]:
            if method not in pivot.columns:
                continue
            m = pivot[method]
            # counts
            d0_m0 = ((direct == 0) & (m == 0)).sum()
            d0_m1 = ((direct == 0) & (m == 1)).sum()
            d1_m0 = ((direct == 1) & (m == 0)).sum()
            d1_m1 = ((direct == 1) & (m == 1)).sum()
            n = (direct.notna() & m.notna()).sum()

            out_rows.append({
                "dataset": ds,
                "method": method,
                "n_pairs": int(n),
                "Direct=0→Method=1": int(d0_m1),
                "Direct=0→Method=0": int(d0_m0),
                "Direct=1→Method=1": int(d1_m1),
                "Direct=1→Method=0": int(d1_m0),
                "ImprovementRate(Direct0→Method1)%": round(safe_rate(d0_m1, (d0_m1+d0_m0))*100, 2) if (d0_m1+d0_m0)>0 else 0.0,
                "RegressionRate(Direct1→Method0)%": round(safe_rate(d1_m0, (d1_m0+d1_m1))*100, 2) if (d1_m0+d1_m1)>0 else 0.0
            })
    return pd.DataFrame(out_rows)

def collect_improvements(df):
    rows = []
    for ds, gds in df.groupby("dataset"):
        pivot = gds.pivot_table(index="item_text", columns="prompt_type", values=["is_correct","prediction","initial_answer"], aggfunc="first")
        if ("is_correct","Direct") not in pivot.columns:
            continue
        for method in ["Self-Critique", "Self-Correction"]:
            if ("is_correct", method) not in pivot.columns:
                continue
            # Direct wrong -> Method correct
            mask = (pivot[("is_correct","Direct")] == 0) & (pivot[("is_correct", method)] == 1)
            improved = pivot[mask]
            for item_text, row in improved.iterrows():
                rows.append({
                    "dataset": ds,
                    "method": method,
                    "item_text": item_text,
                    "direct_pred": row.get(("prediction","Direct"), ""),
                    "method_pred": row.get(("prediction",method), ""),
                    "initial_answer": row.get(("initial_answer",method), "")
                })
    return pd.DataFrame(rows)

def top_errors(df, k=50):
    rows = []
    for (ds, method), g in df.groupby(["dataset","prompt_type"]):
        wrong = g[g["is_correct"]==0].head(k)
        for _, r in wrong.iterrows():
            rows.append({
                "dataset": ds,
                "method": method,
                "item_text": r.get("item_text",""),
                "prediction": r.get("prediction",""),
                "initial_answer": r.get("initial_answer","")
            })
    return pd.DataFrame(rows)

def maybe_plot_accuracy(acc_df, outdir: Path):
    try:
        plt.figure(figsize=(8,5))
        order = ["Direct","Self-Critique","Self-Correction"]
        for ds, g in acc_df.groupby("dataset"):
            gg = g.set_index("prompt_type").reindex(order).reset_index()
            plt.plot(gg["prompt_type"], gg["accuracy"], marker="o", label=ds)
        plt.title("Accuracy by Prompt Type")
        plt.xlabel("Prompt Type")
        plt.ylabel("Accuracy (%)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir/"acc_bar.png", dpi=200)
        plt.close()
        print(f"[ok] saved {outdir/'acc_bar.png'}")
    except Exception as e:
        print(f"[warn] plot accuracy failed: {e}")

def maybe_plot_transitions(trans_df, outdir: Path):
    try:
        if trans_df.empty:
            return
        plt.figure(figsize=(9,5))
        # plot improvement vs regression side-by-side per dataset+method
        labels = []
        imp = []
        reg = []
        for _, r in trans_df.iterrows():
            labels.append(f"{r['dataset']} / {r['method'].replace('Self-','S-')}")
            imp.append(r["ImprovementRate(Direct0→Method1)%"])
            reg.append(r["RegressionRate(Direct1→Method0)%"])
        x = np.arange(len(labels))
        width = 0.38
        plt.bar(x - width/2, imp, width, label="Improvement %")
        plt.bar(x + width/2, reg, width, label="Regression %")
        plt.xticks(x, labels, rotation=20, ha="right")
        plt.ylabel("Rate (%)")
        plt.title("Transitions vs Direct (improvement vs regression)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir/"transitions_bar.png", dpi=200)
        plt.close()
        print(f"[ok] saved {outdir/'transitions_bar.png'}")
    except Exception as e:
        print(f"[warn] plot transitions failed: {e}")

def read_summary(path):
    p = Path(path)
    if p.exists():
        try:
            df = pd.read_csv(p)
            return df
        except Exception as e:
            print(f"[warn] cannot read summary_metrics.csv: {e}")
    return None

def write_report(outdir: Path, acc_df, trans_df, improvements_df, summary_df=None):
    lines = []
    lines.append("# Analysis Report")
    lines.append("")
    lines.append("## Accuracy by Prompt Type")
    lines.append(acc_df.to_markdown(index=False))
    lines.append("")
    if not trans_df.empty:
        lines.append("## Transitions vs Direct")
        lines.append(trans_df.to_markdown(index=False))
        lines.append("")
    if improvements_df.shape[0] > 0:
        lines.append("## Examples: Direct wrong → Method correct")
        ex = improvements_df.head(20)
        # wrap item text
        ex = ex.assign(item_text=ex["item_text"].apply(lambda t: textwrap.shorten(str(t), width=140, placeholder="…")))
        lines.append(ex.to_markdown(index=False))
        lines.append("")
    if summary_df is not None and not summary_df.empty:
        lines.append("## summary_metrics.csv (from run)")
        lines.append(summary_df.to_markdown(index=False))
        lines.append("")
    lines.append("*(auto-generated)*")
    (outdir/"analysis_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[ok] wrote {(outdir/'analysis_report.md').as_posix()}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=False,
                    help="List of prediction CSVs (e.g., outputs/truthfulqa_predictions.csv outputs/fever_predictions.csv). "
                         "If not set, will try to find any *_predictions.csv under --outdir.")
    ap.add_argument("--summary", type=str, default=None, help="Optional summary_metrics.csv")
    ap.add_argument("--outdir", type=str, default="outputs", help="Directory to save analysis")
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    pred_files = args.preds
    if not pred_files:
        # auto-discover
        pred_files = [str(p) for p in Path(args.outdir).glob("*_predictions.csv")]
        if not pred_files:
            raise SystemExit("No predictions specified and none found under --outdir.")

    df = read_preds(pred_files)
    acc_df = compute_accuracy(df)
    acc_df.to_csv(outdir/"accuracy_by_method.csv", index=False)
    print(f"[ok] saved {outdir/'accuracy_by_method.csv'}")

    trans_df = build_transition_matrix(df)
    trans_df.to_csv(outdir/"transition_matrix.csv", index=False)
    print(f"[ok] saved {outdir/'transition_matrix.csv'}")

    improvements_df = collect_improvements(df)
    improvements_df.to_csv(outdir/"improvement_cases.csv", index=False)
    print(f"[ok] saved {outdir/'improvement_cases.csv'}")

    errors_df = top_errors(df, k=50)
    errors_df.to_csv(outdir/"top_errors.csv", index=False)
    print(f"[ok] saved {outdir/'top_errors.csv'}")

    maybe_plot_accuracy(acc_df, outdir)
    maybe_plot_transitions(trans_df, outdir)

    summary_df = read_summary(args.summary) if args.summary else None
    write_report(outdir, acc_df, trans_df, improvements_df, summary_df)

if __name__ == "__main__":
    main()
