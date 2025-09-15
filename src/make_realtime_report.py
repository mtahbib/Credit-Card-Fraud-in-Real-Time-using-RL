# src/make_realtime_report.py
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys, time

ROOT = Path(__file__).resolve().parents[1]
CSV  = ROOT / "models" / "metrics" / "realtime_runs.csv"
FIGS = ROOT / "models" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

def latest_block(df):
    # keep only the last contiguous block for the latest URL/workers/rows/duration
    df = df.copy()
    key_cols = ["url","workers","rows","duration"]
    last = df.iloc[-1][key_cols].to_dict()
    m = (df["url"]==last["url"]) & (df["workers"]==last["workers"]) & (df["rows"]==last["rows"]) & (df["duration"]==last["duration"])
    return df[m]

def make_capacity_plot(df):
    # single-plot, no explicit colors
    plt.figure()
    plt.plot(df["rate"], df["tps"], marker="o")
    plt.xlabel("Target rate (req/s)")
    plt.ylabel("Achieved TPS")
    plt.title("Capacity curve (HTTP)")
    out = FIGS / "capacity_curve.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved figure -> {out}")

def make_latex_table(best):
    print(r"\begin{tabular}{rrrrrr}")
    print(r"\toprule")
    print(r"Target req/s & TPS & p50 (ms) & p95 (ms) & p99 (ms) & Count \\ \midrule")
    for _,r in best.sort_values("rate").iterrows():
        print(f"{int(r.rate)} & {r.tps:.1f} & {r.p50_ms:.1f} & {r.p95_ms:.1f} & {r.p99_ms:.1f} & {int(r.count)} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")

def sla_summary(best):
    # choose the highest-rate row as headline
    r = best.sort_values("rate").iloc[-1]
    sla_pass = (r.tps >= 500.0) and (r.p95_ms <= 300.0)
    return r, sla_pass

def main():
    df = pd.read_csv(CSV)
    block = latest_block(df)
    make_capacity_plot(block)

    # latex table
    tex = ROOT / "models" / "metrics" / "realtime_table.tex"
    from io import StringIO
    buf = StringIO()
    sys_stdout = sys.stdout
    sys.stdout = buf
    make_latex_table(block)
    sys.stdout = sys_stdout
    tex.write_text(buf.getvalue(), encoding="utf-8")
    print(f"Saved LaTeX -> {tex}")

    head, ok = sla_summary(block)
    print("\nHeadline (highest target):")
    print(f"Target {int(head.rate)} | TPS {head.tps:.1f} | p95 {head.p95_ms:.1f} ms | p99 {head.p99_ms:.1f} ms | Count {int(head.count)}")
    print(f"SLA (TPS>=500 & p95<=300 ms): {'PASS' if ok else 'FAIL'}")

if __name__ == "__main__":
    main()
