# src/rt_sla_monitor_fast.py
# Fast + realistic SLA/accuracy monitor:
# - Accuracy: full test set (RL env rollout; baselines @ ~1% FPR)
# - Latency: true single-request timing (subset) for p50/p95/p99 in ms
# - Throughput: batched timing to estimate TPS upper bound
# - Options: cap RL rollout, skip RF timing (keep accuracy), include/exclude XGB in RL latency

import time, json, random
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import roc_curve, precision_score, recall_score, f1_score
from xgboost import Booster, DMatrix
import joblib, torch

from src.data_loader import chrono_split
from src.features import add_derived
from src.rl_env import CreditFraudEnv

ROOT   = Path(__file__).resolve().parents[1]
DATA   = ROOT / "data" / "creditcard.csv"
MODELS = ROOT / "models"
LOGS   = MODELS / "rt_logs"
FIGS   = MODELS / "figs"
LOGS.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

# ---------------- helpers ----------------
def threshold_at_fpr(y_true, scores, target_fpr=0.01):
    fpr, tpr, thr = roc_curve(y_true, scores)
    i = int(np.argmin(np.abs(fpr - target_fpr)))
    return float(thr[i])

def batch_latency(fn_batch, X, batch_size=512, warmup=3, repeat=12):
    """
    Time batched inference to estimate throughput and per-tx latency.
    Returns dict: mean_ms, p95_ms, p99_ms (per-tx), tps (upper bound under batching).
    """
    # Warmup
    xb0 = X.iloc[:min(batch_size, len(X))]
    for _ in range(warmup):
        _ = fn_batch(xb0)

    lat_batch_ms = []
    n_done = 0
    for i in range(repeat):
        a = (i * batch_size) % len(X)
        b = min(a + batch_size, len(X))
        xb = X.iloc[a:b]
        t1 = time.perf_counter()
        _ = fn_batch(xb)
        dt_ms = (time.perf_counter() - t1) * 1000.0
        lat_batch_ms.append(dt_ms)
        n_done += len(xb)

    lat_batch_ms = np.asarray(lat_batch_ms, dtype=float)
    per_tx_ms = lat_batch_ms / float(batch_size)  # approximate per-tx
    mean_ms = float(np.mean(per_tx_ms))
    p95_ms  = float(np.percentile(per_tx_ms, 95))
    p99_ms  = float(np.percentile(per_tx_ms, 99))
    total_s = float(np.sum(lat_batch_ms)) / 1000.0
    tps = (n_done / total_s) if total_s > 0 else float("nan")
    return dict(mean_ms=mean_ms, p95_ms=p95_ms, p99_ms=p99_ms, tps=float(tps))

def single_latency(fn_single, X, N=2000, warmup=20):
    """
    Time true single-request latency over N random rows (realistic per-call overhead).
    Returns dict: mean_ms, p50_ms, p95_ms, p99_ms
    """
    N = min(N, len(X))
    idxs = random.sample(range(len(X)), N)
    # warmup
    for i in idxs[:min(warmup, N)]:
        _ = fn_single(X.iloc[i:i+1])
    # measure
    lat = []
    for i in idxs:
        t1 = time.perf_counter()
        _ = fn_single(X.iloc[i:i+1])
        lat.append((time.perf_counter() - t1) * 1000.0)
    lat = np.asarray(lat, dtype=float)
    return dict(
        mean_ms=float(np.mean(lat)),
        p50_ms=float(np.percentile(lat, 50)),
        p95_ms=float(np.percentile(lat, 95)),
        p99_ms=float(np.percentile(lat, 99)),
    )

def load_artifacts():
    lr = joblib.load(MODELS / "lr.joblib")
    rf = joblib.load(MODELS / "rf.joblib")
    booster = Booster(); booster.load_model(str(MODELS / "xgb_base.json"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ts, pt = MODELS / "dqn_policy.ts", MODELS / "dqn_policy.pt"
    if ts.exists():
        policy = torch.jit.load(str(ts), map_location=device).eval(); scripted=True
    elif pt.exists():
        from src.rl_train_dqn import DuelingQ
        # placeholder; will re-init with correct obs_dim when needed
        policy = ("pt_fallback", device); scripted=False
    else:
        raise FileNotFoundError("Missing RL policy (models/dqn_policy.ts or .pt)")
    return lr, rf, booster, policy, scripted, device

def ensure_pt(policy_tuple, obs_dim, n_actions):
    from src.rl_train_dqn import DuelingQ
    _, device = policy_tuple
    net = DuelingQ(obs_dim, n_actions).to(device).eval()
    net.load_state_dict(torch.load(MODELS / "dqn_policy.pt", map_location=device))
    return net

def build_obs_batch(X, booster):
    """obs = [features..., xgb_score, budget_ratio=1.0] for a batch"""
    base = X.values.astype(np.float32)
    xg   = booster.predict(DMatrix(X)).astype(np.float32).reshape(-1,1)
    ones = np.ones((len(X),1), dtype=np.float32)
    return np.concatenate([base, xg, ones], axis=1)

def build_obs_single(x1, booster):
    """Same as batch but for a single-row DataFrame."""
    base = x1.values.astype(np.float32)
    xg   = booster.predict(DMatrix(x1)).astype(np.float32).reshape(-1,1)
    ones = np.ones((len(x1),1), dtype=np.float32)
    return np.concatenate([base, xg, ones], axis=1)

# ---------------- main ----------------
def main(
    target_fpr=0.01,
    batch_size=512,
    repeat=12,                   # batches to time per model for TPS proxy
    cap_max_steps=15000,         # cap RL rollout to speed up; None for full
    skip_timing=("RF",),         # keep RF accuracy but skip its timing
    rl_include_xgb_in_latency=True,  # include XGB score inside RL latency
    single_N=2000,               # number of single requests to time per model
):
    random.seed(1234)
    np.random.seed(1234)

    # ----- Data -----
    df = pd.read_csv(DATA)
    sp = chrono_split(df)
    Xtr = add_derived(sp.X_train); Xva = add_derived(sp.X_val)
    Xte = add_derived(sp.X_test).reset_index(drop=True)
    yva = sp.y_val.values.astype(int)
    yte = sp.y_test.values.astype(int)
    n = len(Xte)

    # ----- Artifacts -----
    lr, rf, booster, policy, scripted, device = load_artifacts()
    torch_device = "cuda" if torch.cuda.is_available() else "cpu"

    # ----- Baseline accuracy (full test; vectorized) -----
    lr_va, lr_te = lr.predict_proba(Xva)[:,1], lr.predict_proba(Xte)[:,1]
    rf_va, rf_te = rf.predict_proba(Xva)[:,1], rf.predict_proba(Xte)[:,1]
    xg_va, xg_te = booster.predict(DMatrix(Xva)), booster.predict(DMatrix(Xte))
    thr_lr  = threshold_at_fpr(yva, lr_va, target_fpr)
    thr_rf  = threshold_at_fpr(yva, rf_va, target_fpr)
    thr_xgb = threshold_at_fpr(yva, xg_va, target_fpr)
    yhat_lr  = (lr_te  >= thr_lr ).astype(int)
    yhat_rf  = (rf_te  >= thr_rf ).astype(int)
    yhat_xgb = (xg_te >= thr_xgb).astype(int)

    # ----- RL accuracy via env rollout (can cap steps) -----
    xgb_scores_te = booster.predict(DMatrix(Xte)).astype(np.float32)
    steps = n if cap_max_steps is None else min(cap_max_steps, n)
    env = CreditFraudEnv(
        X=Xte.iloc[:steps], y=pd.Series(yte[:steps]),
        xgb_scores=xgb_scores_te[:steps],
        review_rate=0.05, episode_len=steps, seed=999
    )
    if isinstance(policy, tuple):
        policy = ensure_pt(policy, env.observation_space.shape[0], env.action_space.n)

    acts = []
    obs,_ = env.reset()
    with torch.inference_mode():
        for _ in range(steps):
            q = policy(torch.as_tensor(obs, dtype=torch.float32, device=torch_device).unsqueeze(0))
            a = int(q.argmax(1).item())  # 0/1/2
            acts.append(a)
            obs, _, done, _, _ = env.step(a)
            if done: break
    yhat_rl = (np.array(acts) == 2).astype(int)
    yte_rl  = yte[:len(yhat_rl)]

    def acc(y_true, y_pred):
        return dict(
            Precision=float(precision_score(y_true, y_pred, zero_division=0)),
            Recall=float(recall_score(y_true, y_pred, zero_division=0)),
            F1=float(f1_score(y_true, y_pred, zero_division=0)),
        )

    accuracy = {
        "LR":  acc(yte,   yhat_lr),
        "RF":  acc(yte,   yhat_rf),
        "XGB": acc(yte,   yhat_xgb),
        "RL":  acc(yte_rl,yhat_rl),
    }

    # ----- Latency (single-request realistic) + TPS (batched proxy) -----
    timings_latency = {}
    timings_tps     = {}

    # LR
    def lr_batch(Xb):  return lr.predict_proba(Xb)[:,1]
    def lr_single(x1): return lr.predict_proba(x1)[:,1]
    timings_latency["LR"] = single_latency(lr_single, Xte, N=single_N, warmup=20)
    timings_tps["LR"]     = batch_latency(lr_batch, Xte, batch_size=batch_size, repeat=repeat)

    # RF (optional timing)
    if "RF" not in skip_timing:
        def rf_batch(Xb):  return rf.predict_proba(Xb)[:,1]
        def rf_single(x1): return rf.predict_proba(x1)[:,1]
        timings_latency["RF"] = single_latency(rf_single, Xte, N=max(800, single_N//2), warmup=10)
        timings_tps["RF"]     = batch_latency(rf_batch, Xte, batch_size=batch_size, repeat=repeat)
    else:
        timings_latency["RF"] = {"mean_ms": np.nan, "p50_ms": np.nan, "p95_ms": np.nan, "p99_ms": np.nan}
        timings_tps["RF"]     = {"mean_ms": np.nan, "p95_ms": np.nan, "p99_ms": np.nan, "tps": np.nan}

    # XGB
    def xgb_batch(Xb):  return booster.predict(DMatrix(Xb))
    def xgb_single(x1): return booster.predict(DMatrix(x1))
    timings_latency["XGB"] = single_latency(xgb_single, Xte, N=single_N, warmup=20)
    timings_tps["XGB"]     = batch_latency(xgb_batch, Xte, batch_size=batch_size, repeat=repeat)

    # RL (include XGB inside latency unless you set rl_include_xgb_in_latency=False)
    # Batched TPS: RL forward on obs batches (obs = [features, xgb_score, 1.0])
    # Single latency: recompute obs for each single-row request (honest)
    # Prepare RL model shape for batch
    obs_full = build_obs_batch(Xte, booster)  # includes xgb_score and budget_ratio

    if isinstance(policy, tuple):
        # If user changed earlier flow, ensure policy instantiated here too
        policy = ensure_pt(policy, obs_full.shape[1], 3)

    def rl_batch(Xb):
        if rl_include_xgb_in_latency:
            ob = build_obs_batch(Xb, booster)
        else:
            # no xgb recompute; assume score is available (only if that's true in deploy)
            ob = np.concatenate([Xb.values.astype(np.float32),
                                 np.zeros((len(Xb),1),dtype=np.float32),
                                 np.ones((len(Xb),1), dtype=np.float32)], axis=1)
        with torch.inference_mode():
            q = policy(torch.as_tensor(ob, dtype=torch.float32, device=torch_device))
            _ = q.argmax(dim=1)
        return _

    def rl_single(x1):
        if rl_include_xgb_in_latency:
            ob = build_obs_single(x1, booster)
        else:
            ob = np.concatenate([x1.values.astype(np.float32),
                                 np.zeros((len(x1),1),dtype=np.float32),
                                 np.ones((len(x1),1), dtype=np.float32)], axis=1)
        with torch.inference_mode():
            q = policy(torch.as_tensor(ob, dtype=torch.float32, device=torch_device))
            _ = int(q.argmax(dim=1).item())
        return _

    timings_latency["RL"] = single_latency(rl_single, Xte, N=single_N, warmup=20)
    timings_tps["RL"]     = batch_latency(rl_batch,   Xte, batch_size=batch_size, repeat=repeat)

    # ----- Save artifacts -----
    (LOGS/"fast_accuracy.json").write_text(json.dumps(accuracy, indent=2), encoding="utf-8")
    out_lat = {k: v for k,v in timings_latency.items()}
    out_tps = {k: v for k,v in timings_tps.items()}
    (LOGS/"fast_latency_single.json").write_text(json.dumps(out_lat, indent=2), encoding="utf-8")
    (LOGS/"fast_throughput_batched.json").write_text(json.dumps(out_tps, indent=2), encoding="utf-8")

    # ----- Print summary -----
    print("\n=== Accuracy (full test) ===")
    for k in ["LR","RF","XGB","RL"]:
        m = accuracy[k]; print(f"{k:3s}  P={m['Precision']:.3f}  R={m['Recall']:.3f}  F1={m['F1']:.3f}")

    print("\n=== Single-request latency (ms): p50 / p95 / p99 (realistic per-call) ===")
    for k in ["LR","RF","XGB","RL"]:
        t = timings_latency[k]; print(f"{k:3s}  p50={t['p50_ms']:.3f}  p95={t['p95_ms']:.3f}  p99={t['p99_ms']:.3f}  mean={t['mean_ms']:.3f}")

    print("\n=== Batched throughput proxy (TPS) and per-tx p95 (ms) ===")
    for k in ["LR","RF","XGB","RL"]:
        t = timings_tps[k]; print(f"{k:3s}  p95={t['p95_ms']:.3f}ms  p99={t['p99_ms']:.3f}ms  TPS={t['tps']:.0f}")

    print(f"\nSaved JSON -> {LOGS/'fast_accuracy.json'}")
    print(f"Saved JSON -> {LOGS/'fast_latency_single.json'}")
    print(f"Saved JSON -> {LOGS/'fast_throughput_batched.json'}")

    # Optional quick bar charts
    try:
        import matplotlib.pyplot as plt
        labels = ["LogReg","RandomForest","XGBoost","RL (BLOCK)"]
        # F1
        f1_vals = [accuracy["LR"]["F1"], accuracy["RF"]["F1"], accuracy["XGB"]["F1"], accuracy["RL"]["F1"]]
        plt.figure(figsize=(7.2,4.2)); bars = plt.bar(labels, f1_vals, color=["#888","#888","#888","#0aa6b7"])
        for b,v in zip(bars,f1_vals): plt.text(b.get_x()+b.get_width()/2, v+0.01, f"{v:.2f}", ha="center")
        plt.ylabel("F1"); plt.title("Accuracy (F1) — Baselines vs RL"); plt.ylim(0, max(0.1, max(f1_vals)+0.15))
        plt.tight_layout(); plt.savefig(FIGS/"fast_accuracy_f1.png", dpi=200); plt.close()
        # Single-request p95
        p95s = [timings_latency["LR"]["p95_ms"], timings_latency["RF"]["p95_ms"],
                timings_latency["XGB"]["p95_ms"], timings_latency["RL"]["p95_ms"]]
        plt.figure(figsize=(7.2,4.2)); bars = plt.bar(labels, p95s, color=["#888","#888","#888","#0aa6b7"])
        for b,v in zip(bars,p95s): plt.text(b.get_x()+b.get_width()/2, v+0.02*max([x for x in p95s if not np.isnan(x)]), f"{v:.2f}", ha="center")
        plt.ylabel("Latency p95 (ms) — single-request"); plt.title("Latency (realistic per-call)"); plt.tight_layout()
        plt.savefig(FIGS/"fast_latency_single_p95.png", dpi=200); plt.close()
        # TPS (batched)
        tps_vals = [timings_tps["LR"]["tps"], timings_tps["RF"]["tps"], timings_tps["XGB"]["tps"], timings_tps["RL"]["tps"]]
        plt.figure(figsize=(7.2,4.2)); bars = plt.bar(labels, tps_vals, color=["#888","#888","#888","#0aa6b7"])
        ymax = max([x for x in tps_vals if not np.isnan(x)])
        for b,v in zip(bars,tps_vals): plt.text(b.get_x()+b.get_width()/2, (v if not np.isnan(v) else 0)+0.02*ymax, f"{(0 if np.isnan(v) else v):.0f}", ha="center")
        plt.ylabel("Transactions per second (batched proxy)"); plt.title("Throughput (TPS)"); plt.tight_layout()
        plt.savefig(FIGS/"fast_throughput_tps.png", dpi=200); plt.close()
        print(f"Saved figs -> {FIGS/'fast_accuracy_f1.png'}, {FIGS/'fast_latency_single_p95.png'}, {FIGS/'fast_throughput_tps.png'}")
    except Exception as e:
        print("Plotting skipped:", e)

if __name__ == "__main__":
    main()
