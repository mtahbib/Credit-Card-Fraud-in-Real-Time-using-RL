# src/speed_compare.py
# End-to-end comparison: Throughput (TPS), Latency (p95/p99), and Accuracy vs baselines

import time, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score, precision_score, recall_score, f1_score
from xgboost import Booster, DMatrix
import joblib, torch

# local imports
from src.data_loader import chrono_split
from src.features import add_derived

# ---------- Paths ----------
ROOT   = Path(__file__).resolve().parents[1]
DATA   = ROOT / "data" / "creditcard.csv"
MODELS = ROOT / "models"
FIGS   = MODELS / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

# ---------- Helpers ----------
def time_it(fn, N, warmup=20):
    # warmup to stabilize caches
    for _ in range(warmup):
        fn()
    lat = []
    t0 = time.perf_counter()
    for _ in range(N):
        t1 = time.perf_counter()
        fn()
        lat.append((time.perf_counter() - t1) * 1000.0)  # ms
    total = time.perf_counter() - t0
    tps = N / total if total > 0 else float("nan")
    return {
        "count": N,
        "mean_ms": float(np.mean(lat)),
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "p99_ms": float(np.percentile(lat, 99)),
        "tps": float(tps),
    }, lat

def threshold_at_fpr(y_true, scores, target_fpr=0.01):
    fpr, tpr, thr = roc_curve(y_true, scores)
    i = int(np.argmin(np.abs(fpr - target_fpr)))
    return float(thr[i])

def metrics(ytrue, yhat, proba):
    return dict(
        AUROC=float(roc_auc_score(ytrue, proba)),
        AUPRC=float(average_precision_score(ytrue, proba)),
        Precision=float(precision_score(ytrue, yhat, zero_division=0)),
        Recall=float(recall_score(ytrue, yhat, zero_division=0)),
        F1=float(f1_score(ytrue, yhat, zero_division=0)),
    )

# ---------- Data / Models ----------
def load_data():
    df = pd.read_csv(DATA)
    sp = chrono_split(df)
    Xtr = add_derived(sp.X_train)
    Xva = add_derived(sp.X_val)
    Xte = add_derived(sp.X_test).reset_index(drop=True)
    yva = sp.y_val.values.astype(int)
    yte = sp.y_test.values.astype(int)
    return Xtr, Xva, Xte, yva, yte

def load_artifacts():
    lr = joblib.load(MODELS / "lr.joblib")
    rf = joblib.load(MODELS / "rf.joblib")
    booster = Booster(); booster.load_model(str(MODELS / "xgb_base.json"))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ts = MODELS / "dqn_policy.ts"
    pt = MODELS / "dqn_policy.pt"
    if ts.exists():
        policy = torch.jit.load(str(ts), map_location=device).eval(); scripted = True
    elif pt.exists():
        from src.rl_train_dqn import DuelingQ
        policy = ("pt_fallback", device)  # will rebuild with proper obs_dim later
        scripted = False
    else:
        raise FileNotFoundError("Missing RL policy file (models/dqn_policy.ts or .pt)")
    return lr, rf, booster, policy, scripted, device

# ---------- Latency/Throughput payloads & callables ----------
def build_payloads(X, booster, K=5000, seed=42):
    """
    Precompute K rows + their XGB score to avoid variable-time work inside timing loop.
    Each payload: {"row": 1-row DataFrame, "xgb": float}
    """
    rng = np.random.default_rng(seed)
    K = min(K, len(X))
    idx = rng.choice(len(X), size=K, replace=False)
    rows = []
    for i in idx:
        row = X.iloc[i:i+1]
        xgb_s = float(booster.predict(DMatrix(row))[0])
        rows.append({"row": row, "xgb": xgb_s})
    return rows

def make_lr_fn(lr, payloads):
    it = {"i":0, "n":len(payloads)}
    def fn():
        p = payloads[it["i"]]; it["i"] = (it["i"] + 1) % it["n"]
        _ = lr.predict_proba(p["row"])[:,1][0]
    return fn

def make_rf_fn(rf, payloads):
    it = {"i":0, "n":len(payloads)}
    def fn():
        p = payloads[it["i"]]; it["i"] = (it["i"] + 1) % it["n"]
        _ = rf.predict_proba(p["row"])[:,1][0]
    return fn

def make_xgb_fn(booster, payloads):
    it = {"i":0, "n":len(payloads)}
    def fn():
        p = payloads[it["i"]]; it["i"] = (it["i"] + 1) % it["n"]
        _ = booster.predict(DMatrix(p["row"]))[0]
    return fn

def make_rl_fn(policy, scripted, device, payloads):
    """
    RL single-transaction call: obs = [features..., xgb_score, budget_ratio=1.0]
    If .pt: rebuild with correct obs_dim lazily.
    """
    # infer obs_dim from first payload
    f = payloads[0]["row"].values.astype(np.float32).squeeze()
    obs_dim = f.shape[0] + 2

    if isinstance(policy, tuple):  # pt fallback
        from src.rl_train_dqn import DuelingQ
        device = policy[1]
        net = DuelingQ(obs_dim, 3).to(device).eval()
        net.load_state_dict(torch.load(MODELS / "dqn_policy.pt", map_location=device))
    else:
        net = policy

    it = {"i":0, "n":len(payloads)}
    def fn():
        p = payloads[it["i"]]; it["i"] = (it["i"] + 1) % it["n"]
        obs = np.concatenate([
            p["row"].values.astype(np.float32).squeeze(),
            np.array([p["xgb"]], dtype=np.float32),
            np.array([1.0], dtype=np.float32)  # budget ratio ~ 1.0 during stateless eval
        ], axis=0)
        with torch.inference_mode():
            q = net(torch.as_tensor(obs, device=device).unsqueeze(0))
            _ = int(q.argmax(1).item())  # 0/1/2
    return fn

# ---------- RL accuracy rollout ----------
def rl_block_predictions(policy, scripted, device, Xte, booster, batch=4096):
    """
    Produce RL BLOCK-only predictions (1 if action==BLOCK, else 0) across Xte.
    obs = [features..., xgb_score, budget_ratio=1.0]; stateless per-tx eval.
    """
    xgb_scores_te = booster.predict(DMatrix(Xte)).astype(np.float32)
    base = Xte.values.astype(np.float32)
    ones = np.ones((len(Xte), 1), dtype=np.float32)
    obs = np.concatenate([base, xgb_scores_te.reshape(-1,1), ones], axis=1)

    # if .pt: rebuild with correct obs_dim
    if isinstance(policy, tuple):
        from src.rl_train_dqn import DuelingQ
        device = policy[1]
        obs_dim = obs.shape[1]
        net = DuelingQ(obs_dim, 3).to(device).eval()
        net.load_state_dict(torch.load(MODELS / "dqn_policy.pt", map_location=device))
    else:
        net = policy

    acts = []
    with torch.inference_mode():
        for i in range(0, len(obs), batch):
            q = net(torch.as_tensor(obs[i:i+batch], device=device, dtype=torch.float32))
            a = q.argmax(1).detach().cpu().numpy().astype(int)
            acts.append(a)
    acts = np.concatenate(acts, axis=0)
    yhat_rl_block = (acts == 2).astype(int)
    return yhat_rl_block

# ---------- Main ----------
def main():
    # Data & models
    Xtr, Xva, Xte, yva, yte = load_data()
    lr, rf, booster, policy, scripted, device = load_artifacts()

    # Build payloads for timing (rotate through K rows)
    payloads = build_payloads(Xte, booster, K=3000)

    # Single-tx callables
    fn_lr  = make_lr_fn(lr, payloads)
    fn_rf  = make_rf_fn(rf, payloads)
    fn_xgb = make_xgb_fn(booster, payloads)
    fn_rl  = make_rl_fn(policy, scripted, device, payloads)

    # -------- SYSTEM METRICS: TPS & Latency --------
    N = 5000
    results = {}
    print(f"Benchmarking {N} single-transaction calls per model (local, no HTTP)...\n")
    for name, fn in [("LR", fn_lr), ("RF", fn_rf), ("XGB", fn_xgb), ("RL", fn_rl)]:
        stats, _ = time_it(fn, N=N, warmup=50)
        results[name] = stats
        print(f"{name:3s}  TPS={stats['tps']:.1f}  p95={stats['p95_ms']:.3f}ms  "
              f"p99={stats['p99_ms']:.3f}ms  mean={stats['mean_ms']:.3f}ms")

    # Persist system metrics
    (MODELS / "latency_tps.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame(results).T.to_csv(MODELS / "latency_tps.csv")

    # -------- ACCURACY METRICS: Baselines @ ~1% FPR + RL (BLOCK) --------
    # Baseline scores
    lr_va, lr_te = lr.predict_proba(Xva)[:,1], lr.predict_proba(Xte)[:,1]
    rf_va, rf_te = rf.predict_proba(Xva)[:,1], rf.predict_proba(Xte)[:,1]
    xg_va, xg_te = booster.predict(DMatrix(Xva)), booster.predict(DMatrix(Xte))

    thr_lr  = threshold_at_fpr(yva, lr_va, 0.01)
    thr_rf  = threshold_at_fpr(yva, rf_va, 0.01)
    thr_xgb = threshold_at_fpr(yva, xg_va, 0.01)

    yhat_lr  = (lr_te  >= thr_lr ).astype(int)
    yhat_rf  = (rf_te  >= thr_rf ).astype(int)
    yhat_xgb = (xg_te >= thr_xgb).astype(int)

    # RL BLOCK-only predictions via stateless rollout
    yhat_rl_block = rl_block_predictions(policy, scripted, device, Xte, booster)

    acc = {
        "LR":  metrics(yte, yhat_lr,  lr_te),
        "RF":  metrics(yte, yhat_rf,  rf_te),
        "XGB": metrics(yte, yhat_xgb, xg_te),
        "RL":  metrics(yte, yhat_rl_block, xg_te),  # RL is a policy, not a scorer; report PR/F1; AUROC/AUPRC from XGB as teacher if you want
    }

    # Persist accuracy
    (MODELS / "latency_accuracy.json").write_text(json.dumps(acc, indent=2))
    pd.DataFrame(acc).T.to_csv(MODELS / "latency_accuracy.csv")

    # -------- VISUALS --------
    labels = ["LR","RF","XGB","RL"]

    # Latency p95
    p95_vals = [results[k]["p95_ms"] for k in labels]
    plt.figure(figsize=(7.2, 4.2))
    bars = plt.bar(labels, p95_vals, color=["#888","#888","#888","#0aa6b7"])
    plt.ylabel("Latency p95 (ms)")
    plt.title("Latency (p95) — single-transaction inference")
    for b, v in zip(bars, p95_vals):
        plt.text(b.get_x()+b.get_width()/2, v + 0.02*max(p95_vals), f"{v:.2f}", ha="center")
    plt.tight_layout()
    out_p95 = FIGS / "latency_p95_bars.png"
    plt.savefig(out_p95, dpi=200); plt.close()

    # Latency p99 (explicit, to “show clearly”)
    p99_vals = [results[k]["p99_ms"] for k in labels]
    plt.figure(figsize=(7.2, 4.2))
    bars = plt.bar(labels, p99_vals, color=["#888","#888","#888","#0aa6b7"])
    plt.ylabel("Latency p99 (ms)")
    plt.title("Latency (p99) — single-transaction inference")
    for b, v in zip(bars, p99_vals):
        plt.text(b.get_x()+b.get_width()/2, v + 0.02*max(p99_vals), f"{v:.2f}", ha="center")
    plt.tight_layout()
    out_p99 = FIGS / "latency_p99_bars.png"
    plt.savefig(out_p99, dpi=200); plt.close()

    # Throughput (TPS)
    tps_vals = [results[k]["tps"] for k in labels]
    plt.figure(figsize=(7.2, 4.2))
    bars = plt.bar(labels, tps_vals, color=["#888","#888","#888","#0aa6b7"])
    plt.ylabel("Transactions per second")
    plt.title("Throughput (TPS) — single-transaction inference")
    for b, v in zip(bars, tps_vals):
        plt.text(b.get_x()+b.get_width()/2, v + 0.02*max(tps_vals), f"{v:.0f}", ha="center")
    plt.tight_layout()
    out_tps = FIGS / "throughput_tps_bars.png"
    plt.savefig(out_tps, dpi=200); plt.close()

    # Accuracy — F1
    f1_vals = [acc[k]["F1"] for k in labels]
    plt.figure(figsize=(7.2, 4.2))
    bars = plt.bar(labels, f1_vals, color=["#888","#888","#888","#0aa6b7"])
    plt.ylabel("F1 (test)")
    plt.title("Fraud Detection Accuracy (F1) — baselines @ ~1% FPR vs RL (BLOCK)")
    for b, v in zip(bars, f1_vals):
        plt.text(b.get_x()+b.get_width()/2, v + 0.01, f"{v:.2f}", ha="center")
    plt.ylim(0, max(0.1, max(f1_vals) + 0.15))
    plt.tight_layout()
    out_f1 = FIGS / "accuracy_f1_bars.png"
    plt.savefig(out_f1, dpi=200); plt.close()

    # Console summary
    print("\n=== Saved outputs ===")
    print("System metrics (JSON/CSV):", MODELS / "latency_tps.json", ",", MODELS / "latency_tps.csv")
    print("Accuracy metrics (JSON/CSV):", MODELS / "latency_accuracy.json", ",", MODELS / "latency_accuracy.csv")
    print("Figures:")
    print(" -", out_p95)
    print(" -", out_p99)
    print(" -", out_tps)
    print(" -", out_f1)

if __name__ == "__main__":
    main()
