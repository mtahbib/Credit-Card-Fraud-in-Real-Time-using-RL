# src/kappa_advanced.py
# Agreement metrics (Cohen's Kappa and MCC) at ~1% FPR + RL (BLOCK-only)
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, cohen_kappa_score, matthews_corrcoef

from src.data_loader import chrono_split
from src.features import add_derived

import joblib
from xgboost import Booster, DMatrix
import torch

ROOT   = Path(__file__).resolve().parents[1]
DATA   = ROOT / "data" / "creditcard.csv"
MODELS = ROOT / "models"
FIGS   = MODELS / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

# ------------------------- helpers -------------------------
def threshold_at_fpr(y_true, scores, target_fpr=0.01):
    fpr, tpr, thr = roc_curve(y_true, scores)
    i = int(np.argmin(np.abs(fpr - target_fpr)))
    return float(thr[i])

def kappa(y_true, y_pred): return float(cohen_kappa_score(y_true, y_pred))
def mcc(y_true, y_pred):   return float(matthews_corrcoef(y_true, y_pred))

def try_load_rl_policy():
    """Return (policy, scripted:bool, device) or (None, False, device) if absent."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ts = MODELS / "dqn_policy.ts"
    pt = MODELS / "dqn_policy.pt"
    if ts.exists():
        return torch.jit.load(str(ts), map_location=device).eval(), True, device
    if pt.exists():
        from src.rl_train_dqn import DuelingQ
        net = DuelingQ(1, 3).to(device).eval()
        net.load_state_dict(torch.load(pt, map_location=device))
        return net, False, device
    return None, False, device

# ------------------------- main -------------------------
def main():
    # ---------- Data ----------
    df = pd.read_csv(DATA)
    sp = chrono_split(df)
    Xtr = add_derived(sp.X_train); Xva = add_derived(sp.X_val); Xte = add_derived(sp.X_test)
    yva = sp.y_val.values.astype(int)
    yte = sp.y_test.values.astype(int)

    # ---------- Baselines ----------
    lr = joblib.load(MODELS / "lr.joblib")
    rf = joblib.load(MODELS / "rf.joblib")
    booster = Booster(); booster.load_model(str(MODELS / "xgb_base.json"))

    lr_va  = lr.predict_proba(Xva)[:,1];   lr_te  = lr.predict_proba(Xte)[:,1]
    rf_va  = rf.predict_proba(Xva)[:,1];   rf_te  = rf.predict_proba(Xte)[:,1]
    xgb_va = booster.predict(DMatrix(Xva)); xgb_te = booster.predict(DMatrix(Xte))

    thr_lr  = threshold_at_fpr(yva, lr_va, 0.01)
    thr_rf  = threshold_at_fpr(yva, rf_va, 0.01)
    thr_xgb = threshold_at_fpr(yva, xgb_va, 0.01)

    yhat_lr   = (lr_te  >= thr_lr ).astype(int)
    yhat_rf   = (rf_te  >= thr_rf ).astype(int)
    yhat_xgb  = (xgb_te >= thr_xgb).astype(int)

    # ---------- RL (BLOCK-only) ----------
    policy, scripted, device = try_load_rl_policy()
    has_rl = policy is not None
    if has_rl:
        xgb_scores_te = booster.predict(DMatrix(Xte)).astype(np.float32)
        base = Xte.values.astype(np.float32)
        ones = np.ones((len(Xte), 1), dtype=np.float32)
        obs_te = np.concatenate([base, xgb_scores_te.reshape(-1,1), ones], axis=1)

        if not scripted and isinstance(policy, torch.nn.Module):
            from src.rl_train_dqn import DuelingQ
            obs_dim = obs_te.shape[1]
            policy = DuelingQ(obs_dim, 3).to(device).eval()
            policy.load_state_dict(torch.load(MODELS / "dqn_policy.pt", map_location=device))

        acts = []
        with torch.inference_mode():
            for i in range(0, len(obs_te), 2048):
                batch = torch.as_tensor(obs_te[i:i+2048], device=device, dtype=torch.float32)
                q = policy(batch)
                a = q.argmax(dim=1).detach().cpu().numpy().astype(int)
                acts.append(a)
        acts = np.concatenate(acts, axis=0)
        yhat_rl_block = (acts == 2).astype(int)
    else:
        yhat_rl_block = None
        print("[WARN] RL policy not found; computing baselines only.")

    # ---------- Metrics ----------
    kappa_vals = {
        "LogReg": kappa(yte, yhat_lr),
        "RandomForest": kappa(yte, yhat_rf),
        "XGBoost": kappa(yte, yhat_xgb),
    }
    mcc_vals = {
        "LogReg": mcc(yte, yhat_lr),
        "RandomForest": mcc(yte, yhat_rf),
        "XGBoost": mcc(yte, yhat_xgb),
    }
    if has_rl:
        kappa_vals["RL (BLOCK)"] = kappa(yte, yhat_rl_block)
        mcc_vals["RL (BLOCK)"]   = mcc(yte, yhat_rl_block)

    results = {
        "thresholds_val_FPR1pct": {"LogReg": thr_lr, "RandomForest": thr_rf, "XGBoost": thr_xgb},
        "kappa_at_valFPR1pct": kappa_vals,
        "mcc_at_valFPR1pct": mcc_vals,
    }

    # ---------- Print summary ----------
    print("\n=== Agreement Metrics (Test) at ~1% FPR (val thresholds) ===")
    print("Kappa:")
    for k,v in kappa_vals.items():
        print(f"  • {k:14s}= {v:.3f}")
    print("MCC:")
    for k,v in mcc_vals.items():
        print(f"  • {k:14s}= {v:.3f}")

    # ---------- Save tables ----------
    pd.DataFrame([kappa_vals]).to_csv(MODELS / "kappa_at_valFPR1pct.csv", index=False)
    pd.DataFrame([mcc_vals]).to_csv(MODELS / "mcc_at_valFPR1pct.csv", index=False)
    (MODELS / "agreement_metrics.json").write_text(json.dumps(results, indent=2))

    # ---------- Visuals ----------
    labels_k = list(kappa_vals.keys())
    vals_k   = [kappa_vals[k] for k in labels_k]
    colors   = ["#888888"] * len(labels_k)
    if has_rl: colors[-1] = "#0aa6b7"

    plt.figure(figsize=(7.6, 4.2))
    bars = plt.bar(labels_k, vals_k, color=colors)
    plt.axhline(0, color="black", linestyle="--", linewidth=1)
    plt.ylabel("Cohen's Kappa (test)")
    plt.title("Figure 4.10 — Cohen's Kappa at ~1% FPR")
    for b, v in zip(bars, vals_k):
        plt.text(b.get_x()+b.get_width()/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    plt.ylim(0, max(0.05, max(vals_k) + 0.10))
    plt.tight_layout()
    fig_k = FIGS / "figure_4_10_kappa.png"
    plt.savefig(fig_k, dpi=200); plt.close()

    labels_m = list(mcc_vals.keys())
    vals_m   = [mcc_vals[k] for k in labels_m]
    colors_m = ["#888888"] * len(labels_m)
    if has_rl: colors_m[-1] = "#0aa6b7"

    plt.figure(figsize=(7.6, 4.2))
    bars = plt.bar(labels_m, vals_m, color=colors_m)
    plt.axhline(0, color="black", linestyle="--", linewidth=1)
    plt.ylabel("Matthews Correlation Coefficient (test)")
    plt.title("Figure 4.11 — MCC at ~1% FPR")
    for b, v in zip(bars, vals_m):
        plt.text(b.get_x()+b.get_width()/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    plt.ylim(0, max(0.05, max(vals_m) + 0.10))
    plt.tight_layout()
    fig_m = FIGS / "figure_4_11_mcc.png"
    plt.savefig(fig_m, dpi=200); plt.close()

    print(f"\nSaved plots:\n  - {fig_k}\n  - {fig_m}")
    print(f"CSV/JSON saved under: {MODELS.resolve()}")

if __name__ == "__main__":
    main()
