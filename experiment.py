"""

Software System for Anomaly Detection in IoT Sensor Data Streams
Rolling Z-score vs Isolation Forest vs Ensemble on NAB (real data).

"""
import json
import os
import sys
import urllib.request
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, roc_curve

# ----------------------------- parameters -----------------------------
RANDOM_STATE = 42
WINDOW_SIZE = 100
ZSCORE_THRESHOLD = 3.0
ENSEMBLE_ALPHA = 0.5            # weight of Z-score in the ensemble
TRAIN_FRAC, CAL_FRAC = 0.5, 0.2  # remaining 0.3 = test
LOWER_Q, UPPER_Q = 0.01, 0.99
WINDOW_SIZES = [50, 100, 200]
ALPHAS = [0.25, 0.50, 0.75]
DATASETS = [
    "realKnownCause/machine_temperature_system_failure.csv",
    "realKnownCause/ambient_temperature_system_failure.csv",
]
RAW = "https://raw.githubusercontent.com/numenta/NAB/master/"
LABELS_REL = "labels/combined_windows.json"
FIG_DIR = "figures"
METHODS = ["Z-SCORE", "ISOLATION FOREST", "ENSEMBLE"]
COLORS = {"Z-SCORE": "#1f77b4", "ISOLATION FOREST": "#2ca02c", "ENSEMBLE": "#d62728"}


# ----------------------------- data loading ---------------------------
def get_file(rel, nab_dir):
    """Find file locally (nab_dir/rel, nab_dir/data/rel, nab_dir/basename) or download it."""
    base = os.path.basename(rel)
    cands = []
    if nab_dir:
        cands += [os.path.join(nab_dir, rel), os.path.join(nab_dir, "data", rel),
                  os.path.join(nab_dir, base)]
    cands += [os.path.join("nab_data", rel)]
    for c in cands:
        if os.path.isfile(c):
            return c
    dst = os.path.join("nab_data", rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = RAW + ("data/" + rel if not rel.startswith("labels/") else rel)
    urllib.request.urlretrieve(url, dst)
    return dst


def load_dataset(rel, nab_dir, all_windows):
    df = pd.read_csv(get_file(rel, nab_dir))
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    n_raw = len(df)
    n_missing = int(df["value"].isna().sum())
    n_dup = int(df.duplicated(subset="timestamp").sum())
    df = df.sort_values("timestamp").drop_duplicates(subset="timestamp", keep="first")
    df = df.dropna(subset=["value"]).reset_index(drop=True)
    wins = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in all_windows[rel]]
    y = np.zeros(len(df), dtype=int)
    for a, b in wins:
        y[((df["timestamp"] >= a) & (df["timestamp"] <= b)).values] = 1
    info = dict(rows_raw=n_raw, missing=n_missing, duplicates=n_dup, rows_used=len(df))
    return df, y, wins, info


# ----------------------------- streaming features ---------------------
def stream_features(values, w):
    """Process observations one by one. Window = previous w values only (current excluded).
    Columns: value, prev_mean, prev_std, diff, abs_diff, zscore. NaN during warm-up."""
    n = len(values)
    out = np.full((n, 6), np.nan)
    buf = deque(maxlen=w)
    prev = None
    for i in range(n):
        v = values[i]
        if len(buf) == w and prev is not None:
            arr = np.fromiter(buf, dtype=float, count=w)
            m, s = arr.mean(), arr.std()
            d = v - prev
            out[i] = [v, m, s, d, abs(d), abs(v - m) / max(s, 1e-6)]
        buf.append(v)
        prev = v
    return out


# ----------------------------- thresholds / metrics -------------------
def select_threshold(cal_scores, cal_y):
    """Max-F1 threshold on calibration data. If calibration has no anomalies -> 99th percentile."""
    if cal_y.sum() == 0:
        return float(np.quantile(cal_scores, 0.99)), "fallback_q99 (no calibration anomalies)"
    cands = np.unique(np.quantile(cal_scores, np.linspace(0.5, 0.999, 300)))
    best_f1, best_t = -1.0, cands[0]
    for t in cands:
        p = cal_scores > t
        tp = int((p & (cal_y == 1)).sum()); fp = int((p & (cal_y == 0)).sum())
        fn = int((~p & (cal_y == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, "max_F1_on_calibration"


def safe_auc(y, s):
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def point_metrics(y, s, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return dict(precision=prec, recall=rec, f1=f1, auc=safe_auc(y, s), tp=tp, fp=fp, tn=tn, fn=fn, fpr=fpr)


def window_metrics(ts_test, pred, wins):
    """Windows overlapping the test segment. Delay = observations from the start of the
    (test-truncated) window to the first detection. Missed windows get no delay."""
    n_w, det, delays = 0, 0, []
    for a, b in wins:
        idx = np.where(((ts_test >= a) & (ts_test <= b)).values)[0]
        if len(idx) == 0:
            continue
        n_w += 1
        hit = np.where(pred[idx] == 1)[0]
        if len(hit):
            det += 1
            delays.append(int(hit[0]))
    return dict(windows=n_w, detected=det, missed=n_w - det,
                mean_delay=float(np.mean(delays)) if delays else None,
                median_delay=float(np.median(delays)) if delays else None)


# ----------------------------- one experiment run ---------------------
def normalize(x, cal):
    lo, hi = np.quantile(cal, LOWER_Q), np.quantile(cal, UPPER_Q)
    return np.clip((x - lo) / max(hi - lo, 1e-12), 0.0, 1.0)


def run(df, y, wins, w, alphas):
    n = len(df)
    i_tr, i_cal = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + CAL_FRAC))
    feats = stream_features(df["value"].values.astype(float), w)
    valid = ~np.isnan(feats).any(axis=1)
    idx = np.arange(n)
    tr = idx[(idx < i_tr) & valid]
    cal = idx[(idx >= i_tr) & (idx < i_cal) & valid]
    te = idx[(idx >= i_cal) & valid]

    model = IsolationForest(n_estimators=100, max_samples="auto", contamination="auto",
                            random_state=RANDOM_STATE)
    model.fit(feats[tr, :5])                                   # training data only
    iso = np.full(n, np.nan)
    iso[valid] = -model.score_samples(feats[valid, :5])        # higher = more anomalous
    z = feats[:, 5]

    nz_cal, ni_cal = normalize(z[cal], z[cal]), normalize(iso[cal], iso[cal])
    nz_te, ni_te = normalize(z[te], z[cal]), normalize(iso[te], iso[cal])  # calibration quantiles only

    results = {}
    for alpha in alphas:
        ens_cal = alpha * nz_cal + (1 - alpha) * ni_cal
        ens_te = alpha * nz_te + (1 - alpha) * ni_te
        sc = {"Z-SCORE": (z[cal], z[te], ZSCORE_THRESHOLD, "fixed (spec)"),
              "ISOLATION FOREST": (iso[cal], iso[te], None, None),
              "ENSEMBLE": (ens_cal, ens_te, None, None)}
        res = {}
        for m, (sc_cal, sc_te, thr, how) in sc.items():
            if thr is None:
                thr, how = select_threshold(sc_cal, y[cal])
            pred = (sc_te > thr).astype(int)
            met = point_metrics(y[te], sc_te, pred)
            met.update(window_metrics(df["timestamp"].iloc[te], pred, wins))
            met.update(threshold=thr, threshold_how=how, scores=sc_te, pred=pred)
            res[m] = met
        results[alpha] = res
    ctx = dict(te=te, tr=tr, cal=cal, i_tr=i_tr, i_cal=i_cal, y_cal_pos=int(y[cal].sum()),
               y_te_pos=int(y[te].sum()), n_tr=len(tr), n_cal=len(cal), n_te=len(te))
    return results, ctx


# ----------------------------- figures --------------------------------
def shade(ax, wins, label=True):
    for k, (a, b) in enumerate(wins):
        ax.axvspan(a, b, color="orange", alpha=0.3, label="Anomaly window" if (k == 0 and label) else None)


def make_figures(name, df, wins, y, res, ctx):
    ts, v, te = df["timestamp"], df["value"], ctx["te"]
    tag = os.path.basename(name).replace(".csv", "")
    os.makedirs(FIG_DIR, exist_ok=True)
    kw = dict(dpi=300, bbox_inches="tight")

    # 1. Ground truth
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(ts, v, lw=0.6, color="black", label="Sensor value")
    shade(ax, wins)
    for i, lab in [(ctx["i_tr"], "train | calibration"), (ctx["i_cal"], "calibration | test")]:
        ax.axvline(ts.iloc[i], color="gray", ls="--", lw=1)
        ax.text(ts.iloc[i], ax.get_ylim()[1], lab, rotation=90, va="top", ha="right", fontsize=8)
    ax.set(title=f"Ground truth: {tag}", xlabel="Time", ylabel="Sensor value")
    ax.legend(loc="lower left"); fig.autofmt_xdate()
    fig.savefig(f"{FIG_DIR}/{tag}_1_ground_truth.png", **kw); plt.close(fig)

    # 2. Detection results (test segment)
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    tt, vt = ts.iloc[te], v.iloc[te]
    axes[0].plot(tt, vt, lw=0.6, color="black"); shade(axes[0], wins)
    axes[0].set(title=f"Detection results (test segment): {tag}", ylabel="Ground truth")
    for ax, m in zip(axes[1:], METHODS):
        p = res[m]["pred"] == 1
        ax.plot(tt, vt, lw=0.5, color="lightgray")
        ax.scatter(tt[p], vt[p], s=6, color=COLORS[m], label=f"{m} detections ({int(p.sum())})")
        shade(ax, wins, label=False); ax.set_ylabel(m.title()); ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time"); fig.autofmt_xdate()
    fig.savefig(f"{FIG_DIR}/{tag}_2_detection_results.png", **kw); plt.close(fig)

    # 3. Anomaly scores + thresholds
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for ax, m in zip(axes, METHODS):
        ax.plot(tt, res[m]["scores"], lw=0.5, color=COLORS[m], label=f"{m} score")
        ax.axhline(res[m]["threshold"], color="black", ls="--", label=f"Threshold = {res[m]['threshold']:.3f}")
        shade(ax, wins, label=False); ax.set_ylabel("Anomaly score"); ax.legend(loc="upper right", fontsize=8)
    axes[0].set_title(f"Anomaly scores and thresholds (test segment): {tag}")
    axes[-1].set_xlabel("Time"); fig.autofmt_xdate()
    fig.savefig(f"{FIG_DIR}/{tag}_3_anomaly_scores.png", **kw); plt.close(fig)

    # 5. ROC curves
    fig, ax = plt.subplots(figsize=(6, 5.5))
    if len(np.unique(y[te])) == 2:
        for m in METHODS:
            fpr, tpr, _ = roc_curve(y[te], res[m]["scores"])
            ax.plot(fpr, tpr, color=COLORS[m], label=f"{m} (AUC = {res[m]['auc']:.3f})")
    else:
        ax.text(0.5, 0.5, "ROC-AUC: N/A\n(one class in test data)", ha="center")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Chance")
    ax.set(title=f"ROC curves: {tag}", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right")
    fig.savefig(f"{FIG_DIR}/{tag}_5_roc_curves.png", **kw); plt.close(fig)

    # 6. Confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, m in zip(axes, METHODS):
        r = res[m]; cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(cm, cmap="Blues")
        for (i, j), val in np.ndenumerate(cm):
            ax.text(j, i, str(val), ha="center", va="center", fontsize=12,
                    color="white" if val > cm.max() / 2 else "black")
        ax.set(title=m.title(), xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Actual",
               xticklabels=["Normal", "Anomaly"], yticklabels=["Normal", "Anomaly"])
    fig.suptitle(f"Confusion matrices: {tag}")
    fig.savefig(f"{FIG_DIR}/{tag}_6_confusion_matrices.png", **kw); plt.close(fig)


def f1_figure(all_res):
    names = [os.path.basename(k).replace(".csv", "") for k in all_res]
    x = np.arange(len(names)); wd = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, m in enumerate(METHODS):
        vals = [all_res[d][m]["f1"] for d in all_res]
        bars = ax.bar(x + (k - 1) * wd, vals, wd, color=COLORS[m], label=m.title())
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set(title="F1-score comparison (test data)", ylabel="F1-score", xticks=x, ylim=(0, 1.05))
    ax.set_xticklabels(names, fontsize=9); ax.set_xlabel("Dataset"); ax.legend()
    fig.savefig(f"{FIG_DIR}/4_f1_comparison.png", dpi=300, bbox_inches="tight"); plt.close(fig)


# ----------------------------- results text ---------------------------
def fmt(x, nd=4):
    return "N/A" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main():
    nab_dir = sys.argv[1] if len(sys.argv) > 1 else None
    print("Loading dataset...")
    all_windows = json.load(open(get_file(LABELS_REL, nab_dir)))

    out = [f"PARAMETERS: window={WINDOW_SIZE}, z_threshold={ZSCORE_THRESHOLD}, alpha={ENSEMBLE_ALPHA}, "
           f"split={TRAIN_FRAC}/{CAL_FRAC}/{round(1 - TRAIN_FRAC - CAL_FRAC, 2)}, seed={RANDOM_STATE}",
           "Detection delay: observations from start of window (truncated to test segment) to first detection; missed windows excluded.",
           "Z-score threshold fixed at spec value; Isolation Forest / Ensemble thresholds: max-F1 on calibration "
           "(fallback: 99th percentile of calibration scores if calibration has no anomalies).", ""]
    summary, sens_w, sens_a, base_res = [], [], [], {}

    for rel in DATASETS:
        name = os.path.basename(rel).replace(".csv", "")
        print(f"Preprocessing {name}...")
        df, y, wins, info = load_dataset(rel, nab_dir, all_windows)
        print("Training Isolation Forest...")
        print("Running Z-score...\nRunning Isolation Forest...\nRunning Ensemble...")
        results, ctx = run(df, y, wins, WINDOW_SIZE, sorted(set(ALPHAS + [ENSEMBLE_ALPHA])))
        res = results[ENSEMBLE_ALPHA]
        base_res[rel] = res
        print("Calculating metrics...")
        out += [f"DATASET: {name}",
                f"Rows raw/used: {info['rows_raw']}/{info['rows_used']}; missing values removed: {info['missing']}; "
                f"duplicate timestamps removed: {info['duplicates']}",
                f"Train/Calibration/Test observations (after warm-up): {ctx['n_tr']}/{ctx['n_cal']}/{ctx['n_te']}; "
                f"anomalous points in calibration/test: {ctx['y_cal_pos']}/{ctx['y_te_pos']}", ""]
        for m in METHODS:
            r = res[m]
            out += [f"METHOD: {m}", f"Threshold: {fmt(r['threshold'], 6)} [{r['threshold_how']}]",
                    f"Precision: {fmt(r['precision'])}", f"Recall: {fmt(r['recall'])}", f"F1: {fmt(r['f1'])}",
                    f"ROC-AUC: {fmt(r['auc'])}", f"TP: {r['tp']}", f"FP: {r['fp']}", f"TN: {r['tn']}", f"FN: {r['fn']}",
                    f"False Positive Rate: {fmt(r['fpr'])}", f"Anomaly Windows: {r['windows']}",
                    f"Detected Windows: {r['detected']}", f"Missed Windows: {r['missed']}",
                    f"Mean Detection Delay: {fmt(r['mean_delay'], 2)}",
                    f"Median Detection Delay: {fmt(r['median_delay'], 2)}", ""]
            summary.append(f"{name} | {m} | {fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r['f1'])} | {fmt(r['auc'])}")
        for a in ALPHAS:
            e = results[a]["ENSEMBLE"]
            sens_a.append(f"{name} | alpha={a:.2f} | F1={fmt(e['f1'])} | ROC-AUC={fmt(e['auc'])}")
        for w in WINDOW_SIZES:
            print(f"Sensitivity: window={w} ({name})")
            rw, _ = run(df, y, wins, w, [ENSEMBLE_ALPHA])
            for m in METHODS:
                r = rw[ENSEMBLE_ALPHA][m]
                sens_w.append(f"{name} | window={w} | {m} | F1={fmt(r['f1'])} | ROC-AUC={fmt(r['auc'])}")
        print("Generating figures...")
        make_figures(rel, df, wins, y, res, ctx)

    f1_figure(base_res)
    out += ["SUMMARY TABLE", "Dataset | Method | Precision | Recall | F1 | ROC-AUC"] + summary
    out += ["", "SENSITIVITY ANALYSIS: WINDOW SIZE (alpha=%.2f)" % ENSEMBLE_ALPHA,
            "Dataset | Window | Method | F1 | ROC-AUC"] + sens_w
    out += ["", f"SENSITIVITY ANALYSIS: ENSEMBLE ALPHA (window={WINDOW_SIZE})",
            "Dataset | Alpha (Z-score weight) | F1 | ROC-AUC"] + sens_a
    print("Saving results...")
    with open("results.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
