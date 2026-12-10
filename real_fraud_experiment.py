#!/usr/bin/env python3
"""
Explainable fraud detection proof-of-concept (MIT 8212 seminar, Chapter 3 and 4).

What it does
------------
1. Loads the IEEE-CIS Fraud Detection data (or any CSV with a fraud label).
2. Drops features with too many missing values, encodes categories.
3. Makes a stratified 70/15/15 train/validation/test split.
4. Trains logistic regression, Random Forest and XGBoost.
   XGBoost is compared with two imbalance strategies (class weight vs SMOTE on
   training data only); the better one on the validation set is kept.
5. Picks each model's decision threshold on the validation set (best F1).
6. Reports precision, recall, F1, PR-AUC, ROC-AUC and accuracy on the test set.
7. Explains the XGBoost model with SHAP (global and local) and checks how stable
   the top features are across random seeds.

Setup (laptop or Google Colab)
------------------------------
    pip install xgboost shap imbalanced-learn scikit-learn pandas matplotlib kaggle

IEEE-CIS data: create a Kaggle account, join the competition at
https://www.kaggle.com/c/ieee-fraud-detection, then
    kaggle competitions download -c ieee-fraud-detection -p data/ieee-cis
    unzip data/ieee-cis/ieee-fraud-detection.zip -d data/ieee-cis
You need train_transaction.csv (and train_identity.csv if present) in --data-dir.

Run
---
    python fraud_experiment.py --data-dir data/ieee-cis --sample 100000   # quick first run
    python fraud_experiment.py --data-dir data/ieee-cis                   # full run

Optional second dataset (e.g. the Nigerian synthetic data), any CSV:
    python fraud_experiment.py --csv nigerian.csv --label is_fraud \
        --drop transaction_id timestamp --out results_nigerian

Everything is saved in --out (default: results/).
"""
import argparse
import json
import platform
import time
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 42

DEFAULT_XGB = dict(n_estimators=300, max_depth=6, learning_rate=0.1,
                   subsample=0.8, colsample_bytree=0.8)
SEARCH_SPACE = dict(n_estimators=[200, 400], max_depth=[4, 6, 8],
                    learning_rate=[0.05, 0.1], subsample=[0.8, 1.0],
                    colsample_bytree=[0.6, 0.8, 1.0])


# ----------------------------------------------------------------- loading
def load_ieee(data_dir):
    d = Path(data_dir)
    tx = pd.read_csv(d / "train_transaction.csv")
    ident = d / "train_identity.csv"
    if ident.exists():
        tx = tx.merge(pd.read_csv(ident), on="TransactionID", how="left")
    y = tx["isFraud"].astype(int).to_numpy()
    # TransactionDT is a time offset; dropped so the model cannot memorise time.
    X = tx.drop(columns=["isFraud", "TransactionID", "TransactionDT"])
    return X, y


def load_generic(path, label, drop):
    df = pd.read_csv(path)
    y = df[label].astype(int).to_numpy()
    X = df.drop(columns=[label] + [c for c in drop if c in df.columns])
    return X, y


def prepare(X, max_missing):
    """Drop sparse columns, turn text/category columns into numeric codes."""
    miss = X.isna().mean()
    X = X.loc[:, miss <= max_missing].copy()
    for c in X.columns:
        col = X[c]
        if pd.api.types.is_bool_dtype(col):
            X[c] = col.astype(float)
        elif not pd.api.types.is_numeric_dtype(col):
            codes = col.astype("category").cat.codes
            X[c] = codes.where(codes >= 0, np.nan)
    return X.astype(np.float32)


# ----------------------------------------------------------------- metrics
def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    return float(th[int(np.argmax(f1))])


def evaluate(name, y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(model=name, threshold=round(thr, 4),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0),
                pr_auc=average_precision_score(y, p),
                roc_auc=roc_auc_score(y, p),
                accuracy=accuracy_score(y, pred),
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))


# ------------------------------------------------------------------ models
def xgb_model(params, seed, spw):
    from xgboost import XGBClassifier
    return XGBClassifier(**params, scale_pos_weight=spw, tree_method="hist",
                         eval_metric="aucpr", random_state=seed, n_jobs=-1)


def tune_xgb(X_tr, y_tr, spw, a):
    rng_idx = np.arange(len(y_tr))
    if a.tune_rows and a.tune_rows < len(y_tr):
        rng_idx, _ = train_test_split(rng_idx, train_size=a.tune_rows,
                                      stratify=y_tr, random_state=SEED)
    search = RandomizedSearchCV(
        xgb_model({}, SEED, spw), SEARCH_SPACE, n_iter=a.n_iter,
        scoring="average_precision",
        cv=StratifiedKFold(a.cv_folds, shuffle=True, random_state=SEED),
        random_state=SEED, n_jobs=1, refit=False)
    search.fit(X_tr.iloc[rng_idx], y_tr[rng_idx])
    return search.best_params_


def fit_xgb(strategy, params, X_tr, y_tr, seed, spw):
    """Returns (model, imputer). imputer is None unless SMOTE is used."""
    if strategy == "smote":
        from imblearn.over_sampling import SMOTE
        imp = SimpleImputer(strategy="median").fit(X_tr)
        Xi = pd.DataFrame(imp.transform(X_tr), columns=X_tr.columns)
        # SMOTE touches the training data only, so nothing leaks into val/test.
        Xr, yr = SMOTE(sampling_strategy=0.2, random_state=seed).fit_resample(Xi, y_tr)
        return xgb_model(params, seed, 1.0).fit(Xr, yr), imp
    return xgb_model(params, seed, spw).fit(X_tr, y_tr), None


def to_xgb_input(imp, X):
    if imp is None:
        return X
    return pd.DataFrame(imp.transform(X), columns=X.columns, index=X.index)


# -------------------------------------------------------------------- SHAP
def shap_values_for(model, X):
    import shap
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    return sv[1] if isinstance(sv, list) else sv


def plot_case(rows, title, path):
    d = rows.reindex(rows["shap"].abs().sort_values(ascending=False).index).head(8)
    d = d.iloc[::-1]
    colors = ["tab:red" if v > 0 else "tab:blue" for v in d["shap"]]
    labels = [f"{f} = {v:.3g}" for f, v in zip(d["feature"], d["value"])]
    plt.figure(figsize=(7, 4))
    plt.barh(labels, d["shap"], color=colors)
    plt.axvline(0, color="grey", lw=0.8)
    plt.xlabel("SHAP value (red pushes towards fraud, blue away)")
    plt.title(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def explain(model, Xte, y_te, p_te, thr, out, a):
    import shap
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Xte), size=min(a.shap_rows, len(Xte)), replace=False)
    Xs = Xte.iloc[idx]
    sv = shap_values_for(model, Xs)

    mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=Xs.columns)
    mean_abs.sort_values(ascending=False).head(30).to_csv(out / "shap_top_features.csv",
                                                           header=["mean_abs_shap"])
    plt.figure()
    shap.summary_plot(sv, Xs, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(out / "shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()
    plt.figure()
    shap.summary_plot(sv, Xs, plot_type="bar", show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(out / "shap_summary_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Local explanations: two true positives, false positives, false negatives.
    pred = p_te >= thr
    groups = {"true_positive": np.where(pred & (y_te == 1))[0],
              "false_positive": np.where(pred & (y_te == 0))[0],
              "false_negative": np.where(~pred & (y_te == 1))[0]}
    picks = []
    for name, ids in groups.items():
        take = rng.choice(ids, size=min(2, len(ids)), replace=False) if len(ids) else []
        picks += [(name, int(i)) for i in take]
    records = []
    if picks:
        rows = Xte.iloc[[i for _, i in picks]]
        sv_local = shap_values_for(model, rows)
        for k, (name, i) in enumerate(picks):
            df = pd.DataFrame({"case": name, "row": i, "score": float(p_te[i]),
                               "feature": rows.columns, "value": rows.iloc[k].to_numpy(),
                               "shap": sv_local[k]})
            records.append(df)
            plot_case(df, f"{name.replace('_', ' ')} (row {i}, score {p_te[i]:.2f})",
                      out / f"shap_case_{name}_{k}.png")
    if records:
        pd.concat(records).to_csv(out / "shap_local_cases.csv", index=False)
    return Xs, mean_abs


def stability(best, strategy, X_tr, y_tr, Xs_source, idx_rows, spw, base_top, out, seeds):
    tops = {SEED: set(base_top)}
    for s in seeds:
        m, imp = fit_xgb(strategy, best, X_tr, y_tr, s, spw)
        Xs = to_xgb_input(imp, Xs_source).iloc[idx_rows]
        sv = shap_values_for(m, Xs)
        ma = pd.Series(np.abs(sv).mean(axis=0), index=Xs.columns)
        tops[s] = set(ma.sort_values(ascending=False).head(10).index)
    jac = [len(tops[x] & tops[y]) / len(tops[x] | tops[y]) for x, y in combinations(tops, 2)]
    res = dict(seeds=list(tops), mean_top10_jaccard=float(np.mean(jac)),
               top10_by_seed={str(k): sorted(v) for k, v in tops.items()})
    (out / "shap_stability.json").write_text(json.dumps(res, indent=2))
    return res


# -------------------------------------------------------------------- main
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default="data/ieee-cis")
    ap.add_argument("--csv", help="Use one generic CSV instead of IEEE-CIS")
    ap.add_argument("--label", default="isFraud", help="label column for --csv")
    ap.add_argument("--drop", nargs="*", default=[], help="columns to drop for --csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--sample", type=int, default=0, help="stratified row sample (0 = all)")
    ap.add_argument("--max-missing", type=float, default=0.40)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--n-iter", type=int, default=8)
    ap.add_argument("--tune-rows", type=int, default=100000)
    ap.add_argument("--shap-rows", type=int, default=5000)
    ap.add_argument("--rf-trees", type=int, default=100)
    ap.add_argument("--rf-depth", type=int, default=20)
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--no-smote", action="store_true")
    ap.add_argument("--no-stability", action="store_true")
    return ap.parse_args()


def main():
    a = parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    X, y = load_generic(a.csv, a.label, a.drop) if a.csv else load_ieee(a.data_dir)
    if a.sample and a.sample < len(y):
        X, _, y, _ = train_test_split(X, y, train_size=a.sample, stratify=y, random_state=SEED)
    n_raw = X.shape[1]
    X = prepare(X.reset_index(drop=True), a.max_missing)
    print(f"Rows {len(y):,} | features {n_raw} -> {X.shape[1]} after dropping >"
          f"{a.max_missing:.0%} missing | fraud rate {y.mean():.2%}")

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp,
                                              random_state=SEED)
    spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    print(f"Split: train {len(y_tr):,} | validation {len(y_va):,} | test {len(y_te):,}")

    rows, probs = [], {}

    # ---- baselines
    baselines = {
        "Logistic regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000)),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=a.rf_trees, max_depth=a.rf_depth,
                                   min_samples_leaf=2,
                                   class_weight="balanced_subsample", n_jobs=-1,
                                   random_state=SEED)),
    }
    for name, model in baselines.items():
        print(f"Training {name} ...")
        model.fit(X_tr, y_tr)
        pv, pt = model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]
        thr = best_threshold(y_va, pv)
        probs[name] = pt
        rows.append(evaluate(name, y_te, pt, thr))

    # ---- XGBoost: tune, compare imbalance strategies, keep the better one
    params = dict(DEFAULT_XGB)
    if not a.no_tune:
        print(f"Tuning XGBoost ({a.n_iter} settings x {a.cv_folds}-fold CV) ...")
        params = tune_xgb(X_tr, y_tr, spw, a)
    print("XGBoost parameters:", params)

    strategies = ["weight"]
    if not a.no_smote:
        try:
            import imblearn  # noqa: F401
            strategies.append("smote")
        except ImportError:
            print("imbalanced-learn not installed: SMOTE comparison skipped")
    comp, fitted = [], {}
    for s in strategies:
        print(f"Training XGBoost with strategy '{s}' ...")
        m, imp = fit_xgb(s, params, X_tr, y_tr, SEED, spw)
        pv = m.predict_proba(to_xgb_input(imp, X_va))[:, 1]
        fitted[s] = (m, imp)
        comp.append(dict(strategy=s, val_pr_auc=average_precision_score(y_va, pv),
                         val_best_f1=evaluate(s, y_va, pv, best_threshold(y_va, pv))["f1"]))
    pd.DataFrame(comp).round(4).to_csv(out / "strategy_comparison_validation.csv", index=False)
    strategy = max(comp, key=lambda r: r["val_pr_auc"])["strategy"]
    model, imp = fitted[strategy]
    print(f"Chosen imbalance strategy: {strategy}")

    Xva_x, Xte_x = to_xgb_input(imp, X_va), to_xgb_input(imp, X_te)
    thr = best_threshold(y_va, model.predict_proba(Xva_x)[:, 1])
    p_te = model.predict_proba(Xte_x)[:, 1]
    probs["XGBoost"] = p_te
    rows.append(evaluate("XGBoost", y_te, p_te, thr))

    res = pd.DataFrame(rows)
    res.round(4).to_csv(out / "results_table.csv", index=False)
    print("\nTest results\n", res.round(4).to_string(index=False))

    # ---- plots: PR curves and threshold trade-off
    plt.figure(figsize=(6, 4.5))
    for name, p in probs.items():
        pr, rc, _ = precision_recall_curve(y_te, p)
        plt.plot(rc, pr, label=f"{name} (PR-AUC {average_precision_score(y_te, p):.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(); plt.tight_layout()
    plt.savefig(out / "pr_curves.png", dpi=150); plt.close()

    pr, rc, th = precision_recall_curve(y_te, p_te)
    plt.figure(figsize=(6, 4.5))
    plt.plot(th, pr[:-1], label="Precision")
    plt.plot(th, rc[:-1], label="Recall")
    plt.axvline(thr, color="grey", ls="--", label=f"chosen threshold {thr:.2f}")
    plt.xlabel("Decision threshold"); plt.legend(); plt.tight_layout()
    plt.savefig(out / "threshold_tradeoff.png", dpi=150); plt.close()

    # ---- SHAP
    print("Computing SHAP explanations ...")
    Xs, mean_abs = explain(model, Xte_x, y_te, p_te, thr, out, a)
    print("Top 10 features by mean |SHAP|:\n", mean_abs.sort_values(ascending=False).head(10))
    stab = None
    if not a.no_stability:
        print("Checking stability across seeds ...")
        rng = np.random.default_rng(SEED)
        idx_rows = rng.choice(len(Xte_x), size=min(a.shap_rows, len(Xte_x)), replace=False)
        top = mean_abs.sort_values(ascending=False).head(10).index
        stab = stability(params, strategy, X_tr, y_tr, X_te, idx_rows, spw, top, out, [7, 2026])
        print(f"Mean Jaccard overlap of top-10 features across seeds: "
              f"{stab['mean_top10_jaccard']:.2f}")

    import sklearn
    info = dict(python=platform.python_version(), sklearn=sklearn.__version__,
                pandas=pd.__version__, numpy=np.__version__, args=vars(a),
                xgb_params=params, imbalance_strategy=strategy, threshold=thr,
                scale_pos_weight=spw, features_used=int(X.shape[1]),
                stability=stab, minutes=round((time.time() - t0) / 60, 1))
    for lib in ("xgboost", "shap", "imblearn"):
        try:
            info[lib] = __import__(lib).__version__
        except Exception:
            info[lib] = "not installed"
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(f"\nDone in {info['minutes']} min. Files saved in: {out.resolve()}")


if __name__ == "__main__":
    main()
