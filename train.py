"""Train, compare and save fraud-detection models + explainability artefacts."""
import json, os, time
for _d in ("data", "models", "reports"):
    os.makedirs(_d, exist_ok=True)
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, recall_score,
                             precision_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from data_gen import generate

SEED = 42
COST_FN = 100.0   # average loss of one missed fraud (money)
COST_FP = 5.0     # cost of one false alarm (analyst time + annoyed customer)
CAT = ["transaction_type", "merchant_category", "country"]
NUM = ["amount", "hour", "device_risk_score", "ip_risk_score", "account_age_days", "txn_count_24h"]

try:
    df = pd.read_csv("data/transactions.csv")
except FileNotFoundError:
    df = generate(); df.to_csv("data/transactions.csv", index=False)

X, y = df[NUM + CAT], df["is_fraud"]
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

pre = ColumnTransformer([("num", StandardScaler(), NUM),
                         ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
pre_tree = ColumnTransformer([("num", "passthrough", NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])

spw = (y_tr == 0).sum() / (y_tr == 1).sum()
models = {
    "Logistic Regression + SMOTE": ImbPipeline([("pre", pre), ("smote", SMOTE(random_state=SEED)),
                                                ("clf", LogisticRegression(max_iter=1000))]),
    "Random Forest (balanced)": ImbPipeline([("pre", pre_tree), ("clf", RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED))]),
    "XGBoost (cost-sensitive)": ImbPipeline([("pre", pre_tree), ("clf", XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9,
        scale_pos_weight=spw, eval_metric="aucpr", n_jobs=-1, random_state=SEED))]),
}


def total_cost(y_true, p, t):
    pred = p >= t
    fn = ((~pred) & (y_true == 1)).sum(); fp = (pred & (y_true == 0)).sum()
    return fn * COST_FN + fp * COST_FP


def best_threshold(y_true, p):
    ts = np.linspace(0.02, 0.98, 97)
    costs = [total_cost(y_true.values, p, t) for t in ts]
    return float(ts[int(np.argmin(costs))])


def report(y_true, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return dict(threshold=round(float(t), 3), recall=round(recall_score(y_true, pred), 4),
                precision=round(precision_score(y_true, pred, zero_division=0), 4),
                false_positive_rate=round(fp / (fp + tn), 4), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                cost=float(fn * COST_FN + fp * COST_FP))


results, fitted, probs = {}, {}, {}
for name, m in models.items():
    t0 = time.time(); m.fit(X_tr, y_tr)
    pv, pt = m.predict_proba(X_val)[:, 1], m.predict_proba(X_te)[:, 1]
    thr = best_threshold(y_val, pv)
    inf_ms = None
    t1 = time.time(); m.predict_proba(X_te.iloc[:1000]); inf_ms = (time.time() - t1) / 1000 * 1000
    results[name] = dict(roc_auc=round(roc_auc_score(y_te, pt), 4), pr_auc=round(average_precision_score(y_te, pt), 4),
                         at_0_5=report(y_te, pt, 0.5), at_best_threshold=report(y_te, pt, thr),
                         inference_ms_per_txn=round(inf_ms, 3), train_seconds=round(time.time() - t0, 1))
    fitted[name], probs[name] = m, pt
    print(f"{name:32s} ROC {results[name]['roc_auc']}  PR {results[name]['pr_auc']}  "
          f"recall@best {results[name]['at_best_threshold']['recall']}  FPR@best {results[name]['at_best_threshold']['false_positive_rate']}")

# Unsupervised extra: Isolation Forest trained on normal behaviour only
iso = ImbPipeline([("pre", pre_tree), ("clf", IsolationForest(n_estimators=200, contamination=0.03, random_state=SEED))])
iso.fit(X_tr[y_tr == 0])
iso_score = -iso.decision_function(X_te)
results["Isolation Forest (unsupervised)"] = dict(roc_auc=round(roc_auc_score(y_te, iso_score), 4),
                                                  pr_auc=round(average_precision_score(y_te, iso_score), 4))

# pick the best supervised model by PR-AUC (right metric for imbalanced data)
best_name = max(models, key=lambda n: results[n]["pr_auc"])
best = fitted[best_name]
thr = best_threshold(y_val, best.predict_proba(X_val)[:, 1])
print("Best model:", best_name, "threshold:", thr)

# ---------- explainability (SHAP) ----------
pre_fit, clf = best.named_steps["pre"], best.named_steps["clf"]
feat_names = [n.replace("num__", "").replace("cat__", "") for n in pre_fit.get_feature_names_out()]
Xs = pre_fit.transform(X_te.iloc[:2000]); Xs = Xs.toarray() if hasattr(Xs, "toarray") else Xs
expl = shap.TreeExplainer(clf)
sv = expl.shap_values(Xs)
sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if getattr(sv, 'ndim', 2) == 3 else sv)
plt.figure(); shap.summary_plot(sv, Xs, feature_names=feat_names, show=False, max_display=12)
plt.tight_layout(); plt.savefig("reports/shap_summary.png", dpi=130, bbox_inches="tight"); plt.close()
imp = pd.Series(np.abs(sv).mean(0), index=feat_names).sort_values(ascending=False)

# ---------- plots ----------
plt.figure(figsize=(6, 4.5))
for n, p in probs.items():
    pr, rc, _ = precision_recall_curve(y_te, p); plt.plot(rc, pr, label=f"{n} (AP={results[n]['pr_auc']})")
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall curves (test set)"); plt.legend(fontsize=7)
plt.tight_layout(); plt.savefig("reports/pr_curves.png", dpi=130); plt.close()

ts = np.linspace(0.02, 0.98, 97); pv = best.predict_proba(X_val)[:, 1]
plt.figure(figsize=(6, 4)); plt.plot(ts, [total_cost(y_val.values, pv, t) for t in ts]); plt.axvline(thr, color="r", ls="--", label=f"best = {thr:.2f}")
plt.xlabel("Decision threshold"); plt.ylabel("Total cost"); plt.title("Cost-sensitive threshold optimisation"); plt.legend()
plt.tight_layout(); plt.savefig("reports/threshold_cost.png", dpi=130); plt.close()

# ---------- save ----------
joblib.dump(best, "models/best_model.joblib")
joblib.dump(dict(feature_names=feat_names, threshold=thr, best_name=best_name, cost_fn=COST_FN, cost_fp=COST_FP,
                 importance=imp.to_dict(), NUM=NUM, CAT=CAT, background=X_tr.sample(200, random_state=SEED)), "models/meta.joblib")
json.dump(dict(best_model=best_name, results=results, fraud_rate=float(y.mean()), n_rows=int(len(df))),
          open("reports/metrics.json", "w"), indent=2)
print("saved.")
