import json, os, subprocess, sys
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

st.set_page_config(page_title="SentinelGuard", page_icon="🛡️", layout="wide")

if not os.path.exists("models/best_model.joblib"):          # first run on a fresh server
    with st.spinner("Training model for the first time (about a minute)..."):
        subprocess.run([sys.executable, "train.py"], check=True)


@st.cache_resource
def load():
    return joblib.load("models/best_model.joblib"), joblib.load("models/meta.joblib")


model, meta = load()
metrics = json.load(open("reports/metrics.json"))
best = metrics["best_model"]
res = metrics["results"][best]
pre, clf = model.named_steps["pre"], model.named_steps["clf"]

st.sidebar.title("🛡️ SentinelGuard")
page = st.sidebar.radio("Go to", ["Overview", "Score a transaction", "Model comparison", "Threshold lab", "Explainability"])

if page == "Overview":
    st.title("SentinelGuard - Real-Time Banking Fraud Intelligence")
    st.write("An explainable fraud-scoring system for a digital bank where fewer than 2% of transactions are fraudulent. "
             "It flags suspicious transactions in milliseconds, explains every decision with SHAP, and lets analysts "
             "tune the fraud-vs-false-alarm trade-off with a cost-based threshold.")
    t = res["at_best_threshold"]
    c = st.columns(4)
    c[0].metric("Fraud recall", f"{t['recall']:.1%}", help="Target > 80%")
    c[1].metric("False positive rate", f"{t['false_positive_rate']:.1%}", help="Target < 5%")
    c[2].metric("PR-AUC", res["pr_auc"])
    c[3].metric("Latency / txn", f"{res['inference_ms_per_txn']:.2f} ms", help="Target < 100 ms")
    st.caption(f"Best model: **{best}** | decision threshold {meta['threshold']:.2f} | "
               f"{metrics['n_rows']:,} transactions, {metrics['fraud_rate']:.2%} fraud")
    st.image("reports/pr_curves.png", width=520)

elif page == "Score a transaction":
    st.title("Score a transaction")
    a, b, c = st.columns(3)
    amount = a.number_input("Amount", 1.0, 100000.0, 250.0)
    hour = a.slider("Hour of day", 0, 23, 14)
    ttype = a.selectbox("Transaction type", ["pos", "online", "atm", "transfer"])
    merch = b.selectbox("Merchant category", ["grocery", "fuel", "electronics", "travel", "restaurant", "gaming", "jewellery"])
    country = b.selectbox("Country", ["IN", "US", "UK", "AE", "NG", "RU"])
    age = b.number_input("Account age (days)", 5, 3650, 900)
    dev = c.slider("Device risk score", 0.0, 1.0, 0.2)
    ip = c.slider("IP risk score", 0.0, 1.0, 0.2)
    cnt = c.slider("Transactions in last 24h", 0, 20, 2)
    row = pd.DataFrame([dict(amount=amount, hour=hour, device_risk_score=dev, ip_risk_score=ip, account_age_days=age,
                             txn_count_24h=cnt, transaction_type=ttype, merchant_category=merch, country=country)])
    p = float(model.predict_proba(row)[0, 1])
    flag = p >= meta["threshold"]
    (st.error if flag else st.success)(f"{'🚨 FLAGGED AS SUSPICIOUS' if flag else '✅ Looks legitimate'} - fraud probability {p:.1%} "
                                       f"(threshold {meta['threshold']:.0%})")
    X = pre.transform(row); X = X.toarray() if hasattr(X, "toarray") else X
    sv = shap.TreeExplainer(clf).shap_values(X)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
    contrib = pd.Series(sv[0], index=meta["feature_names"])
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:8][::-1]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(top.index, top.values, color=["#d62728" if v > 0 else "#2ca02c" for v in top.values])
    ax.set_title("Why this score? (red pushes toward fraud, green away)"); ax.set_xlabel("SHAP value")
    st.pyplot(fig)

elif page == "Model comparison":
    st.title("Model comparison (held-out test set)")
    rows = []
    for n, r in metrics["results"].items():
        t = r.get("at_best_threshold", {})
        rows.append({"Model": n, "ROC-AUC": r["roc_auc"], "PR-AUC": r["pr_auc"], "Recall": t.get("recall"),
                     "Precision": t.get("precision"), "False pos. rate": t.get("false_positive_rate"), "Total cost": t.get("cost")})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.info("Accuracy is useless here: predicting 'not fraud' every time is 98.5% accurate. "
            "We compare models with PR-AUC, recall and false positive rate instead.")
    st.image("reports/pr_curves.png", width=560)

elif page == "Threshold lab":
    st.title("Cost-sensitive threshold lab")
    st.write("Missing a fraud costs far more than a false alarm. Move the sliders to see the best operating point.")
    c1, c2 = st.columns(2)
    cfn = c1.slider("Cost of a missed fraud", 10, 1000, int(meta["cost_fn"]))
    cfp = c2.slider("Cost of a false alarm", 1, 100, int(meta["cost_fp"]))
    df = pd.read_csv("data/transactions.csv").sample(30000, random_state=1)
    y = df.pop("is_fraud").values
    p = model.predict_proba(df[meta["NUM"] + meta["CAT"]])[:, 1]
    ts = np.linspace(0.02, 0.98, 97)
    cost = [(((p < t) & (y == 1)).sum() * cfn + ((p >= t) & (y == 0)).sum() * cfp) for t in ts]
    bt = ts[int(np.argmin(cost))]
    pred = p >= bt
    st.metric("Best threshold", f"{bt:.2f}")
    d = st.columns(3)
    d[0].metric("Fraud caught", f"{(pred & (y == 1)).sum() / (y == 1).sum():.1%}")
    d[1].metric("False alarms", f"{(pred & (y == 0)).sum() / (y == 0).sum():.2%}")
    d[2].metric("Total cost", f"{min(cost):,.0f}")
    st.line_chart(pd.DataFrame({"threshold": ts, "total cost": cost}).set_index("threshold"))

else:
    st.title("Explainability")
    st.write("SHAP shows which features drive the model's fraud decisions overall - needed for compliance (e.g. PSD2).")
    st.image("reports/shap_summary.png", width=620)
    imp = pd.Series(meta["importance"]).sort_values(ascending=False)[:10][::-1]
    st.bar_chart(imp)
