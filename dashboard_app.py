"""
Web Attack Detection — Interactive Multi-Dashboard Streamlit App

Tabs:
  1. Request Prediction (Live HTTP Request Analyzer & Feature Audit)
  2. Attack Classification (Normal vs Attack Model Evaluation)
  3. Severity & Token Regression (Attack Severity & Suspicious Token Count)
  4. Risk Triage & Explorer (Combined Policy & CSIC 2010 Dataset Explorer)
  5. About & Limitations

Run:
    python -m streamlit run dashboard_app.py
    """

import os
import warnings
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from web_attack_detection.attack_classification import train_and_evaluate_classifiers
from web_attack_detection.dashboard_charts import (
    build_classification_bars_fig,
    build_confusion_matrix_fig,
    build_dataset_balance_fig,
    build_feature_importance_fig,
    build_pred_vs_actual_fig,
    build_regression_metric_bars,
    build_residuals_fig,
    build_roc_curves_fig,
    build_triage_and_agreement_figs,
)
from web_attack_detection.data_loading_and_cleaning import (
    clean_and_deduplicate,
    load_csic_dataset,
    summarize_regression_targets,
)
from web_attack_detection.feature_engineering import (
    _extract_param_names,
    build_batch_request_inputs,
    build_single_request_inputs,
    prepare_splits_and_features,
)
from web_attack_detection.severity_and_token_regression import train_and_evaluate_regressors

warnings.filterwarnings("ignore")

DATA_PATH = os.path.join("data", "csic_final.csv")

st.set_page_config(
    page_title="Web Attack Detection — CSIC 2010",
    page_icon="🛡️",
    layout="wide",
)

# Dark-mode styling with clean metric cards, subtle borders, and tab polish
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.4rem;
        border-bottom: 1px solid #2a2e39;
    }
    .stTabs [data-baseweb="tab"] {
        padding-top: 0.65rem;
        padding-bottom: 0.75rem;
        font-size: 0.96rem;
        font-weight: 500;
    }
    div[data-testid="stMetric"] {
        background-color: #161920;
        border: 1px solid #272c38;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2.0rem;
        font-weight: 650;
    }
    .hero-sub {
        color: #9ca3af;
        font-size: 0.95rem;
        margin-top: -0.6rem;
        margin-bottom: 1rem;
    }
    .triage-pill {
        display: inline-block;
        padding: 0.28rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.04em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_and_train_all():
    """Load CSIC 2010 once, preprocess with leakage control, and fit all models."""
    with st.status("Loading CSIC 2010 & initializing models (first load ~2 min, then cached)...", expanded=True) as status:
        st.write("1/4 Loading & deduplicating CSIC 2010 HTTP requests...")
        df_raw = load_csic_dataset(DATA_PATH)
        df_clean = clean_and_deduplicate(df_raw)

        st.write("2/4 Extracting request features, targets & TF-IDF vectors...")
        bundle = prepare_splits_and_features(df_clean)
        target_diag = summarize_regression_targets(bundle.y_sev_all, bundle.y_tok_all)

        st.write("3/4 Fitting attack classification models...")
        clf_df, clf_preds, clf_probs, clf_models = train_and_evaluate_classifiers(
            bundle.task1_classification, fast_mode=True
        )

        st.write("4/4 Fitting severity & suspicious token regression models...")
        sev_df, sev_preds, sev_models = train_and_evaluate_regressors(
            bundle.task2_severity, task_label="Severity", clip_max=100.0, include_poisson=False, fast_mode=True
        )
        tok_df, tok_preds, tok_models = train_and_evaluate_regressors(
            bundle.task3_token_count, task_label="TokenCount", clip_max=None, include_poisson=True, fast_mode=True
        )
        status.update(label="Models ready!", state="complete", expanded=False)

    train_feats = bundle.feat_df.iloc[bundle.idx_train].copy()
    train_feats["Class"] = np.where(bundle.y_class_all[bundle.idx_train] == 1, "Attack", "Normal")
    avg_by_class = train_feats.groupby("Class").mean().round(2)

    return {
        "df_raw": df_raw,
        "df_clean": df_clean,
        "bundle": bundle,
        "target_diag": target_diag,
        "clf_df": clf_df,
        "clf_preds": clf_preds,
        "clf_probs": clf_probs,
        "clf_models": clf_models,
        "sev_df": sev_df,
        "sev_preds": sev_preds,
        "sev_models": sev_models,
        "tok_df": tok_df,
        "tok_preds": tok_preds,
        "tok_models": tok_models,
        "avg_by_class": avg_by_class,
    }


def _preset_samples(df_clean: pd.DataFrame, bundle) -> Dict[str, dict]:
    """Curated held-out test HTTP samples plus an editable custom template."""
    test_df = df_clean.iloc[bundle.idx_test].copy()
    test_df["payload"] = np.where(test_df["POST-Data"] != "", test_df["POST-Data"], test_df["GET-Query"])

    presets: Dict[str, dict] = {}
    valid_row = test_df[test_df["Class"] == "Valid"].iloc[0]
    presets["Normal Request (Valid Shopping Cart)"] = {
        "method": valid_row["Method"], "host": valid_row["Host"],
        "uri": valid_row["URI"], "payload": valid_row["payload"], "true_label": "Valid (Normal)",
    }

    sqli = test_df[(test_df["Class"] == "Anomalous") & (test_df["payload"].str.contains("DROP|SELECT|OR", case=False, regex=True))]
    if len(sqli) > 0:
        r = sqli.iloc[0]
        presets["SQL Injection Attack (Test Sample)"] = {
            "method": r["Method"], "host": r["Host"], "uri": r["URI"],
            "payload": r["payload"], "true_label": "Anomalous (Attack)",
        }

    xss = test_df[(test_df["Class"] == "Anomalous") & (test_df["payload"].str.contains("script|alert", case=False, regex=True))]
    if len(xss) > 0:
        r = xss.iloc[0]
        presets["XSS Script Attack (Test Sample)"] = {
            "method": r["Method"], "host": r["Host"], "uri": r["URI"],
            "payload": r["payload"], "true_label": "Anomalous (Attack)",
        }

    crlf = test_df[(test_df["Class"] == "Anomalous") & (test_df["payload"].str.contains("Set-cookie|%0D%0A", case=False, regex=True))]
    if len(crlf) > 0:
        r = crlf.iloc[0]
        presets["CRLF Injection Attack (Test Sample)"] = {
            "method": r["Method"], "host": r["Host"], "uri": r["URI"],
            "payload": r["payload"], "true_label": "Anomalous (Attack)",
        }

    presets["Custom HTTP Request (Edit Below)"] = {
        "method": "GET", "host": "localhost:8080",
        "uri": "/tienda1/publico/anadir.jsp",
        "payload": "id=2&nombre=Jam%F3n&cantidad='; DROP TABLE usuarios;--",
        "true_label": "Custom Input",
    }
    return presets


def _parse_raw_http(raw_text: str) -> dict:
    """Parse a pasted raw HTTP request block into Method, Host, URI, and Payload."""
    lines = [ln.rstrip("\r") for ln in raw_text.strip().splitlines()]
    method, uri, host, payload = "GET", "/tienda1/index.jsp", "localhost:8080", ""
    if not lines:
        return {"method": method, "host": host, "uri": uri, "payload": payload}

    first_parts = lines[0].split()
    if len(first_parts) >= 2 and first_parts[0].upper() in ("GET", "POST", "PUT"):
        method = first_parts[0].upper()
        full_uri = first_parts[1]
        if "?" in full_uri:
            uri, payload = full_uri.split("?", 1)
        else:
            uri = full_uri

    body_start = None
    for idx, ln in enumerate(lines[1:], start=1):
        if ln.strip() == "":
            body_start = idx + 1
            break
        if ln.lower().startswith("host:"):
            parsed_host = ln.split(":", 1)[1].strip()
            if parsed_host in ("localhost:8080", "localhost:9090"):
                host = parsed_host

    if body_start is not None and body_start < len(lines):
        body = "\n".join(lines[body_start:]).strip()
        if body:
            payload = body

    return {"method": method, "host": host, "uri": uri, "payload": payload}


def _explain_request_signals(feat_row: pd.DataFrame, dec_payload: str, known_params: set) -> list[str]:
    """Generate concise human-readable explanations for suspicious request signals."""
    signals = []
    if feat_row["sql_keyword_count"].iloc[0] > 0:
        signals.append(f"SQL injection keywords detected ({int(feat_row['sql_keyword_count'].iloc[0])})")
    if feat_row["xss_pattern_count"].iloc[0] > 0:
        signals.append(f"XSS / script patterns detected ({int(feat_row['xss_pattern_count'].iloc[0])})")
    if feat_row["path_traversal_count"].iloc[0] > 0:
        signals.append(f"Path traversal pattern detected ({int(feat_row['path_traversal_count'].iloc[0])})")
    if feat_row["crlf_or_null_count"].iloc[0] > 0:
        signals.append("CRLF header injection or null byte detected")
    if feat_row["double_encoded_count"].iloc[0] > 0:
        signals.append(f"Double URL encoding (`%25`) evasion pattern ({int(feat_row['double_encoded_count'].iloc[0])})")
    if feat_row["unknown_param_count"].iloc[0] > 0:
        unknowns = [p for p in _extract_param_names(dec_payload) if p not in known_params]
        signals.append(f"Unrecognized parameter name(s) (possible tampering): `{', '.join(unknowns[:4])}`")
    if feat_row["max_param_len"].iloc[0] > 80:
        signals.append(f"Unusually long parameter value ({int(feat_row['max_param_len'].iloc[0])} chars)")
    if feat_row["num_quotes"].iloc[0] + feat_row["num_semicolons"].iloc[0] > 0:
        signals.append(f"Suspicious syntax tokens (quotes={int(feat_row['num_quotes'].iloc[0])}, semicolons={int(feat_row['num_semicolons'].iloc[0])})")
    if feat_row["has_backup_ext"].iloc[0] == 1:
        signals.append("Backup/hidden file extension requested (`~`, `.bak`, `.old`, `.inc`)")
    return signals


def render_prediction_tab(state: dict) -> None:
    """Tab 1: Interactive HTTP Request Analyzer."""
    bundle = state["bundle"]
    presets = _preset_samples(state["df_clean"], bundle)

    st.subheader("Analyze an HTTP Request")
    preset_name = st.selectbox("Select sample request (held-out test set or custom)", list(presets.keys()))
    preset = presets[preset_name]

    with st.expander("Paste a raw HTTP request (optional auto-fill)"):
        raw_http_input = st.text_area(
            "Raw HTTP request text",
            placeholder="POST /tienda1/publico/pagar.jsp HTTP/1.1\nHost: localhost:8080\n\nmodoA=insertar&precio=100/",
            height=110,
        )
        if st.button("Parse & analyze raw HTTP"):
            parsed = _parse_raw_http(raw_http_input)
            st.session_state["last_pred_request"] = {
                **parsed,
                "clf_choice": st.session_state.get("last_pred_request", {}).get("clf_choice", "Random Forest"),
            }

    with st.form("request_prediction_form"):
        c1, c2, c3 = st.columns([1.0, 1.0, 2.0])
        with c1:
            method = st.selectbox(
                "HTTP Method", ["GET", "POST", "PUT"],
                index=["GET", "POST", "PUT"].index(preset["method"]),
                key=f"method_{preset_name}",
            )
        with c2:
            host = st.selectbox(
                "Host", ["localhost:8080", "localhost:9090"],
                index=["localhost:8080", "localhost:9090"].index(preset["host"]),
                key=f"host_{preset_name}",
            )
        with c3:
            clf_choice = st.selectbox(
                "Classifier model",
                ["Random Forest", "Logistic Regression", "Decision Tree", "K-Nearest Neighbors"],
                index=0,
            )

        u_col, p_col = st.columns(2)
        with u_col:
            uri = st.text_input("URI Path", value=preset["uri"], key=f"uri_{preset_name}")
        with p_col:
            payload = st.text_input("Query String / POST Payload", value=preset["payload"], key=f"payload_{preset_name}")

        st.caption(f"Source tag: `{preset['true_label']}` — Click **Generate prediction** to run Classification, Severity, and Token Count models.")
        submitted = st.form_submit_button("Generate prediction", type="primary")

    if submitted or "last_pred_request" not in st.session_state:
        st.session_state["last_pred_request"] = {
            "method": method, "host": host, "uri": uri, "payload": payload, "clf_choice": clf_choice,
        }

    req = st.session_state["last_pred_request"]
    feat_row, dec_payload, mats = build_single_request_inputs(
        bundle, req["method"], req["host"], req["uri"], req["payload"]
    )
    X1_raw, X1_sc = mats["task1"]
    X2_raw, _ = mats["task2"]
    X3_raw, X3_sc = mats["task3"]

    clf_model = state["clf_models"][req["clf_choice"]]
    X1_in = X1_sc if req["clf_choice"] in ("Logistic Regression", "K-Nearest Neighbors") else X1_raw
    prob_normal, prob_attack = clf_model.predict_proba(X1_in)[0]

    pred_severity = float(np.clip(state["sev_models"]["Random Forest Regressor"].predict(X2_raw)[0], 0.0, 100.0))
    pred_tokens_rf = float(np.clip(state["tok_models"]["Random Forest Regressor"].predict(X3_raw)[0], 0.0, None))
    pred_tokens_pois = float(np.clip(state["tok_models"]["Poisson Regressor"].predict(X3_sc)[0], 0.0, None))

    if prob_attack >= 0.70 or pred_severity >= 40.0:
        triage_label, pill_bg, pill_fg = "BLOCK", "rgba(255, 75, 75, 0.20)", "#ff6b6b"
    elif prob_attack >= 0.40 or pred_severity >= 20.0:
        triage_label, pill_bg, pill_fg = "FLAG FOR REVIEW", "rgba(255, 184, 77, 0.20)", "#ffb84d"
    else:
        triage_label, pill_bg, pill_fg = "ALLOW", "rgba(46, 204, 113, 0.20)", "#2ecc71"

    st.markdown(
        f"### `{req['method']} {req['uri']}` &nbsp; "
        f"<span class='triage-pill' style='background:{pill_bg}; color:{pill_fg};'>{triage_label}</span>",
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Attack Probability", f"{prob_attack * 100:.1f}%")
    m2.metric("Normal Probability", f"{prob_normal * 100:.1f}%")
    m3.metric("Recommended Action", triage_label)

    r1, r2, r3 = st.columns(3)
    r1.metric("Predicted Severity (0–100)", f"{pred_severity:.2f}")
    r2.metric("Suspicious Tokens (Random Forest)", f"{pred_tokens_rf:.2f}")
    r3.metric("Suspicious Tokens (Poisson)", f"{pred_tokens_pois:.2f}")

    signals = _explain_request_signals(feat_row, dec_payload, bundle.known_normal_params)
    if signals:
        st.info("**Key Risk Signals Detected:**\n" + "\n".join(f"- {s}" for s in signals))
    else:
        st.success("**No explicit injection/tampering signatures detected** — request scored purely on structural & TF-IDF patterns.")

    st.subheader("What the Models Looked At (Extracted Request Features)")
    avg_df = state["avg_by_class"]
    inspect_cols = [
        ("uri_length", "URI length (chars)"),
        ("payload_length", "Payload length (chars)"),
        ("num_params", "Number of parameters"),
        ("unknown_param_count", "Unknown parameter names"),
        ("max_param_len", "Max parameter value length"),
        ("payload_entropy", "Payload Shannon entropy"),
        ("special_char_ratio", "Special-character ratio"),
        ("pct_encoded_count", "URL-encoded chars (%)"),
        ("double_encoded_count", "Double-encoded patterns (%25)"),
        ("num_quotes", "Quotes (' and \")"),
        ("num_semicolons", "Semicolons (;)"),
        ("sql_keyword_count", "SQL injection keywords"),
        ("xss_pattern_count", "XSS / script patterns"),
        ("path_traversal_count", "Path traversal patterns (../)"),
        ("crlf_or_null_count", "CRLF / Null byte injections"),
    ]
    rows = [
        {
            "Feature": label,
            "This Request": round(float(feat_row[col].iloc[0]), 3),
            "Normal Avg (Train)": float(avg_df.loc["Normal", col]),
            "Attack Avg (Train)": float(avg_df.loc["Attack", col]),
        }
        for col, label in inspect_cols
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_classification_tab(state: dict) -> None:
    """Tab 2: HTTP Attack Classification Dashboard."""
    clf_df = state["clf_df"]
    y_test = state["bundle"].task1_classification.y_test
    preds = state["clf_preds"]
    probs = state["clf_probs"]
    rf_clf = state["clf_models"]["Random Forest"]
    feat_names = state["bundle"].task1_classification.feature_names

    st.subheader("HTTP Attack Classification (Normal vs Attack)")
    best_row = clf_df.sort_values("Test F1", ascending=False).iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Classifier", best_row["Model"])
    k2.metric("Test Accuracy", f"{best_row['Test Accuracy'] * 100:.2f}%")
    k3.metric("Attack Recall", f"{best_row['Test Recall'] * 100:.2f}%")
    k4.metric("F1 / ROC-AUC", f"{best_row['Test F1']:.3f} / {best_row['ROC-AUC']:.3f}")

    st.markdown("#### Model Comparison (Held-Out Test Set)")
    st.dataframe(clf_df.round(4), width="stretch", hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        sel_model = st.selectbox("Select classifier for Confusion Matrix", list(preds.keys()), index=2)
        fig_cm = build_confusion_matrix_fig(y_test, preds[sel_model], sel_model)
        st.pyplot(fig_cm, width="stretch")
        plt.close(fig_cm)

    with c_right:
        fig_roc = build_roc_curves_fig(y_test, probs)
        st.pyplot(fig_roc, width="stretch")
        plt.close(fig_roc)

    b_left, b_right = st.columns(2)
    with b_left:
        fig_bar = build_classification_bars_fig(clf_df)
        st.pyplot(fig_bar, width="stretch")
        plt.close(fig_bar)

    with b_right:
        fig_imp = build_feature_importance_fig(rf_clf.feature_importances_, feat_names, top_n=15)
        st.pyplot(fig_imp, width="stretch")
        plt.close(fig_imp)


def render_regression_tab(state: dict) -> None:
    """Tab 3: Attack Severity & Suspicious Token Count Regression Dashboard."""
    st.subheader("Attack Severity & Suspicious Token Regression")
    target_pick = st.radio(
        "Select regression target",
        ["Attack Severity Score (0–100)", "Suspicious Token Count (≥ 0)"],
        horizontal=True,
    )

    if target_pick.startswith("Attack Severity"):
        res_df = state["sev_df"]
        preds = state["sev_preds"]
        y_test = state["bundle"].task2_severity.y_test
        target_label = "Severity (0–100)"
    else:
        res_df = state["tok_df"]
        preds = state["tok_preds"]
        y_test = state["bundle"].task3_token_count.y_test
        target_label = "Suspicious Token Count"

    best_row = res_df.sort_values("Test RMSE").iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Regressor", best_row["Model"])
    k2.metric("Test RMSE", f"{best_row['Test RMSE']:.4f}")
    k3.metric("Test MAE", f"{best_row['Test MAE']:.4f}")
    k4.metric("Test R²", f"{best_row['Test R2']:.4f}")

    st.markdown(f"#### {target_pick} — Model Evaluation")
    st.dataframe(res_df.round(4), width="stretch", hide_index=True)

    sel_reg = st.selectbox("Select regressor for diagnostic plots", list(preds.keys()), index=min(1, len(preds) - 1))
    y_p = preds[sel_reg]

    c1, c2 = st.columns(2)
    with c1:
        fig_sc = build_pred_vs_actual_fig(y_test, y_p, sel_reg, target_label)
        st.pyplot(fig_sc, width="stretch")
        plt.close(fig_sc)
    with c2:
        fig_res = build_residuals_fig(y_test, y_p, sel_reg, target_label)
        st.pyplot(fig_res, width="stretch")
        plt.close(fig_res)

    fig_err, fig_r2 = build_regression_metric_bars(res_df)
    m1, m2 = st.columns(2)
    with m1:
        st.pyplot(fig_err, width="stretch")
        plt.close(fig_err)
    with m2:
        st.pyplot(fig_r2, width="stretch")
        plt.close(fig_r2)


def render_triage_and_explorer_tab(state: dict) -> None:
    """Tab 4: Risk Triage Policy & CSIC 2010 Dataset Explorer."""
    bundle = state["bundle"]
    df_clean = state["df_clean"]
    df_raw = state["df_raw"]

    st.subheader("Risk Triage Policy & CSIC 2010 Explorer")
    s1, s2 = st.columns(2)
    with s1:
        block_prob = st.slider("Block threshold: Attack Probability >=", 0.50, 0.95, 0.70, 0.05)
        block_sev = st.slider("Block threshold: Severity Score >=", 25.0, 80.0, 40.0, 5.0)
    with s2:
        flag_prob = st.slider("Flag threshold: Attack Probability >=", 0.20, 0.65, 0.40, 0.05)
        flag_sev = st.slider("Flag threshold: Severity Score >=", 10.0, 35.0, 20.0, 5.0)

    y_true = bundle.task1_classification.y_test
    clf_pred = state["clf_preds"]["Random Forest"]
    clf_prob = state["clf_probs"]["Random Forest"]
    sev_pred = state["sev_preds"]["Random Forest Regressor"]

    triage = np.where(
        (clf_prob >= block_prob) | (sev_pred >= block_sev), "Block",
        np.where((clf_prob >= flag_prob) | (sev_pred >= flag_sev), "Flag for Review", "Allow"),
    )
    outcomes = np.where(
        (y_true == 1) & (clf_pred == 1), "TP (Attack Caught)",
        np.where((y_true == 1) & (clf_pred == 0), "FN (Attack Missed)",
        np.where((y_true == 0) & (clf_pred == 1), "FP (False Alarm)", "TN (Normal Allowed)")),
    )
    combo_df = pd.DataFrame({
        "Actual_Label": np.where(y_true == 1, "Anomalous", "Valid"),
        "Pred_Attack_Prob": clf_prob,
        "Pred_Severity": sev_pred,
        "Triage_Decision": triage,
        "Clf_Outcome": outcomes,
    })

    triage_summary = (
        combo_df.groupby("Triage_Decision")
        .agg(
            Requests=("Actual_Label", "count"),
            Actual_Attacks=("Actual_Label", lambda s: int((s == "Anomalous").sum())),
            Attack_Rate_Pct=("Actual_Label", lambda s: round((s == "Anomalous").mean() * 100, 2)),
            Mean_Pred_Severity=("Pred_Severity", lambda s: round(s.mean(), 2)),
        )
        .reindex(["Block", "Flag for Review", "Allow"])
    )
    st.markdown("#### Three-Tier Security Triage Summary (Test Set)")
    st.dataframe(triage_summary, width="stretch")

    fig_t, fig_a = build_triage_and_agreement_figs(combo_df)
    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(fig_t, width="stretch")
        plt.close(fig_t)
    with c2:
        st.pyplot(fig_a, width="stretch")
        plt.close(fig_a)

    st.divider()
    st.markdown("#### CSIC 2010 Dataset Distribution & Request Explorer")
    fig_bal = build_dataset_balance_fig(df_raw, df_clean)
    st.pyplot(fig_bal, width="stretch")
    plt.close(fig_bal)

    f1, f2 = st.columns(2)
    with f1:
        cls_filter = st.multiselect("Filter by Class", ["Valid", "Anomalous"], default=["Valid", "Anomalous"])
    with f2:
        meth_filter = st.multiselect("Filter by HTTP Method", ["GET", "POST", "PUT"], default=["GET", "POST", "PUT"])

    filtered = df_clean[df_clean["Class"].isin(cls_filter) & df_clean["Method"].isin(meth_filter)]
    st.caption(f"Showing first 100 of {len(filtered):,} deduplicated requests (raw dataset: {len(df_raw):,} rows).")
    st.dataframe(
        filtered[["Class", "Method", "Host", "URI", "GET-Query", "POST-Data"]].head(100),
        width="stretch", hide_index=True,
    )

    st.divider()
    st.markdown("#### Batch HTTP Request Scoring (CSV Upload & Export)")
    st.caption("Upload a CSV with columns `Method`, `URI`, and optional `Host`, `Payload` (or `POST-Data` / `GET-Query`).")
    uploaded = st.file_uploader("Upload HTTP requests CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        if "Method" not in batch_df.columns or "URI" not in batch_df.columns:
            st.error("CSV must contain at least `Method` and `URI` columns.")
        else:
            b_methods = batch_df["Method"].fillna("GET").astype(str)
            b_hosts = batch_df["Host"].fillna("localhost:8080").astype(str) if "Host" in batch_df.columns else pd.Series(["localhost:8080"] * len(batch_df))
            b_uris = batch_df["URI"].fillna("/").astype(str)
            if "Payload" in batch_df.columns:
                b_payloads = batch_df["Payload"].fillna("").astype(str)
            elif "POST-Data" in batch_df.columns and "GET-Query" in batch_df.columns:
                b_payloads = pd.Series(
                    np.where(batch_df["POST-Data"].fillna("") != "", batch_df["POST-Data"].fillna(""), batch_df["GET-Query"].fillna("")),
                    index=batch_df.index,
                ).astype(str)
            else:
                b_payloads = pd.Series([""] * len(batch_df))

            _, _, b_mats = build_batch_request_inputs(bundle, b_methods, b_hosts, b_uris, b_payloads)
            rf_clf = state["clf_models"]["Random Forest"]
            b_probs = rf_clf.predict_proba(b_mats["task1"][0])[:, 1]
            b_sev = np.clip(state["sev_models"]["Random Forest Regressor"].predict(b_mats["task2"][0]), 0.0, 100.0)
            b_tok = np.clip(state["tok_models"]["Random Forest Regressor"].predict(b_mats["task3"][0]), 0.0, None)
            b_action = np.where(
                (b_probs >= block_prob) | (b_sev >= block_sev), "Block",
                np.where((b_probs >= flag_prob) | (b_sev >= flag_sev), "Flag for Review", "Allow"),
            )

            out_df = batch_df.copy()
            out_df["Predicted_Label"] = np.where(b_probs >= 0.5, "Anomalous", "Valid")
            out_df["Attack_Probability"] = np.round(b_probs, 4)
            out_df["Predicted_Severity"] = np.round(b_sev, 2)
            out_df["Predicted_Tokens"] = np.round(b_tok, 2)
            out_df["Triage_Action"] = b_action

            st.dataframe(out_df.head(50), width="stretch", hide_index=True)
            st.download_button(
                "Download Scored CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="scored_http_requests.csv",
                mime="text/csv",
            )


def render_about_tab(state: dict) -> None:
    """Tab 5: Project Overview, Methodology & Limitations."""
    st.subheader("Web Attack Detection — Project Overview & Limitations")
    st.markdown(
        """
        **Course:** Machine Learning Fundamentals (Section BCS-6B)  
        **Submitted to:** Ma'am Sania Umer  
        **Team:** Zainab Fatima (`SP24-BCS-082`), Zainab Naseer (`SP24-BCS-083`), Alia Arshad (`SP24-BCS-066`)

        ### Core Modeling Objectives
        1. **HTTP Attack Classification (`Normal` vs `Attack`):** Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors, and unsupervised Isolation Forest.
        2. **Attack Severity Regression (`0–100`):** Linear Regression and Random Forest Regressor predicting a continuous severity score.
        3. **Suspicious Token Count Regression (`≥ 0`):** Linear Regression, Random Forest Regressor, and Poisson Regressor predicting counts of quotes, semicolons, SQL keywords, and `<script>` tags.

        ### Data Cleaning & Leakage Control
        - **Duplicate Removal Before Split:** Ignoring unique `JSESSIONID` cookies revealed 35,479 duplicate requests; deduplication reduced the dataset from `61,065` to `25,586` unique requests so identical requests never span train and test splits.
        - **Strict Leakage Control:** Exact counts used in the severity or token-count formulas are excluded from that regression model's input features, and the binary attack label is never provided to regressors.
        - **Train-Only Fitting:** `OneHotEncoder`, `TfidfVectorizer` (word & char n-grams), and `StandardScaler` are fitted strictly on the 80% training split.

        ### Regression Target Summary
        """
    )
    st.dataframe(state["target_diag"], width="stretch")
    st.markdown(
        """
        ### Limitations & Future Work
        - **Single Older Web Application:** CSIC 2010 captures simulated traffic on one mock e-commerce server (`localhost:8080`), so modern JSON/GraphQL APIs and newer attack payloads differ.
        - **Rule-Derived Regression Targets:** Severity scores and token counts are computed using documented heuristic rules rather than expert analyst labels.
        """
    )


def main() -> None:
    st.title("🛡️ Web Attack Detection")
    st.markdown(
        "<div class='hero-sub'>CSIC 2010 HTTP Anomaly Classification, Attack Severity Scoring & Suspicious Token Estimation</div>",
        unsafe_allow_html=True,
    )
    state = load_and_train_all()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🛡️ Request prediction",
        "📊 Attack classification",
        "📈 Severity & token regression",
        "🚦 Risk triage & explorer",
        "ℹ️ About & limitations",
    ])

    with tab1:
        render_prediction_tab(state)
    with tab2:
        render_classification_tab(state)
    with tab3:
        render_regression_tab(state)
    with tab4:
        render_triage_and_explorer_tab(state)
    with tab5:
        render_about_tab(state)


if __name__ == "__main__":
    main()
