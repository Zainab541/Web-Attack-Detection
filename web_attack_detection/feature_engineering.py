"""
Step 2: Feature Engineering, Regression Target Rules, Leakage Control,
Stratified 80/20 Train-Test Split, Encoding & Scaling
(Project Proposal Section 4)
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple
from urllib.parse import unquote_plus

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from web_attack_detection import RANDOM_STATE

SQL_RE = re.compile(
    r"\b(select|union|insert|update|delete|drop|where|from|having|order\s+by|"
    r"exec|sleep|benchmark|into\s+outfile)\b|'or'|1\s*=\s*1|--|/\*"
)
SCRIPT_RE = re.compile(r"<\s*/?\s*script")
XSS_RE = re.compile(
    r"<\s*/?\s*script|onerror\s*=|onload\s*=|onmouseover\s*=|javascript\s*:|"
    r"alert\s*\(|document\.cookie|<\s*iframe|<\s*img|<\s*svg|style\s*="
)
TRAV_RE = re.compile(r"\.\./|\.\.\\|/etc/passwd|win\.ini|boot\.ini")
CRLF_RE = re.compile(r"\r|\n|\x00")
BAK_RE = re.compile(r"(?:~|\.bak|\.old|\.inc)$")
PARAM_NAME_RE = re.compile(r"(?:^|&)([^=&\s]+)=")

# Leakage control: withhold exact counts used to construct each regression target
SEVERITY_EXCLUDED_FEATURES = {
    "sql_keyword_count", "xss_pattern_count", "script_tag_count",
    "path_traversal_count", "crlf_or_null_count", "payload_length",
    "total_length", "content_length", "max_param_len",
}
TOKEN_COUNT_EXCLUDED_FEATURES = {
    "num_quotes", "num_semicolons", "sql_keyword_count",
    "script_tag_count", "xss_pattern_count",
}


@dataclass
class TaskSplitData:
    """Train/test matrices (unscaled for trees, scaled for linear/KNN/Poisson) for one task."""
    X_train: np.ndarray
    X_test: np.ndarray
    X_train_scaled: np.ndarray
    X_test_scaled: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    num_cols: List[str]
    scaler: StandardScaler


@dataclass
class PreprocessedBundle:
    """Shared 80/20 split outputs, transformers, and feature tables for all 3 tasks."""
    y_class_all: np.ndarray
    y_sev_all: np.ndarray
    y_tok_all: np.ndarray
    feat_df: pd.DataFrame
    idx_train: np.ndarray
    idx_test: np.ndarray
    known_normal_params: Set[str]
    ohe: OneHotEncoder
    tfidf_word: TfidfVectorizer
    tfidf_char: TfidfVectorizer
    task1_classification: TaskSplitData
    task2_severity: TaskSplitData
    task3_token_count: TaskSplitData


def _double_unquote(text: str) -> str:
    """Decode single and double URL encoding used in attack obfuscation."""
    return unquote_plus(unquote_plus(str(text)))


def _shannon_entropy(text: str) -> float:
    """Compute character-level Shannon entropy of a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _max_param_value_len(payload: str) -> int:
    """Return length of the longest parameter value in a query/POST string."""
    if not payload:
        return 0
    max_len = 0
    for part in payload.split("&"):
        val = part.split("=", 1)[1] if "=" in part else part
        if len(val) > max_len:
            max_len = len(val)
    return max_len


def _extract_param_names(payload: str) -> List[str]:
    """Extract parameter keys from a decoded query/POST payload."""
    if not payload:
        return []
    return PARAM_NAME_RE.findall(payload)


def compute_numeric_features(
    raw_uri: pd.Series,
    raw_payload: pd.Series,
    content_length: pd.Series,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Compute syntactic, entropy, and security-pattern numeric features from raw HTTP strings."""
    dec_uri = raw_uri.astype(str).apply(_double_unquote)
    dec_payload = raw_payload.astype(str).apply(_double_unquote)
    dec_full = dec_uri + " " + dec_payload
    dec_lower = dec_full.str.lower()

    feat = pd.DataFrame(index=raw_uri.index)
    feat["uri_length"] = dec_uri.str.len()
    feat["payload_length"] = dec_payload.str.len()
    feat["total_length"] = feat["uri_length"] + feat["payload_length"]
    feat["content_length"] = content_length.astype(float).values
    has_payload = dec_payload.str.len() > 0
    feat["num_params"] = np.where(has_payload, dec_payload.str.count("&") + dec_payload.str.count("="), 0)
    feat["max_param_len"] = dec_payload.apply(_max_param_value_len)
    feat["payload_entropy"] = dec_payload.apply(_shannon_entropy)
    feat["num_digits"] = dec_full.str.count(r"\d")
    feat["digit_ratio"] = feat["num_digits"] / np.maximum(feat["total_length"], 1)
    special_chars = dec_full.str.count(r"[^a-zA-Z0-9\s]")
    feat["special_char_ratio"] = special_chars / np.maximum(feat["total_length"], 1)
    feat["uppercase_count"] = dec_full.str.count(r"[A-Z]")
    feat["pct_encoded_count"] = raw_uri.astype(str).str.count("%") + raw_payload.astype(str).str.count("%")
    feat["double_encoded_count"] = raw_uri.astype(str).str.count("%25") + raw_payload.astype(str).str.count("%25")
    feat["num_slashes"] = dec_full.str.count("/")
    feat["num_dots"] = dec_full.str.count(r"\.")
    feat["num_equals"] = dec_full.str.count("=")
    feat["num_ampersands"] = dec_full.str.count("&")
    feat["num_parens"] = dec_full.str.count(r"[()]")
    feat["num_angle_brackets"] = dec_full.str.count(r"[<>]")
    feat["num_quotes"] = dec_full.str.count(r"['\"]")
    feat["num_semicolons"] = dec_full.str.count(";")
    feat["sql_keyword_count"] = dec_lower.str.count(SQL_RE)
    feat["script_tag_count"] = dec_lower.str.count(SCRIPT_RE)
    feat["xss_pattern_count"] = dec_lower.str.count(XSS_RE)
    feat["path_traversal_count"] = dec_lower.str.count(TRAV_RE)
    feat["crlf_or_null_count"] = dec_full.str.count(CRLF_RE)
    feat["has_backup_ext"] = dec_uri.str.lower().str.contains(BAK_RE).astype(int)
    return feat, dec_uri, dec_payload


def extract_features_and_targets(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, np.ndarray, np.ndarray, np.ndarray]:
    """Create syntactic/security features, unified request text, and documented targets."""
    raw_uri = df["URI"].astype(str)
    raw_payload = pd.Series(
        np.where(df["POST-Data"] != "", df["POST-Data"], df["GET-Query"]),
        index=df.index,
    ).astype(str)

    feat, dec_uri, dec_payload = compute_numeric_features(
        raw_uri, raw_payload, df["Content-Length"]
    )

    # Task 1 label: 0 = Normal (Valid), 1 = Attack (Anomalous)
    y_class = (df["Class"] == "Anomalous").astype(int).values

    # Task 2 target: weighted severity score (0-100)
    y_sev = np.clip(
        18.0 * feat["sql_keyword_count"]
        + 22.0 * feat["xss_pattern_count"]
        + 25.0 * feat["path_traversal_count"]
        + 15.0 * feat["crlf_or_null_count"]
        + np.minimum(feat["payload_length"] / 15.0, 25.0),
        0.0,
        100.0,
    ).values

    # Task 3 target: suspicious token count (>= 0)
    y_tok = (
        feat["num_quotes"]
        + feat["num_semicolons"]
        + feat["sql_keyword_count"]
        + feat["script_tag_count"]
    ).values

    full_text = df["Method"] + " " + dec_uri + " " + dec_payload
    return feat, dec_payload, full_text, y_class, y_sev, y_tok


def _assemble_task_split(
    feat: pd.DataFrame,
    num_cols: List[str],
    idx_train: np.ndarray,
    idx_test: np.ndarray,
    X_cat_tr: np.ndarray,
    X_cat_te: np.ndarray,
    X_tw_tr: np.ndarray,
    X_tw_te: np.ndarray,
    X_tc_tr: np.ndarray,
    X_tc_te: np.ndarray,
    shared_names: List[str],
    y_all: np.ndarray,
) -> TaskSplitData:
    """Assemble task matrix and fit StandardScaler on training rows only."""
    X_tr = np.hstack([feat.iloc[idx_train][num_cols].values, X_cat_tr, X_tw_tr, X_tc_tr]).astype(np.float32)
    X_te = np.hstack([feat.iloc[idx_test][num_cols].values, X_cat_te, X_tw_te, X_tc_te]).astype(np.float32)

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_sc = scaler.transform(X_te).astype(np.float32)

    return TaskSplitData(
        X_train=X_tr,
        X_test=X_te,
        X_train_scaled=X_tr_sc,
        X_test_scaled=X_te_sc,
        y_train=y_all[idx_train],
        y_test=y_all[idx_test],
        feature_names=list(num_cols) + shared_names,
        num_cols=list(num_cols),
        scaler=scaler,
    )


def prepare_splits_and_features(df_clean: pd.DataFrame) -> PreprocessedBundle:
    """Run feature engineering, stratified 80/20 split, one-hot encoding, TF-IDF, and scaling."""
    feat, dec_payload, full_text, y_class, y_sev, y_tok = extract_features_and_targets(df_clean)

    idx_train, idx_test = train_test_split(
        np.arange(len(df_clean)),
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_class,
    )

    # Train-only normal parameter vocabulary (no test leakage) to catch parameter tampering (e.g. modoA, B1A)
    normal_train_idx = idx_train[y_class[idx_train] == 0]
    known_normal_params: Set[str] = set()
    for p_str in dec_payload.iloc[normal_train_idx]:
        known_normal_params.update(_extract_param_names(p_str))

    feat["unknown_param_count"] = dec_payload.apply(
        lambda s: sum(1 for k in _extract_param_names(s) if k not in known_normal_params)
    )

    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X_cat_tr = ohe.fit_transform(df_clean.iloc[idx_train][["Method", "Host"]])
    X_cat_te = ohe.transform(df_clean.iloc[idx_test][["Method", "Host"]])
    cat_names = list(ohe.get_feature_names_out(["Method", "Host"]))

    tfidf_word = TfidfVectorizer(
        max_features=250, ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b|[<>'\";()]"
    )
    tfidf_char = TfidfVectorizer(max_features=200, analyzer="char_wb", ngram_range=(3, 4))

    X_tw_tr = tfidf_word.fit_transform(full_text.iloc[idx_train]).toarray()
    X_tw_te = tfidf_word.transform(full_text.iloc[idx_test]).toarray()
    X_tc_tr = tfidf_char.fit_transform(full_text.iloc[idx_train]).toarray()
    X_tc_te = tfidf_char.transform(full_text.iloc[idx_test]).toarray()

    shared_names = (
        cat_names
        + [f"tfidf_w_{t}" for t in tfidf_word.get_feature_names_out()]
        + [f"tfidf_c_{t}" for t in tfidf_char.get_feature_names_out()]
    )

    clf_cols = list(feat.columns)
    sev_cols = [c for c in feat.columns if c not in SEVERITY_EXCLUDED_FEATURES]
    tok_cols = [c for c in feat.columns if c not in TOKEN_COUNT_EXCLUDED_FEATURES]

    task1 = _assemble_task_split(
        feat, clf_cols, idx_train, idx_test,
        X_cat_tr, X_cat_te, X_tw_tr, X_tw_te, X_tc_tr, X_tc_te, shared_names, y_class,
    )
    task2 = _assemble_task_split(
        feat, sev_cols, idx_train, idx_test,
        X_cat_tr, X_cat_te, X_tw_tr, X_tw_te, X_tc_tr, X_tc_te, shared_names, y_sev,
    )
    task3 = _assemble_task_split(
        feat, tok_cols, idx_train, idx_test,
        X_cat_tr, X_cat_te, X_tw_tr, X_tw_te, X_tc_tr, X_tc_te, shared_names, y_tok,
    )

    return PreprocessedBundle(
        y_class_all=y_class,
        y_sev_all=y_sev,
        y_tok_all=y_tok,
        feat_df=feat,
        idx_train=idx_train,
        idx_test=idx_test,
        known_normal_params=known_normal_params,
        ohe=ohe,
        tfidf_word=tfidf_word,
        tfidf_char=tfidf_char,
        task1_classification=task1,
        task2_severity=task2,
        task3_token_count=task3,
    )


def build_batch_request_inputs(
    bundle: PreprocessedBundle,
    methods: pd.Series,
    hosts: pd.Series,
    uris: pd.Series,
    payloads: pd.Series,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Transform one or more HTTP requests into raw/scaled matrices for all 3 models."""
    content_lens = np.where(
        methods.isin(["POST", "PUT"]) & (payloads.astype(str).str.len() > 0),
        payloads.astype(str).str.len().astype(float),
        0.0,
    )
    feat_df, dec_uris, dec_payloads = compute_numeric_features(
        uris, payloads, pd.Series(content_lens, index=uris.index)
    )
    feat_df["unknown_param_count"] = dec_payloads.apply(
        lambda s: sum(1 for k in _extract_param_names(s) if k not in bundle.known_normal_params)
    )

    full_txt = methods.astype(str) + " " + dec_uris + " " + dec_payloads
    cat_df = pd.DataFrame({"Method": methods.astype(str), "Host": hosts.astype(str)})
    cat_vec = bundle.ohe.transform(cat_df)
    tw_vec = bundle.tfidf_word.transform(full_txt).toarray()
    tc_vec = bundle.tfidf_char.transform(full_txt).toarray()

    matrices: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for key, task in [
        ("task1", bundle.task1_classification),
        ("task2", bundle.task2_severity),
        ("task3", bundle.task3_token_count),
    ]:
        raw = np.hstack([feat_df[task.num_cols].values, cat_vec, tw_vec, tc_vec]).astype(np.float32)
        sc = task.scaler.transform(raw).astype(np.float32)
        matrices[key] = (raw, sc)

    return feat_df, dec_payloads, matrices


def build_single_request_inputs(
    bundle: PreprocessedBundle,
    method: str,
    host: str,
    uri: str,
    payload: str,
) -> Tuple[pd.DataFrame, str, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Transform a single HTTP request into raw/scaled matrices and decoded payload."""
    feat_df, dec_payloads, matrices = build_batch_request_inputs(
        bundle,
        pd.Series([method]),
        pd.Series([host]),
        pd.Series([uri]),
        pd.Series([payload]),
    )
    return feat_df, str(dec_payloads.iloc[0]), matrices
