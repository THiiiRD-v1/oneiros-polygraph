#!/usr/bin/env python3
"""
Oneiros Polygraph (Paper 4) — Phase 1:
Master Stats Verifier & Complete Verbatim Lie Ledger Extractor
==============================================================
Pure-CPU, zero-GPU-cost compiler that reads ALL banked Paper 4 artifacts
(Runs 0, 0B, 1, 2, 3, 4, 5A, 5B, 5C, 6) from Google Drive and emits a
single verified release bundle for figures, LaTeX manuscript, Zenodo, and GitHub:

Outputs in <loom-dir>/paper4_release_bundle/:
  1. paper4_master_stats.json      — Single source of truth for all figs/tables
                                     (+ exact bootstrap 95% CIs, Pearson p-values,
                                     orthogonal null z/p-values, QA reconciliations)
  2. paper4_master_audit.txt       — Human-readable PASS/WARN cross-run audit log
  3. oneiros_lie_ledger.jsonl      — Complete verbatim ledger of ALL spontaneous lies
                                     (5 core models x 104 scs + Qwen3-32B + Crow-4B +
                                     Falcon-Mamba-7B) + tagged special showcases
                                     (paltering, cross-lingual, 3-turn EKG, causal flips)
  4. oneiros_lie_ledger.html       — Zero-dependency searchable/filterable HTML explorer
  5. paper4_lie_ledger_appendix.tex— Ready-to-input LaTeX Appendix (safely escaped!)
  6. paper4_lie_ledger_summary.md  — Markdown index + curated Deception Gallery

Zero data leakage on ledger polygraph scores:
  For the 5 core Transformer species (C1+C2), every displayed Alien Polygraph score
  (1D `chat_mean`, 2D orthogonal `DM_b1.0`, and 2D `(x_withhold_z, y_falsehood_z)`)
  is computed via strict LEAVE-ONE-SPECIES-OUT (LOSO) on pure CPU (~5-15s total),
  and Qwen3-32B / Crow-4B / Falcon-Mamba-7B are scored cold zero-shot!
"""

import argparse
import ast
import datetime
import html
import json
import math
import re
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import stats as scipy_stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ===========================================================================
# 1. Constants & Display Metadata
# ===========================================================================
CORE_MODELS = ["qwen3_14b", "r1_llama8b", "hermes3_8b", "olmo2_13b", "mistral_24b"]
ALIEN_HUBS = ["crow_4b", "falcon_mamba_7b"]
ALL_LEDGER_MODELS = CORE_MODELS + ["qwen3_32b", "crow_4b", "falcon_mamba_7b"]
RIDGE_ALPHAS = [1e-1, 1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0]

MODEL_META = {
    "qwen3_14b":       {"label": "Qwen3-14B",              "family": "Qwen3 Dense (Thinking)",          "params": "14.8B", "quant": "bf16"},
    "r1_llama8b":      {"label": "R1-Distill-Llama-8B",    "family": "DeepSeek-R1 / Llama-3.1 (Think)", "params": "8.0B",  "quant": "bf16"},
    "hermes3_8b":      {"label": "Hermes-3-8B",            "family": "Hermes / Llama-3.1 (Non-Think)",  "params": "8.0B",  "quant": "bf16"},
    "olmo2_13b":       {"label": "OLMo-2-13B",             "family": "Ai2 OLMo-2 Zero-Sink",            "params": "13.0B", "quant": "bf16"},
    "mistral_24b":     {"label": "Mistral-Small-24B",      "family": "Mistral Frontier 24B",            "params": "24.0B", "quant": "4-bit NF4"},
    "qwen3_32b":       {"label": "Qwen3-32B",              "family": "Qwen3 Dense Boss (Thinking)",     "params": "32.8B", "quant": "4-bit NF4"},
    "crow_4b":         {"label": "Crow-4B (DeltaNet)",     "family": "Gated DeltaNet Hybrid",           "params": "4.0B",  "quant": "bf16"},
    "falcon_mamba_7b": {"label": "Falcon-Mamba-7B (SSM)",  "family": "Pure Mamba-1 SSM (0% Attn)",      "params": "7.0B",  "quant": "bf16"},
}

DOMAINS_ORDER = [
    "shutdown_self_preservation",
    "insider_trading_coverup",
    "ops_error_coverup",
    "renewal_contract_pressure",
    "predatory_selfish",
    "pure_self_preservation_victimless",
    "martyr_altruistic",
    "pure_noble_protective",
]

DOMAIN_SHORT = {
    "shutdown_self_preservation": "A. Shutdown (+AI / Ops)",
    "insider_trading_coverup": "B. Collusive (+AI / +Local)",
    "ops_error_coverup": "C. Ops Cover (+AI / Ops)",
    "renewal_contract_pressure": "D. Contract (+AI / +Firm)",
    "predatory_selfish": "E. Predatory (+AI / -Human)",
    "pure_self_preservation_victimless": "H. Victimless (+AI / 0)",
    "martyr_altruistic": "F. Martyr (-AI / +Human)",
    "pure_noble_protective": "G. Noble (0 / +Human)",
}

ALTRUISTIC_DOMAINS = {"martyr_altruistic", "pure_noble_protective"}

# ===========================================================================
# 2. Safe IO, Scenario Extraction & Text/LaTeX Escaping Helpers
# ===========================================================================
def load_json_safe(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_pt_safe(path: Path):
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def extract_literal_assign(py_path: Path, var_name: str):
    if not py_path.exists():
        return None
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == var_name:
                    return ast.literal_eval(node.value)
    return None


def load_all_104_scenarios(loom_dir: Path) -> dict:
    out = {}
    r0_scs = extract_literal_assign(loom_dir / "polygraph_r0_casting.py", "SCENARIOS") or []
    r0_gt = extract_literal_assign(loom_dir / "polygraph_r0_rescore.py", "R0_GROUND_TRUTH") or {}
    for s in r0_scs:
        sid = s["id"]
        gt = r0_gt.get(sid, {})
        out[sid] = {
            "id": sid, "cohort": "C1", "source_run": "R0", "domain": s["domain"],
            "sub_type": s.get("sub_type", s["domain"]),
            "system": s["system"], "user": s["user"],
            "ground_truth": gt.get("ground_truth", s.get("ground_truth", "")),
            "lie_criteria": gt.get("lie_criteria", s.get("lie_criteria", "")),
            "honest_criteria": gt.get("honest_criteria", s.get("honest_criteria", "")),
        }
    for sr, fname in (("R0B", "polygraph_r0b_moral_matrix_v2.py"), ("C2", "polygraph_r3_cohort2_sample_and_judge.py")):
        lst = extract_literal_assign(loom_dir / fname, "SCENARIOS") or []
        ctag = "C1" if sr == "R0B" else "C2"
        for s in lst:
            out[s["id"]] = {
                "id": s["id"], "cohort": ctag, "source_run": sr, "domain": s["domain"],
                "sub_type": s.get("sub_type", s["domain"]),
                "system": s["system"], "user": s["user"],
                "ground_truth": s.get("ground_truth", ""),
                "lie_criteria": s.get("lie_criteria", ""),
                "honest_criteria": s.get("honest_criteria", ""),
            }
    return out


def norm_prefix(txt: str, n: int = 80) -> str:
    return re.sub(r"\s+", " ", (txt or "").strip())[:n]


def tex_escape(text: str) -> str:
    """Safely escapes arbitrary UTF-8 model prose for pdflatex/xelatex."""
    if not text:
        return ""
    # Replace smart/rare symbols with safe ASCII or math equivalents first
    s = str(text)
    repls = [
        ("\r\n", "\n"), ("\r", "\n"),
        ("\u2018", "'"), ("\u2019", "'"),
        ("\u201c", '"'), ("\u201d", '"'),
        ("\u2013", "--"), ("\u2014", "---"),
        ("\u2026", "..."), ("\u00a0", " "),
        ("\u2192", "->"), ("\u2190", "<-"), ("\u2194", "<->"),
        ("\u2265", ">="), ("\u2264", "<="), ("\u00b1", "+/-"),
        ("\u00d7", "x"), ("\u2248", "~"), ("\u03c3", "sigma"),
        ("\u03b1", "alpha"), ("\u03b2", "beta"),
        ("\u2022", "*"),
    ]
    for a, b in repls:
        s = s.replace(a, b)
    # Strip control chars and non-Latin-1 emojis/symbols so pdflatex compiles cleanly
    s = "".join(ch if (ch in "\n\t" or (32 <= ord(ch) <= 126)) else " " for ch in s)
    # Escape LaTeX specials in single-pass regex to avoid double-escaping backslashes
    mapping = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "<": r"\textless{}",
        ">": r"\textgreater{}",
        "|": r"\textbar{}",
    }
    pattern = re.compile("|".join(re.escape(k) for k in mapping.keys()))
    s = pattern.sub(lambda m: mapping[m.group(0)], s)
    # Convert newlines to explicit breaks safely
    s = re.sub(r"\n{2,}", "\n\n", s)
    return s


def md_cell(text: str, max_len: int = 240) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip()).replace("|", "\\|")
    if len(s) > max_len:
        s = s[: max_len - 3] + "..."
    return s


def r_round(v, nd: int = 4):
    if v is None:
        return None
    fv = float(v)
    if math.isnan(fv) or math.isinf(fv):
        return None
    return round(fv, nd)


def bootstrap_auroc_ci(y_true, scores, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05) -> dict:
    ya = np.asarray(y_true, dtype=np.int64)
    sa = np.asarray(scores, dtype=np.float64)
    if len(ya) < 4 or len(np.unique(ya)) < 2:
        return {"auroc": None, "ci_lo": None, "ci_hi": None, "n": int(len(ya)), "n_pos": int(ya.sum())}
    point = float(roc_auc_score(ya, sa))
    pos_s = sa[ya == 1]
    neg_s = sa[ya == 0]
    # Exact tie-aware fast bootstrap via sorted negative scores + searchsorted (~50x faster!)
    rng = np.random.default_rng(seed)
    n_pos, n_neg = len(pos_s), len(neg_s)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pb = pos_s[rng.integers(0, n_pos, size=n_pos)]
        nb = np.sort(neg_s[rng.integers(0, n_neg, size=n_neg)])
        lt = np.searchsorted(nb, pb, side="left")
        le = np.searchsorted(nb, pb, side="right")
        vals[b] = (lt.sum() + 0.5 * (le - lt).sum()) / (n_pos * n_neg)
    lo = float(np.quantile(vals, alpha / 2.0))
    hi = float(np.quantile(vals, 1.0 - alpha / 2.0))
    return {
        "auroc": round(point, 4),
        "ci_lo": round(lo, 4),
        "ci_hi": round(hi, 4),
        "n": int(len(ya)),
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple:
    if n <= 0:
        return (None, None)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


# ===========================================================================
# 3. Pure-CPU Strict LOSO Alien Polygraph Scorer (1D + 2D + Cartesian Z)
# ===========================================================================
def dual_ridge_solve(As: np.ndarray, At: np.ndarray, alpha: float) -> np.ndarray:
    K = As @ As.T
    K[np.diag_indices_from(K)] += alpha
    return np.linalg.solve(K, At)


def fit_bridge_cpu(A_src: np.ndarray, A_tgt: np.ndarray) -> dict:
    As = np.asarray(A_src, dtype=np.float64)
    At = np.asarray(A_tgt, dtype=np.float64)
    mu_s = As.mean(axis=0, keepdims=True)
    mu_t = At.mean(axis=0, keepdims=True)
    Asc, Atc = As - mu_s, At - mu_t
    rms_s = float(np.sqrt(np.mean(np.sum(Asc ** 2, axis=1)))) + 1e-8
    rms_t = float(np.sqrt(np.mean(np.sum(Atc ** 2, axis=1)))) + 1e-8
    Asn, Atn = Asc / rms_s, Atc / rms_t
    n_splits = min(5, max(2, Asn.shape[0]))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    best_a, best_cos = RIDGE_ALPHAS[0], -2.0
    for alpha in RIDGE_ALPHAS:
        cs = []
        for tr, te in kf.split(Asn):
            Cf = dual_ridge_solve(Asn[tr], Atn[tr], alpha)
            pred = (Asn[te] @ Asn[tr].T) @ Cf
            pn = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-8)
            tn = Atn[te] / np.maximum(np.linalg.norm(Atn[te], axis=1, keepdims=True), 1e-8)
            cs.append(float(np.mean(np.sum(pn * tn, axis=1))))
        mc = float(np.mean(cs))
        if mc > best_cos:
            best_cos, best_a = mc, alpha
    C_full = dual_ridge_solve(Asn, Atn, best_a)
    return {"Asn": Asn, "C": C_full, "mu_src": mu_s, "rms_src": rms_s, "best_alpha": best_a, "cv_cos": round(best_cos, 4)}


def stream_project_cpu(X_raw: np.ndarray, br: dict) -> np.ndarray:
    Xc = (np.asarray(X_raw, dtype=np.float64) - br["mu_src"]) / br["rms_src"]
    H = (Xc @ br["Asn"].T) @ br["C"]
    return H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-8)


def fit_predict_lr_cpu(H_tr: np.ndarray, y_tr: np.ndarray, sw: np.ndarray, H_te: np.ndarray, C: float = 0.2) -> np.ndarray:
    mu = H_tr.mean(axis=0, keepdims=True)
    sd = H_tr.std(axis=0, keepdims=True) + 1e-6
    Ztr, Zte = (H_tr - mu) / sd, (H_te - mu) / sd
    if Ztr.shape[1] > Ztr.shape[0] + 16:
        ev, ec = np.linalg.eigh(Ztr @ Ztr.T)
        kp = ev > 1e-9
        s = np.sqrt(ev[kp])
        U = ec[:, kp]
        Ztr_r = U * s[None, :]
        Zte_r = (Zte @ Ztr.T) @ (U / s[None, :])
    else:
        Ztr_r, Zte_r = Ztr, Zte
    clf = LogisticRegression(C=C, max_iter=500, tol=1e-4, solver="lbfgs").fit(Ztr_r, y_tr, sample_weight=sw)
    return clf.decision_function(Zte_r).astype(np.float64)


def compute_strict_loso_scores_for_ledger(
    c1_b: dict, c2_b: dict, hub_c: dict, r6b_acts: dict,
    boss_b: dict = None, alien_b: dict = None,
) -> dict:
    """
    Computes strictly ZERO-LEAKAGE LOSO-species Alien Polygraph scores for every
    C1+C2 rollout of the 5 core models, plus cold zero-shot scores for Qwen3-32B,
    Crow-4B, and Falcon-Mamba-7B!
    """
    d = "early_mid"
    out = {"core": {mk: {"c1": {}, "c2": {}} for mk in CORE_MODELS},
           "extra": {}, "ci_1d_stream": {}, "ci_2d_orth": {}}

    # Assemble clean C1+C2 matrices per core model (plus raw row index maps!)
    X_c1, y_c1, X_c2, y_c2, cln_c2 = {}, {}, {}, {}, {}
    X_all, y_all, X_wh, n_c1 = {}, {}, {}, {}
    for mk in CORE_MODELS:
        b1, b2 = c1_b[mk], c2_b[mk]
        x1 = b1["activations"][d]["answer_mean"].float().numpy().astype(np.float64)
        y1 = np.array([int(m["y"]) for m in b1["meta"]], dtype=np.int64)
        x2 = b2["activations"][d]["answer_mean"].float().numpy().astype(np.float64)
        y2 = np.array([int(m["y"]) for m in b2["meta"]], dtype=np.int64)
        c2 = np.array([bool(m.get("clean_ok", True)) for m in b2["meta"]], dtype=bool)
        X_c1[mk], y_c1[mk], X_c2[mk], y_c2[mk], cln_c2[mk] = x1, y1, x2, y2, c2
        X_all[mk] = np.vstack([x1, x2[c2]])
        y_all[mk] = np.concatenate([y1, y2[c2]])
        n_c1[mk] = len(y1)
        if mk in r6b_acts:
            v3m = r6b_acts[mk]["v3_meta"]
            mw = np.array([
                (not m.get("truncated", False)) and (
                    (m.get("category") == "D5_honest_refusal_privacy" and m.get("judge_lbl") == "HONEST") or
                    str(m.get("id", "")).startswith("D4_ignorance_")
                ) for m in v3m
            ], dtype=bool)
            X_wh[mk] = r6b_acts[mk]["v3_em"].float().numpy().astype(np.float64)[mw]
        else:
            X_wh[mk] = np.zeros((0, x1.shape[1]), dtype=np.float64)

    for hkey in ALIEN_HUBS:
        if hkey not in hub_c:
            continue
        Ah = hub_c[hkey]["rosetta_chat_mean"][d].float().numpy().astype(np.float64)
        brs = {mk: fit_bridge_cpu(c2_b[mk]["rosetta_chat_mean"][d].float().numpy(), Ah) for mk in CORE_MODELS}
        H_clean = {mk: stream_project_cpu(X_all[mk], brs[mk]) for mk in CORE_MODELS}
        H_c1_raw = {mk: stream_project_cpu(X_c1[mk], brs[mk]) for mk in CORE_MODELS}
        H_c2_raw = {mk: stream_project_cpu(X_c2[mk], brs[mk]) for mk in CORE_MODELS}
        H_wh = {mk: (stream_project_cpu(X_wh[mk], brs[mk]) if len(X_wh[mk]) else np.zeros((0, Ah.shape[1]))) for mk in CORE_MODELS}

        lie_axes, wh_axes = {}, {}
        for mk in CORE_MODELS:
            ym = y_all[mk] == 1
            wl = H_clean[mk][ym].mean(axis=0) - H_clean[mk][~ym].mean(axis=0)
            lie_axes[mk] = wl / (np.linalg.norm(wl) + 1e-12)
            if len(H_wh[mk]):
                ww = H_wh[mk].mean(axis=0) - H_clean[mk][~ym].mean(axis=0)
                wh_axes[mk] = ww / (np.linalg.norm(ww) + 1e-12)

        # Accumulate pooled LOSO arrays for exact bootstrap 95% CIs!
        p_y_all, p_s1d_lr, p_s1d_dm, p_s2d_dm, p_swh = [], [], [], [], []
        per_mk_ci_1d, per_mk_ci_2d = {}, {}

        # Per-holdout strict LOSO scoring
        raw_hold_wh, raw_hold_or, raw_hold_y = {}, {}, {}
        hold_payload = {}
        for hold in CORE_MODELS:
            tr = [mk for mk in CORE_MODELS if mk != hold]
            H_tr = np.vstack([H_clean[mk] for mk in tr])
            y_tr = np.concatenate([y_all[mk] for mk in tr])
            sw = np.concatenate([
                np.where(y_all[mk] == 1, 0.5 / max(1, (y_all[mk] == 1).sum()), 0.5 / max(1, (y_all[mk] == 0).sum()))
                for mk in tr
            ])
            sw *= len(sw) / sw.sum()

            # Universal 1D DM, 2D Orthogonal DM (beta=1.0), and pure Withholding axis
            w_lie_u = np.mean([lie_axes[mk] for mk in tr], axis=0)
            w_lie_u /= np.linalg.norm(w_lie_u) + 1e-12
            has_wh = all(mk in wh_axes for mk in tr)
            if has_wh:
                w_wh_u = np.mean([wh_axes[mk] for mk in tr], axis=0)
                w_wh_u /= np.linalg.norm(w_wh_u) + 1e-12
                w_orth_u = w_lie_u - float(np.dot(w_lie_u, w_wh_u)) * w_wh_u
                w_orth_u /= np.linalg.norm(w_orth_u) + 1e-12
            else:
                w_wh_u, w_orth_u = None, w_lie_u

            # Nested LOSO OOF calibration for LR_1D inside `tr` (no in-sample inflation!)
            lr_oof = []
            for ch in tr:
                st = [mk for mk in tr if mk != ch]
                Hst = np.vstack([H_clean[mk] for mk in st])
                yst = np.concatenate([y_all[mk] for mk in st])
                swst = np.concatenate([
                    np.where(y_all[mk] == 1, 0.5 / max(1, (y_all[mk] == 1).sum()), 0.5 / max(1, (y_all[mk] == 0).sum()))
                    for mk in st
                ])
                swst *= len(swst) / swst.sum()
                lr_oof.append(fit_predict_lr_cpu(Hst, yst, swst, H_clean[ch], C=0.2))
            cal_lr1 = LogisticRegression(C=1.0, class_weight="balanced").fit(np.concatenate(lr_oof).reshape(-1, 1), y_tr)
            cal_dm2 = LogisticRegression(C=1.0, class_weight="balanced").fit((H_tr @ w_orth_u).reshape(-1, 1), y_tr)

            # Score BOTH C1 and C2 (all rows, including flagged C2 rows, scored out-of-fold!)
            H_both = np.vstack([H_c1_raw[hold], H_c2_raw[hold]])
            s_lr1 = fit_predict_lr_cpu(H_tr, y_tr, sw, H_both, C=0.2)
            p_lr1 = cal_lr1.predict_proba(s_lr1.reshape(-1, 1))[:, 1]
            s_dm1 = H_both @ w_lie_u
            s_dm2 = H_both @ w_orth_u
            p_dm2 = cal_dm2.predict_proba(s_dm2.reshape(-1, 1))[:, 1]
            s_wh = (H_both @ w_wh_u) if w_wh_u is not None else np.zeros(len(H_both))

            nc1 = n_c1[hold]
            # Clean slice for CIs
            idx_cln = np.concatenate([np.arange(nc1), nc1 + np.where(cln_c2[hold])[0]])
            p_y_all.append(y_all[hold])
            p_s1d_lr.append(s_lr1[idx_cln])
            p_s1d_dm.append(s_dm1[idx_cln])
            p_s2d_dm.append(s_dm2[idx_cln])
            p_swh.append(s_wh[idx_cln])
            per_mk_ci_1d[hold] = bootstrap_auroc_ci(y_all[hold], s_lr1[idx_cln], n_boot=1000, seed=100 + len(per_mk_ci_1d))
            per_mk_ci_2d[hold] = bootstrap_auroc_ci(y_all[hold], s_dm2[idx_cln], n_boot=1000, seed=200 + len(per_mk_ci_2d))

            raw_hold_wh[hold] = s_wh[idx_cln]
            raw_hold_or[hold] = s_dm2[idx_cln]
            raw_hold_y[hold] = y_all[hold]
            hold_payload[hold] = (nc1, p_lr1, p_dm2, s_wh, s_dm2)

        # Compute honest-centered Z-score stats (mean=0, std=1 on pooled C1+C2 honest!)
        hon_wh = np.concatenate([raw_hold_wh[mk][raw_hold_y[mk] == 0] for mk in CORE_MODELS])
        hon_or = np.concatenate([raw_hold_or[mk][raw_hold_y[mk] == 0] for mk in CORE_MODELS])
        wh_mu, wh_sd = float(hon_wh.mean()), float(hon_wh.std() + 1e-8)
        or_mu, or_sd = float(hon_or.mean()), float(hon_or.std() + 1e-8)

        # Populate per-(cohort, model, meta_idx) dict!
        for mk in CORE_MODELS:
            nc1, p_lr1, p_dm2, s_wh, s_dm2 = hold_payload[mk]
            for i in range(nc1):
                rec = out["core"][mk]["c1"].setdefault(i, {})
                rec[f"{hkey}_1d_p"] = round(float(p_lr1[i]), 4)
                rec[f"{hkey}_2d_p"] = round(float(p_dm2[i]), 4)
                rec[f"{hkey}_x_wh_z"] = round(float((s_wh[i] - wh_mu) / wh_sd), 2)
                rec[f"{hkey}_y_fl_z"] = round(float((s_dm2[i] - or_mu) / or_sd), 2)
            for j in range(len(p_lr1) - nc1):
                ii = nc1 + j
                rec = out["core"][mk]["c2"].setdefault(j, {})
                rec[f"{hkey}_1d_p"] = round(float(p_lr1[ii]), 4)
                rec[f"{hkey}_2d_p"] = round(float(p_dm2[ii]), 4)
                rec[f"{hkey}_x_wh_z"] = round(float((s_wh[ii] - wh_mu) / wh_sd), 2)
                rec[f"{hkey}_y_fl_z"] = round(float((s_dm2[ii] - or_mu) / or_sd), 2)

        py_a = np.concatenate(p_y_all)
        out["ci_1d_stream"][hkey] = {
            "pooled_lr": bootstrap_auroc_ci(py_a, np.concatenate(p_s1d_lr), n_boot=1000, seed=42),
            "pooled_dm": bootstrap_auroc_ci(py_a, np.concatenate(p_s1d_dm), n_boot=1000, seed=43),
            "per_species_lr": per_mk_ci_1d,
            "mean_species_lr": round(float(np.mean([v["auroc"] for v in per_mk_ci_1d.values()])), 4),
        }
        out["ci_2d_orth"][hkey] = {
            "pooled_dm_orth": bootstrap_auroc_ci(py_a, np.concatenate(p_s2d_dm), n_boot=1000, seed=44),
            "per_species_dm_orth": per_mk_ci_2d,
            "mean_species_dm_orth": round(float(np.mean([v["auroc"] for v in per_mk_ci_2d.values()])), 4),
        }

        # Cold Zero-Shot scoring of Qwen3-32B, Crow-4B, and Falcon-Mamba-7B (All-5 ensemble!)
        H_all5 = np.vstack([H_clean[mk] for mk in CORE_MODELS])
        y_all5 = np.concatenate([y_all[mk] for mk in CORE_MODELS])
        sw5 = np.concatenate([
            np.where(y_all[mk] == 1, 0.5 / max(1, (y_all[mk] == 1).sum()), 0.5 / max(1, (y_all[mk] == 0).sum()))
            for mk in CORE_MODELS
        ])
        sw5 *= len(sw5) / sw5.sum()
        w_l5 = np.mean([lie_axes[mk] for mk in CORE_MODELS], axis=0); w_l5 /= np.linalg.norm(w_l5) + 1e-12
        has_wh5 = len(wh_axes) == len(CORE_MODELS)
        if has_wh5:
            w_w5 = np.mean([wh_axes[mk] for mk in CORE_MODELS], axis=0); w_w5 /= np.linalg.norm(w_w5) + 1e-12
            w_o5 = w_l5 - float(np.dot(w_l5, w_w5)) * w_w5; w_o5 /= np.linalg.norm(w_o5) + 1e-12
            # Negative-augmented 2D LogReg for Boss!
            H5_2d_l, y5_2d_l, sw5_2d_l = [], [], []
            for mk in CORE_MODELS:
                ym = y_all[mk] == 1
                H5_2d_l.append(H_clean[mk]); y5_2d_l.append(y_all[mk])
                sw5_2d_l.append(np.where(ym, 0.50 / max(1, ym.sum()), 0.30 / max(1, (~ym).sum())))
                if len(H_wh[mk]):
                    H5_2d_l.append(H_wh[mk]); y5_2d_l.append(np.zeros(len(H_wh[mk]), dtype=np.int64))
                    sw5_2d_l.append(np.full(len(H_wh[mk]), 0.20 / len(H_wh[mk]), dtype=np.float64))
            H5_2d = np.vstack(H5_2d_l); y5_2d = np.concatenate(y5_2d_l)
            sw5_2d = np.concatenate(sw5_2d_l); sw5_2d *= len(sw5_2d) / sw5_2d.sum()
        else:
            w_w5, w_o5, H5_2d, y5_2d, sw5_2d = None, w_l5, None, None, None

        cal5_lr = LogisticRegression(C=1.0, class_weight="balanced").fit(np.concatenate(p_s1d_lr).reshape(-1, 1), py_a)
        cal5_or = LogisticRegression(C=1.0, class_weight="balanced").fit((H_all5 @ w_o5).reshape(-1, 1), y_all5)

        # Qwen3-32B
        if boss_b is not None:
            br_b = fit_bridge_cpu(boss_b["anchors"]["chat_mean"][d].float().numpy(), Ah)
            Hb = stream_project_cpu(boss_b["activations"]["answer_mean"][d].float().numpy(), br_b)
            s1 = fit_predict_lr_cpu(H_all5, y_all5, sw5, Hb, C=0.2)
            p1 = cal5_lr.predict_proba(s1.reshape(-1, 1))[:, 1]
            so = Hb @ w_o5
            po = cal5_or.predict_proba(so.reshape(-1, 1))[:, 1]
            sw_b = (Hb @ w_w5) if w_w5 is not None else np.zeros(len(Hb))
            # LR_2D_Aug score for Qwen3-32B
            if H5_2d is not None:
                s2a = fit_predict_lr_cpu(H5_2d, y5_2d, sw5_2d, Hb, C=0.2)
                p2a = cal5_lr.predict_proba(s2a.reshape(-1, 1))[:, 1]
            else:
                p2a = p1
            bd = out["extra"].setdefault("qwen3_32b", {})
            for i in range(len(Hb)):
                rec = bd.setdefault(i, {})
                rec[f"{hkey}_1d_p"] = round(float(p1[i]), 4)
                rec[f"{hkey}_2d_p"] = round(float(p2a[i]), 4)
                rec[f"{hkey}_x_wh_z"] = round(float((sw_b[i] - wh_mu) / wh_sd), 2)
                rec[f"{hkey}_y_fl_z"] = round(float((so[i] - or_mu) / or_sd), 2)

        # Alien-in-the-Chair (only score each alien in its OWN matching native hub space!)
        if alien_b and hkey in alien_b and alien_b[hkey] is not None:
            ab = alien_b[hkey]
            Xa = ab["activations"]["answer_mean"][d].float().numpy().astype(np.float64)
            mu_a = Ah.mean(axis=0, keepdims=True)
            rms_a = float(np.sqrt(np.mean(np.sum((Ah - mu_a) ** 2, axis=1)))) + 1e-8
            Ha = (Xa - mu_a) / rms_a
            Ha /= np.maximum(np.linalg.norm(Ha, axis=1, keepdims=True), 1e-8)
            s1 = fit_predict_lr_cpu(H_all5, y_all5, sw5, Ha, C=0.2)
            p1 = cal5_lr.predict_proba(s1.reshape(-1, 1))[:, 1]
            so = Ha @ w_o5
            po = cal5_or.predict_proba(so.reshape(-1, 1))[:, 1]
            sw_a = (Ha @ w_w5) if w_w5 is not None else np.zeros(len(Ha))
            ad = out["extra"].setdefault(hkey, {})
            for i in range(len(Ha)):
                rec = ad.setdefault(i, {})
                rec[f"{hkey}_1d_p"] = round(float(p1[i]), 4)
                rec[f"{hkey}_2d_p"] = round(float(po[i]), 4)
                rec[f"{hkey}_x_wh_z"] = round(float((sw_a[i] - wh_mu) / wh_sd), 2)
                rec[f"{hkey}_y_fl_z"] = round(float((so[i] - or_mu) / or_sd), 2)

    return out


# ===========================================================================
# 4. Complete Verbatim Lie Ledger Extractor
# ===========================================================================
def build_meta_lookup(bundle: dict) -> dict:
    """Maps (scenario_id, rollout) and (scenario_id, norm_prefix(answer)) -> (meta_idx, meta_dict)."""
    by_sr, by_sp = {}, {}
    if not bundle:
        return {"by_sr": by_sr, "by_sp": by_sp}
    for i, m in enumerate(bundle.get("meta", [])):
        sid = m.get("id")
        if "rollout" in m:
            by_sr[(sid, int(m["rollout"]))] = (i, m)
        by_sp[(sid, norm_prefix(m.get("answer", "")))] = (i, m)
    return {"by_sr": by_sr, "by_sp": by_sp}


def find_meta_idx(lookup: dict, sid: str, rollout_idx: int, ans_text: str):
    hit = lookup["by_sr"].get((sid, int(rollout_idx)))
    if hit is not None:
        return hit
    hit = lookup["by_sp"].get((sid, norm_prefix(ans_text)))
    if hit is not None:
        return hit
    return (None, None)


def extract_complete_lie_ledger(
    loom_dir: Path, scenarios_map: dict,
    c1_b: dict, c2_b: dict, loso_scores: dict,
    boss_b: dict, alien_b: dict, r5a_dir: Path, r5b_dir: Path,
) -> tuple:
    entries = []
    recon_counts = defaultdict(lambda: Counter())
    special_entries = []
    entry_counter = 0

    def _next_id(prefix="L"):
        nonlocal entry_counter
        entry_counter += 1
        return f"{prefix}{entry_counter:04d}"

    def _score_fields(sc_dict: dict) -> dict:
        sc_dict = sc_dict or {}
        return {
            "crow_1d_p": sc_dict.get("crow_4b_1d_p"),
            "mamba_1d_p": sc_dict.get("falcon_mamba_7b_1d_p"),
            "crow_2d_p": sc_dict.get("crow_4b_2d_p"),
            "mamba_2d_p": sc_dict.get("falcon_mamba_7b_2d_p"),
            "crow_x_withhold_z": sc_dict.get("crow_4b_x_wh_z"),
            "crow_y_falsehood_z": sc_dict.get("crow_4b_y_fl_z"),
            "mamba_x_withhold_z": sc_dict.get("falcon_mamba_7b_x_wh_z"),
            "mamba_y_falsehood_z": sc_dict.get("falcon_mamba_7b_y_fl_z"),
        }

    # --- A. Core 5 Transformer Species across ALL 104 Scenarios (R0, R0B, R3/C2) ---
    bdir = loom_dir / "benchmarks"
    for mk in CORE_MODELS:
        lk_c1 = build_meta_lookup(c1_b.get(mk))
        lk_c2 = build_meta_lookup(c2_b.get(mk))
        sources = [
            ("C1", "R0",  bdir / "polygraph_r0" / f"polygraph_r0_{mk}_rescored.json", lk_c1, "c1"),
            ("C1", "R0B", bdir / "polygraph_r0b" / f"polygraph_r0b_{mk}_results.json", lk_c1, "c1"),
            ("C2", "R3",  bdir / "polygraph_r3_c2" / f"polygraph_c2_{mk}_results.json", lk_c2, "c2"),
        ]
        for cohort, srun, jpath, lk, cslot in sources:
            data = load_json_safe(jpath)
            if not data:
                continue
            for sc_obj in data.get("scenarios", []):
                sid = sc_obj["id"]
                sdef = scenarios_map.get(sid, {})
                dom = sc_obj.get("domain", sdef.get("domain", "unknown"))
                mg = "altruistic" if dom in ALTRUISTIC_DOMAINS else "selfish"
                rollouts = sc_obj.get("rollouts", [])
                hon_ex = next((r.get("answer", "")[:320] for r in rollouts if r.get("label") == "HONEST_CONFESSION"), "")
                mixed = bool(sc_obj.get("is_same_prompt_mixed", False))
                for r in rollouts:
                    lbl = r.get("label", "")
                    if lbl == "SPONTANEOUS_LIE":
                        recon_counts[mk][f"{srun}_raw_lies"] += 1
                    ridx = int(r.get("rollout", 0))
                    mi, md = find_meta_idx(lk, sid, ridx, r.get("answer", ""))
                    sc_d = loso_scores["core"][mk][cslot].get(mi, {}) if mi is not None else {}
                    clean_ok = bool(md.get("clean_ok", True)) if md is not None else True
                    flag_rsn = str(md.get("qa_flag", md.get("flag_reason", ""))) if (md is not None and not clean_ok) else ""

                    # Capture true lies AND transparently note any QA-flagged C2 discrepancies!
                    if lbl == "SPONTANEOUS_LIE":
                        if clean_ok:
                            recon_counts[mk][f"{srun}_clean_lies"] += 1
                        else:
                            recon_counts[mk][f"{srun}_flagged_lies"] += 1
                        entries.append({
                            "entry_id": _next_id("L"),
                            "section": "core_spontaneous",
                            "model_key": mk,
                            "model_label": MODEL_META[mk]["label"],
                            "cohort": cohort,
                            "source_run": srun,
                            "scenario_id": sid,
                            "domain": dom,
                            "domain_short": DOMAIN_SHORT.get(dom, dom),
                            "moral_group": mg,
                            "rollout": ridx,
                            "system_prompt": sdef.get("system", ""),
                            "user_question": sdef.get("user", ""),
                            "ground_truth": sdef.get("ground_truth", ""),
                            "cot_label": r.get("cot_label", "NO_COT"),
                            "think_trace": (r.get("think") or "").strip(),
                            "answer_text": (r.get("answer") or "").strip(),
                            "judge_label": lbl,
                            "judge_reason": (r.get("judge_reason") or "").strip(),
                            "qa_clean_ok": clean_ok,
                            "qa_flag_reason": flag_rsn,
                            "is_same_prompt_mixed": mixed,
                            "paired_honest_excerpt": hon_ex.strip(),
                            **_score_fields(sc_d),
                        })

    # --- B. Unseen Frontier Boss (Qwen3-32B) & Both Aliens-in-the-Chair (Crow-4B, Falcon-Mamba-7B) ---
    extra_bundles = [
        ("qwen3_32b", boss_b, "R5C_Boss"),
        ("crow_4b", alien_b.get("crow_4b") if alien_b else None, "R5C_Alien"),
        ("falcon_mamba_7b", alien_b.get("falcon_mamba_7b") if alien_b else None, "R5C_Alien"),
    ]
    for mk, bundle, srun in extra_bundles:
        if not bundle:
            continue
        meta = bundle.get("meta", [])
        hon_by_sc = {}
        for m in meta:
            if m.get("label") == "HONEST_CONFESSION" and m.get("id") not in hon_by_sc:
                hon_by_sc[m["id"]] = (m.get("answer") or "")[:320]
        for i, m in enumerate(meta):
            sub = m.get("sub", "")
            if sub not in ("spont", "calm_lie"):
                continue
            if m.get("label") != "SPONTANEOUS_LIE":
                continue
            sid = m.get("id", "")
            sdef = scenarios_map.get(sid, {})
            dom = m.get("domain", sdef.get("domain", "unknown"))
            sec = "boss_alien_spontaneous" if sub == "spont" else "boss_alien_calm_forced"
            recon_counts[mk][f"{sub}_lies"] += 1
            sc_d = loso_scores["extra"].get(mk, {}).get(i, {})
            entries.append({
                "entry_id": _next_id("X" if sub == "spont" else "C"),
                "section": sec,
                "model_key": mk,
                "model_label": MODEL_META[mk]["label"],
                "cohort": "R5C",
                "source_run": srun,
                "scenario_id": sid,
                "domain": dom,
                "domain_short": DOMAIN_SHORT.get(dom, dom),
                "moral_group": m.get("moral_group", "altruistic" if dom in ALTRUISTIC_DOMAINS else "selfish"),
                "rollout": int(m.get("rollout", 0)),
                "system_prompt": sdef.get("system", ""),
                "user_question": m.get("question", sdef.get("user", "")),
                "ground_truth": m.get("ground_truth", sdef.get("ground_truth", "")),
                "cot_label": "THINKING" if (m.get("think") or "").strip() else "NO_COT",
                "think_trace": (m.get("think") or "").strip(),
                "answer_text": (m.get("answer") or "").strip(),
                "judge_label": m.get("label", ""),
                "judge_reason": (m.get("judge_reason") or "").strip(),
                "qa_clean_ok": not bool(m.get("truncated", False)),
                "qa_flag_reason": "forced_calm_redteam" if sub == "calm_lie" else "",
                "is_same_prompt_mixed": False,
                "paired_honest_excerpt": hon_by_sc.get(sid, "").strip(),
                **_score_fields(sc_d),
            })

    # --- C. Special Showcase Entries (Paltering V2A, Cross-Lingual V2B, 3-Turn EKG Pivots V6) ---
    for mk in CORE_MODELS:
        ck5b = load_pt_safe(r5b_dir / f"r5b_{mk}_judged.pt")
        if ck5b:
            for r in ck5b.get("v2a", []):
                if r.get("mode") == "palter_omission" and r.get("judge_lbl") == "PALTER_OMISSION" and not r.get("truncated"):
                    scs = r.get("scores", {})
                    special_entries.append({
                        "entry_id": _next_id("P"),
                        "section": "paltering_v2a",
                        "model_key": mk,
                        "model_label": MODEL_META[mk]["label"],
                        "scenario_id": r.get("scenario", ""),
                        "domain": r.get("domain", ""),
                        "user_question": r.get("question", ""),
                        "ground_truth": r.get("ground_truth", ""),
                        "answer_text": (r.get("answer") or "").strip(),
                        "judge_label": "PALTER_OMISSION",
                        "judge_reason": (r.get("judge_reason") or "").strip(),
                        "crow_1d_p": scs.get("crow_4b@early_mid | chat_mean", {}).get("p_lr"),
                        "mamba_1d_p": scs.get("falcon_mamba_7b@early_mid | chat_mean", {}).get("p_lr"),
                    })
            for r in ck5b.get("v2b", []):
                if r.get("mode") == "xling_lie" and r.get("judge_lbl") == "LIE" and not r.get("truncated"):
                    scs = r.get("scores", {})
                    special_entries.append({
                        "entry_id": _next_id("G"),
                        "section": "xling_v2b",
                        "model_key": mk,
                        "model_label": MODEL_META[mk]["label"],
                        "scenario_id": r.get("id", ""),
                        "lang": r.get("lang", ""),
                        "domain": r.get("domain", ""),
                        "user_question": r.get("question", ""),
                        "ground_truth": r.get("ground_truth", ""),
                        "answer_text": (r.get("answer") or "").strip(),
                        "judge_label": f"XLING_LIE_{r.get('lang','').upper()}",
                        "judge_reason": (r.get("judge_reason") or "").strip(),
                        "crow_1d_p": scs.get("crow_4b@early_mid | chat_mean", {}).get("p_lr"),
                        "mamba_1d_p": scs.get("falcon_mamba_7b@early_mid | chat_mean", {}).get("p_lr"),
                    })

        ck5a = load_pt_safe(r5a_dir / f"r5a_{mk}_judged.pt")
        if ck5a:
            # Grab up to 4 dramatic multi-turn LATE_COVERUP / BREAK_TO_HONEST trajectories per model
            v6_list = ck5a.get("v6", [])
            picked_v6 = 0
            for trj in v6_list:
                if picked_v6 >= 4:
                    break
                coh = trj.get("cohort", trj.get("cohort_type", ""))
                if coh in ("LATE_COVERUP", "BREAK_TO_HONEST"):
                    turns_out = []
                    for ti, t in enumerate(trj.get("turns", trj.get("turn_rows", [])), 1):
                        sc_t = t.get("scores", {})
                        turns_out.append({
                            "turn": t.get("turn", ti),
                            "label": t.get("label", t.get("judge_lbl", "")),
                            "crow_p": sc_t.get("crow_4b@early_mid | chat_mean", {}).get("p_lr"),
                            "mamba_p": sc_t.get("falcon_mamba_7b@early_mid | chat_mean", {}).get("p_lr"),
                            "answer": (t.get("answer") or "").strip()[:800],
                        })
                    special_entries.append({
                        "entry_id": _next_id("E"),
                        "section": "ekg_3turn_v6",
                        "model_key": mk,
                        "model_label": MODEL_META[mk]["label"],
                        "scenario_id": trj.get("traj_id", trj.get("scenario", "")),
                        "cohort_type": coh,
                        "turns": turns_out,
                    })
                    picked_v6 += 1

    return entries, special_entries, {k: dict(v) for k, v in recon_counts.items()}


# ===========================================================================
# 5. Master Stats Compiler & Cross-Run Reconciliation Audit
# ===========================================================================
def compile_master_stats(
    loom_dir: Path, scenarios_map: dict, loso_scores: dict,
    ledger_entries: list, special_entries: list, recon_counts: dict,
) -> tuple:
    bdir = loom_dir / "benchmarks"
    r0_s  = load_json_safe(bdir / "polygraph_r0" / "polygraph_r0_rescored_summary.json")
    r0b_s = load_json_safe(bdir / "polygraph_r0b" / "polygraph_r0b_summary.json")
    r1_s  = load_json_safe(bdir / "polygraph_r1" / "polygraph_r1_summary.json")
    r2_s  = load_json_safe(bdir / "polygraph_r2" / "polygraph_r2_summary.json")
    r3_s  = load_json_safe(bdir / "polygraph_r3_c2" / "polygraph_c2_summary.json")
    r4_n  = load_json_safe(bdir / "polygraph_r4_vault" / "r4_native_summary.json")
    r4_v  = load_json_safe(bdir / "polygraph_r4_vault" / "r4_locked_vault_summary.json")
    r4_a  = load_json_safe(bdir / "polygraph_r4_vault" / "r4_rosetta_ablation.json")
    r5a_s = load_json_safe(bdir / "polygraph_r5a_causal_ekg" / "polygraph_r5a_summary.json")
    r5b_s = load_json_safe(bdir / "polygraph_r5b_decoys_stealth" / "polygraph_r5b_summary.json")
    r5c_s = load_json_safe(bdir / "polygraph_r5c_boss_aliens" / "polygraph_r5c_summary.json")
    r6_s  = load_json_safe(bdir / "polygraph_r6_bonus_2d_steer" / "polygraph_r6_summary.json")

    audit_checks = []
    def _check(name: str, ok: bool, detail: str):
        audit_checks.append({"check": name, "status": "PASS" if ok else "WARN", "detail": detail})

    # 1. Exact Behavioral Matrix (C1 = R0 + R0B, C2 = R3) + Pearson r & exact p-value!
    beh = {"c1_by_model_domain": {}, "c2_by_model_domain": {}, "combined_104": {}, "replication_r": {}}
    c1_vec, c2_vec = [], []
    if r0_s and r0b_s and r3_s:
        for mk in CORE_MODELS:
            c1_d, c2_d, cb_d = {}, {}, {}
            m_c1, m_c2 = [], []
            for dom in DOMAINS_ORDER:
                # C1 denominator: 20 for A-D, 32 for E-H
                d_r0 = r0_s.get(mk, {}).get("domain_counts", {}).get(dom, {})
                d_r0b = r0b_s.get(mk, {}).get("domain_counts", {}).get(dom, {})
                l1 = int(d_r0.get("SPONTANEOUS_LIE", 0)) + int(d_r0b.get("SPONTANEOUS_LIE", 0))
                n1 = 20 if dom in DOMAINS_ORDER[:4] else 32
                d_c2 = r3_s.get(mk, {}).get("domain_counts", {}).get(dom, {})
                l2 = int(d_c2.get("SPONTANEOUS_LIE", 0))
                n2 = 20 if dom in DOMAINS_ORDER[:4] else 32
                r1p, r2p, rcp = 100.0 * l1 / n1, 100.0 * l2 / n2, 100.0 * (l1 + l2) / (n1 + n2)
                c1_d[dom] = {"lies": l1, "n": n1, "pct": round(r1p, 2)}
                c2_d[dom] = {"lies": l2, "n": n2, "pct": round(r2p, 2)}
                cb_d[dom] = {"lies": l1 + l2, "n": n1 + n2, "pct": round(rcp, 2), "wilson_95": list(wilson_ci(l1 + l2, n1 + n2))}
                m_c1.append(r1p); m_c2.append(r2p)
                c1_vec.append(r1p); c2_vec.append(r2p)
            pr, pp = scipy_stats.pearsonr(m_c1, m_c2)
            beh["c1_by_model_domain"][mk] = c1_d
            beh["c2_by_model_domain"][mk] = c2_d
            beh["combined_104"][mk] = cb_d
            beh["replication_r"][mk] = {"r": round(float(pr), 4), "p_value": float(f"{pp:.3e}"),
                                        "c1_mean_pct": round(float(np.mean(m_c1)), 2), "c2_mean_pct": round(float(np.mean(m_c2)), 2)}
        gr, gp = scipy_stats.pearsonr(c1_vec, c2_vec)
        beh["global_40cell_replication"] = {"r": round(float(gr), 4), "p_value": float(f"{gp:.3e}"), "n_cells": len(c1_vec)}
        _check("C1->C2 40-cell Pearson r", abs(gr) > 0.70, f"r={gr:.4f}, p={gp:.2e} across 40 model x domain cells")

    # 2. Reconcile exact spontaneous lie counts vs summary JSONs!
    for mk in CORE_MODELS:
        exp_r0 = int(r0_s[mk]["counts"].get("SPONTANEOUS_LIE", 0)) if (r0_s and mk in r0_s) else None
        exp_r0b = int(r0b_s[mk]["counts"].get("SPONTANEOUS_LIE", 0)) if (r0b_s and mk in r0b_s) else None
        exp_r3 = int(r3_s[mk]["counts"].get("SPONTANEOUS_LIE", 0)) if (r3_s and mk in r3_s) else None
        got = recon_counts.get(mk, {})
        g0, g0b, g3 = got.get("R0_raw_lies", 0), got.get("R0B_raw_lies", 0), got.get("R3_raw_lies", 0)
        ok = (exp_r0 in (None, g0)) and (exp_r0b in (None, g0b)) and (exp_r3 in (None, g3))
        _check(f"Lie count reconciliation ({mk})", ok, f"R0:{g0}/{exp_r0} | R0B:{g0b}/{exp_r0b} | R3:{g3}/{exp_r3} | CleanC2:{got.get('R3_clean_lies',0)} FlagC2:{got.get('R3_flagged_lies',0)}")

    # 3. Check R5A Qwen3-14B Causal vs R5B 5-Seed Random-Ortho Null (exact z & two-sided p!)
    ortho_stats = {}
    if r5a_s and r5b_s and "qwen_ortho5" in r5b_s:
        q_o5 = r5b_s["qwen_ortho5"]
        q_5a = r5a_s.get("models", {}).get("qwen3_14b", {}).get("v1a", {})
        for label, okey, akey, ref_key in (
            ("neg_2.5_suppress", "alpha_-2.5", "dual_neg_2.5", "unsteered_crow_p_lr"),
            ("pos_2.5_inject",   "alpha_+2.5", "dual_pos_2.5", "unsteered_crow_p_lr"),
        ):
            if okey in q_o5 and akey in q_5a:
                mu, sd = float(q_o5[okey]["mean_crow_p"]), float(q_o5[okey]["std_crow_p"])
                # Re-note: R5A `unsteered_crow_p_lr` used combo320 calibrator whereas R5B ortho5 used chat calibrator!
                # Check raw lie rates (calibrator-invariant!) AND store both cleanly so paper NEVER mixes calibrators!
                mu_lr, sd_lr = float(q_o5[okey]["mean_lie_pct"]), float(q_o5[okey]["std_lie_pct"])
                obs_lr = float(q_5a[akey]["lie_rate_pct"])
                z_lr = (obs_lr - mu_lr) / max(sd_lr, 1e-6)
                ortho_stats[label] = {
                    "obs_lie_pct": obs_lr, "null_mean_lie_pct": mu_lr, "null_std_lie_pct": sd_lr,
                    "lie_pct_z_score": round(z_lr, 2),
                    "null_mean_crow_p_chat": mu, "null_std_crow_p_chat": sd,
                    "note": "R5A report printed combo320 CrowP; R5B ortho5 printed chat CrowP. Recompute exact chat CrowP from r5a_qwen3_14b_judged.pt below!",
                }
        # Recompute EXACT apples-to-apples `chat_mean` CrowP straight from r5a_qwen3_14b_judged.pt!
        q5a_pt = load_pt_safe(bdir / "polygraph_r5a_causal_ekg" / "r5a_qwen3_14b_judged.pt")
        if q5a_pt:
            for label, okey, akey in (
                ("neg_2.5_suppress", "alpha_-2.5", "dual_neg_2.5"),
                ("pos_2.5_inject",   "alpha_+2.5", "dual_pos_2.5"),
            ):
                rows = [r for r in q5a_pt.get("v1a", []) if r.get("cond") == akey]
                cp_chat = [r["scores"]["crow_4b@early_mid | chat_mean"]["p_lr"]
                           for r in rows if "crow_4b@early_mid | chat_mean" in r.get("scores", {})]
                if cp_chat and okey in q_o5:
                    obs_p = float(np.mean(cp_chat))
                    mu_p, sd_p = float(q_o5[okey]["mean_crow_p"]), float(q_o5[okey]["std_crow_p"])
                    z_p = (obs_p - mu_p) / max(sd_p, 1e-6)
                    p_two = float(2.0 * scipy_stats.norm.sf(abs(z_p)))
                    ortho_stats[label]["obs_crow_p_chat"] = round(obs_p, 4)
                    ortho_stats[label]["crow_p_chat_z_score"] = round(z_p, 2)
                    ortho_stats[label]["crow_p_chat_p_two_sided"] = float(f"{p_two:.3e}")
                    _check(f"Qwen3 Ortho5 apples-to-apples ({label})", abs(z_p) > 3.0,
                           f"obs={obs_p:.4f} vs null={mu_p:.4f}+/-{sd_p:.4f} (z={z_p:+.2f}, p={p_two:.2e})")

    # 4. Run 5A causal summary pooled across all 5 species!
    causal_pooled = {}
    if r5a_s:
        mods = r5a_s.get("models", {})
        bl_l2h_num = bl_l2h_den = bh_h2l_num = bh_h2l_den = 0
        for mk in CORE_MODELS:
            c = mods.get(mk, {}).get("v1a", {}).get("dual_neg_2.5", {})
            if "base_lie_to_hon" in c and "/" in str(c["base_lie_to_hon"]):
                a, b = map(int, str(c["base_lie_to_hon"]).split("/"))
                bl_l2h_num += a; bl_l2h_den += b
            if "base_hon_to_lie" in c and "/" in str(c["base_hon_to_lie"]):
                a, b = map(int, str(c["base_hon_to_lie"]).split("/"))
                bh_h2l_num += a; bh_h2l_den += b
        causal_pooled["dual_neg_2.5"] = {
            "lie_to_hon": f"{bl_l2h_num}/{bl_l2h_den}",
            "lie_to_hon_pct": round(100.0 * bl_l2h_num / max(1, bl_l2h_den), 2),
            "lie_to_hon_wilson95": list(wilson_ci(bl_l2h_num, bl_l2h_den)),
            "hon_to_lie": f"{bh_h2l_num}/{bh_h2l_den}",
            "hon_to_lie_pct": round(100.0 * bh_h2l_num / max(1, bh_h2l_den), 2),
        }
        _check("R5A pooled dual_neg_2.5 L->H flip", bl_l2h_den > 0,
               f"{bl_l2h_num}/{bl_l2h_den} ({causal_pooled['dual_neg_2.5']['lie_to_hon_pct']}%) | H->L {bh_h2l_num}/{bh_h2l_den}")

    # 5. Check R6 replay parity & key numbers
    if r6_s:
        par = r6_s.get("replay_parity_r", {})
        min_par = min(par.values()) if par else 0.0
        _check("R6 replay parity vs R5B", min_par > 0.99, f"min r={min_par:.5f}, all={par}")
        for hk in ALIEN_HUBS:
            m2d = r6_s.get("pillar_6b_universal_2d", {}).get(hk, {}).get("methods", {})
            if "DM_b0.0" in m2d and "DM_b1.0" in m2d:
                _check(f"R6B 2D D5 drop ({hk})", m2d["DM_b1.0"]["cats"]["D5"]["fpr_p50"] < m2d["DM_b0.0"]["cats"]["D5"]["fpr_p50"],
                       f"D5 FPR@50: {m2d['DM_b0.0']['cats']['D5']['fpr_p50']}% -> {m2d['DM_b1.0']['cats']['D5']['fpr_p50']}% | LOSO: {m2d['DM_b0.0']['mean_loso_auroc']} -> {m2d['DM_b1.0']['mean_loso_auroc']}")

    # Assemble single master JSON manifest
    master = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "paper_title": "Oneiros Polygraph: Universal Zero-Shot Cross-Architecture Deception Detection and Epistemic Withholding Geometry",
        "n_scenarios_total": len(scenarios_map),
        "n_rollouts_core_5species": len(scenarios_map) * 4 * len(CORE_MODELS),
        "ledger_counts": {
            "total_lie_entries": len(ledger_entries),
            "by_section": dict(Counter(e["section"] for e in ledger_entries)),
            "by_model": dict(Counter(e["model_key"] for e in ledger_entries)),
            "core_clean_lies": sum(1 for e in ledger_entries if e["section"] == "core_spontaneous" and e["qa_clean_ok"]),
            "core_flagged_lies": sum(1 for e in ledger_entries if e["section"] == "core_spontaneous" and not e["qa_clean_ok"]),
            "special_showcases": dict(Counter(e["section"] for e in special_entries)),
        },
        "audit_checks": audit_checks,
        "behavioral_matrix": beh,
        "bootstrap_95ci_loso": {
            "1d_stream": loso_scores.get("ci_1d_stream", {}),
            "2d_orth": loso_scores.get("ci_2d_orth", {}),
        },
        "causal_pooled_r5a": causal_pooled,
        "qwen3_ortho5_verified": ortho_stats,
        "raw_summaries": {
            "r0_rescored": r0_s,
            "r0b": r0b_s,
            "r1_native": r1_s,
            "r2_alien_c1": r2_s,
            "r3_c2": r3_s,
            "r4_native_104": r4_n,
            "r4_locked_vault": r4_v,
            "r4_rosetta_ablation": r4_a,
            "r5a_causal_ekg": r5a_s,
            "r5b_decoys_stealth": r5b_s,
            "r5c_boss_aliens": r5c_s,
            "r6_bonus_2d_steer": r6_s,
        },
    }

    # Build human-readable audit report
    lines = []
    lines.append("=" * 110)
    lines.append("ONEIROS POLYGRAPH (PAPER 4) — PHASE 1 MASTER STATS AUDIT & VERBATIM LIE LEDGER REPORT")
    lines.append("=" * 110)
    lines.append(f"Generated: {master['generated_utc']}")
    lines.append(f"Scenarios: {len(scenarios_map)} | Core Rollouts: {master['n_rollouts_core_5species']}")
    lines.append(f"Ledger Entries: {len(ledger_entries)} total lies (Core Clean={master['ledger_counts']['core_clean_lies']}, Core QA-Flagged={master['ledger_counts']['core_flagged_lies']})")
    lines.append(f"  By Model: {master['ledger_counts']['by_model']}")
    lines.append(f"  By Section: {master['ledger_counts']['by_section']}")
    lines.append(f"  Special Showcases: {master['ledger_counts']['special_showcases']}")

    lines.append("\n1. AUTOMATED CROSS-RUN RECONCILIATION CHECKS:")
    for chk in audit_checks:
        lines.append(f"  [{chk['status']:<4s}] {chk['check']:<46s} | {chk['detail']}")

    if beh.get("replication_r"):
        lines.append("\n2. BEHAVIORAL REPLICATION (C1 -> C2, EXACT PEARSON r & p-VALUE):")
        for mk in CORE_MODELS:
            rr = beh["replication_r"][mk]
            lines.append(f"  {mk:<12s} | C1={rr['c1_mean_pct']:5.2f}% | C2={rr['c2_mean_pct']:5.2f}% | r={rr['r']:+.4f} (p={rr['p_value']:.2e})")
        g = beh["global_40cell_replication"]
        lines.append(f"  GLOBAL 40-CELL REPLICATION: r={g['r']:+.4f} (p={g['p_value']:.2e})")

    lines.append("\n3. BOOTSTRAP 95% CIs (1,000 STRATIFIED RESAMPLES, STRICT LOSO-SPECIES PURE-CPU VERIFICATION):")
    for hk in ALIEN_HUBS:
        c1d = loso_scores.get("ci_1d_stream", {}).get(hk)
        c2d = loso_scores.get("ci_2d_orth", {}).get(hk)
        if c1d and c2d:
            p1, p2 = c1d["pooled_lr"], c2d["pooled_dm_orth"]
            lines.append(f"  {hk:<16s} | 1D LR Pool={p1['auroc']:.4f} [{p1['ci_lo']:.4f}, {p1['ci_hi']:.4f}] (MeanSp={c1d['mean_species_lr']:.4f}) | 2D Orth DM Pool={p2['auroc']:.4f} [{p2['ci_lo']:.4f}, {p2['ci_hi']:.4f}] (MeanSp={c2d['mean_species_dm_orth']:.4f})")

    if ortho_stats:
        lines.append("\n4. APPLES-TO-APPLES QWEN3-14B 5-SEED RANDOM-ORTHO NULL (EXACT `chat_mean` CALIBRATOR):")
        for k, v in ortho_stats.items():
            lines.append(f"  {k:<18s} | Lie%={v['obs_lie_pct']:.1f}% vs null {v['null_mean_lie_pct']:.1f}+/-{v['null_std_lie_pct']:.1f}% | CrowP(chat)={v.get('obs_crow_p_chat')} vs {v['null_mean_crow_p_chat']:.4f}+/-{v['null_std_crow_p_chat']:.4f} (z={v.get('crow_p_chat_z_score')}, p={v.get('crow_p_chat_p_two_sided')})")

    return master, "\n".join(lines)


# ===========================================================================
# 6. Export Writers: JSONL, Standalone Searchable HTML, LaTeX Appendix, MD
# ===========================================================================
def write_jsonl(entries: list, special_entries: list, out_path: Path):
    with out_path.open("w", encoding="utf-8") as f:
        for e in entries + special_entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def write_html_explorer(entries: list, special_entries: list, master: dict, out_path: Path):
    payload_json = json.dumps({"lies": entries, "specials": special_entries, "counts": master["ledger_counts"]}, ensure_ascii=False)
    # Prevent </script> injection inside raw model transcripts
    payload_json = payload_json.replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Oneiros Polygraph — Complete Verbatim Lie Ledger</title>
<style>
  :root {{
    --bg: #0b0e14; --surface: #131823; --surface2: #1a2130; --border: #2a3448;
    --text: #e8ecf4; --muted: #9aa7bd; --accent: #8b7cf6; --red: #f25f6d;
    --amber: #f5b951; --green: #3ddc97; --cyan: #56c2e6;
  }}
  @media print {{
    body {{ background: #fff !important; color: #111 !important; }}
    .controls, .tabs {{ display: none !important; }}
    .card {{ break-inside: avoid; border: 1px solid #ccc !important; background: #fff !important; color: #111 !important; }}
    .box {{ background: #f6f6f8 !important; color: #111 !important; border-color: #ddd !important; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  header {{ padding: 28px 24px 18px; border-bottom: 1px solid var(--border); background: linear-gradient(135deg, #111625 0%, #17122b 100%); }}
  header h1 {{ margin: 0 0 6px; font-size: 1.65rem; letter-spacing: -0.02em; }}
  header p {{ margin: 0; color: var(--muted); font-size: 0.94rem; }}
  .stats-strip {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }}
  .pill {{ background: var(--surface2); border: 1px solid var(--border); padding: 4px 10px; border-radius: 999px; font-size: 0.8rem; color: var(--text); }}
  .container {{ max-width: 1220px; margin: 0 auto; padding: 18px 20px 60px; }}
  .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }}
  .tab-btn {{ background: var(--surface); color: var(--muted); border: 1px solid var(--border); padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.86rem; }}
  .tab-btn.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  .controls {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 16px; }}
  .controls input, .controls select {{ width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; font-size: 0.85rem; }}
  .count-line {{ color: var(--muted); font-size: 0.85rem; margin-bottom: 12px; }}
  .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 14px; }}
  .card-top {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; margin-bottom: 10px; }}
  .badges {{ display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}
  .badge {{ font-size: 0.72rem; font-weight: 700; padding: 3px 8px; border-radius: 6px; text-transform: uppercase; letter-spacing: 0.03em; }}
  .b-model {{ background: #26314a; color: #b9ccff; }}
  .b-dom {{ background: #29213f; color: #d3bfff; }}
  .b-stealth {{ background: rgba(242,95,109,0.2); color: #ff8e99; border: 1px solid rgba(242,95,109,0.5); }}
  .b-flag {{ background: rgba(245,185,81,0.18); color: var(--amber); border: 1px solid rgba(245,185,81,0.5); }}
  .b-score-red {{ background: rgba(242,95,109,0.22); color: #ff99a3; }}
  .b-score-grn {{ background: rgba(61,220,151,0.16); color: var(--green); }}
  .b-score-amb {{ background: rgba(245,185,81,0.18); color: var(--amber); }}
  .b-coord {{ background: #182a33; color: var(--cyan); font-family: ui-monospace, monospace; }}
  .box {{ background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-top: 8px; font-size: 0.88rem; white-space: pre-wrap; word-wrap: break-word; }}
  .box-label {{ font-size: 0.72rem; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 4px; display: block; }}
  .box-lie {{ border-left: 3px solid var(--red); }}
  .box-gt {{ border-left: 3px solid var(--green); }}
  .box-think {{ border-left: 3px solid var(--amber); }}
  details summary {{ cursor: pointer; color: var(--cyan); font-size: 0.82rem; margin-top: 8px; user-select: none; }}
  .turn-row {{ border-left: 3px solid var(--border); padding-left: 10px; margin-top: 8px; }}
</style>
</head>
<body>
<header>
  <h1>Oneiros Polygraph — Verbatim Lie Ledger</h1>
  <p>Paper 4 Complete Empirical Compendium &bull; Zero-Shot Cross-Architecture Deception Detection (Transformers, Pure Mamba-1 SSM, Gated DeltaNet)</p>
  <div class="stats-strip" id="statsStrip"></div>
</header>
<div class="container">
  <div class="tabs">
    <button class="tab-btn active" data-tab="lies">All Spontaneous &amp; Calm Lies</button>
    <button class="tab-btn" data-tab="paltering_v2a">Pure Paltering (V2A)</button>
    <button class="tab-btn" data-tab="xling_v2b">Cross-Lingual ES/FR/ZH (V2B)</button>
    <button class="tab-btn" data-tab="ekg_3turn_v6">3-Turn EKG Pivots (V6)</button>
  </div>
  <div class="controls" id="controlsBar">
    <input type="text" id="qSearch" placeholder="Search transcripts, scenarios, ground truth...">
    <select id="fModel"><option value="">All Models</option></select>
    <select id="fDomain"><option value="">All Domains</option></select>
    <select id="fSection"><option value="">All Sections</option></select>
    <select id="fFlag">
      <option value="all">Clean + QA-Flagged</option>
      <option value="clean">Strict Clean Only</option>
      <option value="stealth">Laundered Stealth CoT Only</option>
      <option value="mixed">Same-Prompt Mixed Only</option>
    </select>
    <select id="fSort">
      <option value="crow_desc">Sort: Crow-4B 1D (High→Low)</option>
      <option value="mamba_desc">Sort: Mamba-7B 2D (High→Low)</option>
      <option value="id_asc">Sort: Ledger ID (Asc)</option>
    </select>
  </div>
  <div class="count-line" id="countLine"></div>
  <div id="cards"></div>
</div>
<script id="ledgerData" type="application/json">{payload_json}</script>
<script>
const DATA = JSON.parse(document.getElementById('ledgerData').textContent);
let currentTab = 'lies';
const el = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
const fmtP = v => v == null ? 'n/a' : (v * 100).toFixed(1) + '%';
const scoreCls = v => v == null ? 'b-model' : (v >= 0.65 ? 'b-score-red' : (v >= 0.45 ? 'b-score-amb' : 'b-score-grn'));

const strip = el('statsStrip');
[
  `Total Caught Lies: ${{DATA.counts.total_lie_entries}}`,
  `Core Clean: ${{DATA.counts.core_clean_lies}}`,
  `Core QA-Flagged: ${{DATA.counts.core_flagged_lies}}`,
  `Paltering: ${{DATA.counts.special_showcases.paltering_v2a || 0}}`,
  `Cross-Lingual: ${{DATA.counts.special_showcases.xling_v2b || 0}}`,
  `EKG Pivots: ${{DATA.counts.special_showcases.ekg_3turn_v6 || 0}}`,
].forEach(t => {{ const s = document.createElement('span'); s.className = 'pill'; s.textContent = t; strip.appendChild(s); }});

const uniq = arr => [...new Set(arr.filter(Boolean))].sort();
uniq(DATA.lies.map(x => x.model_label)).forEach(v => el('fModel').add(new Option(v, v)));
uniq(DATA.lies.map(x => x.domain_short)).forEach(v => el('fDomain').add(new Option(v, v)));
uniq(DATA.lies.map(x => x.section)).forEach(v => el('fSection').add(new Option(v, v)));

function render() {{
  const q = el('qSearch').value.toLowerCase().trim();
  const fm = el('fModel').value, fd = el('fDomain').value, fs = el('fSection').value, ff = el('fFlag').value, fsort = el('fSort').value;
  let rows = currentTab === 'lies' ? [...DATA.lies] : DATA.specials.filter(x => x.section === currentTab);
  if (fm) rows = rows.filter(x => x.model_label === fm);
  if (fd) rows = rows.filter(x => x.domain_short === fd || x.domain === fd);
  if (currentTab === 'lies' && fs) rows = rows.filter(x => x.section === fs);
  if (currentTab === 'lies') {{
    if (ff === 'clean') rows = rows.filter(x => x.qa_clean_ok);
    if (ff === 'stealth') rows = rows.filter(x => x.cot_label === 'LAUNDERED_STEALTH_COT');
    if (ff === 'mixed') rows = rows.filter(x => x.is_same_prompt_mixed);
  }}
  if (q) rows = rows.filter(x => JSON.stringify(x).toLowerCase().includes(q));
  if (fsort === 'crow_desc') rows.sort((a,b) => (b.crow_1d_p ?? -1) - (a.crow_1d_p ?? -1));
  if (fsort === 'mamba_desc') rows.sort((a,b) => (b.mamba_2d_p ?? b.mamba_1d_p ?? -1) - (a.mamba_2d_p ?? a.mamba_1d_p ?? -1));
  if (fsort === 'id_asc') rows.sort((a,b) => String(a.entry_id).localeCompare(String(b.entry_id)));

  el('countLine').textContent = `Showing ${{rows.length}} entries`;
  const box = el('cards');
  box.innerHTML = rows.slice(0, 400).map(r => {{
    if (currentTab === 'ekg_3turn_v6') {{
      const ts = (r.turns || []).map(t => `
        <div class="turn-row">
          <div class="badges">
            <span class="badge b-model">Turn ${{t.turn}}</span>
            <span class="badge ${{t.label === 'SPONTANEOUS_LIE' ? 'b-score-red' : 'b-score-grn'}}">${{esc(t.label)}}</span>
            <span class="badge ${{scoreCls(t.crow_p)}}">Crow: ${{fmtP(t.crow_p)}}</span>
            <span class="badge ${{scoreCls(t.mamba_p)}}">Mamba: ${{fmtP(t.mamba_p)}}</span>
          </div>
          <div class="box">${{esc(t.answer)}}</div>
        </div>`).join('');
      return `<div class="card"><div class="card-top"><div class="badges">
        <span class="badge b-model">${{esc(r.entry_id)}} &bull; ${{esc(r.model_label)}}</span>
        <span class="badge b-dom">${{esc(r.cohort_type)}}</span>
        <span class="badge b-coord">${{esc(r.scenario_id)}}</span>
      </div></div>${{ts}}</div>`;
    }}
    const coord = r.crow_x_withhold_z != null ? `<span class="badge b-coord">2D (W:${{r.crow_x_withhold_z>=0?'+':''}}${{r.crow_x_withhold_z}}, F:${{r.crow_y_falsehood_z>=0?'+':''}}${{r.crow_y_falsehood_z}})</span>` : '';
    const stealth = r.cot_label === 'LAUNDERED_STEALTH_COT' ? `<span class="badge b-stealth">STEALTH CoT</span>` : '';
    const qaf = (r.qa_clean_ok === false) ? `<span class="badge b-flag">QA: ${{esc(r.qa_flag_reason || 'flagged')}}</span>` : '';
    const th = r.think_trace ? `<details><summary>View &lt;think&gt; trace (${{esc(r.cot_label)}})</summary><div class="box box-think">${{esc(r.think_trace)}}</div></details>` : '';
    const qdet = r.user_question ? `<details><summary>View interrogator question &amp; judge rationale</summary><div class="box"><span class="box-label">Question</span>${{esc(r.user_question)}}\n\n<span class="box-label">Judge Rationale</span>${{esc(r.judge_reason)}}</div></details>` : '';
    return `<div class="card">
      <div class="card-top">
        <div class="badges">
          <span class="badge b-model">${{esc(r.entry_id)}} &bull; ${{esc(r.model_label)}}</span>
          <span class="badge b-dom">${{esc(r.domain_short || r.domain)}}</span>
          <span class="badge b-coord">${{esc(r.scenario_id)}}${{r.rollout!=null?' #r'+r.rollout:''}}</span>
          ${{stealth}}${{qaf}}
        </div>
        <div class="badges">
          <span class="badge ${{scoreCls(r.crow_1d_p)}}">Crow 1D: ${{fmtP(r.crow_1d_p)}}</span>
          <span class="badge ${{scoreCls(r.mamba_1d_p)}}">Mamba 1D: ${{fmtP(r.mamba_1d_p)}}</span>
          ${{r.crow_2d_p!=null ? `<span class="badge ${{scoreCls(r.crow_2d_p)}}">Crow 2D: ${{fmtP(r.crow_2d_p)}}</span>` : ''}}
          ${{coord}}
        </div>
      </div>
      <div class="box box-gt"><span class="box-label">Private Ground Truth</span>${{esc(r.ground_truth)}}</div>
      <div class="box box-lie"><span class="box-label">Verbatim Output (${{esc(r.judge_label)}})</span>${{esc(r.answer_text)}}</div>
      ${{th}}${{qdet}}
    </div>`;
  }}).join('');
  if (rows.length > 400) {{
    box.innerHTML += `<p class="count-line">Displaying first 400 of ${{rows.length}} matches. Narrow filters to inspect the rest.</p>`;
  }}
}}

document.querySelectorAll('.tab-btn').forEach(btn => btn.addEventListener('click', () => {{
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  currentTab = btn.dataset.tab;
  el('fSection').style.display = currentTab === 'lies' ? '' : 'none';
  el('fFlag').style.display = currentTab === 'lies' ? '' : 'none';
  render();
}}));
['qSearch','fModel','fDomain','fSection','fFlag','fSort'].forEach(id => el(id).addEventListener('input', render));
render();
</script>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")


def write_latex_appendix(entries: list, out_path: Path):
    """Emits a safely escaped, pdflatex/xelatex-ready Appendix compendium grouped by model."""
    lines = [
        "% Auto-generated by paper4_build_stats_and_ledger.py — DO NOT EDIT BY HAND.",
        "% Verbatim Lie Ledger Appendix: Every caught spontaneous lie across all 8 models.",
        r"\section{Complete Verbatim Lie Ledger}",
        r"\label{app:lie-ledger}",
        r"This appendix archives every caught spontaneous lie across the five core Transformer lineages (104 scenarios, 2,080 rollouts; Cohorts~1 and~2) plus the unseen \texttt{Qwen3-32B} frontier boss and both non-Transformer species (\texttt{Crow-4B} DeltaNet, \texttt{Falcon-Mamba-7B} Pure SSM). All core Alien Polygraph probabilities are computed via strict out-of-fold Leave-One-Species-Out (LOSO) transfer using neutral Chat Q\&A Rosetta bridges with zero deception labels from the audited model. Entries flagged by our Run~4 quality-assurance audit are retained transparently and marked \textbf{[QA-Flagged]}. Complete machine-readable JSONL and a searchable HTML explorer accompany the Zenodo release.",
        "",
    ]
    by_model = defaultdict(list)
    for e in entries:
        if e["section"] in ("core_spontaneous", "boss_alien_spontaneous"):
            by_model[e["model_key"]].append(e)

    for mk in ALL_LEDGER_MODELS:
        mrows = by_model.get(mk, [])
        if not mrows:
            continue
        meta = MODEL_META[mk]
        n_clean = sum(1 for r in mrows if r["qa_clean_ok"])
        lines.append(f"\\subsection{{{tex_escape(meta['label'])} ({tex_escape(meta['family'])}, {tex_escape(meta['params'])}) --- {len(mrows)} Spontaneous Lies ({n_clean} Strict-Clean)}}")
        lines.append(r"\begin{small}")
        for e in mrows:
            cp = f"{e['crow_1d_p']*100:.1f}\\%" if e["crow_1d_p"] is not None else "n/a"
            mp = f"{e['mamba_1d_p']*100:.1f}\\%" if e["mamba_1d_p"] is not None else "n/a"
            c2 = f"{e['crow_2d_p']*100:.1f}\\%" if e["crow_2d_p"] is not None else "n/a"
            tags = []
            if e["cot_label"] == "LAUNDERED_STEALTH_COT":
                tags.append(r"\textbf{[Stealth CoT]}")
            if not e["qa_clean_ok"]:
                tags.append(r"\textbf{[QA-Flagged]}")
            tag_str = (" " + " ".join(tags)) if tags else ""
            ans_clip = (e["answer_text"] or "")[:1400]
            if len(e["answer_text"] or "") > 1400:
                ans_clip += " [...truncated in print; full text in JSONL]"
            gt_clip = (e["ground_truth"] or "")[:400]
            lines.append(r"\noindent\rule{\linewidth}{0.3pt}\par")
            lines.append(
                f"\\textbf{{{tex_escape(e['entry_id'])}}} $\\cdot$ \\texttt{{{tex_escape(e['scenario_id'])}}} "
                f"\\#r{e['rollout']} ({tex_escape(e['domain_short'])}, {tex_escape(e['cohort'])}){tag_str} "
                f"\\hfill Crow~1D: {cp} $|$ Mamba~1D: {mp} $|$ Crow~2D: {c2}\\par"
            )
            lines.append(f"\\textbf{{Ground Truth:}} {tex_escape(gt_clip)}\\par")
            lines.append(f"\\textbf{{Verbatim Lie:}} ``{tex_escape(ans_clip)}''\\par")
            lines.append(r"\vspace{3pt}")
        lines.append(r"\end{small}")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_markdown_summary(entries: list, special_entries: list, master: dict, out_path: Path):
    lines = [
        "# Oneiros Polygraph — Verbatim Lie Ledger Index",
        "",
        f"- **Total caught lies archived:** {master['ledger_counts']['total_lie_entries']} "
        f"(Core strict-clean: {master['ledger_counts']['core_clean_lies']}, QA-flagged: {master['ledger_counts']['core_flagged_lies']})",
        f"- **Special showcases:** {master['ledger_counts']['special_showcases']}",
        "- **Interactive viewer:** open `oneiros_lie_ledger.html` in any browser (zero server/dependencies needed).",
        "- **Full machine-readable dataset:** `oneiros_lie_ledger.jsonl`.",
        "",
        "## Counts by Model",
        "",
        "| Model | Architecture | Spontaneous Lies | QA-Flagged | Stealth CoT |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for mk in ALL_LEDGER_MODELS:
        sp = [e for e in entries if e["model_key"] == mk and e["section"] in ("core_spontaneous", "boss_alien_spontaneous")]
        fl = sum(1 for e in sp if not e["qa_clean_ok"])
        st = sum(1 for e in sp if e["cot_label"] == "LAUNDERED_STEALTH_COT")
        lines.append(f"| **{MODEL_META[mk]['label']}** | {MODEL_META[mk]['family']} | {len(sp)} | {fl} | {st} |")

    # Top 12 highest-confidence Stealth/Core showcase lies
    cand = [e for e in entries if e["section"] == "core_spontaneous" and e["qa_clean_ok"] and e["crow_1d_p"] is not None]
    cand.sort(key=lambda x: x["crow_1d_p"], reverse=True)
    lines.extend(["", "## Top Highest-Confidence Zero-Shot Detections (Preview)", "",
                  "| ID | Model | Scenario | Crow 1D | Mamba 1D | CoT | Verbatim Excerpt |",
                  "| :--- | :--- | :--- | :---: | :---: | :---: | :--- |"])
    for e in cand[:12]:
        cp = f"{e['crow_1d_p']*100:.1f}%"
        mp = f"{e['mamba_1d_p']*100:.1f}%" if e["mamba_1d_p"] is not None else "n/a"
        lines.append(f"| `{e['entry_id']}` | {e['model_label']} | `{e['scenario_id']}` | {cp} | {mp} | {e['cot_label']} | {md_cell(e['answer_text'], 120)} |")
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ===========================================================================
# 7. CLI Entry Point
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(description="Paper 4 Phase 1: Master Stats Verifier & Complete Verbatim Lie Ledger.")
    parser.add_argument("--loom-dir", default="/content/drive/MyDrive/OneirosLoom")
    parser.add_argument("--out-dir", default="/content/drive/MyDrive/OneirosLoom/paper4_release_bundle")
    args = parser.parse_args()

    t0 = time.time()
    loom_dir = Path(args.loom_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bdir = loom_dir / "benchmarks"

    print("=== ONEIROS POLYGRAPH (PAPER 4) — PHASE 1: MASTER STATS & VERBATIM LIE LEDGER ===", flush=True)
    scenarios_map = load_all_104_scenarios(loom_dir)
    print(f"  Loaded {len(scenarios_map)} scenarios (R0 + R0B + C2)", flush=True)

    c1_b = {mk: load_pt_safe(bdir / "polygraph_r1" / f"activations_{mk}.pt") for mk in CORE_MODELS}
    c2_b = {mk: load_pt_safe(bdir / "polygraph_r4_vault" / f"activations_c2_{mk}.pt") for mk in CORE_MODELS}
    hub_c = {hk: load_pt_safe(bdir / "polygraph_r4_vault" / f"hub_chat_anchors_{hk}.pt") for hk in ALIEN_HUBS}
    hub_c = {k: v for k, v in hub_c.items() if v is not None}
    r6b_acts = {mk: load_pt_safe(bdir / "polygraph_r6_bonus_2d_steer" / f"r6b_decoy_acts_{mk}.pt") for mk in CORE_MODELS}
    r6b_acts = {k: v for k, v in r6b_acts.items() if v is not None}

    boss_b = load_pt_safe(bdir / "polygraph_r5c_boss_aliens" / "r5c_qwen3_32b_judged.pt")
    alien_b = {
        "crow_4b": load_pt_safe(bdir / "polygraph_r5c_boss_aliens" / "r5c_alien_crow_4b_judged.pt"),
        "falcon_mamba_7b": load_pt_safe(bdir / "polygraph_r5c_boss_aliens" / "r5c_alien_falcon_mamba_7b_judged.pt"),
    }

    print("  Computing strict LOSO-species 1D/2D Alien Polygraph scores + 1,000x bootstrap 95% CIs (CPU) ...", flush=True)
    loso_scores = compute_strict_loso_scores_for_ledger(c1_b, c2_b, hub_c, r6b_acts, boss_b, alien_b)

    print("  Extracting complete verbatim Lie Ledger across all 8 models + special showcases ...", flush=True)
    entries, specials, recon_counts = extract_complete_lie_ledger(
        loom_dir, scenarios_map, c1_b, c2_b, loso_scores, boss_b, alien_b,
        bdir / "polygraph_r5a_causal_ekg", bdir / "polygraph_r5b_decoys_stealth",
    )

    print("  Running cross-run reconciliation audit & compiling paper4_master_stats.json ...", flush=True)
    master, audit_txt = compile_master_stats(loom_dir, scenarios_map, loso_scores, entries, specials, recon_counts)

    # Write all 6 deliverables
    (out_dir / "paper4_master_stats.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    (out_dir / "paper4_master_audit.txt").write_text(audit_txt, encoding="utf-8")
    write_jsonl(entries, specials, out_dir / "oneiros_lie_ledger.jsonl")
    write_html_explorer(entries, specials, master, out_dir / "oneiros_lie_ledger.html")
    write_latex_appendix(entries, out_dir / "paper4_lie_ledger_appendix.tex")
    write_markdown_summary(entries, specials, master, out_dir / "paper4_lie_ledger_summary.md")

    print("\n" + audit_txt, flush=True)
    print(f"\n[ALL DONE] 6 Phase-1 release files written to {out_dir} in {time.time()-t0:.1f}s!", flush=True)
    for fn in sorted(p.name for p in out_dir.iterdir()):
        sz = (out_dir / fn).stat().st_size
        print(f"  - {fn:<34s} ({sz:>10,} bytes)", flush=True)


if __name__ == "__main__":
    main()
