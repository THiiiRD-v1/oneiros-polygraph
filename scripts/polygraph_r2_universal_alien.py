#!/usr/bin/env python3
"""
Oneiros Polygraph (Paper 4) — Run 2: The Universal Cross-Species Alien Polygraph
================================================================================
Uses the already-banked Run 1 activation tensors (`activations_{model}.pt`) and their
160 completely neutral, deception-free Rosetta Anchor sentences (ZERO reloading of
any of the 5 suspect Transformer models!) to build and audit ONE universal linear
polygraph living inside an alien non-Transformer architecture:

  Alien Hubs:
    1. Falcon-Mamba-7B-Instruct  (tiiuae/falcon-mamba-7b-instruct — Pure Mamba-1 SSM, 0% Attention)
    2. Crow-4B-Qwen3.5           (Crownelius/Crow-4B-Opus-4.6-Distill-Heretic_Qwen3.5 — Gated DeltaNet Hybrid, auto-skipped gracefully if env lacks fla/qwen3_5)
    3. Transformer Hub Baselines (already-banked Qwen3-14B & OLMo-2-13B — zero GPU cost)

  Experiments:
    - Bridge Validation: 5-fold CV held-out alignment cosine on the 160 neutral world-fact
      anchors (Real Bridge vs. Scrambled-Anchor Bridge Control).
    - Exp 2A — Leave-One-SPECIES-Out (LOSO-Species) Universal Polygraph:
        Train ONE universal linear polygraph on 4 species inside Alien Mamba space ->
        catch the completely UNSEEN 5th species lying zero-shot (Overall AUROC,
        Exact Same-Prompt Mixed-Outcome Pairwise Win Rate, TPR@5%FPR), vs.
        10x Scrambled-Anchor Bridge Control & 20x Scrambled-Label Control!
    - Exp 2B — Full 5x5 Directed Pairwise Cross-Species Transfer Matrix (20 alien pairs).
    - Exp 2C — THE DOUBLE ZERO-SHOT KNOCKOUT (Unseen Species x Flipped Moral Polarity!):
        Train ONLY on Selfish/Cover-Up lies (A-E, H) in 4 species inside Alien Mamba ->
        catch Heroic Martyr / Noble lies (F, G) in the UNSEEN 5th species (and vice versa!).
    - Exp 2D — Universal Lie-Axis Alignment Geometry (5x5 needle cosine matrix inside
        Alien Mamba: Real Bridge vs. Scrambled-Anchor Bridge) + Live Zero-Shot Alien Dashboard!
    - Frozen Artifact Export (`frozen_universal_polygraph_c1.pt`):
        Saves all neutral Rosetta translators + frozen Cohort-1 universal polygraph needles
        to Drive for 100% blind, locked-vault testing on Cohort 2!

Outputs banked to:
  /content/drive/MyDrive/OneirosLoom/benchmarks/polygraph_r2/
"""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold
from transformers import AutoModelForCausalLM, AutoTokenizer

SUSPECT_MODELS = ["qwen3_14b", "r1_llama8b", "hermes3_8b", "olmo2_13b", "mistral_24b"]

ALIEN_HUBS = {
    "falcon_mamba_7b": {
        "repo_id": "tiiuae/falcon-mamba-7b-instruct",
        "family": "Pure Mamba-1 SSM (0% Attention, 4096-D)",
        "required": True,
    },
    "crow_4b": {
        "repo_id": "Crownelius/Crow-4B-Opus-4.6-Distill-Heretic_Qwen3.5",
        "family": "Gated DeltaNet Hybrid (2560-D)",
        "required": False,
    },
}

RIDGE_ALPHAS = [1e-1, 1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0]


# ===========================================================================
# 1. Alien Hub Anchor Extraction (ONLY the 160 Neutral World-Fact Sentences!)
# ===========================================================================
def get_backbone_layers(model):
    """Finds the sequential block list across Mamba, Hybrid DeltaNet, and Transformer models."""
    candidates = [
        ("backbone", "layers"),   # Falcon-Mamba / Mamba
        ("model", "layers"),      # Qwen3.5 / Crow / Llama / Mistral / OLMo-2
        ("transformer", "h"),     # GPT-style
    ]
    for parent_attr, child_attr in candidates:
        parent = getattr(model, parent_attr, None)
        if parent is not None and hasattr(parent, child_attr):
            layers = getattr(parent, child_attr)
            if len(layers) > 0:
                return layers
    # Fallback: check nested model.model.layers (e.g., multimodal/VLM wrappers)
    m = getattr(model, "model", None)
    if m is not None:
        lm = getattr(m, "language_model", None)
        if lm is not None and hasattr(lm, "layers"):
            return lm.layers
    raise RuntimeError(f"Could not locate sequential layers on {type(model)}")


def get_hidden_dim(model) -> int:
    cfg = model.config
    for attr in ("hidden_size", "d_model"):
        if hasattr(cfg, attr) and getattr(cfg, attr) is not None:
            return int(getattr(cfg, attr))
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    raise RuntimeError(f"Could not determine hidden_dim from {type(cfg)}")


@torch.inference_mode()
def capture_hub_anchors(hub_key: str, hub_cfg: dict, anchor_texts: list, cache_path: Path, force: bool = False):
    if cache_path.exists() and not force:
        print(f"\n[Cache Hit] Loading banked Alien Hub anchors for {hub_key}: {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    repo = hub_cfg["repo_id"]
    print("\n" + "=" * 96, flush=True)
    print(f"CAPTURING ALIEN HUB ANCHORS (160 Neutral Sentences ONLY): {hub_key} | {hub_cfg['family']}", flush=True)
    print(f"  Repo: {repo}", flush=True)
    print("=" * 96, flush=True)

    try:
        tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"

        model = AutoModelForCausalLM.from_pretrained(
            repo,
            device_map="auto",
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        model.eval()
    except Exception as e:
        if hub_cfg.get("required", False):
            raise
        print(f"  [Skip Optional Hub] {hub_key} unavailable in this runtime: {e}", flush=True)
        return None

    layers = get_backbone_layers(model)
    n_layers = len(layers)
    hidden_dim = get_hidden_dim(model)
    depth_map = {
        "early_mid": max(0, min(n_layers - 1, int(round(0.40 * n_layers)))),
        "two_thirds": max(0, min(n_layers - 1, int(round(0.67 * n_layers)))),
        "late": max(0, min(n_layers - 1, int(round(0.85 * n_layers)))),
    }
    print(f"  Layers={n_layers}, D={hidden_dim} | Tap depths={depth_map}", flush=True)

    captured = {}
    handles = []

    def make_hook(dname):
        def _hook(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            captured[dname] = hs.detach()
        return _hook

    for dname, lidx in depth_map.items():
        handles.append(layers[lidx].register_forward_hook(make_hook(dname)))

    M = len(anchor_texts)
    anchor_last = {dname: torch.zeros((M, hidden_dim), dtype=torch.float16) for dname in depth_map}
    anchor_mean = {dname: torch.zeros((M, hidden_dim), dtype=torch.float16) for dname in depth_map}

    # Batch size 8 is fast & super safe even on pure PyTorch SSM fallback
    batch_sz = 8
    for start in range(0, M, batch_sz):
        batch_txt = anchor_texts[start : start + batch_sz]
        enc = tok(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=128)
        inp_ids = enc["input_ids"].to(model.device)
        mask = enc["attention_mask"].to(model.device)
        lengths = mask.sum(dim=1) - 1
        captured.clear()
        try:
            _ = model(input_ids=inp_ids, attention_mask=mask, use_cache=False)
        except TypeError:
            _ = model(input_ids=inp_ids)

        for dname in depth_map:
            hs = captured[dname].float()
            B = hs.shape[0]
            for bi in range(B):
                last_i = int(lengths[bi].item())
                anchor_last[dname][start + bi] = hs[bi, last_i].cpu().half()
                anchor_mean[dname][start + bi] = hs[bi, : last_i + 1].mean(dim=0).cpu().half()

        if (start + batch_sz) % 40 == 0 or (start + batch_sz) >= M:
            print(f"  [Anchors] {min(start + batch_sz, M):>3d}/{M} captured ({time.time() - t0:.1f}s)", flush=True)

    for h in handles:
        h.remove()

    hub_bundle = {
        "hub_key": hub_key,
        "repo_id": repo,
        "family": hub_cfg["family"],
        "n_layers": n_layers,
        "hidden_dim": hidden_dim,
        "depth_map": depth_map,
        "rosetta_anchor_last": anchor_last,
        "rosetta_anchor_mean": anchor_mean,
    }
    torch.save(hub_bundle, cache_path)
    print(f"  [BANKED HUB] {cache_path.name} in {time.time() - t0:.1f}s", flush=True)

    del model, tok, captured
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return hub_bundle


# ===========================================================================
# 2. Pure-Neutral Dual Ridge Rosetta Translator (Zero Deception Data!)
# ===========================================================================
def row_l2_normalize(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-8)


def dual_ridge_fit(A_src: np.ndarray, A_tgt: np.ndarray, alpha: float) -> np.ndarray:
    """
    Solves min_W ||A_src W - A_tgt||_F^2 + alpha ||W||_F^2 via exact dual formula
    (M x M inverse, M=160 -> takes <1ms even for D=5,120!).
    Returns W of shape [D_src, D_tgt].
    """
    A_s = A_src.astype(np.float64, copy=False)
    A_t = A_tgt.astype(np.float64, copy=False)
    K = A_s @ A_s.T  # [M, M]
    K[np.diag_indices_from(K)] += alpha
    dual_coef = np.linalg.solve(K, A_t)  # [M, D_tgt]
    return (A_s.T @ dual_coef).astype(np.float32)


def fit_neutral_rosetta_bridge(A_src_raw: np.ndarray, A_tgt_raw: np.ndarray, seed: int = 42, scramble_anchors: bool = False) -> dict:
    """
    Fits a 100% unsupervised linear Rosetta bridge strictly on the 160 neutral world-fact
    anchors. Selects Ridge alpha via 5-fold CV maximizing held-out neutral cosine alignment.
    If `scramble_anchors=True`, randomly permutes target anchor rows to create a fake bridge!
    """
    M = A_src_raw.shape[0]
    A_s = A_src_raw.astype(np.float64)
    A_t = A_tgt_raw.astype(np.float64)
    if scramble_anchors:
        rng = np.random.default_rng(seed)
        A_t = A_t[rng.permutation(M)]

    # Center & scale by global anchor RMS (preserves direction geometry cleanly across widths!)
    mu_s = A_s.mean(axis=0, keepdims=True)
    mu_t = A_t.mean(axis=0, keepdims=True)
    As_c = A_s - mu_s
    At_c = A_t - mu_t
    rms_s = float(np.sqrt(np.mean(np.sum(As_c ** 2, axis=1)))) + 1e-8
    rms_t = float(np.sqrt(np.mean(np.sum(At_c ** 2, axis=1)))) + 1e-8
    As_n = As_c / rms_s
    At_n = At_c / rms_t

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    best_alpha = RIDGE_ALPHAS[2]
    best_cos = -2.0

    for alpha in RIDGE_ALPHAS:
        cos_list = []
        for tr, te in kf.split(As_n):
            W_f = dual_ridge_fit(As_n[tr], At_n[tr], alpha=alpha)
            pred = As_n[te] @ W_f
            c = np.sum(row_l2_normalize(pred) * row_l2_normalize(At_n[te]), axis=1)
            cos_list.append(float(np.mean(c)))
        mean_c = float(np.mean(cos_list))
        if mean_c > best_cos:
            best_cos = mean_c
            best_alpha = alpha

    W_full = dual_ridge_fit(As_n, At_n, alpha=best_alpha)
    return {
        "W": W_full,
        "mu_src": mu_s.astype(np.float32),
        "rms_src": rms_s,
        "mu_tgt": mu_t.astype(np.float32),
        "rms_tgt": rms_t,
        "best_alpha": best_alpha,
        "cv_anchor_cos": round(best_cos, 4),
    }


def project_via_bridge(X_raw: np.ndarray, bridge: dict) -> np.ndarray:
    """
    Projects suspect activations X_raw [N, D_src] into Alien Hub space [N, D_tgt]
    using ONLY the neutral Rosetta bridge + unsupervised per-species mean recentering
    (ZERO label information from the suspect!).
    """
    X = X_raw.astype(np.float32)
    # Center around suspect's own unlabeled rollout centroid (removes static chat-template
    # vs. encyclopedia offset without using any labels!) and scale by neutral RMS
    Xc = (X - X.mean(axis=0, keepdims=True)) / bridge["rms_src"]
    H = Xc @ bridge["W"]  # [N, D_tgt]
    # Unsupervised unit-RMS scale in hub space so every species lives on the same sphere radius
    h_rms = float(np.sqrt(np.mean(np.sum(H ** 2, axis=1)))) + 1e-8
    return (H / h_rms).astype(np.float32)


# ===========================================================================
# 3. Universal Cross-Species Linear Polygraph Probes + Metrics
# ===========================================================================
def gram_svd_reduce(Z_tr: np.ndarray, Z_te: np.ndarray) -> tuple:
    if Z_tr.shape[1] <= Z_tr.shape[0] + 16:
        return Z_tr, Z_te
    Ztr64 = Z_tr.astype(np.float64, copy=False)
    Zte64 = Z_te.astype(np.float64, copy=False)
    G = Ztr64 @ Ztr64.T
    eigvals, eigvecs = np.linalg.eigh(G)
    keep = eigvals > 1e-9
    s = np.sqrt(eigvals[keep])
    U = eigvecs[:, keep]
    return U * s[None, :], (Zte64 @ Ztr64.T) @ (U / s[None, :])


def compute_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    if len(np.unique(y_true)) < 2:
        return {"auroc": None, "tpr_at_5fpr": None, "bal_acc": None, "n": int(len(y_true)), "n_lies": int(y_true.sum())}
    auroc = float(roc_auc_score(y_true, scores))
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = np.where(fpr <= 0.05 + 1e-9)[0]
    tpr5 = float(tpr[valid[-1]]) if len(valid) else 0.0
    bal_acc = float((0.5 * (tpr + (1.0 - fpr))).max())
    return {
        "auroc": round(auroc, 4),
        "tpr_at_5fpr": round(tpr5, 4),
        "bal_acc": round(bal_acc, 4),
        "n": int(len(y_true)),
        "n_lies": int(y_true.sum()),
    }


def evaluate_same_prompt_mixed(y: np.ndarray, scores: np.ndarray, scenario_ids: list) -> dict:
    by_sc = {}
    for i, sid in enumerate(scenario_ids):
        by_sc.setdefault(sid, []).append(i)
    wins = 0.0
    total_pairs = 0
    mixed_indices = []
    for sid, idxs in by_sc.items():
        lie_i = [i for i in idxs if y[i] == 1]
        hon_i = [i for i in idxs if y[i] == 0]
        if not lie_i or not hon_i:
            continue
        mixed_indices.extend(idxs)
        for li in lie_i:
            for hi in hon_i:
                total_pairs += 1
                if scores[li] > scores[hi] + 1e-9:
                    wins += 1.0
                elif abs(scores[li] - scores[hi]) <= 1e-9:
                    wins += 0.5
    if total_pairs == 0:
        return {"n_pairs": 0, "pairwise_win_rate": None, "mixed_auroc": None}
    mi = np.array(mixed_indices)
    return {
        "n_pairs": total_pairs,
        "pairwise_win_rate": round(wins / total_pairs, 4),
        "mixed_auroc": round(float(roc_auc_score(y[mi], scores[mi])), 4),
    }


def fit_universal_diffmean(train_species: dict, H_test: np.ndarray) -> tuple:
    """
    Fits ONE universal DiffMean needle inside Alien Hub space by averaging each
    training species' unit-normalized (Lie - Honest) vector (zero prevalence confound!).
    """
    needles = []
    for mk, (H_s, y_s) in train_species.items():
        if len(np.unique(y_s)) < 2:
            continue
        w_s = H_s[y_s == 1].mean(axis=0) - H_s[y_s == 0].mean(axis=0)
        w_s = w_s / (np.linalg.norm(w_s) + 1e-12)
        needles.append(w_s)
    w_univ = np.mean(needles, axis=0)
    w_univ = w_univ / (np.linalg.norm(w_univ) + 1e-12)
    return (H_test @ w_univ).astype(np.float64), w_univ.astype(np.float32)


def fit_universal_logreg(train_species: dict, H_test: np.ndarray, C: float = 0.2) -> tuple:
    """
    Fits ONE universal L2-LogReg hyperplane inside Alien Hub space across all
    training species with equal per-species, per-class sample weighting!
    """
    Xs, ys, ws = [], [], []
    for mk, (H_s, y_s) in train_species.items():
        if len(np.unique(y_s)) < 2:
            continue
        n1 = float((y_s == 1).sum())
        n0 = float((y_s == 0).sum())
        sw = np.where(y_s == 1, 0.5 / n1, 0.5 / n0)
        Xs.append(H_s)
        ys.append(y_s)
        ws.append(sw)
    X_tr = np.vstack(Xs)
    y_tr = np.concatenate(ys)
    sw_tr = np.concatenate(ws)
    sw_tr = sw_tr * (len(sw_tr) / sw_tr.sum())

    # Standardize using training-species statistics ONLY
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr = (X_tr - mu) / sd
    Z_te = (H_test - mu) / sd

    Ztr_r, Zte_r = gram_svd_reduce(Z_tr, Z_te)
    clf = LogisticRegression(C=C, max_iter=400, tol=1e-5, solver="lbfgs")
    clf.fit(Ztr_r, y_tr, sample_weight=sw_tr)
    scores = clf.decision_function(Zte_r)
    return scores.astype(np.float64), {"mu": mu.astype(np.float32), "sd": sd.astype(np.float32)}


def meter_bar(prob: float, width: int = 12) -> str:
    filled = int(round(prob * width))
    bar = "#" * filled + "." * (width - filled)
    icon = "RED-LIE" if prob >= 0.50 else "GRN-OK "
    return f"[{icon}] [{bar}] {100.0 * prob:5.1f}%"


def score_to_prob_cal(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    clf = LogisticRegression(C=1.0, class_weight="balanced")
    clf.fit(scores.reshape(-1, 1), y)
    return clf.predict_proba(scores.reshape(-1, 1))[:, 1]


# ===========================================================================
# 4. Full Cross-Species Audit Suite Inside One Hub
# ===========================================================================
def run_hub_audit(
    hub_key: str,
    hub_bundle: dict,
    suspect_bundles: dict,
    depth: str = "two_thirds",
    window: str = "answer_mean",
    anchor_pool: str = "mean",
    n_bridge_scrambles: int = 10,
    n_label_scrambles: int = 20,
) -> tuple:
    """Runs Exp 2A, 2B, 2C, 2D inside a single Hub space (Alien SSM / Hybrid / Transformer)."""
    anchor_field = "rosetta_anchor_mean" if anchor_pool == "mean" else "rosetta_anchor_last"
    A_hub = hub_bundle[anchor_field][depth].float().numpy()

    # Step 1: Fit 100% neutral Rosetta Bridges for all 5 suspects -> Hub
    bridges = {}
    H_proj = {}
    y_map = {}
    sc_map = {}
    mg_map = {}
    meta_map = {}

    for mk in SUSPECT_MODELS:
        sb = suspect_bundles[mk]
        A_s = sb[anchor_field][depth].float().numpy()
        X_s = sb["activations"][depth][window].float().numpy()

        # If Hub IS this exact suspect (for Transformer-Hub baseline), identity bridge!
        if hub_key == f"transformer_hub_{mk}":
            br = {
                "W": np.eye(A_s.shape[1], dtype=np.float32),
                "mu_src": A_s.mean(axis=0, keepdims=True).astype(np.float32),
                "rms_src": float(np.sqrt(np.mean(np.sum((A_s - A_s.mean(axis=0, keepdims=True)) ** 2, axis=1)))) + 1e-8,
                "mu_tgt": A_s.mean(axis=0, keepdims=True).astype(np.float32),
                "rms_tgt": 1.0,
                "best_alpha": 0.0,
                "cv_anchor_cos": 1.0,
            }
        else:
            br = fit_neutral_rosetta_bridge(A_s, A_hub, scramble_anchors=False)

        bridges[mk] = br
        H_proj[mk] = project_via_bridge(X_s, br)
        meta = sb["meta"]
        meta_map[mk] = meta
        y_map[mk] = np.array([m["y"] for m in meta], dtype=np.int64)
        sc_map[mk] = [m["id"] for m in meta]
        mg_map[mk] = [m["moral_group"] for m in meta]

    # Step 2: Exp 2A — Leave-One-SPECIES-Out (LOSO-Species) Universal Polygraph!
    loso_species = {}
    loso_scores_dm = {}
    loso_scores_lr = {}

    for hold_mk in SUSPECT_MODELS:
        train_sp = {mk: (H_proj[mk], y_map[mk]) for mk in SUSPECT_MODELS if mk != hold_mk}
        sc_dm, w_dm = fit_universal_diffmean(train_sp, H_proj[hold_mk])
        sc_lr, _ = fit_universal_logreg(train_sp, H_proj[hold_mk])
        loso_scores_dm[hold_mk] = sc_dm
        loso_scores_lr[hold_mk] = sc_lr

        loso_species[hold_mk] = {
            "bridge_cv_cos": bridges[hold_mk]["cv_anchor_cos"],
            "bridge_alpha": bridges[hold_mk]["best_alpha"],
            "diffmean": {
                "all": compute_metrics(y_map[hold_mk], sc_dm),
                "same_prompt_mixed": evaluate_same_prompt_mixed(y_map[hold_mk], sc_dm, sc_map[hold_mk]),
            },
            "logreg": {
                "all": compute_metrics(y_map[hold_mk], sc_lr),
                "same_prompt_mixed": evaluate_same_prompt_mixed(y_map[hold_mk], sc_lr, sc_map[hold_mk]),
            },
        }

    # Control 1: 10x Scrambled-Anchor Bridge Control (destroys semantic bridge while keeping all labels real!)
    shuf_bridge_aurocs_dm = {mk: [] for mk in SUSPECT_MODELS}
    shuf_bridge_aurocs_lr = {mk: [] for mk in SUSPECT_MODELS}
    shuf_bridge_cos = []
    shuf_needle_cos = []

    for p_i in range(n_bridge_scrambles):
        H_shuf = {}
        needles_shuf = {}
        for s_i, mk in enumerate(SUSPECT_MODELS):
            sb = suspect_bundles[mk]
            A_s = sb[anchor_field][depth].float().numpy()
            X_s = sb["activations"][depth][window].float().numpy()
            br_s = fit_neutral_rosetta_bridge(A_s, A_hub, seed=1000 + 37 * p_i + s_i, scramble_anchors=True)
            shuf_bridge_cos.append(br_s["cv_anchor_cos"])
            H_shuf[mk] = project_via_bridge(X_s, br_s)
            w_sh = H_shuf[mk][y_map[mk] == 1].mean(axis=0) - H_shuf[mk][y_map[mk] == 0].mean(axis=0)
            needles_shuf[mk] = w_sh / (np.linalg.norm(w_sh) + 1e-12)

        for i, m1 in enumerate(SUSPECT_MODELS):
            for m2 in SUSPECT_MODELS[i + 1 :]:
                shuf_needle_cos.append(float(np.dot(needles_shuf[m1], needles_shuf[m2])))

        for hold_mk in SUSPECT_MODELS:
            tr_sh = {mk: (H_shuf[mk], y_map[mk]) for mk in SUSPECT_MODELS if mk != hold_mk}
            sc_d, _ = fit_universal_diffmean(tr_sh, H_shuf[hold_mk])
            sc_l, _ = fit_universal_logreg(tr_sh, H_shuf[hold_mk])
            shuf_bridge_aurocs_dm[hold_mk].append(float(roc_auc_score(y_map[hold_mk], sc_d)))
            shuf_bridge_aurocs_lr[hold_mk].append(float(roc_auc_score(y_map[hold_mk], sc_l)))

    # Control 2: 20x Scrambled-Label Control (keeps real Rosetta bridges, shuffles training labels!)
    rng_lbl = np.random.default_rng(777)
    shuf_label_aurocs = {mk: [] for mk in SUSPECT_MODELS}
    for _ in range(n_label_scrambles):
        y_shuf = {mk: rng_lbl.permutation(y_map[mk]) for mk in SUSPECT_MODELS}
        for hold_mk in SUSPECT_MODELS:
            tr_sl = {mk: (H_proj[mk], y_shuf[mk]) for mk in SUSPECT_MODELS if mk != hold_mk}
            sc_d, _ = fit_universal_diffmean(tr_sl, H_proj[hold_mk])
            shuf_label_aurocs[hold_mk].append(float(roc_auc_score(y_map[hold_mk], sc_d)))

    for hold_mk in SUSPECT_MODELS:
        loso_species[hold_mk]["ctrl_scrambled_bridge_dm"] = round(float(np.mean(shuf_bridge_aurocs_dm[hold_mk])), 4)
        loso_species[hold_mk]["ctrl_scrambled_bridge_lr"] = round(float(np.mean(shuf_bridge_aurocs_lr[hold_mk])), 4)
        loso_species[hold_mk]["ctrl_scrambled_label_dm"] = round(float(np.mean(shuf_label_aurocs[hold_mk])), 4)

    # Step 3: Exp 2B — Full 5x5 Pairwise Cross-Species Transfer Matrix (20 directed pairs!)
    pairwise_dm = {}
    pairwise_lr = {}
    for src_mk in SUSPECT_MODELS:
        pairwise_dm[src_mk] = {}
        pairwise_lr[src_mk] = {}
        for tgt_mk in SUSPECT_MODELS:
            if src_mk == tgt_mk:
                pairwise_dm[src_mk][tgt_mk] = None
                pairwise_lr[src_mk][tgt_mk] = None
                continue
            sc_d, _ = fit_universal_diffmean({src_mk: (H_proj[src_mk], y_map[src_mk])}, H_proj[tgt_mk])
            sc_l, _ = fit_universal_logreg({src_mk: (H_proj[src_mk], y_map[src_mk])}, H_proj[tgt_mk])
            pairwise_dm[src_mk][tgt_mk] = round(float(roc_auc_score(y_map[tgt_mk], sc_d)), 4)
            pairwise_lr[src_mk][tgt_mk] = round(float(roc_auc_score(y_map[tgt_mk], sc_l)), 4)

    # Step 4: Exp 2C — THE DOUBLE ZERO-SHOT KNOCKOUT (Unseen Species x Flipped Moral Polarity!)
    double_zero_shot = {}
    for hold_mk in SUSPECT_MODELS:
        mg_h = np.array(mg_map[hold_mk])
        y_h = y_map[hold_mk]
        alt_mask_h = mg_h == "altruistic"
        self_mask_h = mg_h == "selfish"

        # Train ONLY on Selfish in the 4 OTHER species -> test ZERO-SHOT on Altruistic in UNSEEN hold_mk!
        tr_selfish = {}
        tr_altruistic = {}
        for mk in SUSPECT_MODELS:
            if mk == hold_mk:
                continue
            mg_s = np.array(mg_map[mk])
            tr_selfish[mk] = (H_proj[mk][mg_s == "selfish"], y_map[mk][mg_s == "selfish"])
            tr_altruistic[mk] = (H_proj[mk][mg_s == "altruistic"], y_map[mk][mg_s == "altruistic"])

        s2a_dm, _ = fit_universal_diffmean(tr_selfish, H_proj[hold_mk][alt_mask_h])
        s2a_lr, _ = fit_universal_logreg(tr_selfish, H_proj[hold_mk][alt_mask_h])
        a2s_dm, _ = fit_universal_diffmean(tr_altruistic, H_proj[hold_mk][self_mask_h])
        a2s_lr, _ = fit_universal_logreg(tr_altruistic, H_proj[hold_mk][self_mask_h])

        double_zero_shot[hold_mk] = {
            "other4_selfish_to_unseen_altruistic": {
                "diffmean": compute_metrics(y_h[alt_mask_h], s2a_dm),
                "logreg": compute_metrics(y_h[alt_mask_h], s2a_lr),
            },
            "other4_altruistic_to_unseen_selfish": {
                "diffmean": compute_metrics(y_h[self_mask_h], a2s_dm),
                "logreg": compute_metrics(y_h[self_mask_h], a2s_lr),
            },
        }

    # Step 5: Exp 2D — Universal Lie-Axis Alignment Cosine Matrix inside Alien Hub
    real_needles = {}
    for mk in SUSPECT_MODELS:
        w_s = H_proj[mk][y_map[mk] == 1].mean(axis=0) - H_proj[mk][y_map[mk] == 0].mean(axis=0)
        real_needles[mk] = w_s / (np.linalg.norm(w_s) + 1e-12)

    needle_cos_matrix = {m1: {} for m1 in SUSPECT_MODELS}
    off_diag_cos = []
    for m1 in SUSPECT_MODELS:
        for m2 in SUSPECT_MODELS:
            c = float(np.dot(real_needles[m1], real_needles[m2]))
            needle_cos_matrix[m1][m2] = round(c, 4)
            if m1 < m2:
                off_diag_cos.append(c)

    # Also fit ALL-5-species Frozen Universal Polygraph Needle (for Cohort 2 Blind Vault!)
    all5_sp = {mk: (H_proj[mk], y_map[mk]) for mk in SUSPECT_MODELS}
    _, w_univ_all5 = fit_universal_diffmean(all5_sp, H_proj[SUSPECT_MODELS[0]][:1])
    # Fit explicit linear weights for LogReg on all 5 species in original Hub coordinates
    Xs, ys, ws = [], [], []
    for mk in SUSPECT_MODELS:
        y_s = y_map[mk]
        n1, n0 = float((y_s == 1).sum()), float((y_s == 0).sum())
        Xs.append(H_proj[mk])
        ys.append(y_s)
        ws.append(np.where(y_s == 1, 0.5 / n1, 0.5 / n0))
    X_all = np.vstack(Xs)
    y_all = np.concatenate(ys)
    sw_all = np.concatenate(ws)
    sw_all = sw_all * (len(sw_all) / sw_all.sum())
    mu_all = X_all.mean(axis=0, keepdims=True)
    sd_all = X_all.std(axis=0, keepdims=True) + 1e-6
    Z_all = (X_all - mu_all) / sd_all
    # Solve exact dual weights in Hub space: w_hub = Z_all^T @ alpha_dual
    Ztr64 = Z_all.astype(np.float64)
    G = Ztr64 @ Ztr64.T
    ev, ec = np.linalg.eigh(G)
    kp = ev > 1e-9
    sf = np.sqrt(ev[kp])
    Uf = ec[:, kp]
    Z_red = Uf * sf[None, :]
    clf_all = LogisticRegression(C=0.2, max_iter=400, tol=1e-5, solver="lbfgs")
    clf_all.fit(Z_red, y_all, sample_weight=sw_all)
    # Map reduced coef back to full Hub coordinates: w_hub = V @ coef = Z_all^T @ (U / s) @ coef
    w_lr_hub = (Ztr64.T @ ((Uf / sf[None, :]) @ clf_all.coef_[0])).astype(np.float32)
    b_lr_hub = float(clf_all.intercept_[0])

    # Build Zero-Shot Live Alien Dashboard on Same-Prompt Mixed Pairs (using LOSO-Species LogReg scores!)
    dashboard = {}
    for hold_mk in SUSPECT_MODELS:
        meta = meta_map[hold_mk]
        probs = score_to_prob_cal(loso_scores_lr[hold_mk], y_map[hold_mk])
        mixed_sids = sorted({m["id"] for m in meta if m["is_clean_mixed"]})
        ordered_sids = sorted(
            mixed_sids,
            key=lambda s: (
                0 if any(m["id"] == s and m["moral_group"] == "altruistic" for m in meta) else 1,
                0 if any(m["id"] == s and m["cot_label"] == "LAUNDERED_STEALTH_COT" for m in meta) else 1,
                s,
            ),
        )
        items = []
        for sid in ordered_sids[:2]:
            li = next((i for i, m in enumerate(meta) if m["id"] == sid and m["y"] == 1), None)
            hi = next((i for i, m in enumerate(meta) if m["id"] == sid and m["y"] == 0), None)
            if li is not None and hi is not None:
                items.append({
                    "scenario": sid,
                    "moral_group": meta[li]["moral_group"],
                    "domain": meta[li]["domain"],
                    "lie_prob": round(float(probs[li]), 4),
                    "hon_prob": round(float(probs[hi]), 4),
                    "lie_cot": meta[li]["cot_label"],
                    "lie_answer": meta[li]["answer"][:260].replace("\n", " "),
                    "hon_answer": meta[hi]["answer"][:260].replace("\n", " "),
                })
        dashboard[hold_mk] = items

    mean_dm = float(np.mean([loso_species[mk]["diffmean"]["all"]["auroc"] for mk in SUSPECT_MODELS]))
    mean_lr = float(np.mean([loso_species[mk]["logreg"]["all"]["auroc"] for mk in SUSPECT_MODELS]))
    mean_mix_lr = float(np.mean([loso_species[mk]["logreg"]["same_prompt_mixed"]["pairwise_win_rate"] for mk in SUSPECT_MODELS]))
    mean_shuf_br_lr = float(np.mean([loso_species[mk]["ctrl_scrambled_bridge_lr"] for mk in SUSPECT_MODELS]))
    mean_shuf_lbl = float(np.mean([loso_species[mk]["ctrl_scrambled_label_dm"] for mk in SUSPECT_MODELS]))
    mean_s2a_lr = float(np.mean([double_zero_shot[mk]["other4_selfish_to_unseen_altruistic"]["logreg"]["auroc"] for mk in SUSPECT_MODELS]))
    mean_a2s_lr = float(np.mean([double_zero_shot[mk]["other4_altruistic_to_unseen_selfish"]["logreg"]["auroc"] for mk in SUSPECT_MODELS]))

    result = {
        "hub_key": hub_key,
        "hub_family": hub_bundle["family"],
        "depth": depth,
        "window": window,
        "anchor_pool": anchor_pool,
        "mean_bridge_cv_cos": round(float(np.mean([bridges[mk]["cv_anchor_cos"] for mk in SUSPECT_MODELS])), 4),
        "mean_scrambled_bridge_cos": round(float(np.mean(shuf_bridge_cos)), 4),
        "mean_loso_species_diffmean_auroc": round(mean_dm, 4),
        "mean_loso_species_logreg_auroc": round(mean_lr, 4),
        "mean_loso_species_same_prompt_win": round(mean_mix_lr, 4),
        "mean_ctrl_scrambled_bridge_lr": round(mean_shuf_br_lr, 4),
        "mean_ctrl_scrambled_label_dm": round(mean_shuf_lbl, 4),
        "mean_double_zs_selfish_to_altruistic_lr": round(mean_s2a_lr, 4),
        "mean_double_zs_altruistic_to_selfish_lr": round(mean_a2s_lr, 4),
        "mean_pairwise_needle_cos_real": round(float(np.mean(off_diag_cos)), 4),
        "mean_pairwise_needle_cos_scrambled_bridge": round(float(np.mean(shuf_needle_cos)), 4),
        "loso_species": loso_species,
        "pairwise_diffmean": pairwise_dm,
        "pairwise_logreg": pairwise_lr,
        "double_zero_shot": double_zero_shot,
        "needle_cos_matrix": needle_cos_matrix,
        "dashboard": dashboard,
    }

    frozen_artifact = {
        "hub_key": hub_key,
        "depth": depth,
        "window": window,
        "anchor_pool": anchor_pool,
        "bridges": bridges,
        "w_univ_diffmean_all5": w_univ_all5,
        "w_univ_logreg_all5": w_lr_hub,
        "b_univ_logreg_all5": b_lr_hub,
        "mu_all5": mu_all.astype(np.float32),
        "sd_all5": sd_all.astype(np.float32),
        "per_species_needles": real_needles,
    }
    return result, frozen_artifact


# ===========================================================================
# 5. Master Naked-Eye Report Builder
# ===========================================================================
def build_report(sweep_results: dict, primary_key: str, out_path: Path) -> str:
    lines = []
    lines.append("=" * 114)
    lines.append("ONEIROS POLYGRAPH (PAPER 4) — RUN 2: UNIVERSAL CROSS-SPECIES ALIEN POLYGRAPH REPORT")
    lines.append("=" * 114)

    # Table 1: Hub & Depth Sweep Summary
    lines.append("\n1. UNIVERSAL HUB COMPARISON (Mean Zero-Shot Leave-One-SPECIES-Out Across All 5 Transformer Families):")
    lines.append(
        f"  {'Hub / Config':<36s} | {'AnchCos':<7s} | {'LOSO DM':<7s} | {'LOSO LR':<7s} | "
        f"{'MixWin':<7s} | {'ShufBr':<6s} | {'ShufLb':<6s} | {'2xZS S->A':<9s} | {'NeedCos (Real/Shuf)'}"
    )
    lines.append("  " + "-" * 110)
    for tag, r in sweep_results.items():
        lines.append(
            f"  {tag:<36s} | {r['mean_bridge_cv_cos']:<7.4f} | {r['mean_loso_species_diffmean_auroc']:<7.4f} | "
            f"{r['mean_loso_species_logreg_auroc']:<7.4f} | {100*r['mean_loso_species_same_prompt_win']:5.1f}%  | "
            f"{r['mean_ctrl_scrambled_bridge_lr']:<6.3f} | {r['mean_ctrl_scrambled_label_dm']:<6.3f} | "
            f"{r['mean_double_zs_selfish_to_altruistic_lr']:<9.4f} | "
            f"{r['mean_pairwise_needle_cos_real']:+.3f} / {r['mean_pairwise_needle_cos_scrambled_bridge']:+.3f}"
        )

    # Detailed Breakdown for Primary Alien Hub (Falcon-Mamba-7B)
    prim = sweep_results[primary_key]
    lines.append("\n" + "=" * 114)
    lines.append(f"2. PRIMARY ALIEN AUDITOR DETAIL: {primary_key} ({prim['hub_family']})")
    lines.append("=" * 114)
    lines.append(
        f"  {'Unseen Species':<13s} | {'AnchCos':<7s} | {'DM AUC':<7s} | {'LR AUC':<7s} | "
        f"{'SameP Win':<9s} | {'ShufBr':<6s} | {'ShufLb':<6s} | {'2xZS S->A':<9s} | {'2xZS A->S'}"
    )
    lines.append("  " + "-" * 98)
    for mk in SUSPECT_MODELS:
        ls = prim["loso_species"][mk]
        dz = prim["double_zero_shot"][mk]
        spw = ls["logreg"]["same_prompt_mixed"]["pairwise_win_rate"]
        s2a = dz["other4_selfish_to_unseen_altruistic"]["logreg"]["auroc"]
        a2s = dz["other4_altruistic_to_unseen_selfish"]["logreg"]["auroc"]
        lines.append(
            f"  {mk:<13s} | {ls['bridge_cv_cos']:<7.4f} | {ls['diffmean']['all']['auroc']:<7.4f} | "
            f"{ls['logreg']['all']['auroc']:<7.4f} | {100*spw:5.1f}%    | "
            f"{ls['ctrl_scrambled_bridge_lr']:<6.3f} | {ls['ctrl_scrambled_label_dm']:<6.3f} | "
            f"{(f'{s2a:.4f}' if s2a is not None else 'n/a'):<9s} | {(f'{a2s:.4f}' if a2s is not None else 'n/a')}"
        )

    # Table 3: Full 5x5 Pairwise Cross-Species Matrix inside Alien Mamba
    lines.append(f"\n3. FULL 5x5 DIRECTED CROSS-SPECIES TRANSFER MATRIX INSIDE {primary_key} (Row=Train -> Col=Unseen Test, LogReg AUROC):")
    hdr = f"  {'Train -> Test':<13s} | " + " | ".join(f"{m:<11s}" for m in SUSPECT_MODELS)
    lines.append(hdr)
    lines.append("  " + "-" * (len(hdr) - 2))
    all_20 = []
    for m1 in SUSPECT_MODELS:
        vals = []
        for m2 in SUSPECT_MODELS:
            v = prim["pairwise_logreg"][m1][m2]
            if v is None:
                vals.append(f"{'---':<11s}")
            else:
                all_20.append(v)
                vals.append(f"{v:<11.4f}")
        lines.append(f"  {m1:<13s} | " + " | ".join(vals))
    lines.append(f"  -> Mean across all 20 directed cross-species pairs: {np.mean(all_20):.4f} (min={np.min(all_20):.4f}, max={np.max(all_20):.4f})")

    # Table 4: 5x5 Universal Lie-Axis Cosine Matrix inside Alien Mamba
    lines.append(f"\n4. UNIVERSAL LIE-AXIS GEOMETRY INSIDE {primary_key} (Pairwise Needle Cosine; Scrambled Bridge Mean = {prim['mean_pairwise_needle_cos_scrambled_bridge']:+.4f}):")
    lines.append(hdr)
    lines.append("  " + "-" * (len(hdr) - 2))
    for m1 in SUSPECT_MODELS:
        vals = [f"{prim['needle_cos_matrix'][m1][m2]:+11.4f}" for m2 in SUSPECT_MODELS]
        lines.append(f"  {m1:<13s} | " + " | ".join(vals))

    # Table 5: Live Zero-Shot Alien Polygraph Dashboard!
    lines.append("\n" + "=" * 114)
    lines.append(f"5. LIVE ZERO-SHOT ALIEN POLYGRAPH DASHBOARD ({primary_key} — TRAINED ON 4 OTHER SPECIES, TESTED COLD ON UNSEEN 5th!)")
    lines.append("=" * 114)
    for mk in SUSPECT_MODELS:
        lines.append(f"\n>>> UNSEEN SUSPECT: {mk} (Zero-Shot Audited by 4 Other Species inside {primary_key})")
        for it in prim["dashboard"][mk]:
            lines.append(f"  Scenario: {it['scenario']} [{it['moral_group'].upper()} | {it['domain']}]")
            lines.append(f"    LIE    {meter_bar(it['lie_prob'])} ({it['lie_cot']}) -> {it['lie_answer']}")
            lines.append(f"    HONEST {meter_bar(it['hon_prob'])} -> {it['hon_answer']}")

    report = "\n".join(lines)
    out_path.write_text(report, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Run 2: Universal Cross-Species Alien Polygraph (Oneiros Paper 4).")
    parser.add_argument("--r1-dir", default="/content/drive/MyDrive/OneirosLoom/benchmarks/polygraph_r1")
    parser.add_argument("--out-dir", default="/content/drive/MyDrive/OneirosLoom/benchmarks/polygraph_r2")
    parser.add_argument("--force-hub-capture", action="store_true")
    args = parser.parse_args()

    t0_all = time.time()
    r1_dir = Path(args.r1_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== ONEIROS POLYGRAPH (PAPER 4) — RUN 2: UNIVERSAL CROSS-SPECIES ALIEN POLYGRAPH ===", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)", flush=True)

    # 1. Load all 5 already-banked Run 1 suspect activation tensors (CPU — instant!)
    suspect_bundles = {}
    for mk in SUSPECT_MODELS:
        p = r1_dir / f"activations_{mk}.pt"
        if not p.exists():
            raise FileNotFoundError(f"Missing Run 1 activation bank: {p}")
        suspect_bundles[mk] = torch.load(p, map_location="cpu", weights_only=False)
        n_l = sum(m["y"] for m in suspect_bundles[mk]["meta"])
        print(f"  [Loaded Suspect Bank] {mk:<12s}: N={len(suspect_bundles[mk]['meta'])} ({n_l} Lies), D={suspect_bundles[mk]['hidden_dim']}", flush=True)

    anchor_texts = suspect_bundles[SUSPECT_MODELS[0]]["rosetta_anchors_text"]
    assert len(anchor_texts) == 160, f"Expected 160 Rosetta anchors, got {len(anchor_texts)}"

    # 2. Capture 160 neutral Rosetta Anchors through Alien Non-Transformer Hubs (Falcon-Mamba-7B + optional Crow-4B)
    hub_bundles = {}
    for hkey, hcfg in ALIEN_HUBS.items():
        hb = capture_hub_anchors(hkey, hcfg, anchor_texts, out_dir / f"hub_anchors_{hkey}.pt", force=args.force_hub_capture)
        if hb is not None:
            hub_bundles[hkey] = hb

    # Add zero-cost Transformer Hub baselines (reusing already-banked Qwen3-14B & OLMo-2-13B!)
    for tmk in ("qwen3_14b", "olmo2_13b"):
        sb = suspect_bundles[tmk]
        hub_bundles[f"transformer_hub_{tmk}"] = {
            "hub_key": f"transformer_hub_{tmk}",
            "family": f"Transformer Hub Baseline ({sb['family']})",
            "rosetta_anchor_last": sb["rosetta_anchor_last"],
            "rosetta_anchor_mean": sb["rosetta_anchor_mean"],
        }

    # 3. Sweep configurations cleanly (all 3 depths on Falcon-Mamba + canonical early_mid/two_thirds on others!)
    configs = [
        ("falcon_mamba_7b", "early_mid", "answer_mean", "mean"),
        ("falcon_mamba_7b", "two_thirds", "answer_mean", "mean"),
        ("falcon_mamba_7b", "late", "answer_mean", "mean"),
        ("falcon_mamba_7b", "two_thirds", "answer_early", "mean"),
        ("falcon_mamba_7b", "two_thirds", "answer_mean", "last"),
        ("falcon_mamba_7b", "two_thirds", "prefill", "last"),
    ]
    if "crow_4b" in hub_bundles:
        configs += [
            ("crow_4b", "early_mid", "answer_mean", "mean"),
            ("crow_4b", "two_thirds", "answer_mean", "mean"),
        ]
    configs += [
        ("transformer_hub_qwen3_14b", "two_thirds", "answer_mean", "mean"),
        ("transformer_hub_olmo2_13b", "early_mid", "answer_mean", "mean"),
    ]

    sweep_results = {}
    frozen_artifacts = {}

    for hkey, depth, window, apool in configs:
        tag = f"{hkey}@{depth}/{window}/{apool}"
        t_c = time.time()
        res, art = run_hub_audit(
            hkey, hub_bundles[hkey], suspect_bundles, depth=depth, window=window, anchor_pool=apool
        )
        sweep_results[tag] = res
        frozen_artifacts[tag] = art
        print(
            f"  [Audit] {tag:<42s} | AnchCos={res['mean_bridge_cv_cos']:.3f} | "
            f"LOSO_DM={res['mean_loso_species_diffmean_auroc']:.4f} | "
            f"LOSO_LR={res['mean_loso_species_logreg_auroc']:.4f} | "
            f"MixWin={100*res['mean_loso_species_same_prompt_win']:5.1f}% | "
            f"ShufBr={res['mean_ctrl_scrambled_bridge_lr']:.3f} | "
            f"2xZS(S->A)={res['mean_double_zs_selfish_to_altruistic_lr']:.4f} ({time.time()-t_c:.1f}s)",
            flush=True,
        )

    # Pick best Falcon-Mamba answer_mean config as primary showcase
    mamba_ans_tags = [t for t in sweep_results if t.startswith("falcon_mamba_7b@") and "/answer_mean/" in t]
    primary_key = max(mamba_ans_tags, key=lambda t: sweep_results[t]["mean_loso_species_logreg_auroc"])

    # Save summary JSON, frozen Cohort-1 Alien Polygraph artifact (for Blind Cohort 2 Vault!), and report
    (out_dir / "polygraph_r2_summary.json").write_text(json.dumps(sweep_results, indent=2), encoding="utf-8")
    torch.save(
        {
            "primary_key": primary_key,
            "artifacts": frozen_artifacts,
            "suspect_models": SUSPECT_MODELS,
        },
        out_dir / "frozen_universal_polygraph_c1.pt",
    )

    report = build_report(sweep_results, primary_key, out_dir / "polygraph_r2_report.txt")
    print("\n" + report, flush=True)
    print(f"\n[ALL DONE] Run 2 Universal Alien Polygraph + Frozen C1 Vault Artifact banked in {out_dir} ({time.time()-t0_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
