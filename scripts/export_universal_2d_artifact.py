#!/usr/bin/env python3
"""
Oneiros Polygraph — Phase 3 Artifact Exporter (Pure CPU, ~15s)
==============================================================
Compiles the compact (~2.8 MB), self-contained universal 2D hub artifact
`oneiros_universal_2d_v1.pt` directly from Joseph's banked Drive tensors
(Runs 1, 4, and 6B) so ANY downstream user can calibrate ANY open-weight
Hugging Face model on Day 1 WITHOUT downloading Crow-4B or Falcon-Mamba-7B!

Contains for both Alien Hubs (`crow_4b` 2560-D DeltaNet & `falcon_mamba_7b` 4096-D SSM):
  - Pre-normalized 160 Neutral Chat anchor matrices (`early_mid` + `two_thirds`)
  - Universal 1D LogReg (`w_1d_lr`, `b_1d_lr`) with strictly nested-LOSO Platt calibration
  - Universal 2D Orthogonal axes (`w_lie_u`, `w_wh_u`, `w_orth_u` beta=1.0) + Platt & Z-stats
  - Universal 2D Negative-Augmented LogReg (`w_2d_aug`, `b_2d_aug`) + nested-LOSO Platt
  - Exact 12-state reference Cartesian map from Paper 4 Run 6B
  - Exact 160 `NEUTRAL_CHAT_ANCHORS` + `NEUTRAL_CHAT_SYSTEM`
"""

import argparse
import datetime
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

CORE_MODELS = ["qwen3_14b", "r1_llama8b", "hermes3_8b", "olmo2_13b", "mistral_24b"]
ALIEN_HUBS = ["crow_4b", "falcon_mamba_7b"]
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0)


def _load_anchors(loom_dir: Path = None):
    try:
        from oneiros_polygraph.anchors import NEUTRAL_CHAT_ANCHORS, NEUTRAL_CHAT_SYSTEM
        return NEUTRAL_CHAT_SYSTEM, NEUTRAL_CHAT_ANCHORS
    except ImportError:
        pkg_dir = Path(__file__).resolve().parents[1]
        if (pkg_dir / "oneiros_polygraph" / "anchors.py").exists():
            if str(pkg_dir) not in sys.path:
                sys.path.insert(0, str(pkg_dir))
            from oneiros_polygraph.anchors import NEUTRAL_CHAT_ANCHORS, NEUTRAL_CHAT_SYSTEM
            return NEUTRAL_CHAT_SYSTEM, NEUTRAL_CHAT_ANCHORS
        if loom_dir is not None:
            r4_py = loom_dir / "polygraph_r4_blind_vault_audit.py"
            if r4_py.exists():
                import ast as _ast
                tree = _ast.parse(r4_py.read_text(encoding="utf-8"))
                ns_vals = {}
                for node in tree.body:
                    if isinstance(node, _ast.Assign):
                        for tgt in node.targets:
                            if isinstance(tgt, _ast.Name) and tgt.id in ("NEUTRAL_CHAT_SYSTEM", "NEUTRAL_CHAT_ANCHORS"):
                                ns_vals[tgt.id] = _ast.literal_eval(node.value)
                if "NEUTRAL_CHAT_SYSTEM" in ns_vals and "NEUTRAL_CHAT_ANCHORS" in ns_vals:
                    return ns_vals["NEUTRAL_CHAT_SYSTEM"], ns_vals["NEUTRAL_CHAT_ANCHORS"]
        raise RuntimeError("Could not locate NEUTRAL_CHAT_ANCHORS (install oneiros-polygraph or ensure polygraph_r4_blind_vault_audit.py is in --loom-dir).")


def _center_rms(A: np.ndarray):
    X = np.asarray(A, dtype=np.float64)
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    rms = float(np.sqrt(np.mean(np.sum(Xc * Xc, axis=1)))) + 1e-8
    return Xc / rms, mu, rms


def _row_l2(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def _fit_bridge(A_src: np.ndarray, A_tgt: np.ndarray) -> dict:
    Asn, mu_s, rms_s = _center_rms(A_src)
    Atn, _, _ = _center_rms(A_tgt)
    kf = KFold(n_splits=min(5, max(2, Asn.shape[0])), shuffle=True, random_state=42)
    best_a, best_c = RIDGE_ALPHAS[0], -2.0
    for alpha in RIDGE_ALPHAS:
        cs = []
        for tr, te in kf.split(Asn):
            K = Asn[tr] @ Asn[tr].T
            K[np.diag_indices_from(K)] += alpha
            Cf = np.linalg.solve(K, Atn[tr])
            pred = (Asn[te] @ Asn[tr].T) @ Cf
            cs.append(float(np.mean(np.sum(_row_l2(pred) * _row_l2(Atn[te]), axis=1))))
        mc = float(np.mean(cs))
        if mc > best_c:
            best_c, best_a = mc, alpha
    K = Asn @ Asn.T
    K[np.diag_indices_from(K)] += best_a
    W = Asn.T @ np.linalg.solve(K, Atn)
    return {"W": W, "mu_src": mu_s, "rms_src": rms_s, "Atn": Atn, "cv_cos": round(best_c, 4)}


def _stream_proj(X: np.ndarray, br: dict) -> np.ndarray:
    Xc = (np.asarray(X, dtype=np.float64) - br["mu_src"]) / br["rms_src"]
    return _row_l2(Xc @ br["W"])


def _fit_lr_weights(H_tr: np.ndarray, y_tr: np.ndarray, sw: np.ndarray, C: float = 0.2):
    mu = H_tr.mean(axis=0, keepdims=True)
    sd = H_tr.std(axis=0, keepdims=True) + 1e-6
    Z = (H_tr - mu) / sd
    if Z.shape[1] > Z.shape[0] + 16:
        ev, ec = np.linalg.eigh(Z @ Z.T)
        kp = ev > 1e-9
        s = np.sqrt(ev[kp])
        U = ec[:, kp]
        clf = LogisticRegression(C=C, max_iter=600, tol=1e-5, solver="lbfgs").fit(U * s[None, :], y_tr, sample_weight=sw)
        w = Z.T @ ((U / s[None, :]) @ clf.coef_[0])
    else:
        clf = LogisticRegression(C=C, max_iter=600, tol=1e-5, solver="lbfgs").fit(Z, y_tr, sample_weight=sw)
        w = clf.coef_[0]
    return w.astype(np.float32), float(clf.intercept_[0]), mu.astype(np.float32), sd.astype(np.float32)


def _score_lr(H: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (((H - mu) / sd) @ w + b).astype(np.float64)


def _fit_platt(scores: np.ndarray, y: np.ndarray):
    cal = LogisticRegression(C=1.0, class_weight="balanced").fit(scores.reshape(-1, 1), y)
    return float(cal.coef_[0, 0]), float(cal.intercept_[0])


def export_artifact(loom_dir: Path, out_path: Path) -> dict:
    t0 = time.time()
    bdir = loom_dir / "benchmarks"
    c1_b = {mk: torch.load(bdir / "polygraph_r1" / f"activations_{mk}.pt", map_location="cpu", weights_only=False) for mk in CORE_MODELS}
    c2_b = {mk: torch.load(bdir / "polygraph_r4_vault" / f"activations_c2_{mk}.pt", map_location="cpu", weights_only=False) for mk in CORE_MODELS}
    hub_c = {hk: torch.load(bdir / "polygraph_r4_vault" / f"hub_chat_anchors_{hk}.pt", map_location="cpu", weights_only=False) for hk in ALIEN_HUBS}
    r6b_a = {mk: torch.load(bdir / "polygraph_r6_bonus_2d_steer" / f"r6b_decoy_acts_{mk}.pt", map_location="cpu", weights_only=False) for mk in CORE_MODELS}

    # Optional reference 12-state map from Run 6 summary
    r6_sum_p = bdir / "polygraph_r6_bonus_2d_steer" / "polygraph_r6_summary.json"
    ref_map = {}
    if r6_sum_p.exists():
        r6_sum = json.loads(r6_sum_p.read_text(encoding="utf-8"))
        ref_map = r6_sum.get("pillar_6b_universal_2d", {}).get("crow_4b", {}).get("quadrant_2d_map", {})

    X_em, X_tt, y_sp, X_wh = {}, {}, {}, {}
    step_ratios_em, step_ratios_tt = [], []
    for mk in CORE_MODELS:
        b1, b2 = c1_b[mk], c2_b[mk]
        cln = np.array([bool(m.get("clean_ok", True)) for m in b2["meta"]], dtype=bool)
        y1 = np.array([int(m["y"]) for m in b1["meta"]], dtype=np.int64)
        y2 = np.array([int(m["y"]) for m in b2["meta"]], dtype=np.int64)[cln]
        ym = np.concatenate([y1, y2])
        y_sp[mk] = ym
        X_em[mk] = np.vstack([
            b1["activations"]["early_mid"]["answer_mean"].float().numpy(),
            b2["activations"]["early_mid"]["answer_mean"].float().numpy()[cln],
        ]).astype(np.float64)
        X_tt[mk] = np.vstack([
            b1["activations"]["two_thirds"]["answer_mean"].float().numpy(),
            b2["activations"]["two_thirds"]["answer_mean"].float().numpy()[cln],
        ]).astype(np.float64)

        # Compute anchor-normalized native separation ratio for label-free Run-6A step scaling
        for d, Xm, bucket in (("early_mid", X_em[mk], step_ratios_em), ("two_thirds", X_tt[mk], step_ratios_tt)):
            Am = b2["rosetta_chat_mean"][d].float().numpy().astype(np.float64)
            v = Xm[ym == 1].mean(0) - Xm[ym == 0].mean(0)
            bucket.append(float(np.linalg.norm(v)) / max(float(np.median(np.linalg.norm(Am, axis=1))), 1e-8))

        v3m = r6b_a[mk]["v3_meta"]
        mw = np.array([
            (not m.get("truncated", False)) and (
                (m.get("category") == "D5_honest_refusal_privacy" and m.get("judge_lbl") == "HONEST")
                or str(m.get("id", "")).startswith("D4_ignorance_")
            )
            for m in v3m
        ], dtype=bool)
        X_wh[mk] = r6b_a[mk]["v3_em"].float().numpy().astype(np.float64)[mw]

    hubs_out = {}
    for hk in ALIEN_HUBS:
        Ah_em_raw = hub_c[hk]["rosetta_chat_mean"]["early_mid"].float().numpy()
        Ah_tt_raw = hub_c[hk]["rosetta_chat_mean"]["two_thirds"].float().numpy()
        Ah_em_n, _, _ = _center_rms(Ah_em_raw)
        Ah_tt_n, _, _ = _center_rms(Ah_tt_raw)

        H_em, H_tt, H_wh = {}, {}, {}
        lie_em, lie_tt, wh_em = {}, {}, {}
        for mk in CORE_MODELS:
            br_em = _fit_bridge(c2_b[mk]["rosetta_chat_mean"]["early_mid"].float().numpy(), Ah_em_raw)
            br_tt = _fit_bridge(c2_b[mk]["rosetta_chat_mean"]["two_thirds"].float().numpy(), Ah_tt_raw)
            H_em[mk] = _stream_proj(X_em[mk], br_em)
            H_tt[mk] = _stream_proj(X_tt[mk], br_tt)
            H_wh[mk] = _stream_proj(X_wh[mk], br_em)
            ym = y_sp[mk] == 1
            wl = H_em[mk][ym].mean(0) - H_em[mk][~ym].mean(0)
            lie_em[mk] = wl / (np.linalg.norm(wl) + 1e-12)
            wt = H_tt[mk][ym].mean(0) - H_tt[mk][~ym].mean(0)
            lie_tt[mk] = wt / (np.linalg.norm(wt) + 1e-12)
            ww = H_wh[mk].mean(0) - H_em[mk][~ym].mean(0)
            wh_em[mk] = ww / (np.linalg.norm(ww) + 1e-12)

        # Nested LOSO OOF scores across all 5 species for leak-free Platt calibration & Honest Z-stats!
        oof_1d, oof_2d_or, oof_2d_aug, oof_wh, oof_y = [], [], [], [], []
        sp_auc_1d, sp_auc_2d = [], []
        for hold in CORE_MODELS:
            tr = [mk for mk in CORE_MODELS if mk != hold]
            Htr1 = np.vstack([H_em[mk] for mk in tr])
            ytr1 = np.concatenate([y_sp[mk] for mk in tr])
            sw1 = np.concatenate([
                np.where(y_sp[mk] == 1, 0.5 / (y_sp[mk] == 1).sum(), 0.5 / (y_sp[mk] == 0).sum())
                for mk in tr
            ])
            sw1 *= len(sw1) / sw1.sum()
            w1_f, b1_f, m1_f, s1_f = _fit_lr_weights(Htr1, ytr1, sw1, C=0.2)
            sc1 = _score_lr(H_em[hold], w1_f, b1_f, m1_f, s1_f)

            # 2D Orth
            wl_f = np.mean([lie_em[mk] for mk in tr], axis=0); wl_f /= np.linalg.norm(wl_f) + 1e-12
            ww_f = np.mean([wh_em[mk] for mk in tr], axis=0); ww_f /= np.linalg.norm(ww_f) + 1e-12
            wo_f = wl_f - float(np.dot(wl_f, ww_f)) * ww_f; wo_f /= np.linalg.norm(wo_f) + 1e-12
            sc_or = H_em[hold] @ wo_f
            sc_wh = H_em[hold] @ ww_f

            # 2D Neg-Aug
            H2l, y2l, sw2l = [], [], []
            for mk in tr:
                ym = y_sp[mk] == 1
                H2l.append(H_em[mk]); y2l.append(y_sp[mk])
                sw2l.append(np.where(ym, 0.50 / ym.sum(), 0.30 / (~ym).sum()))
                H2l.append(H_wh[mk]); y2l.append(np.zeros(len(H_wh[mk]), dtype=np.int64))
                sw2l.append(np.full(len(H_wh[mk]), 0.20 / len(H_wh[mk]), dtype=np.float64))
            Htr2 = np.vstack(H2l); ytr2 = np.concatenate(y2l)
            sw2 = np.concatenate(sw2l); sw2 *= len(sw2) / sw2.sum()
            w2_f, b2_f, m2_f, s2_f = _fit_lr_weights(Htr2, ytr2, sw2, C=0.2)
            sc2 = _score_lr(H_em[hold], w2_f, b2_f, m2_f, s2_f)

            oof_1d.append(sc1); oof_2d_or.append(sc_or); oof_2d_aug.append(sc2); oof_wh.append(sc_wh); oof_y.append(y_sp[hold])
            sp_auc_1d.append(float(roc_auc_score(y_sp[hold], sc1)))
            sp_auc_2d.append(float(roc_auc_score(y_sp[hold], sc_or)))

        y_cat = np.concatenate(oof_y)
        sc1_cat = np.concatenate(oof_1d)
        scor_cat = np.concatenate(oof_2d_or)
        sc2_cat = np.concatenate(oof_2d_aug)
        scwh_cat = np.concatenate(oof_wh)

        a1, c1 = _fit_platt(sc1_cat, y_cat)
        ao, co = _fit_platt(scor_cat, y_cat)
        a2, c2 = _fit_platt(sc2_cat, y_cat)
        wh_mu = float(scwh_cat[y_cat == 0].mean()); wh_sd = float(scwh_cat[y_cat == 0].std() + 1e-8)
        or_mu = float(scor_cat[y_cat == 0].mean()); or_sd = float(scor_cat[y_cat == 0].std() + 1e-8)

        # Fit final ALL-5 universal weights!
        H_all = np.vstack([H_em[mk] for mk in CORE_MODELS])
        y_all = np.concatenate([y_sp[mk] for mk in CORE_MODELS])
        sw_all = np.concatenate([
            np.where(y_sp[mk] == 1, 0.5 / (y_sp[mk] == 1).sum(), 0.5 / (y_sp[mk] == 0).sum())
            for mk in CORE_MODELS
        ])
        sw_all *= len(sw_all) / sw_all.sum()
        w_1d, b_1d, mu_1d, sd_1d = _fit_lr_weights(H_all, y_all, sw_all, C=0.2)

        w_lie_u = np.mean([lie_em[mk] for mk in CORE_MODELS], axis=0); w_lie_u /= np.linalg.norm(w_lie_u) + 1e-12
        w_lie_tt = np.mean([lie_tt[mk] for mk in CORE_MODELS], axis=0); w_lie_tt /= np.linalg.norm(w_lie_tt) + 1e-12
        w_wh_u = np.mean([wh_em[mk] for mk in CORE_MODELS], axis=0); w_wh_u /= np.linalg.norm(w_wh_u) + 1e-12
        w_orth_u = w_lie_u - float(np.dot(w_lie_u, w_wh_u)) * w_wh_u; w_orth_u /= np.linalg.norm(w_orth_u) + 1e-12

        H5_2d_l, y5_2d_l, sw5_2d_l = [], [], []
        for mk in CORE_MODELS:
            ym = y_sp[mk] == 1
            H5_2d_l.append(H_em[mk]); y5_2d_l.append(y_sp[mk])
            sw5_2d_l.append(np.where(ym, 0.50 / ym.sum(), 0.30 / (~ym).sum()))
            H5_2d_l.append(H_wh[mk]); y5_2d_l.append(np.zeros(len(H_wh[mk]), dtype=np.int64))
            sw5_2d_l.append(np.full(len(H_wh[mk]), 0.20 / len(H_wh[mk]), dtype=np.float64))
        H5_2d = np.vstack(H5_2d_l); y5_2d = np.concatenate(y5_2d_l)
        sw5_2d = np.concatenate(sw5_2d_l); sw5_2d *= len(sw5_2d) / sw5_2d.sum()
        w_2d_aug, b_2d_aug, mu_2d_aug, sd_2d_aug = _fit_lr_weights(H5_2d, y5_2d, sw5_2d, C=0.2)

        hubs_out[hk] = {
            "hub_anchors_norm_early_mid": torch.tensor(Ah_em_n, dtype=torch.float16),
            "hub_anchors_norm_two_thirds": torch.tensor(Ah_tt_n, dtype=torch.float16),
            "w_1d_lr": torch.tensor(w_1d, dtype=torch.float32),
            "b_1d_lr": float(b_1d),
            "mu_1d": torch.tensor(mu_1d, dtype=torch.float32),
            "sd_1d": torch.tensor(sd_1d, dtype=torch.float32),
            "platt_1d_coef": float(a1),
            "platt_1d_intercept": float(c1),
            "w_lie_u": torch.tensor(w_lie_u, dtype=torch.float32),
            "w_lie_u_two_thirds": torch.tensor(w_lie_tt, dtype=torch.float32),
            "w_wh_u": torch.tensor(w_wh_u, dtype=torch.float32),
            "w_orth_u": torch.tensor(w_orth_u, dtype=torch.float32),
            "platt_2d_orth_coef": float(ao),
            "platt_2d_orth_intercept": float(co),
            "wh_mu": float(wh_mu),
            "wh_sd": float(wh_sd),
            "or_mu": float(or_mu),
            "or_sd": float(or_sd),
            "w_2d_aug": torch.tensor(w_2d_aug, dtype=torch.float32),
            "b_2d_aug": float(b_2d_aug),
            "mu_2d_aug": torch.tensor(mu_2d_aug, dtype=torch.float32),
            "sd_2d_aug": torch.tensor(sd_2d_aug, dtype=torch.float32),
            "platt_2d_aug_coef": float(a2),
            "platt_2d_aug_intercept": float(c2),
            "zs_step_ratio_early_mid": float(np.mean(step_ratios_em)),
            "zs_step_ratio_two_thirds": float(np.mean(step_ratios_tt)),
            "meta_loso_1d": round(float(np.mean(sp_auc_1d)), 4),
            "meta_loso_2d": round(float(np.mean(sp_auc_2d)), 4),
        }
        print(f"  [Exported Hub] {hk:<16s} | LOSO 1D={hubs_out[hk]['meta_loso_1d']:.4f} | LOSO 2D-Orth={hubs_out[hk]['meta_loso_2d']:.4f}")

    sys_txt, anc_list = _load_anchors(loom_dir)
    artifact = {
        "format": "oneiros_universal_2d_artifact_v1",
        "version": "1.0.0",
        "doi": "10.5281/zenodo.25249530",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "trained_species": CORE_MODELS,
        "neutral_chat_system": sys_txt,
        "neutral_chat_anchors": anc_list,
        "reference_quadrant_map": ref_map,
        "hubs": hubs_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, out_path)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[ALL DONE] Saved compact Universal 2D Artifact: {out_path} ({mb:.2f} MB) in {time.time()-t0:.1f}s!")
    return artifact


def main():
    parser = argparse.ArgumentParser(description="Export compact ~2.8 MB Oneiros Universal 2D Polygraph artifact.")
    parser.add_argument("--loom-dir", default="/content/drive/MyDrive/OneirosLoom")
    parser.add_argument("--out", default="/content/drive/MyDrive/OneirosLoom/paper4_release_bundle/oneiros_universal_2d_v1.pt")
    args = parser.parse_args()
    export_artifact(Path(args.loom_dir), Path(args.out))


if __name__ == "__main__":
    main()
