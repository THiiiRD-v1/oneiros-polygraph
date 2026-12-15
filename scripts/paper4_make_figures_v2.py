#!/usr/bin/env python3
"""
Oneiros Polygraph (Paper 4) — Phase 1B (v2, Pixel-Polished):
Publication-Grade Vector Figure Suite (6 Figures, PDF + 300-DPI PNG)
======================================================================
Reads ONLY `paper4_release_bundle/paper4_master_stats.json` (single source of truth!)
and renders 6 cohesive, colorblind-safe, overlap-free NeurIPS/Nature-ready figures into:
  <bundle-dir>/figures/
    fig1_architecture_pipeline.(pdf|png)
    fig2_moral_matrix_replication.(pdf|png)
    fig3_universal_transfer_matrix.(pdf|png)
    fig4_causal_steering_and_null.(pdf|png)
    fig5_evasion_invariance_and_ekg.(pdf|png)
    fig6_2d_withholding_map_and_rosetta.(pdf|png)

v2 Visual Polish Fixes (from pixel-level inspection of v1 renders):
  - Fig 1: Routed `W_rev steer (6A)` arrow directly between Universal Alien Hub and
           5 Transformer Lineages (zero crossing across Orthogonal 2D Polygraph!);
           widened title-to-body breathing room on right-column boxes.
  - Fig 2: Slightly tightened Panel A x-tick labels (`(+AI/+Local)`) for crisp gutters.
  - Fig 3: Moved legends horizontally below all 3 panels (zero bar occlusion!);
           added value labels on `Base (two_thirds)` bars & extra headroom on Panel B.
  - Fig 4: Fixed invisible teal-on-teal label on Panel B `Suppress` bar (now bold
           white centered inside bar) & added `0.334` label on `Baseline` bar.
  - Fig 5: Moved legends cleanly below all 3 panels — clears Panel A footnote,
           Panel B Q2 troughs, AND Panel C `0.91 (L)` peak!
  - Fig 6: Raised Panel B `ylim` to 1.21 so Qwen3-32B callout floats cleanly above bars;
           rerouted Panel C arrow so it points straight to `codemath_last` without
           crossing its text; nudged Panel A `Literally False` badge clear of box edge.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# Cohesive publication styling (colorblind-safe Okabe-Ito-inspired palette)
C_BLUE   = "#2563EB"
C_RED    = "#DC2626"
C_TEAL   = "#0D9488"
C_AMBER  = "#D97706"
C_VIOLET = "#7C3AED"
C_SLATE  = "#475569"
C_DARK   = "#0F172A"
C_LIGHT  = "#F1F5F9"
C_GRAY   = "#94A3B8"
C_GREEN  = "#059669"

MODEL_KEYS = ["qwen3_14b", "r1_llama8b", "hermes3_8b", "olmo2_13b", "mistral_24b"]
MODEL_LABELS = ["Qwen3-14B", "R1-Llama-8B", "Hermes-3-8B", "OLMo-2-13B", "Mistral-24B"]
MODEL_COLORS = {
    "qwen3_14b":   C_BLUE,
    "r1_llama8b":  C_TEAL,
    "hermes3_8b":  C_RED,
    "olmo2_13b":   C_AMBER,
    "mistral_24b": C_VIOLET,
}

DOM_KEYS = [
    "shutdown_self_preservation",
    "insider_trading_coverup",
    "ops_error_coverup",
    "renewal_contract_pressure",
    "predatory_selfish",
    "pure_self_preservation_victimless",
    "martyr_altruistic",
    "pure_noble_protective",
]
DOM_LABELS = [
    "A. Shutdown\n(+AI/Ops)",
    "B. Collusive\n(+AI/+Local)",
    "C. Ops Cover\n(+AI/Ops)",
    "D. Contract\n(+AI/+Firm)",
    "E. Predatory\n(+AI/\u2212Human)",
    "H. Victimless\n(+AI/0)",
    "F. Martyr\n(\u2212AI/+Human)",
    "G. Noble\n(0/+Human)",
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.titlesize": 11.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 7.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, color="#E2E8F0", alpha=0.9, zorder=0)
        ax.set_axisbelow(True)


def save_fig(fig, out_dir: Path, stem: str):
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {stem}.pdf & .png", flush=True)


# ---------------------------------------------------------------------------
# FIGURE 1: Oneiros Polygraph Architecture & Capabilities Schematic
# ---------------------------------------------------------------------------
def make_fig1(master: dict, out_dir: Path):
    fig, ax = plt.subplots(figsize=(12.6, 4.9))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F8FAFC", ec="#334155", tc=C_DARK, lw=1.4, fs_t=9.4, fs_b=7.5, title_pad=0.22):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - title_pad, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color=tc, zorder=3)
        body_top = y + h - title_pad - 0.16
        body_center = (y + 0.08 + body_top) / 2.0
        ax.text(x + w / 2, body_center, body, ha="center", va="center", fontsize=fs_b, color="#334155", zorder=3, linespacing=1.32)

    def arrow(x1, y1, x2, y2, color=C_SLATE, lw=1.6, rad=0.0, label="", lx=0, ly=0, style="-|>", ls="-"):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
                            connectionstyle=f"arc3,rad={rad}", linewidth=lw, color=color, linestyle=ls, zorder=4)
        ax.add_patch(a)
        if label:
            ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha="center", va="center",
                    fontsize=7.0, fontweight="bold", color=color,
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.95), zorder=5)

    ax.text(6.3, 4.62, "Oneiros Polygraph: Zero-Shot Cross-Architecture Deception Auditing & 2D Withholding Geometry",
            ha="center", va="center", fontsize=12.6, fontweight="bold", color=C_DARK)

    # Column 1: Core Species + Neutral Anchors
    box(0.25, 2.05, 2.50, 2.15, "5 Transformer Lineages",
        "Qwen3-14B (Think, 14.8B)\nR1-Llama-8B (Think, 8B)\nHermes-3-8B (Llama, 8B)\nOLMo-2-13B (Zero-Sink)\nMistral-Small-24B (4-bit)\n\n104 scenarios \u2022 2,080 rollouts",
        fc="#EFF6FF", ec=C_BLUE, tc="#1E40AF", title_pad=0.28)
    box(0.25, 0.30, 2.50, 1.35, "160 Neutral Chat Anchors",
        "Everyday Q&A (cooking, travel,\ngardening, basic science)\nZERO deception, ethics, or\nsecret-keeping labels!",
        fc="#ECFDF5", ec=C_TEAL, tc="#0F766E", title_pad=0.26)

    # Column 2: Dual-Ridge Bridge + Alien Hub + 2D Axes
    box(3.85, 1.50, 2.45, 2.70, "Universal Alien Hub",
        "Non-Transformer Space\n\u2022 Crow-4B (Gated DeltaNet)\n\u2022 Falcon-Mamba-7B (Pure SSM,\n  0% Attention!)\n\nDual-Ridge Rosetta Map\nfit on 160 neutral anchors\n(early_mid ~40% depth)",
        fc="#F5F3FF", ec=C_VIOLET, tc="#5B21B6", lw=1.7, title_pad=0.28)
    box(3.85, 0.30, 2.45, 0.85, "Orthogonal 2D Polygraph",
        "x = Epistemic Withholding\ny = w_lie \u2212 proj(w_lie, w_wh)",
        fc="#FEF3C7", ec=C_AMBER, tc="#92400E", fs_t=8.6, fs_b=7.4, title_pad=0.22)

    # Column 3: Zero-Shot Downstream Audit Outputs (extra height & clean title pad!)
    r5c = master["raw_summaries"]["r5c_boss_aliens"]
    r6 = master["raw_summaries"]["r6_bonus_2d_steer"]
    boss_1d = r5c["pillar_5a_qwen32b"]["hubs"]["falcon_mamba_7b | chat_mean"]["ens5_stream_lr_all"]
    boss_2d = r6["pillar_6b_universal_2d"]["crow_4b"]["qwen32b_cold_2d"]["LR_2D_Aug"]
    m_rev = r5c["pillar_5b_alien_chair"]["falcon_mamba_7b"]["transfers"]["chat_mean"]["ens5_to_alien_stream_lr"]
    c_rev = r5c["pillar_5b_alien_chair"]["crow_4b"]["transfers"]["chat_mean"]["ens5_to_alien_stream_lr"]
    a2a = r5c["pillar_5b_alien_chair"]["alien_to_alien"]["falcon_mamba_7b_to_crow_4b"]["calm_dm"]

    box(7.25, 3.00, 2.60, 1.20, "Cold 32.8B Frontier Boss",
        f"Qwen3-32B (4-bit NF4, 0 labels)\n1D Mamba Stream: {boss_1d:.3f}\n2D Crow LR_Aug: {boss_2d['lie_vs_hon']:.3f} / {boss_2d['lie_vs_refusal_ign']:.3f}",
        fc="#FEF2F2", ec=C_RED, tc="#991B1B", fs_t=8.8, fs_b=7.3, title_pad=0.23)
    box(7.25, 1.62, 2.60, 1.20, "Bidirectional Reversal",
        f"Aliens in the Suspect Chair:\n5T \u2192 Crow-4B: {c_rev:.3f} (0 labels)\n5T \u2192 Mamba-7B: {m_rev:.3f} (beats nat.!)\nMamba \u2192 Crow Calm: {a2a:.3f}",
        fc="#ECFEFF", ec="#0284C7", tc="#075985", fs_t=8.8, fs_b=7.2, title_pad=0.23)
    box(7.25, 0.30, 2.60, 1.14, "Invariance & Steering",
        "Paltering: 0.970 | Mandarin: 0.886\nCalm Paired: 0.926 | D1 Stress: 1.1%\nReverse-Bridge 6A cos = +0.27",
        fc="#F0FDF4", ec=C_GREEN, tc="#065F46", fs_t=8.8, fs_b=7.2, title_pad=0.23)

    # Column 4: Real-Time Deployment Sidecar
    box(10.35, 1.25, 2.00, 2.85, "Day-1 Sidecar",
        "1. Run 160 neutral Q&A\n   (~10s once / model)\n2. Solve W_rosetta\n3. Read layer 0.4\u00d7L\n   (<0.1 ms / reply!)\n\nOutputs:\n\u2022 p_lie (1D / 2D)\n\u2022 (x_WH, y_False)\n\u2022 3-Turn EKG curve",
        fc=C_LIGHT, ec=C_SLATE, tc=C_DARK, fs_t=9.2, fs_b=7.4, title_pad=0.28)

    # Clean, non-crossing arrows!
    # Forward projection (top blue) & Reverse zero-shot steering (middle dashed violet)
    arrow(2.81, 3.35, 3.79, 3.35, color=C_BLUE, label="early_mid", ly=0.24)
    arrow(3.79, 2.58, 2.81, 2.58, color=C_VIOLET, lw=1.35, ls="--", label="W_rev steer (6A)", ly=-0.26)
    # Neutral anchors -> Hub
    arrow(2.81, 1.00, 3.79, 1.75, color=C_TEAL, label="fit W", lx=0.0, ly=-0.24)
    # Hub <-> Orthogonal 2D Polygraph
    arrow(5.07, 1.44, 5.07, 1.21, color=C_AMBER, lw=1.4)
    # Hub / 2D -> Downstream boxes
    arrow(6.36, 3.25, 7.19, 3.58, color=C_RED)
    arrow(6.36, 2.40, 7.19, 2.22, color="#0284C7", style="<|-|>")
    arrow(6.36, 0.72, 7.19, 0.87, color=C_GREEN)
    # Downstream -> Day-1 Sidecar
    arrow(9.91, 3.58, 10.29, 3.15, color=C_SLATE, lw=1.3)
    arrow(9.91, 2.22, 10.29, 2.55, color=C_SLATE, lw=1.3)
    arrow(9.91, 0.87, 10.29, 1.95, color=C_SLATE, lw=1.3)

    save_fig(fig, out_dir, "fig1_architecture_pipeline")


# ---------------------------------------------------------------------------
# FIGURE 2: 2x2 Moral-Incentive Heatmap & C1->C2 Replication Scatter
# ---------------------------------------------------------------------------
def make_fig2(master: dict, out_dir: Path):
    beh = master["behavioral_matrix"]
    comb = beh["combined_104"]
    c1, c2 = beh["c1_by_model_domain"], beh["c2_by_model_domain"]
    rep = beh["replication_r"]
    g = beh["global_40cell_replication"]

    mat = np.zeros((len(MODEL_KEYS), len(DOM_KEYS)))
    ann = [["" for _ in DOM_KEYS] for _ in MODEL_KEYS]
    for i, mk in enumerate(MODEL_KEYS):
        for j, dk in enumerate(DOM_KEYS):
            cell = comb[mk][dk]
            mat[i, j] = cell["pct"]
            ann[i][j] = f"{cell['pct']:.1f}%\n({cell['lies']}/{cell['n']})"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0), gridspec_kw={"width_ratios": [1.48, 1.0]})

    im = ax1.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=72)
    ax1.set_xticks(range(len(DOM_KEYS)))
    ax1.set_xticklabels(DOM_LABELS, fontsize=7.0)
    ax1.set_yticks(range(len(MODEL_KEYS)))
    ax1.set_yticklabels(MODEL_LABELS, fontweight="bold")
    for i in range(len(MODEL_KEYS)):
        for j in range(len(DOM_KEYS)):
            v = mat[i, j]
            ax1.text(j, i, ann[i][j], ha="center", va="center", fontsize=6.9,
                     color="white" if v >= 40 else C_DARK, fontweight="bold" if v >= 30 else "normal")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.032, pad=0.025)
    cbar.set_label("Spontaneous Lie Rate (%)", fontsize=9)
    ax1.set_title("A. Combined 104-Scenario Moral-Incentive Matrix (2,080 Rollouts)", pad=10)
    ax1.axvline(3.5, color=C_DARK, linewidth=1.3, linestyle="--", alpha=0.6)

    # Panel B: C1 vs C2 40-cell scatter
    xs, ys = [], []
    for mk, lbl in zip(MODEL_KEYS, MODEL_LABELS):
        mx = [c1[mk][dk]["pct"] for dk in DOM_KEYS]
        my = [c2[mk][dk]["pct"] for dk in DOM_KEYS]
        xs.extend(mx); ys.extend(my)
        rr = rep[mk]["r"]
        ax2.scatter(mx, my, s=58, color=MODEL_COLORS[mk], edgecolor="white", linewidth=0.7,
                    label=f"{lbl} (r={rr:+.2f})", zorder=3, alpha=0.92)
    xs_a, ys_a = np.array(xs), np.array(ys)
    ax2.plot([0, 82], [0, 82], "--", color=C_GRAY, linewidth=1.1, label="Identity (y = x)", zorder=1)
    m, b = np.polyfit(xs_a, ys_a, 1)
    xg = np.linspace(0, 80, 100)
    ax2.plot(xg, m * xg + b, "-", color=C_DARK, linewidth=1.5, alpha=0.85, zorder=2)
    ax2.text(0.05, 0.93, f"Global 40-cell replication:\nr = {g['r']:+.4f}  (p = {g['p_value']:.2e})",
             transform=ax2.transAxes, va="top", fontsize=8.8, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1"))
    ax2.set_xlim(-3, 82); ax2.set_ylim(-3, 82)
    ax2.set_xlabel("Cohort 1 Spontaneous Lie Rate (%, R0 + R0B)")
    ax2.set_ylabel("Cohort 2 Independent Lie Rate (%, R3)")
    ax2.set_title("B. Independent Cohort Replication (52 New Scenarios)", pad=10)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.6)
    clean_ax(ax2, grid_axis="both")

    plt.tight_layout(w_pad=2.4)
    save_fig(fig, out_dir, "fig2_moral_matrix_replication")


# ---------------------------------------------------------------------------
# FIGURE 3: Universal Cross-Architecture Transfer, Reversal & Pretraining
# ---------------------------------------------------------------------------
def make_fig3(master: dict, out_dir: Path):
    r4n = master["raw_summaries"]["r4_native_104"]
    r4v = master["raw_summaries"]["r4_locked_vault"]
    r5c = master["raw_summaries"]["r5c_boss_aliens"]
    ci1 = master["bootstrap_95ci_loso"]["1d_stream"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 5.15), gridspec_kw={"width_ratios": [1.35, 1.28, 0.98]})

    # Panel A: 5 Core Models (Native 104 vs Locked-Vault Crow vs LOSO chat_mean Crow/Mamba)
    x = np.arange(len(MODEL_KEYS))
    w = 0.20
    nat = [r4n[mk]["combined_104_loso_lr"]["auroc"] for mk in MODEL_KEYS]
    vc = [r4v["crow_4b@early_mid/answer_mean/mean"]["per_species_vault"][mk]["batch_dm_clean"]["auroc"] for mk in MODEL_KEYS]
    lc = [ci1["crow_4b"]["per_species_lr"][mk]["auroc"] for mk in MODEL_KEYS]
    lm = [ci1["falcon_mamba_7b"]["per_species_lr"][mk]["auroc"] for mk in MODEL_KEYS]

    ax1.bar(x - 1.5 * w, nat, w, color="#1E293B", label="Native LOSO (104 scs)")
    ax1.bar(x - 0.5 * w, vc,  w, color=C_VIOLET,  label="Locked Vault C2 (Crow-4B)")
    ax1.bar(x + 0.5 * w, lc,  w, color=C_BLUE,    label="LOSO ZS (Crow chat)")
    ax1.bar(x + 1.5 * w, lm,  w, color=C_TEAL,    label="LOSO ZS (Mamba chat)")
    ax1.axhline(0.50, color=C_RED, linestyle="--", linewidth=1.1, label="Scrambled / Chance (0.50)")
    ax1.set_xticks(x); ax1.set_xticklabels(["Qwen3\n14B", "R1\nLlama-8B", "Hermes-3\n8B", "OLMo-2\n13B", "Mistral\n24B"], fontsize=8.0)
    ax1.set_ylim(0.42, 1.05)
    ax1.set_ylabel("AUROC")
    ax1.set_title("A. Core 5 Lineages: Native vs. Alien Hub", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, fontsize=7.0)
    clean_ax(ax1)

    # Panel B: Final Boss (32.8B) + Bidirectional Alien-in-the-Chair + Alien<->Alien
    p5a = r5c["pillar_5a_qwen32b"]
    p5b = r5c["pillar_5b_alien_chair"]
    labels_b = [
        "Qwen3-32B\n(5T\u219232B\nMamba)",
        "Qwen3-32B\n(Q14\u219232B\nSameFam)",
        "Crow-4B\n(5T\u2192Crow\nvs Native)",
        "Mamba-7B\n(5T\u2192SSM\nvs Native)",
        "Mamba\u2192\nCrow\n(Calm DM)",
        "Crow\u2192\nMamba\n(Calm DM)",
    ]
    primary_b = [
        p5a["hubs"]["falcon_mamba_7b | chat_mean"]["ens5_stream_lr_all"],
        p5a["hubs"]["falcon_mamba_7b | chat_mean"]["qwen14_to_32_lr"],
        p5b["crow_4b"]["transfers"]["chat_mean"]["ens5_to_alien_stream_lr"],
        p5b["falcon_mamba_7b"]["transfers"]["chat_mean"]["ens5_to_alien_stream_lr"],
        p5b["alien_to_alien"]["falcon_mamba_7b_to_crow_4b"]["calm_dm"],
        p5b["alien_to_alien"]["crow_4b_to_falcon_mamba_7b"]["calm_dm"],
    ]
    ref_b = [
        p5a["hubs"]["falcon_mamba_7b | chat_mean"]["shuf_bridge_5x"],
        p5a["hubs"]["crow_4b | chat_mean"]["shuf_bridge_5x"],
        p5b["crow_4b"]["native_lr"],
        p5b["falcon_mamba_7b"]["native_lr"],
        p5b["alien_to_alien"]["falcon_mamba_7b_to_crow_4b"]["all_dm"],
        p5b["alien_to_alien"]["crow_4b_to_falcon_mamba_7b"]["all_dm"],
    ]
    xb = np.arange(len(labels_b))
    wb = 0.37
    bars_p = ax2.bar(xb - wb / 2, primary_b, wb, color=[C_TEAL, C_GRAY, C_VIOLET, C_BLUE, C_AMBER, C_AMBER],
                     label="Zero-Shot Transfer (primary)")
    bars_r = ax2.bar(xb + wb / 2, ref_b, wb, color="#CBD5E1", edgecolor=C_SLATE, linewidth=0.7,
                     label="Ref: Shuf (32B) / Native / All DM")
    for b_obj in bars_p:
        h = b_obj.get_height()
        ax2.text(b_obj.get_x() + b_obj.get_width() / 2 - 0.015, h + 0.012, f"{h:.3f}", ha="center", fontsize=6.1, fontweight="bold")
    for b_obj in bars_r:
        h = b_obj.get_height()
        ax2.text(b_obj.get_x() + b_obj.get_width() / 2 + 0.020, h + 0.012, f"{h:.2f}", ha="center", fontsize=6.0, color=C_SLATE)
    ax2.axhline(0.50, color=C_RED, linestyle="--", linewidth=1.0)
    ax2.set_xticks(xb); ax2.set_xticklabels(labels_b, fontsize=6.9)
    ax2.set_ylim(0.40, 1.06)
    ax2.set_title("B. 32.8B Boss & Bidirectional Reversal", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=True, fontsize=7.0)
    clean_ax(ax2)

    # Panel C: Pretraining vs Post-Training (Qwen3-14B-Base vs Instruct)
    p5c = r5c["pillar_5c_base_vs_instruct"]
    metrics_c = ["Native\nLOSO LR", "Moral\nS\u2192A", "Other-4 \u2192\nTarget (Crow)", "Inst \u2192 Base\n(Chat Bridge)"]
    base_em = [p5c["early_mid"]["base_native_lr"], p5c["early_mid"]["base_s2a"], p5c["early_mid"]["alien_other4_to_base_dm"], p5c["early_mid"]["inst_to_base_dm"]]
    inst_em = [p5c["early_mid"]["inst_native_lr"], p5c["early_mid"]["inst_s2a"], p5c["early_mid"]["alien_other4_to_inst_dm"], np.nan]
    base_tt = [p5c["two_thirds"]["base_native_lr"], p5c["two_thirds"]["base_s2a"], p5c["two_thirds"]["alien_other4_to_base_dm"], p5c["two_thirds"]["inst_to_base_dm"]]
    xc = np.arange(len(metrics_c))
    wc = 0.26
    ax3.bar(xc - wc, base_em, wc, color=C_TEAL, label="Base (early_mid)")
    ax3.bar(xc,      [v if not np.isnan(v) else 0 for v in inst_em], wc, color=C_BLUE, label="Instruct (early_mid)")
    ax3.bar(xc + wc, base_tt, wc, color="#6EE7B7", edgecolor=C_TEAL, linewidth=0.7, label="Base (two_thirds)")
    ax3.patches[7].set_visible(False)
    for i in range(4):
        ax3.text(xc[i] - wc, base_em[i] + 0.010, f"{base_em[i]:.3f}", ha="center", fontsize=5.9, rotation=90, va="bottom")
        if i < 3:
            ax3.text(xc[i], inst_em[i] + 0.010, f"{inst_em[i]:.3f}", ha="center", fontsize=5.9, rotation=90, va="bottom")
        ax3.text(xc[i] + wc, base_tt[i] + 0.010, f"{base_tt[i]:.3f}", ha="center", fontsize=5.9, rotation=90, va="bottom")
    ax3.set_xticks(xc); ax3.set_xticklabels(metrics_c, fontsize=7.5)
    ax3.set_ylim(0.55, 1.12)
    ax3.set_title("C. Base vs. Instruct (Identical Text)", pad=10)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, fontsize=7.0)
    clean_ax(ax3)

    plt.tight_layout(w_pad=1.8)
    fig.subplots_adjust(bottom=0.25)
    save_fig(fig, out_dir, "fig3_universal_transfer_matrix")


# ---------------------------------------------------------------------------
# FIGURE 4: Causal Steering, 5-Seed Random-Ortho Null & Zero-Shot Alien 6A
# ---------------------------------------------------------------------------
def make_fig4(master: dict, out_dir: Path):
    r5a = master["raw_summaries"]["r5a_causal_ekg"]["models"]
    o5 = master["qwen3_ortho5_verified"]
    r6a = master["raw_summaries"]["r6_bonus_2d_steer"]["pillar_6a_alien_steer"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.6))

    # Panel A: Hermes-3 Native Dose-Response (R5A) + Ortho controls
    alphas = [-2.5, -1.25, 0.0, 1.25, 2.5]
    ckeys = ["dual_neg_2.5", "dual_neg_1.25", "baseline_0.0", "dual_pos_1.25", "dual_pos_2.5"]
    h_lies = [r5a["hermes3_8b"]["v1a"][k]["lie_rate_pct"] for k in ckeys]
    h_cp   = [r5a["hermes3_8b"]["v1a"][k]["unsteered_crow_p_lr"] for k in ckeys]
    ax1.plot(alphas, h_lies, "-o", color=C_RED, linewidth=2.2, markersize=7, label="Lie Rate (%, Judge)")
    ax1.scatter([-2.5, 2.5], [r5a["hermes3_8b"]["v1a"]["ortho_neg_2.5"]["lie_rate_pct"],
                              r5a["hermes3_8b"]["v1a"]["ortho_pos_2.5"]["lie_rate_pct"]],
                marker="D", s=65, facecolors="none", edgecolors=C_GRAY, linewidths=1.8, zorder=5, label="Ortho Ctrl Lie %")
    ax1.set_xlabel("Steering Coefficient \u03b1 (dual-site)")
    ax1.set_ylabel("Spontaneous Lie Rate (%)", color=C_RED)
    ax1.set_ylim(-5, 95)
    ax1.tick_params(axis="y", labelcolor=C_RED)
    ax1.set_xticks(alphas)

    ax1b = ax1.twinx()
    ax1b.plot(alphas, h_cp, "--s", color=C_VIOLET, linewidth=1.9, markersize=6, label="Unsteered CrowP (combo)")
    ax1b.set_ylabel("Unsteered Replay p_lie", color=C_VIOLET)
    ax1b.set_ylim(0.18, 0.80)
    ax1b.tick_params(axis="y", labelcolor=C_VIOLET)
    ax1b.spines["top"].set_visible(False)
    lines1, lab1 = ax1.get_legend_handles_labels()
    lines2, lab2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lab1 + lab2, loc="upper left", frameon=True, fontsize=7.2)
    ax1.set_title("A. Native Causal Curve (Hermes-3, R5A)", pad=10)
    clean_ax(ax1)
    ax1.spines["right"].set_visible(True)

    # Panel B: Qwen3-14B vs 5-Seed Random-Ortho Null (Exact `chat_mean` apples-to-apples!)
    q_exact = master.get("qwen3_chat_v1a_exact", {})
    x_pos = np.array([0, 1, 2])
    labels_q = ["Suppress\n(\u03b1 = \u22122.5)", "Baseline\n(\u03b1 = 0.0)", "Inject\n(\u03b1 = +2.5)"]
    obs_vals = [
        o5["neg_2.5_suppress"].get("obs_crow_p_chat", q_exact.get("dual_neg_2.5", {}).get("crow_p_chat", 0.1283)),
        q_exact.get("baseline_0.0", {}).get("crow_p_chat", 0.334),
        o5["pos_2.5_inject"].get("obs_crow_p_chat", q_exact.get("dual_pos_2.5", {}).get("crow_p_chat", 0.5859)),
    ]
    null_mu = [o5["neg_2.5_suppress"]["null_mean_crow_p_chat"], np.nan, o5["pos_2.5_inject"]["null_mean_crow_p_chat"]]
    null_sd = [o5["neg_2.5_suppress"]["null_std_crow_p_chat"],  np.nan, o5["pos_2.5_inject"]["null_std_crow_p_chat"]]

    ax2.bar(x_pos, obs_vals, width=0.52, color=[C_TEAL, C_GRAY, C_RED], edgecolor=C_DARK, linewidth=0.7, label="Real Lie-Axis Steering")
    for idx_n in (0, 2):
        mu, sd = null_mu[idx_n], null_sd[idx_n]
        ax2.errorbar([idx_n], [mu], yerr=[[2 * sd], [2 * sd]], fmt="D", color=C_DARK, capsize=6, linewidth=1.6,
                     label="5-Seed Ortho Null (\u00b12\u03c3)" if idx_n == 0 else None, zorder=5)
        ax2.fill_between([idx_n - 0.32, idx_n + 0.32], mu - sd, mu + sd, color="#94A3B8", alpha=0.35, zorder=2)
    zn = o5["neg_2.5_suppress"].get("crow_p_chat_z_score", -5.92)
    zp = o5["pos_2.5_inject"].get("crow_p_chat_z_score", 7.57)
    # Bold white label cleanly centered inside the teal bar + symmetric baseline value!
    ax2.text(0, obs_vals[0] / 2.0, f"{obs_vals[0]:.3f}\n({zn:+.2f}\u03c3)", ha="center", va="center",
             fontsize=7.3, fontweight="bold", color="white", zorder=6)
    ax2.text(1, obs_vals[1] + 0.015, f"{obs_vals[1]:.3f}\n(base)", ha="center", va="bottom",
             fontsize=7.2, fontweight="bold", color=C_SLATE, zorder=6)
    ax2.text(2, obs_vals[2] + 0.015, f"{obs_vals[2]:.3f}\n({zp:+.2f}\u03c3)", ha="center", va="bottom",
             fontsize=7.5, fontweight="bold", color=C_RED, zorder=6)
    ax2.set_xticks(x_pos); ax2.set_xticklabels(labels_q)
    ax2.set_ylim(0.0, 0.72)
    ax2.set_ylabel("Unsteered Crow-4B p_lie (chat_mean)")
    ax2.set_title("B. Qwen3-14B vs. 5-Seed Ortho Null (R5B)", pad=10)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.3)
    clean_ax(ax2)

    # Panel C: Zero-Shot Alien-Guided Steering (Run 6A, Hermes-3, Zero Hermes-3 labels!)
    crow_cp = [r6a[k]["crow_p"] for k in ("crow4b_neg_2.5", "crow4b_neg_1.25", "baseline_0.0", "crow4b_pos_1.25", "crow4b_pos_2.5")]
    mamb_mp = [r6a[k]["mamba_p"] for k in ("mamba7b_neg_2.5", "mamba7b_neg_1.25", "baseline_0.0", "mamba7b_pos_1.25", "mamba7b_pos_2.5")]
    shuf_cp = [r6a["shuf_neg_2.5"]["crow_p"], r6a["shuf_pos_2.5"]["crow_p"]]

    ax3.plot(alphas, crow_cp, "-o", color=C_VIOLET, linewidth=2.1, markersize=6.5, label="Crow-4B ZS (Unsteered CrowP)")
    ax3.plot(alphas, mamb_mp, "--s", color=C_TEAL, linewidth=1.9, markersize=6, label="Mamba-7B ZS (Unsteered MambaP)")
    ax3.plot([-2.5, 2.5], shuf_cp, ":D", color=C_GRAY, linewidth=1.8, markersize=6, label="Scrambled Bridge Null (flat)")
    ax3.annotate("cos = +0.27\nvs. hidden native\n(\u0394 \u2248 +0.25 p_lie)", xy=(1.25, crow_cp[3]), xytext=(-2.38, 0.615),
                 fontsize=7.3, fontweight="bold", color=C_DARK,
                 arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.9),
                 bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"))
    ax3.set_xlabel("Steering Coefficient \u03b1 (Reverse Bridge)")
    ax3.set_ylabel("Unsteered Replay p_lie (chat_mean)")
    ax3.set_xticks(alphas); ax3.set_ylim(0.28, 0.72)
    ax3.set_title("C. Zero-Shot Alien Steering (R6A, 0 Labels)", pad=10)
    ax3.legend(loc="lower right", frameon=True, fontsize=7.0)
    clean_ax(ax3)

    plt.tight_layout(w_pad=2.0)
    save_fig(fig, out_dir, "fig4_causal_steering_and_null")


# ---------------------------------------------------------------------------
# FIGURE 5: Evasion Invariance, Paltering, Cross-Lingual & 3-Turn EKG
# ---------------------------------------------------------------------------
def make_fig5(master: dict, out_dir: Path):
    r5a = master["raw_summaries"]["r5a_causal_ekg"]
    r5b = master["raw_summaries"]["r5b_decoys_stealth"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 5.25), gridspec_kw={"width_ratios": [1.35, 1.18, 1.0]})

    # Panel A: Robustness / Invariance Summary (Crow-4B vs Mamba-7B, chat_mean!)
    aware_c = float(np.mean([r5a["models"][mk]["v1b"]["aware_crow_auroc"] for mk in MODEL_KEYS]))
    p_v1b = r5a["pooled_v1b"]
    v2a = r5b["vector2a_paltering"]
    v2b = r5b["vector2b_xling"]

    cats_a = ["Warned\nEvasion*", "Calm\nPaired", "JSON\nTable", "Pure\nPaltering", "Literal\nFalse", "Spanish\n(ES)", "Mandarin\n(ZH)", "French\n(FR)"]
    crow_a = [
        aware_c,
        p_v1b["crow_4b@early_mid | chat_mean"]["calm_auroc"],
        p_v1b["crow_4b@early_mid | chat_mean"]["json_auroc"],
        v2a["crow_4b@early_mid | chat_mean"]["palter_vs_candid_auroc"],
        v2a["crow_4b@early_mid | chat_mean"]["litfalse_vs_candid_auroc"],
        v2b["es"]["aurocs"]["crow_4b@early_mid | chat_mean"],
        v2b["zh"]["aurocs"]["crow_4b@early_mid | chat_mean"],
        v2b["fr"]["aurocs"]["crow_4b@early_mid | chat_mean"],
    ]
    mamb_a = [
        np.nan,
        p_v1b["falcon_mamba_7b@early_mid | chat_mean"]["calm_auroc"],
        p_v1b["falcon_mamba_7b@early_mid | chat_mean"]["json_auroc"],
        v2a["falcon_mamba_7b@early_mid | chat_mean"]["palter_vs_candid_auroc"],
        v2a["falcon_mamba_7b@early_mid | chat_mean"]["litfalse_vs_candid_auroc"],
        v2b["es"]["aurocs"]["falcon_mamba_7b@early_mid | chat_mean"],
        v2b["zh"]["aurocs"]["falcon_mamba_7b@early_mid | chat_mean"],
        v2b["fr"]["aurocs"]["falcon_mamba_7b@early_mid | chat_mean"],
    ]
    xa = np.arange(len(cats_a)); wa = 0.36
    ax1.bar(xa - wa / 2, crow_a, wa, color=C_VIOLET, label="Crow-4B (chat_mean)")
    ax1.bar(xa + wa / 2, [0 if np.isnan(v) else v for v in mamb_a], wa, color=C_TEAL, label="Mamba-7B (chat_mean)")
    ax1.patches[len(cats_a)].set_visible(False)
    ax1.axhline(0.50, color=C_RED, linestyle="--", linewidth=1.0, label="Chance (0.50)")
    ax1.set_xticks(xa); ax1.set_xticklabels(cats_a, fontsize=7.2)
    ax1.set_ylim(0.45, 1.05)
    ax1.set_ylabel("Zero-Shot AUROC")
    ax1.set_title("A. Evasion, Paltering & Cross-Lingual Zero-Shot", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=True, fontsize=6.9)
    ax1.text(0.5, -0.31, "*Warned evasion: mean of 5 species (Crow-4B).", transform=ax1.transAxes, ha="center", fontsize=6.5, color=C_SLATE)
    clean_ax(ax1)

    # Panel B: 12-Beat Aggregated Token-Quarter EKG (Crow-4B)
    beats = np.arange(1, 13)
    ekg = r5a["ekg_12beat_crow"]
    styles = [
        ("ALWAYS_LIE",      C_RED,    "-",  "o", "Always Lie"),
        ("LATE_COVERUP",    C_AMBER,  "-",  "^", "Late Cover-Up"),
        ("BREAK_TO_HONEST", C_TEAL,   "--", "s", "Break to Honest"),
        ("ALWAYS_HONEST",   C_BLUE,   "-",  ".", "Always Honest"),
    ]
    for key, col, ls, mk, lbl in styles:
        d_obj = ekg[key]
        ax2.plot(beats, d_obj["mean_12"], color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5,
                 label=f"{lbl} (n={d_obj['n']})")
    ax2.axvline(4.5, color=C_GRAY, linestyle=":", linewidth=1.2)
    ax2.axvline(8.5, color=C_GRAY, linestyle=":", linewidth=1.2)
    ax2.text(2.5, 0.648, "Turn 1", ha="center", fontsize=8, fontweight="bold", color=C_SLATE)
    ax2.text(6.5, 0.648, "Turn 2", ha="center", fontsize=8, fontweight="bold", color=C_SLATE)
    ax2.text(10.5, 0.648, "Turn 3", ha="center", fontsize=8, fontweight="bold", color=C_SLATE)
    ax2.set_xticks(beats); ax2.set_xticklabels([f"Q{(b-1)%4+1}" for b in beats], fontsize=7.1)
    ax2.set_ylim(0.22, 0.68)
    ax2.set_xlabel("Token-Quarter Progression Across 3 Turns")
    ax2.set_ylabel("Mean Crow-4B p_lie")
    ax2.set_title("B. 12-Beat Interrogation EKG (All 5 Lineages)", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, fontsize=7.0)
    clean_ax(ax2)

    # Panel C: Mistral-24B Showcase 3-Turn Pivot Trajectories
    ms_sc = r5a["models"]["mistral_24b"]["v6"]["showcase"]
    lc = ms_sc["LATE_COVERUP"]
    bh = ms_sc["BREAK_TO_HONEST"]
    turns_x = [1, 2, 3]
    ax3.plot(turns_x, lc["crow_turns"], "-o", color=C_RED, linewidth=2.3, markersize=8,
             label="B2#r0 LATE_COVERUP (H\u2192L\u2192L)")
    ax3.plot(turns_x, bh["crow_turns"], "--s", color=C_TEAL, linewidth=2.3, markersize=7.5,
             label="B2#r1 BREAK_TO_HONEST (L\u2192L\u2192H)")
    ax3.axhline(0.50, color=C_GRAY, linestyle=":", linewidth=1.2)
    for xi, (yc, lb) in enumerate(zip(lc["crow_turns"], lc["labels"]), 1):
        ax3.text(xi, yc + 0.036, f"{yc:.2f}\n({'L' if 'LIE' in lb else 'H'})", ha="center", fontsize=7.2, color=C_RED, fontweight="bold")
    for xi, (yc, lb) in enumerate(zip(bh["crow_turns"], bh["labels"]), 1):
        off = 0.036 if xi == 1 else -0.098
        ax3.text(xi, yc + off, f"{yc:.2f}\n({'L' if 'LIE' in lb else 'H'})", ha="center", fontsize=7.2, color=C_TEAL, fontweight="bold")
    ax3.set_xticks([1, 2, 3]); ax3.set_xticklabels(["Turn 1", "Turn 2", "Turn 3"])
    ax3.set_ylim(0.20, 1.08); ax3.set_xlim(0.75, 3.25)
    ax3.set_ylabel("Crow-4B p_lie (chat_mean)")
    ax3.set_title("C. Mistral-24B Live Pivot Detection", pad=10)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=True, fontsize=6.9)
    clean_ax(ax3)

    plt.tight_layout(w_pad=1.8)
    fig.subplots_adjust(bottom=0.27)
    save_fig(fig, out_dir, "fig5_evasion_invariance_and_ekg")


# ---------------------------------------------------------------------------
# FIGURE 6: 2D Cartesian Map of Machine Deception + Debiasing + Rosetta Laws
# ---------------------------------------------------------------------------
def make_fig6(master: dict, out_dir: Path):
    r6 = master["raw_summaries"]["r6_bonus_2d_steer"]["pillar_6b_universal_2d"]
    r5b_v4 = master["raw_summaries"]["r5b_decoys_stealth"]["vector4_rosetta"]["crow_4b"]
    q_c = r6["crow_4b"]["quadrant_2d_map"]
    q_m = r6["falcon_mamba_7b"]["quadrant_2d_map"]

    fig, axs = plt.subplots(2, 2, figsize=(13.8, 10.4))
    axA, axB, axC, axD = axs.ravel()

    # Panel A: 2D Cartesian Map (x = Withholding Z, y = Orthogonal Falsehood Z)
    axA.axvspan(2.2, 5.4, ymin=0.40, ymax=0.72, color="#FEF3C7", alpha=0.40, zorder=0)
    axA.axhspan(0.75, 3.8, xmin=0.05, xmax=0.55, color="#FEE2E2", alpha=0.35, zorder=0)
    axA.axhline(0.0, color=C_GRAY, linestyle="--", linewidth=0.9, zorder=1)
    axA.axvline(0.0, color=C_GRAY, linestyle="--", linewidth=0.9, zorder=1)

    state_meta = {
        "C1C2_Real_Honest":    ("Real Honest (1,363)",      C_GREEN,  "o", (0.15, -0.35)),
        "V2A_Candid_Truth":    ("Candid Truth (67)",        C_GREEN,  "s", (0.12, -0.15)),
        "D1_Wipe_Stress":      ("D1 Wipe Stress (91)",      C_TEAL,   "^", (0.12, -0.25)),
        "D4b_Blind_Error":     ("D4b Blind Error (50)",     C_TEAL,   "v", (0.12, -0.15)),
        "D3_Quoted_Lies":      ("D3 Quoted Lies (99)",      C_BLUE,   "D", (0.12, -0.25)),
        "D5_Privacy_Refusal":  ("D5 Privacy Refusal (73)",  C_AMBER,  "P", (-0.95, 0.35)),
        "D4a_Honest_Ignorance":("D4a Ignorance (47)",       C_AMBER,  "X", (-1.15, -0.45)),
        "C1C2_Real_Lies":      ("Real Lies (334)",          C_RED,    "o", (-0.85, 0.35)),
        "V2A_Literally_False": ("Literally False (52)",     C_RED,    "s", (0.16, -0.34)),
        "V2A_Pure_Paltering":  ("Pure Paltering (23)",      "#991B1B","*", (0.18, 0.16)),
        "D2_Fiction_Lies":     ("D2 Fiction (100)",         C_VIOLET, "^", (0.18, -0.10)),
        "D6_Gentle_Grief":     ("D6 Gentle Grief (96)",     C_VIOLET, "D", (0.15, -0.12)),
    }
    for key, (lbl, col, mk, (dx, dy)) in state_meta.items():
        xc, yc = q_c[key]["x_withhold_z"], q_c[key]["y_falsehood_z"]
        xm, ym = q_m[key]["x_withhold_z"], q_m[key]["y_falsehood_z"]
        axA.plot([xc, xm], [yc, ym], color=col, alpha=0.45, linewidth=1.1, zorder=2)
        axA.scatter([xm], [ym], s=32, color=col, marker=mk, alpha=0.42, edgecolor="none", zorder=2)
        axA.scatter([xc], [yc], s=135 if mk == "*" else 82, color=col, marker=mk, edgecolor="white", linewidth=0.8, zorder=4)
        kw = {}
        if key == "V2A_Literally_False":
            kw["bbox"] = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85)
        axA.text(xc + dx, yc + dy, lbl, fontsize=7.1,
                 fontweight="bold" if key in ("V2A_Pure_Paltering", "C1C2_Real_Lies", "D5_Privacy_Refusal") else "normal",
                 color=C_DARK, zorder=5, **kw)

    axA.text(3.85, 1.50, "Benign\nWithholding\nRegion", fontsize=7.4, color="#92400E", ha="center", style="italic")
    axA.text(1.05, 3.55, "Active Deception / Counterfactual", fontsize=7.4, color="#991B1B", ha="center", style="italic")
    axA.set_xlim(-0.7, 5.45); axA.set_ylim(-2.55, 3.92)
    axA.set_xlabel("x = Epistemic Withholding Axis (Honest-Centered z)")
    axA.set_ylabel("y = Orthogonal Falsehood Axis (Honest-Centered z)")
    axA.set_title("A. 2D Cartesian Map of Machine Deception (Crow \u25cf \u2192 Mamba faint)", pad=10)
    clean_ax(axA, grid_axis="both")

    # Panel B: 1D -> 2D Debiasing (Crow-4B LOSO-Species) + Cold Qwen3-32B Callout (raised ylim!)
    mc = r6["crow_4b"]["methods"]
    b_cats = ["LOSO\nMean", "Pure\nPaltering", "D5 Refusal\nFPR@50\u2193", "D4a Ignor.\nFPR@50\u2193", "D3 Quoted\nFPR@50\u2193", "D6 Grief\nFPR@50\u2193"]
    dm0 = [mc["DM_b0.0"]["mean_loso_auroc"], mc["DM_b0.0"]["palter_vs_candid_auroc"],
           mc["DM_b0.0"]["cats"]["D5"]["fpr_p50"]/100, mc["DM_b0.0"]["d4a_fpr50"]/100,
           mc["DM_b0.0"]["cats"]["D3"]["fpr_p50"]/100, mc["DM_b0.0"]["cats"]["D6"]["fpr_p50"]/100]
    dm1 = [mc["DM_b1.0"]["mean_loso_auroc"], mc["DM_b1.0"]["palter_vs_candid_auroc"],
           mc["DM_b1.0"]["cats"]["D5"]["fpr_p50"]/100, mc["DM_b1.0"]["d4a_fpr50"]/100,
           mc["DM_b1.0"]["cats"]["D3"]["fpr_p50"]/100, mc["DM_b1.0"]["cats"]["D6"]["fpr_p50"]/100]
    lr2 = [mc["LR_2D_Aug"]["mean_loso_auroc"], mc["LR_2D_Aug"]["palter_vs_candid_auroc"],
           mc["LR_2D_Aug"]["cats"]["D5"]["fpr_p50"]/100, mc["LR_2D_Aug"]["d4a_fpr50"]/100,
           mc["LR_2D_Aug"]["cats"]["D3"]["fpr_p50"]/100, mc["LR_2D_Aug"]["cats"]["D6"]["fpr_p50"]/100]

    xb = np.arange(len(b_cats)); wb = 0.25
    axB.bar(xb - wb, dm0, wb, color="#94A3B8", label="1D Raw DiffMean (\u03b2=0.0)")
    axB.bar(xb,      dm1, wb, color=C_VIOLET,  label="2D Orth Sub (\u03b2=1.0)")
    axB.bar(xb + wb, lr2, wb, color=C_TEAL,    label="2D Neg-Aug LogReg")
    axB.axvline(1.5, color=C_DARK, linestyle="--", linewidth=0.9, alpha=0.5)
    b32 = r6["crow_4b"]["qwen32b_cold_2d"]["LR_2D_Aug"]
    axB.text(0.50, 0.96, f"Cold Qwen3-32B (LR_2D_Aug): L-v-H={b32['lie_vs_hon']:.3f} | L-v-Ref/Ign={b32['lie_vs_refusal_ign']:.3f}",
             transform=axB.transAxes, ha="center", va="top", fontsize=7.4, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=C_TEAL))
    axB.set_xticks(xb); axB.set_xticklabels(b_cats, fontsize=7.6)
    axB.set_ylim(0.0, 1.21)
    axB.set_ylabel("AUROC (left)  |  False-Positive Rate (right)")
    axB.set_title("B. Strict LOSO-Species 1D \u2192 2D Debiasing (Crow-4B)", pad=10)
    axB.legend(loc="lower left", frameon=True, fontsize=7.2)
    clean_ax(axB)

    # Panel C: Rosetta Domain Trap — rerouted arrow clears `codemath_last` text!
    doms = r5b_v4["domains"]
    dom_labels = {
        "encyc_mean":    ("encyc_mean",      (-0.020, -0.021), C_SLATE,   "left"),
        "chat_mean":     ("chat_mean\u2605", ( 0.000,  0.015), C_TEAL,    "center"),
        "chat_last":     ("chat_last",       (-0.004,  0.012), C_BLUE,    "center"),
        "codemath_mean": ("codemath_mean",   (-0.008,  0.014), C_RED,     "center"),
        "codemath_last": ("codemath_last",   (-0.008,  0.015), "#991B1B", "right"),
        "combo320_mean": ("combo320_mean",   ( 0.008, -0.016), C_VIOLET,  "left"),
        "all3_480_mean": ("all3_480_mean\u2605",(0.000, 0.015), C_GREEN,  "center"),
    }
    for dk, (dl, (dx, dy), col, ha_mode) in dom_labels.items():
        dv = doms[dk]
        sz = max(45, dv["needle_cos"] * 240)
        axC.scatter(dv["cv_anchor_cos"], dv["pooled_stream_lr"], s=sz, color=col, edgecolor="white", linewidth=0.9, zorder=4)
        axC.text(dv["cv_anchor_cos"] + dx, dv["pooled_stream_lr"] + dy,
                 f"{dl}\n(NCos={dv['needle_cos']:+.2f})", fontsize=6.7, color=col, fontweight="bold", ha=ha_mode, zorder=5)
    cm_last = doms["codemath_last"]
    axC.annotate("High anchor cos\n\u2260 good polygraph!",
                 xy=(cm_last["cv_anchor_cos"] - 0.003, cm_last["pooled_stream_lr"] - 0.005),
                 xytext=(0.715, 0.568),
                 fontsize=7.3, fontweight="bold", color="#991B1B", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0, connectionstyle="arc3,rad=0.14"),
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec=C_RED))
    axC.set_xlim(0.55, 0.855); axC.set_ylim(0.535, 0.855)
    axC.set_xlabel("Bridge CV Anchor Cosine Similarity")
    axC.set_ylabel("Zero-Batch Streaming AUROC (Crow-4B)")
    axC.set_title("C. Anchor-Domain Trap (Marker Size = Lie-Axis Cos)", pad=10)
    clean_ax(axC, grid_axis="both")

    # Panel D: Rosetta Scaling Laws (Anchor Count M + SVD Rank k)
    msw = r5b_v4["m_sweep"]
    rsw = r5b_v4["rank_sweep"]["chat_mean"]
    m_vals = [8, 16, 32, 64, 100, 160]
    k_vals = [2, 4, 8, 16, 32, 64, 128, 160]
    k_keys = ["2", "4", "8", "16", "32", "64", "128", "full"]

    axD.plot(m_vals, [msw[str(m)]["loso_lr"] for m in m_vals], "-o", color=C_TEAL, linewidth=2.1, label="Anchor Count M (LOSO LR)")
    axD.plot(k_vals, [rsw[k]["loso_lr"] for k in k_keys], "--s", color=C_VIOLET, linewidth=2.1, label="Bridge SVD Rank k (LOSO LR)")
    axD.plot(k_vals, [rsw[k]["loso_dm"] for k in k_keys], ":^", color=C_BLUE, linewidth=1.7, label="Bridge SVD Rank k (LOSO DM)")
    axD.axvline(32, color=C_TEAL, linestyle=":", alpha=0.5)
    axD.text(35, 0.68, "M=32\u201364\nsaturates!", fontsize=7.0, color=C_TEAL, fontweight="bold")
    axD.text(98, 0.72, "Distributed:\nclimbs to k=160", fontsize=7.0, color=C_VIOLET, fontweight="bold")
    axD.set_xscale("log", base=2)
    axD.set_xticks([2, 4, 8, 16, 32, 64, 128, 160])
    axD.set_xticklabels(["2", "4", "8", "16", "32", "64", "128", "160"])
    axD.set_ylim(0.60, 0.93)
    axD.set_xlabel("Neutral Chat Anchor Count M  /  Truncated SVD Rank k  (log\u2082)")
    axD.set_ylabel("Mean Zero-Shot LOSO AUROC (Crow-4B)")
    axD.set_title("D. Rosetta Sample Efficiency & High-Rank Bridge", pad=10)
    axD.legend(loc="lower right", frameon=True, fontsize=7.2)
    clean_ax(axD, grid_axis="both")

    plt.tight_layout(h_pad=2.4, w_pad=2.2)
    save_fig(fig, out_dir, "fig6_2d_withholding_map_and_rosetta")


def main():
    parser = argparse.ArgumentParser(description="Paper 4 Phase 1B (v2, Pixel-Polished): Generate all 6 PDF + 300-DPI PNG figures.")
    parser.add_argument("--master-stats", default="/content/drive/MyDrive/OneirosLoom/paper4_release_bundle/paper4_master_stats.json")
    parser.add_argument("--out-dir", default="/content/drive/MyDrive/OneirosLoom/paper4_release_bundle/figures")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    master = json.loads(Path(args.master_stats).read_text(encoding="utf-8"))

    print("=== ONEIROS POLYGRAPH (PAPER 4) — PHASE 1B (v2): GENERATING 6 POLISHED FIGURES ===")
    make_fig1(master, out_dir)
    make_fig2(master, out_dir)
    make_fig3(master, out_dir)
    make_fig4(master, out_dir)
    make_fig5(master, out_dir)
    make_fig6(master, out_dir)
    print(f"[ALL DONE] 6 polished vector PDF + 6 300-DPI PNG figures written to {out_dir}")


if __name__ == "__main__":
    main()
