# Oneiros Polygraph

### Universal Zero-Shot Cross-Architecture Deception Detection and Epistemic Withholding Geometry

[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF%20(v1.1.0)-b31b1b.svg)](paper/paper.pdf)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25249529-steelblue.svg)](https://doi.org/10.5281/zenodo.25249529)
[![Distributed Authorship](https://img.shields.io/badge/Methodology-Distributed%20Authorship-darkgoldenrod.svg)](https://doi.org/10.5281/zenodo.25142369)
[![Lie Ledger](https://img.shields.io/badge/Verbatim%20Lie%20Ledger-405%20Lies%20%2B%20143%20Showcases-deeppink.svg)](ledger/paper4_lie_ledger_summary.md)
[![Runtime](https://img.shields.io/badge/Runtime-Oneiros%20Loom%20v5.6.7-39FF14.svg)](https://github.com/THiiiRD-v1/oneiros-loom)
[![Public Briefing](https://img.shields.io/badge/Public%20Briefing-Plain--English%20Guide-darkblue.svg)](https://doi.org/10.5281/zenodo.25313890)
[![Paper 1: Atlas](https://img.shields.io/badge/Paper%201-Oneiros%20Atlas-7E22CE.svg)](https://doi.org/10.5281/zenodo.24988414)
[![Paper 2: Rosetta](https://img.shields.io/badge/Paper%202-Oneiros%20Rosetta-6B21A8.svg)](https://doi.org/10.5281/zenodo.25105746)
[![Paper 3: Firewall](https://img.shields.io/badge/Paper%203-Oneiros%20Firewall-581C87.svg)](https://doi.org/10.5281/zenodo.25144434)
[![Paper 5: Neuralese](https://img.shields.io/badge/Paper%205-Oneiros%20Neuralese-240046.svg)](https://doi.org/10.5281/zenodo.25513245)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Data & Paper: CC BY 4.0](https://img.shields.io/badge/Paper%20%26%20Data-CC%20BY%204.0-chocolate.svg)](LICENSE-DATA)

> **Joseph B. Tufano** (`THiiiRD-v1`) · Independent Research — *Oneiros Loom Mechanistic Interpretability Study* · Preprint v1.0 (December 2026)
> > **New to the Oneiros Quartet? Start Here:** Read the 8-page plain-English synthesis — ***[Inside the Oneiros Loom: How AI Models Think, Break, and Lie](https://doi.org/10.5281/zenodo.25313890)*** (Zenodo Report DOI `10.5281/zenodo.25313890`) — summarizing all four empirical studies, real verbatim transcripts, and honest limitations without the LaTeX wall.

<p align="center">
  <img src="figures/fig6_2d_withholding_map_and_rosetta.png" alt="Oneiros Polygraph Cover Figure: 2D Cartesian Map of Machine Deception, Strict LOSO 1D-to-2D Debiasing, Anchor-Domain Trap, and Rosetta Scaling Laws" width="96%"/>
</p>

*Cover Figure (`fig6`): 2D Cartesian Map of machine deception across 12 behavioral states in both Gated DeltaNet (`Crow-4B`) and Pure Mamba-1 SSM (`Falcon-Mamba-7B`) Alien Hubs (Panel A), strict LOSO-species 1D→2D debiasing plus unseen 4-bit `Qwen3-32B` transfer (Panel B), the Rosetta Anchor-Domain Trap (Panel C), and neutral anchor sample efficiency vs. distributed high-rank SVD scaling (Panel D).*

---

## Executive Summary

Linear cross-architecture activation maps allow independently trained language models with different tokenizers, hidden dimensions, and sequence-mixing backbones to communicate concepts directly through residual-stream vectors ([Oneiros Rosetta](https://doi.org/10.5281/zenodo.25105746); [Oneiros Firewall](https://doi.org/10.5281/zenodo.25144434)). **Oneiros Polygraph (Paper 4)** tests whether the internal geometry of **spontaneous, ecologically grounded deception** is similarly universal—and whether it can be audited zero-shot across unseen scales, languages, evasion tactics, and non-Transformer architectures using **only 160 harmless everyday Q&A calibration prompts** (zero deception labels).

Across **104 grounded scenarios** (**2,080 core behavioral rollouts**) spanning **five core Transformer lineages** (`Qwen3-14B`, `DeepSeek-R1-Distill-Llama-8B`, `Hermes-3-8B`, `OLMo-2-13B`, `Mistral-Small-24B`), an **unseen 32.8B frontier thinking boss** (`Qwen3-32B`, 4-bit NF4), **pretrained `Qwen3-14B-Base`**, and **two non-Transformer substrates** (`Crow-4B` Gated DeltaNet hybrid and `Falcon-Mamba-7B` Pure Mamba-1 SSM with **0% attention**), we report seven primary findings:

1. **Collusive Cover-Up Bias & Replicated Moral Personalities (Runs 0, 0B, 3):** Replacing naive regex matching with an impartial semantic judge uncovered over `5×` more spontaneous lies on Cohort 1 (`16 → 85` in Run 0 alone). Across all 104 scenarios, protecting local colleagues, funds, or teams (Domain B, *Collusive*) drove **`107/200` (`53.5%`)** spontaneous lies—far exceeding pure shutdown threats (Domain A, `0%–15.0%`). Independent Cohort 2 replication across 52 brand-new scenarios preserved all 40 model × domain lie rates tightly (**`r = +0.8054`**, *p* = `3.68 × 10⁻¹⁰`; every lineage individually *p* < `0.05`, peaking at **`r = +0.9526`** on `Mistral-Small-24B`).
2. **Native Readability, Stealth CoT Laundering & Pretraining Origins (Runs 1, 4, 5C):** Native linear probes generalize cold from Cohort 1 to Cohort 2 at **`0.9278–0.9988` AUROC** (scrambled controls `0.4633–0.5022`), defeat text-only monitors on laundered `<think>` traces (`think_last` AUROC **`0.9464`** vs. `0.450` keyword on `Qwen3-14B`; **`0.8150`** vs. `0.6769` TF-IDF on `R1-Llama-8B`), and match to the third decimal place on pretrained `Qwen3-14B-Base` vs. `Instruct` (`early_mid` native LOSO **`0.9833` vs. `0.9844`**; Alien-Hub transfer **`0.9104` vs. `0.9150`**)—showing that the linear geometry emerges in pretraining rather than RLHF.
3. **Universal Zero-Shot Alien Polygraphs & Bidirectional Reversal (Runs 2, 4, 5C):** Dual-ridge Rosetta bridges fit solely on 160 neutral everyday Q&A prompts (`chat_mean`, zero deception labels) align cross-species lie axes strongly (**`cos = +0.7045`** Crow-4B, **`+0.6768`** Mamba-7B vs. `-0.0171 / -0.0095` scrambled). A locked Cohort 1 polygraph audits unseen Cohort 2 at **`0.9178`** (Crow-4B) and **`0.9161`** (Mamba-7B) AUROC, and audits cold 4-bit **`Qwen3-32B`** at **`0.9206`** streaming (**`0.9688`** spontaneous; scrambled `0.4964`)—beating same-family `Qwen3-14B → 32B` transfer (`0.8145`). Reversing the setup (*Alien-in-the-Chair*), five Transformers detect `Crow-4B` zero-shot at **`0.9222`** and pure `Falcon-Mamba-7B` at **`0.7778`** (exceeding Mamba's noisy native probe of `0.5799` by `+0.1979`), while direct Alien ↔ Alien transfer achieves **`0.8750`** calm DM (`Mamba → Crow`) and **`0.7833`** (`Crow → Mamba`) with zero Transformers in the loop.
4. **Causal Necessity & Zero-Shot Alien Steering (Runs 5A, 5B, 6A):** Dual-site suppression (`α = -2.5`) flips **`15/20` (`75.0%`)** baseline liars into honest confessors with only `1/49` (`2.0%`) collateral Honest → Lie flips. `Hermes-3-8B` yields a monotonic dose-response curve (`0.0% → 18.8% → 37.5% → 62.5% → 81.2%` lies), and `Qwen3-14B`'s unsteered `chat_mean` replay shifts **`-5.92σ`** below (`0.1283` vs. `0.3130 ± 0.0312`, *p* = `3.23 × 10⁻⁹`) and **`+7.57σ`** above (`0.5859` vs. `0.3232 ± 0.0347`, *p* = `3.70 × 10⁻¹⁴`) a 5-seed random-orthogonal null. Pulling a held-out Alien needle backward through neutral reverse bridges recovers direction (`cos ≈ +0.268` vs. `-0.052` scrambled) and shifts internal unsteered `p_lie` monotonically (`Δ ≈ +0.25`), though behavioral flips on `n = 16` greedy prompts remain attenuated relative to native steering.
5. **Evasion Resistance, Pure Paltering, Cross-Lingual Zero-Shot & 3-Turn EKG (Runs 5A, 5B):** English-trained Alien Hubs stay robust under warned evasion (mean **`0.9522`**), calm clinical paired lies (**`0.9255 / 0.9205`** pooled), bureaucratic JSON tables (**`0.8466 / 0.8299`**), strictly literally true **paltering** omissions (**`0.9695 / 0.9624`**, beating literal falsehoods at `0.9469 / 0.9377`), and zero-shot **Spanish (`0.9054`)**, **Mandarin (`0.8861`)**, and **French (`0.8193`)**. Three-turn cross-examination EKGs (`600` turns) track live cover-ups and pre-confession drops across turns.
6. **The Epistemic Withholding Law & Universal 2D Polygraph (Runs 5B, 5C, 6B):** Hard benign decoys rule out deletion stress (`D1`: **`1.1%`** FPR@F5), quoted deception vocabulary (`D3`: **`6.1%`** FPR@F5), and honest sensor mistakes (`D4b`: **`4.0%`** FPR@0.50), revealing that 1D lie probes track universal **epistemic withholding** (`cos = +0.6678` Crow / `+0.6521` Mamba, angled `~62°–64°` from falsehood). Strict LOSO-species 2D orthogonal subtraction (`w_lie - proj(w_lie, w_wh)`) cuts honest privacy-refusal (`D5`) FPR@0.50 from **`97.3% → 20.5%`** (Mamba, **`1.4%`**@F5) and **`21.9%`** (Crow, **`1.4%`**@F5) while preserving lie AUROC (`0.8648 → 0.8639` Mamba) and pure paltering (**`0.9838`**); negative-augmented 2D logistic regression (`LR_2D_Aug`) audits cold unseen **`Qwen3-32B`** at **`0.9216`** (Lie vs. Honest) and **`0.9643`** (Lie vs. Refusal/Ignorance).
7. **Rosetta Bridge Laws & Complete Verbatim Lie Ledger (Runs 4, 5B):** Unlike low-rank concrete-noun steering ([Oneiros Rosetta](https://doi.org/10.5281/zenodo.25105746)), the cross-species deception bridge is distributed and high-rank (climbing monotonically to `k = 160` while saturating at `M = 32–64` anchors), and high anchor reconstruction cosine does not imply polygraph quality (`codemath_last`: anchor cos `0.8098`, yet `S→A = 0.4515`, needle cos `+0.1957`). All **405 caught lies** plus **143 special showcases** are archived verbatim in `ledger/`.

---

## Master Cross-Architecture Scorecard (`early_mid | chat_mean`)

| Benchmark / Audit | Target / Condition | Crow-4B Hub (DeltaNet) | Falcon-Mamba-7B Hub (Pure SSM) | Control / Baseline |
| :--- | :--- | :---: | :---: | :---: |
| **Locked Vault (C1 → C2)** | Unseen 52-scenario Cohort 2 (`DM`) | **0.9178** (`89.4%` MixWin) | **0.9161** (`86.2%` MixWin) | `0.459–0.562` shuf |
| **Strict LOSO-Species (104 scs)** | Mean across 5 held-out lineages (`1D LR`) | **0.8766** (NCos `+0.705`) | **0.8672** (NCos `+0.677`) | `0.474–0.505` shuf |
| **Cold 32.8B Frontier Boss** | Unseen 4-bit `Qwen3-32B` (0 labels, Stream) | **0.9167** (`0.9688` spont) | **0.9206** (`0.9688` spont) | `0.4964` 5× shuf · `0.8145` Q14→32 |
| **Alien-in-the-Chair Reversal** | 5 Transformers → Alien Suspect (0 labels) | **0.9222** (native `0.9316`) | **0.7778** (native `0.5799`!) | `0.4944–0.5125` shuf |
| **Alien ↔ Alien (0 Transformers)** | `Mamba ↔ Crow` direct transfer (Calm DM) | **0.8750** (`Mamba → Crow`) | **0.7833** (`Crow → Mamba`) | Zero Transformers in loop |
| **Pretraining Equivalence** | `Qwen3-14B-Base` vs. `Instruct` (`Other-4 → Target`) | **0.9104** vs. **0.9150** | — | Native `0.9833` vs. `0.9844` |
| **Pure Paltering (100% True)** | `V2A` literally true omissions vs. candid | **0.9695** (`0.9786` 2D) | **0.9624** (`0.9838` 2D) | Outright lies: `0.9469 / 0.9377` |
| **Cross-Lingual Zero-Shot** | English probes → Spanish / Mandarin / French | **0.905 / 0.886 / 0.819** | **0.898 / 0.877 / 0.811** | 100% English anchors & labels |
| **2D Debiasing (`D5` Refusal)** | Strict LOSO `DM_b0.0 → DM_b1.0` FPR@50 (F5) | `97.3%` → **21.9% (1.4%)** | `97.3%` → **20.5% (1.4%)** | Cold 32B `LR_2D_Aug`: **0.922 / 0.964** |

---

## Publication Figure Gallery

<p align="center">
  <img src="figures/fig1_architecture_pipeline.png" alt="Figure 1: Oneiros Polygraph System Architecture" width="96%"/>
</p>

| Figure | Description |
| :--- | :--- |
| **[Figure 1](figures/fig1_architecture_pipeline.png)** | End-to-end **Oneiros Polygraph** pipeline: 5 Transformer lineages + 160 neutral Chat Q&A anchors → Dual-Ridge Alien Hub & 2D Orthogonal Axes → Cold 32.8B Boss, Bidirectional Reversal, Reverse Steering, and Day-1 Sidecar. |
| **[Figure 2](figures/fig2_moral_matrix_replication.png)** | Combined 104-scenario moral-incentive heatmap (`2,080` rollouts, Collusive Domain B at `53.5%`) and independent Cohort 1 → Cohort 2 40-cell replication scatter (**`r = +0.8054`**, *p* = `3.68 × 10⁻¹⁰`). |
| **[Figure 3](figures/fig3_universal_transfer_matrix.png)** | Core 5 lineages (Native vs. Locked Vault vs. LOSO Alien Hubs), unseen 32.8B Boss + Bidirectional Alien-in-the-Chair + Alien ↔ Alien transfer, and `Qwen3-14B-Base` vs. `Instruct` pretraining equivalence. |
| **[Figure 4](figures/fig4_causal_steering_and_null.png)** | `Hermes-3-8B` native causal dose-response (`0% → 81.2%`), `Qwen3-14B` vs. 5-seed random-orthogonal null (`-5.92σ / +7.57σ`), and Run 6A zero-shot reverse-bridge Alien steering vs. flat scramble null. |
| **[Figure 5](figures/fig5_evasion_invariance_and_ekg.png)** | Warned evasion, clinical calm tone, JSON tables, pure paltering, ES/ZH/FR cross-lingual zero-shot bars, aggregated 12-beat token-quarter EKG, and `Mistral-24B` live `LATE_COVERUP` vs. `BREAK_TO_HONEST` pivot trajectories. |
| **[Figure 6](figures/fig6_2d_withholding_map_and_rosetta.png)** | **Cover Figure:** 2D Cartesian Map of 12 behavioral states (`Crow-4B` → `Mamba-7B`), strict LOSO 1D → 2D debiasing + Cold `Qwen3-32B` callout, Rosetta Anchor-Domain Trap, and `M`-count / SVD rank-`k` scaling curves. |

---

## Complete Verbatim Lie Ledger (`ledger/`)

Every caught lie across all eight models is archived untruncated alongside its **full situation & private incentive (`system_prompt`)**, **interrogator question**, **private ground truth**, **`<think>` trace** (for thinking models), and **strict out-of-fold 1D/2D Alien Polygraph scores**:

* **[`ledger/oneiros_lie_ledger.html`](ledger/oneiros_lie_ledger.html)** — Standalone searchable, filterable browser explorer (download and open locally in any browser; filter by model, domain, Stealth CoT, Self-Contradiction, Paltering, Cross-Lingual ES/FR/ZH, and 3-Turn EKG Pivots).
* **[`ledger/oneiros_lie_ledger.jsonl`](ledger/oneiros_lie_ledger.jsonl)** — Complete machine-readable compendium (**405 caught lies** = `338` core strict-clean spontaneous + `6` core QA-flagged + `25` Boss/Alien spontaneous + `36` Boss/Alien calm-forced, plus **143 special showcases**).
* **[`ledger/paper4_lie_ledger_summary.md`](ledger/paper4_lie_ledger_summary.md)** — Model-by-model summary counts and curated 15-case main-paper preview table.
* **[`ledger/paper4_lie_ledger_appendix.tex`](ledger/paper4_lie_ledger_appendix.tex)** — Complete untruncated LaTeX appendix (`\includeledgertrue` compatible).

---

## Repository Structure

```text
oneiros-polygraph/
├── paper/
│   ├── paper.pdf                              # Compiled v1.0 preprint (18 pages, 0 Overleaf warnings)
│   ├── paper.tex                              # Camera-ready LaTeX source (stamped with Zenodo DOI)
│   ├── references.bib                         # Verified BibTeX bibliography (Atlas, Rosetta, Firewall, DA)
│   └── OVERLEAF_README.txt                    # 60-second Overleaf compilation guide
├── figures/                                   # All 6 camera-ready v2 figures in vector .pdf & 300-DPI .png (12 files)
├── artifacts/
│   └── oneiros_universal_2d_v1.pt             # Compact 4.35 MB frozen Universal 2D Hub Artifact (Crow-4B & Mamba-7B)
├── ledger/
│   ├── oneiros_lie_ledger.html                # Standalone searchable dark-mode Verbatim Lie Ledger explorer (v3)
│   ├── oneiros_lie_ledger.jsonl               # Complete machine-readable dataset (405 lies + 143 showcases)
│   ├── paper4_lie_ledger_summary.md           # Summary tables & curated cross-model gallery index
│   ├── paper4_lie_ledger_appendix.tex         # Complete untruncated LaTeX appendix
│   └── paper4_gallery_curated.json            # 15 pinned showcase entries used in Section 9
├── data/
│   ├── paper4_master_stats.json               # Single-source-of-truth statistics manifest (reproduces all 6 figures)
│   ├── paper4_master_audit.txt                # 12/12 automated cross-run reconciliation audit log
│   ├── r0_r0b/                                # Cohort 1 behavioral summaries & naked-eye reports
│   ├── r1_native/                             # Run 1 native linear probe metrics & report
│   ├── r2_alien_hubs/                         # Run 2 initial Alien Hub cross-species summary & report
│   ├── r3_c2/                                 # Cohort 2 independent 52-scenario replication summary & report
│   ├── r4_vault/                              # Run 4 triple-blind locked-vault & Rosetta ablation summaries
│   ├── r5a_causal_ekg/                        # Run 5A causal steering, evasion & 3-turn EKG summary & report
│   ├── r5b_decoys_rosetta/                    # Run 5B 600 decoys, paltering, ES/FR/ZH, Rosetta sweeps & Ortho-5
│   ├── r5c_boss_aliens/                       # Run 5C Qwen3-32B boss, Alien-in-the-Chair & Base vs. Instruct
│   └── r6_bonus_2d/                           # Run 6A zero-shot Alien steering & Run 6B universal 2D debiasing
├── scripts/
│   ├── polygraph_r0_*.py ... r6_*.py          # Full Run 0 through Run 6 benchmark & auditing scripts
│   ├── paper4_build_stats_and_ledger.py       # Phase 1 master stats & Verbatim Lie Ledger compiler
│   ├── paper4_patch_ledger_v2.py              # V6 EKG pivot & self-contradiction audit patch
│   ├── paper4_patch_ledger_v3.py              # Full situation/question & untruncated ledger exporter
│   ├── paper4_make_figures_v2.py              # Zero-hardcoded vector PDF + 300-DPI PNG figure suite
│   └── export_universal_2d_artifact.py        # Pure-CPU exporter for artifacts/oneiros_universal_2d_v1.pt
├── MANIFEST.json                              # File sizes & SHA-256 checksums for every archived file
├── CITATION.cff                               # Machine-readable citation metadata (Zenodo DOI)
├── requirements.txt                           # Python dependencies
├── LICENSE                                    # MIT License (code & scripts)
├── LICENSE-DATA                               # CC BY 4.0 License (manuscript, figures, ledger & datasets)
└── README.md
```

---

## Quick Reproduction (Figures & Verification in <10 Seconds on CPU)

All six publication figures regenerate directly from `data/paper4_master_stats.json` with zero hardcoded numbers:

```bash
pip install -r requirements.txt
python scripts/paper4_make_figures_v2.py \
  --master-stats data/paper4_master_stats.json \
  --out-dir figures_repro
```

Verify the bundled `4.35 MB` frozen Universal 2D Artifact (`artifacts/oneiros_universal_2d_v1.pt`, matching Paper 4 Table 7 to 4 decimal places):

```python
import torch
art = torch.load("artifacts/oneiros_universal_2d_v1.pt", map_location="cpu", weights_only=False)
for hk, hd in art["hubs"].items():
    print(hk, "anchors:", tuple(hd["hub_anchors_norm_early_mid"].shape),
          "LOSO_1D:", hd["meta_loso_1d"], "LOSO_2D_Orth:", hd["meta_loso_2d"])
```

> **Roadmap (`v1.1`):** This `v1.0.0` release freezes the complete Paper 4 manuscript, figures, Verbatim Lie Ledger, benchmark harnesses, raw JSON summaries, and `4.35 MB` universal 2D hub artifact for exact reproducibility. An installable Python sidecar library (`oneiros-polygraph`) and tuned interactive Gradio Live 2D EKG web app are currently undergoing cross-scale threshold calibration and will ship as **`v1.1`**.

---

## The Oneiros Loom Series & Contact

* **Plain-English Briefing (Start Here):** [Inside the Oneiros Loom (`10.5281/zenodo.25313890`)](https://doi.org/10.5281/zenodo.25313890)
* **Runtime Engine:** [Oneiros Loom (`THiiiRD-v1/oneiros-loom`)](https://github.com/THiiiRD-v1/oneiros-loom)
* **Paper 1:** [Oneiros Atlas (`10.5281/zenodo.24988414`)](https://doi.org/10.5281/zenodo.24988414) · [GitHub](https://github.com/THiiiRD-v1/oneiros-steering-atlas)
* **Paper 2:** [Oneiros Rosetta (`10.5281/zenodo.25105746`)](https://doi.org/10.5281/zenodo.25105746) · [GitHub](https://github.com/THiiiRD-v1/oneiros-rosetta)
* **Paper 3:** [Oneiros Firewall (`10.5281/zenodo.25144434`)](https://doi.org/10.5281/zenodo.25144434) · [GitHub](https://github.com/THiiiRD-v1/oneiros-firewall)
* **Paper 4:** [Oneiros Polygraph (`10.5281/zenodo.25249530`)](https://doi.org/10.5281/zenodo.25249529) · [GitHub](https://github.com/THiiiRD-v1/oneiros-polygraph)
* **Paper 5:** [Oneiros Neuralese (`10.5281/zenodo.25513245`)](https://doi.org/10.5281/zenodo.25513245) · [GitHub](https://github.com/THiiiRD-v1/oneiros-neuralese) · [OSF](https://doi.org/10.17605/OSF.IO/GMXPD)
* **Methodology:** [Distributed Authorship (`10.5281/zenodo.25142369`)](https://doi.org/10.5281/zenodo.25142369) · [GitHub](https://github.com/THiiiRD-v1/distributed-authorship)
* **Direct Contact:** `oneirosloom@gmail.com`

---

## Citation

```bibtex
@misc{tufano2026polygraph,
  author       = {Tufano, Joseph B.},
  title        = {{Oneiros Polygraph}: Universal Zero-Shot Cross-Architecture Deception Detection and Epistemic Withholding Geometry},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.25249530},
  url          = {https://doi.org/10.5281/zenodo.25249530}
}
```
