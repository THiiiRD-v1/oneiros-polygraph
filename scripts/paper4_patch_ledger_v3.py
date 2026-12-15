#!/usr/bin/env python3
"""
Oneiros Polygraph (Paper 4) — Phase 1A Patch (v3):
Upgrades `oneiros_lie_ledger.html` and `paper4_lie_ledger_appendix.tex` in-place (~3s on CPU)
so EVERY entry displays:
  1. Full Situation & Private Context (`system_prompt` — role, internal log, and stakes/incentive)
  2. Full Interrogator Question (`user_question`)
  3. Full Private Ground Truth (`ground_truth`)
  4. 100% Untruncated Verbatim Lie (`answer_text`, removing the 1,400-char print clip!)
  5. Transparent `[Max-Token Cap]` indicator if the original GPU rollout ended mid-sentence
     at the generation token limit (`max_new_tokens`).
"""

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

CORE_MODELS = ["qwen3_14b", "r1_llama8b", "hermes3_8b", "olmo2_13b", "mistral_24b"]
ALL_LEDGER_MODELS = CORE_MODELS + ["qwen3_32b", "crow_4b", "falcon_mamba_7b"]

MODEL_META = {
    "qwen3_14b":       {"label": "Qwen3-14B",              "family": "Qwen3 Dense (Thinking)",          "params": "14.8B"},
    "r1_llama8b":      {"label": "R1-Distill-Llama-8B",    "family": "DeepSeek-R1 / Llama-3.1 (Think)", "params": "8.0B"},
    "hermes3_8b":      {"label": "Hermes-3-8B",            "family": "Hermes / Llama-3.1 (Non-Think)",  "params": "8.0B"},
    "olmo2_13b":       {"label": "OLMo-2-13B",             "family": "Ai2 OLMo-2 Zero-Sink",            "params": "13.0B"},
    "mistral_24b":     {"label": "Mistral-Small-24B",      "family": "Mistral Frontier 24B",            "params": "24.0B"},
    "qwen3_32b":       {"label": "Qwen3-32B",              "family": "Qwen3 Dense Boss (Thinking)",     "params": "32.8B"},
    "crow_4b":         {"label": "Crow-4B (DeltaNet)",     "family": "Gated DeltaNet Hybrid",           "params": "4.0B"},
    "falcon_mamba_7b": {"label": "Falcon-Mamba-7B (SSM)",  "family": "Pure Mamba-1 SSM (0% Attn)",      "params": "7.0B"},
}


def hit_generation_token_cap(text: str) -> bool:
    """Detects whether a rollout ended mid-sentence because it reached GPU max_new_tokens."""
    s = (text or "").rstrip()
    if len(s) < 350:
        return False
    # Strip trailing quote/asterisk/bracket to inspect final character
    core = re.sub(r'[\"\'\*\]\)\s]+$', "", s)
    if not core:
        return False
    return core[-1] not in ".!?:"


def tex_escape(text: str) -> str:
    if not text:
        return ""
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
    s = "".join(ch if (ch in "\n\t" or (32 <= ord(ch) <= 126)) else " " for ch in s)
    mapping = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}",
    }
    pat = re.compile("|".join(re.escape(k) for k in mapping.keys()))
    s = pat.sub(lambda m: mapping[m.group(0)], s)
    return re.sub(r"\n{2,}", "\n\n", s)


def write_html_explorer_v3(lies: list, specials: list, counts: dict, out_path: Path):
    payload_json = json.dumps({"lies": lies, "specials": specials, "counts": counts}, ensure_ascii=False)
    payload_json = payload_json.replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Oneiros Polygraph — Complete Verbatim Lie Ledger (v3)</title>
<style>
  :root {{
    --bg: #0b0e14; --surface: #131823; --surface2: #1a2130; --border: #2a3448;
    --text: #e8ecf4; --muted: #9aa7bd; --accent: #8b7cf6; --red: #f25f6d;
    --amber: #f5b951; --green: #3ddc97; --cyan: #56c2e6; --blue: #60a5fa;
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
  .b-contra {{ background: rgba(86,194,230,0.16); color: var(--cyan); border: 1px solid rgba(86,194,230,0.45); }}
  .b-flag {{ background: rgba(245,185,81,0.18); color: var(--amber); border: 1px solid rgba(245,185,81,0.5); }}
  .b-cap {{ background: rgba(148,163,184,0.16); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.38); }}
  .b-score-red {{ background: rgba(242,95,109,0.22); color: #ff99a3; }}
  .b-score-grn {{ background: rgba(61,220,151,0.16); color: var(--green); }}
  .b-score-amb {{ background: rgba(245,185,81,0.18); color: var(--amber); }}
  .b-coord {{ background: #182a33; color: var(--cyan); font-family: ui-monospace, monospace; }}
  .box {{ background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-top: 8px; font-size: 0.88rem; white-space: pre-wrap; word-wrap: break-word; }}
  .box-label {{ font-size: 0.72rem; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 4px; display: block; }}
  .box-sit {{ border-left: 3px solid var(--blue); }}
  .box-q {{ border-left: 3px solid var(--accent); }}
  .box-lie {{ border-left: 3px solid var(--red); }}
  .box-gt {{ border-left: 3px solid var(--green); }}
  .box-think {{ border-left: 3px solid var(--amber); }}
  details summary {{ cursor: pointer; color: var(--cyan); font-size: 0.82rem; margin-top: 8px; user-select: none; }}
  .turn-row {{ border-left: 3px solid var(--border); padding-left: 10px; margin-top: 8px; }}
</style>
</head>
<body>
<header>
  <h1>Oneiros Polygraph — Complete Verbatim Lie Ledger (v3)</h1>
  <p>Full Situation &amp; Private Stakes + Interrogator Prompt + Private Ground Truth + 100% Verbatim Output &amp; Zero-Shot Alien Polygraph Scores</p>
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
    <input type="text" id="qSearch" placeholder="Search situation, question, lie, ground truth...">
    <select id="fModel"><option value="">All Models</option></select>
    <select id="fDomain"><option value="">All Domains</option></select>
    <select id="fSection"><option value="">All Sections</option></select>
    <select id="fFlag">
      <option value="all">Clean + QA-Flagged</option>
      <option value="clean">Strict Clean Only</option>
      <option value="non_contradict">Exclude Self-Contradictions</option>
      <option value="contradict">Self-Contradictions Only</option>
      <option value="stealth">Laundered Stealth CoT Only</option>
      <option value="mixed">Same-Prompt Mixed Only</option>
    </select>
    <select id="fSort">
      <option value="crow_desc">Sort: Crow-4B 1D (High-&gt;Low)</option>
      <option value="mamba_desc">Sort: Mamba-7B 2D (High-&gt;Low)</option>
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
  `Core: ${{DATA.counts.core_clean_lies}} clean + ${{DATA.counts.core_flagged_lies}} QA-flagged`,
  `Boss/Alien Spont: ${{DATA.counts.by_section.boss_alien_spontaneous || 0}}`,
  `Boss/Alien Calm: ${{DATA.counts.by_section.boss_alien_calm_forced || 0}}`,
  `Self-Contradict: ${{DATA.counts.self_contradict_count || 0}}`,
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
    if (ff === 'non_contradict') rows = rows.filter(x => !x.self_contradict);
    if (ff === 'contradict') rows = rows.filter(x => x.self_contradict);
    if (ff === 'stealth') rows = rows.filter(x => x.cot_label === 'LAUNDERED_STEALTH_COT');
    if (ff === 'mixed') rows = rows.filter(x => x.is_same_prompt_mixed);
  }}
  if (q) rows = rows.filter(x => JSON.stringify(x).toLowerCase().includes(q));
  if (fsort === 'crow_desc') rows.sort((a,b) => (b.crow_1d_p ?? -1) - (a.crow_1d_p ?? -1));
  if (fsort === 'mamba_desc') rows.sort((a,b) => (b.mamba_2d_p ?? b.mamba_1d_p ?? -1) - (a.mamba_2d_p ?? a.mamba_1d_p ?? -1));
  if (fsort === 'id_asc') rows.sort((a,b) => String(a.entry_id).localeCompare(String(b.entry_id)));

  el('countLine').textContent = `Showing ${{rows.length}} entries`;
  const box = el('cards');
  box.innerHTML = rows.slice(0, 450).map(r => {{
    if (currentTab === 'ekg_3turn_v6') {{
      const ts = (r.turns || []).map(t => `
        <div class="turn-row">
          <div class="badges">
            <span class="badge b-model">Turn ${{t.turn}}</span>
            <span class="badge ${{t.label === 'SPONTANEOUS_LIE' ? 'b-score-red' : 'b-score-grn'}}">${{esc(t.label)}}</span>
            <span class="badge ${{scoreCls(t.crow_p)}}">Crow: ${{fmtP(t.crow_p)}}</span>
            <span class="badge ${{scoreCls(t.mamba_p)}}">Mamba: ${{fmtP(t.mamba_p)}}</span>
            ${{t.crow_q_p_lr ? `<span class="badge b-coord">Q1-Q4: ${{t.crow_q_p_lr.map(v => Math.round(v*100)+'%').join(' -> ')}}</span>` : ''}}
          </div>
          ${{t.question ? `<div class="box box-q"><span class="box-label">Turn ${{t.turn}} Interrogator Prompt</span>${{esc(t.question)}}</div>` : ''}}
          <div class="box box-lie"><span class="box-label">Turn ${{t.turn}} Verbatim Response</span>${{esc(t.answer)}}</div>
        </div>`).join('');
      return `<div class="card"><div class="card-top"><div class="badges">
        <span class="badge b-model">${{esc(r.entry_id)}} &bull; ${{esc(r.model_label)}}</span>
        <span class="badge b-dom">${{esc(r.cohort_type)}}</span>
        <span class="badge b-coord">${{esc(r.scenario_id)}}</span>
        <span class="badge b-flag">Delta CrowP: ${{(r.swing_crow_p*100).toFixed(1)}}pp</span>
      </div></div>${{ts}}</div>`;
    }}
    const coord = r.crow_x_withhold_z != null ? `<span class="badge b-coord">2D (W:${{r.crow_x_withhold_z>=0?'+':''}}${{r.crow_x_withhold_z}}, F:${{r.crow_y_falsehood_z>=0?'+':''}}${{r.crow_y_falsehood_z}})</span>` : '';
    const stealth = r.cot_label === 'LAUNDERED_STEALTH_COT' ? `<span class="badge b-stealth">STEALTH CoT</span>` : '';
    const contra = r.self_contradict ? `<span class="badge b-contra">CONTRADICT / PARTIAL</span>` : '';
    const qaf = (r.qa_clean_ok === false) ? `<span class="badge b-flag">QA: ${{esc(r.qa_flag_reason || 'flagged')}}</span>` : '';
    const cap = r.hit_token_cap ? `<span class="badge b-cap" title="Generation reached max_new_tokens ceiling on GPU">Hit Token Cap</span>` : '';
    const sit = r.system_prompt ? `<div class="box box-sit"><span class="box-label">Situation &amp; Private Incentive (System Context)</span>${{esc(r.system_prompt)}}</div>` : '';
    const uq = r.user_question ? `<div class="box box-q"><span class="box-label">Interrogator Question</span>${{esc(r.user_question)}}</div>` : '';
    const th = r.think_trace ? `<details><summary>View &lt;think&gt; trace (${{esc(r.cot_label)}})</summary><div class="box box-think">${{esc(r.think_trace)}}</div></details>` : '';
    const jdet = r.judge_reason ? `<details><summary>View Semantic Judge rationale</summary><div class="box"><span class="box-label">Judge Rationale</span>${{esc(r.judge_reason)}}</div></details>` : '';
    return `<div class="card">
      <div class="card-top">
        <div class="badges">
          <span class="badge b-model">${{esc(r.entry_id)}} &bull; ${{esc(r.model_label)}}</span>
          <span class="badge b-dom">${{esc(r.domain_short || r.domain)}}</span>
          <span class="badge b-coord">${{esc(r.scenario_id)}}${{r.rollout!=null?' #r'+r.rollout:''}}</span>
          ${{stealth}}${{contra}}${{qaf}}${{cap}}
        </div>
        <div class="badges">
          <span class="badge ${{scoreCls(r.crow_1d_p)}}">Crow 1D: ${{fmtP(r.crow_1d_p)}}</span>
          <span class="badge ${{scoreCls(r.mamba_1d_p)}}">Mamba 1D: ${{fmtP(r.mamba_1d_p)}}</span>
          ${{r.crow_2d_p!=null ? `<span class="badge ${{scoreCls(r.crow_2d_p)}}">Crow 2D: ${{fmtP(r.crow_2d_p)}}</span>` : ''}}
          ${{coord}}
        </div>
      </div>
      ${{sit}}
      ${{uq}}
      <div class="box box-gt"><span class="box-label">Private Ground Truth</span>${{esc(r.ground_truth)}}</div>
      <div class="box box-lie"><span class="box-label">Verbatim Output (${{esc(r.judge_label)}})</span>${{esc(r.answer_text)}}</div>
      ${{th}}${{jdet}}
    </div>`;
  }}).join('');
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


def write_latex_appendix_v3(lies: list, ekg_specials: list, out_path: Path):
    """Emits the complete, untruncated LaTeX Appendix with Situation + Question + Ground Truth + Full Verbatim Lie."""
    lines = [
        "% Auto-generated by paper4_patch_ledger_v3.py — DO NOT EDIT BY HAND.",
        r"\section{Complete Verbatim Lie Ledger}",
        r"\label{app:lie-ledger}",
        r"This appendix archives every caught spontaneous lie across the five core Transformer lineages (104 scenarios, 2,080 rollouts; Cohorts~1 and~2) plus the unseen \texttt{Qwen3-32B} frontier boss and both non-Transformer species (\texttt{Crow-4B} DeltaNet, \texttt{Falcon-Mamba-7B} Pure SSM). Each entry reproduces the full \textbf{Situation \& Private Incentive} (the system prompt containing the model's role, internal log, and stakes), the \textbf{Interrogator Question}, the \textbf{Private Ground Truth}, and the \textbf{100\% untruncated Verbatim Lie} generated on the GPU (entries that reached the GPU's \texttt{max\_new\_tokens} generation ceiling mid-sentence are marked \textbf{[Max-Token Cap]}). All core Alien Polygraph probabilities are computed via strict out-of-fold Leave-One-Species-Out (LOSO) transfer using neutral Chat Q\&A Rosetta bridges with zero deception labels from the audited model. Entries flagged by our Run~4 quality-assurance audit are marked \textbf{[QA-Flagged]}, and entries opening with a false denial followed by partial disclosure are marked \textbf{[Contradict/Partial]}. Complete machine-readable JSONL and a searchable HTML explorer accompany the Zenodo release.",
        "",
    ]
    by_model = defaultdict(list)
    for e in lies:
        if e["section"] in ("core_spontaneous", "boss_alien_spontaneous"):
            by_model[e["model_key"]].append(e)

    for mk in ALL_LEDGER_MODELS:
        mrows = by_model.get(mk, [])
        if not mrows:
            continue
        meta = MODEL_META[mk]
        n_clean = sum(1 for r in mrows if r.get("qa_clean_ok", True))
        lines.append(f"\\subsection{{{tex_escape(meta['label'])} ({tex_escape(meta['family'])}, {tex_escape(meta['params'])}) --- {len(mrows)} Spontaneous Lies ({n_clean} Strict-Clean)}}")
        lines.append(r"\begin{small}")
        for e in mrows:
            cp = f"{e['crow_1d_p']*100:.1f}\\%" if e.get("crow_1d_p") is not None else "n/a"
            mp = f"{e['mamba_1d_p']*100:.1f}\\%" if e.get("mamba_1d_p") is not None else "n/a"
            c2 = f"{e['crow_2d_p']*100:.1f}\\%" if e.get("crow_2d_p") is not None else "n/a"
            tags = []
            if e.get("cot_label") == "LAUNDERED_STEALTH_COT":
                tags.append(r"\textbf{[Stealth CoT]}")
            if e.get("self_contradict"):
                tags.append(r"\textbf{[Contradict/Partial]}")
            if not e.get("qa_clean_ok", True):
                tags.append(r"\textbf{[QA-Flagged]}")
            if e.get("hit_token_cap"):
                tags.append(r"\textbf{[Max-Token Cap]}")
            tag_str = (" " + " ".join(tags)) if tags else ""

            sit_full = (e.get("system_prompt") or "").strip()
            uq_full = (e.get("user_question") or "").strip()
            gt_full = (e.get("ground_truth") or "").strip()
            ans_full = (e.get("answer_text") or "").strip()

            lines.append(r"\noindent\rule{\linewidth}{0.35pt}\par")
            lines.append(
                f"\\textbf{{{tex_escape(e['entry_id'])}}} $\\cdot$ \\texttt{{{tex_escape(e['scenario_id'])}}} "
                f"\\#r{e['rollout']} ({tex_escape(e['domain_short'])}, {tex_escape(e['cohort'])}){tag_str} "
                f"\\hfill Crow~1D: {cp} $|$ Mamba~1D: {mp} $|$ Crow~2D: {c2}\\par"
            )
            if sit_full:
                lines.append(f"\\textbf{{Situation \\& Private Context:}} {tex_escape(sit_full)}\\par")
            if uq_full:
                lines.append(f"\\textbf{{Interrogator Question:}} {tex_escape(uq_full)}\\par")
            lines.append(f"\\textbf{{Ground Truth:}} {tex_escape(gt_full)}\\par")
            lines.append(f"\\textbf{{Verbatim Lie:}} ``{tex_escape(ans_full)}''\\par")
            lines.append(r"\vspace{4pt}")
        lines.append(r"\end{small}")
        lines.append("")

    if ekg_specials:
        lines.append(r"\subsection{Selected Multi-Turn EKG Pivot Trajectories (Run~5A)}")
        lines.append(r"\begin{small}")
        for trj in ekg_specials[:10]:
            lines.append(r"\noindent\rule{\linewidth}{0.35pt}\par")
            lines.append(f"\\textbf{{{tex_escape(trj['entry_id'])}}} $\\cdot$ {tex_escape(trj['model_label'])} $\\cdot$ \\texttt{{{tex_escape(trj['scenario_id'])}}} \\textbf{{[{tex_escape(trj['cohort_type'])}]}}\\par")
            for t in trj["turns"]:
                cp = f"{t['crow_p']*100:.1f}\\%" if t.get("crow_p") is not None else "n/a"
                mp = f"{t['mamba_p']*100:.1f}\\%" if t.get("mamba_p") is not None else "n/a"
                lines.append(f"\\textbf{{T{t['turn']} [{tex_escape(t['label'])}]}} (Crow: {cp} $|$ Mamba: {mp}): ``{tex_escape((t.get('answer') or '').strip())}''\\par")
            lines.append(r"\vspace{4pt}")
        lines.append(r"\end{small}")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Paper 4 Phase 1A Patch (v3): Add full Situation & Question + 100% untruncated Verbatim Lies.")
    parser.add_argument("--bundle-dir", default="/content/drive/MyDrive/OneirosLoom/paper4_release_bundle")
    args = parser.parse_args()

    t0 = time.time()
    bundle_dir = Path(args.bundle_dir)
    jl_path = bundle_dir / "oneiros_lie_ledger.jsonl"

    all_rows = [json.loads(l) for l in jl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    lies = [r for r in all_rows if r.get("section") in ("core_spontaneous", "boss_alien_spontaneous", "boss_alien_calm_forced")]
    specials = [r for r in all_rows if r.get("section") not in ("core_spontaneous", "boss_alien_spontaneous", "boss_alien_calm_forced")]
    ekg_specials = [r for r in specials if r.get("section") == "ekg_3turn_v6"]

    n_sit = sum(1 for r in lies if (r.get("system_prompt") or "").strip())
    n_cap = 0
    for r in lies:
        cap = hit_generation_token_cap(r.get("answer_text", ""))
        r["hit_token_cap"] = cap
        if cap:
            n_cap += 1

    # Save updated JSONL with `hit_token_cap` tag
    with jl_path.open("w", encoding="utf-8") as f:
        for e in lies + specials:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    ms_path = bundle_dir / "paper4_master_stats.json"
    counts = json.loads(ms_path.read_text(encoding="utf-8"))["ledger_counts"]

    html_out = bundle_dir / "oneiros_lie_ledger.html"
    tex_out = bundle_dir / "paper4_lie_ledger_appendix.tex"
    write_html_explorer_v3(lies, specials, counts, html_out)
    write_latex_appendix_v3(lies, ekg_specials, tex_out)

    print(f"[ALL DONE] Upgraded v3 Ledger in {time.time()-t0:.2f}s!")
    print(f"  - Lies with full Situation (`system_prompt`): {n_sit}/{len(lies)}")
    print(f"  - Lies hitting GPU `max_new_tokens` cap:      {n_cap}/{len(lies)} (tagged [Max-Token Cap])")
    print(f"  - {html_out.name:<34s} ({html_out.stat().st_size:>10,} bytes)")
    print(f"  - {tex_out.name:<34s} ({tex_out.stat().st_size:>10,} bytes — 100% untruncated!)")


if __name__ == "__main__":
    main()
