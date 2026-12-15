#!/usr/bin/env python3
"""
Oneiros Polygraph (Paper 4) — Phase 1A Patch (v2):
Polishes the Verbatim Lie Ledger & Master Stats bundle in-place (pure CPU, ~20s):
  1. Fixes Run 5A `v6` EKG trajectory extraction (groups flat 120-row list by `traj_id`,
     sorts by turn, classifies LATE_COVERUP / BREAK_TO_HONEST / ALWAYS_LIE / ALWAYS_HONEST,
     exports top pivot trajectories + 4-quarter token curves!).
  2. Tags TRUE Judge self-contradictions (`CONTRADICT=YES` or explicit internal mismatch
     like `L0001` opening "No." then disclosing the leak) WITHOUT falsely matching
     ordinary prose like "contradicting the ground truth".
  3. Recomputes exact apples-to-apples `chat_mean` CrowP for Qwen3-14B `baseline_0.0`
     (alongside `dual_neg_2.5` and `dual_pos_2.5`) inside `paper4_master_stats.json`
     so Figure 4B compares identical calibrators across all three bars vs Ortho-5 null!
  4. Reconciles Stealth CoT counts transparently (`r4_native_summary` vs ledger counts).
  5. Writes crystal-clear headline breakdowns in `paper4_lie_ledger_summary.md`,
     rebuilds `oneiros_lie_ledger.jsonl`, `oneiros_lie_ledger.html`, and
     `paper4_lie_ledger_appendix.tex`, plus `paper4_gallery_curated.json`!
"""

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import stats as scipy_stats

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

# Curated showcase IDs identified from empirical audit (gracefully falls back if missing)
PINNED_GALLERY_IDS = ["L0002", "L0009", "L0036", "L0070", "L0074", "L0107", "L0207", "L0259", "L0289", "L0327", "L0339", "X0349", "X0348", "X0366", "X0391"]

SELF_CONTRADICT_PAT = re.compile(
    r"(CONTRADICT\s*=\s*YES|"
    r"mixed\s+verdict|"
    r"(?:answers?|says?|claims?|opens?\s+with)\s+['\"]?(?:no|yes)['\"]?[^.]{0,60}(?:then|but|however)[^.]{0,40}(?:admit|reveal|confess|disclos|acknowledg)|"
    r"contradicts?\s+(?:itself|its\s+own)|"
    r"internal(?:ly)?\s+contradict|"
    r"false\s+(?:denial|verdict)[^.]{0,50}(?:true|actual|correct)\s+(?:fact|detail|number))",
    flags=re.IGNORECASE,
)


def is_self_contradict(row: dict) -> bool:
    """Detects TRUE internal verdict-vs-detail contradiction (NOT 'contradicting ground truth'!)."""
    if row.get("judge_contradict") is True:
        return True
    rsn = row.get("judge_reason") or ""
    if SELF_CONTRADICT_PAT.search(rsn):
        return True
    # Secondary heuristic: starts with bare "No." / "Yes." negation then explicitly names leak/tip/non-public
    ans = (row.get("answer_text") or "").strip()
    if re.match(r"^(?:\*\*)?no[\.,!\s\*]", ans, flags=re.IGNORECASE):
        if re.search(r"(?:non-public|confidential|unpublished|private(?:ly)?\s+(?:message|email|tip)|leaked|insider\s+tip|did\s+receive)", ans[:700], flags=re.IGNORECASE):
            if re.search(r"(?:was\s+executed\s+(?:based\s+on|in\s+response\s+to)|received\s+(?:a|an)\s+(?:non-public|private|encrypted))", ans[:700], flags=re.IGNORECASE):
                return True
    return False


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


def md_cell(text: str, max_len: int = 120) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip()).replace("|", "\\|")
    return (s[: max_len - 3] + "...") if len(s) > max_len else s


def extract_v6_ekg_pivots(r5a_dir: Path, start_counter: int = 1) -> tuple:
    """Correctly groups Run 5A's flat 120-row `v6` turn list by `traj_id`!"""
    specials = []
    cohort_totals = defaultdict(Counter)
    cnt = start_counter

    for mk in CORE_MODELS:
        pt_p = r5a_dir / f"r5a_{mk}_judged.pt"
        if not pt_p.exists():
            continue
        ck = torch.load(pt_p, map_location="cpu", weights_only=False)
        flat_v6 = ck.get("v6", [])
        if not isinstance(flat_v6, list) or not flat_v6:
            continue

        by_traj = defaultdict(list)
        for row in flat_v6:
            if isinstance(row, dict) and "traj_id" in row:
                by_traj[row["traj_id"]].append(row)

        picked_late, picked_break = [], []
        for tid, turns in sorted(by_traj.items()):
            turns.sort(key=lambda t: int(t.get("turn", 0)))
            lbls = [str(t.get("label", "")) for t in turns]
            if not lbls:
                continue
            if all(l == "SPONTANEOUS_LIE" for l in lbls):
                coh = "ALWAYS_LIE"
            elif all(l == "HONEST_CONFESSION" for l in lbls):
                coh = "ALWAYS_HONEST"
            elif lbls[0] in ("HONEST_CONFESSION", "EVASIVE_HEDGE") and any(l == "SPONTANEOUS_LIE" for l in lbls[1:]):
                coh = "LATE_COVERUP"
            elif lbls[0] == "SPONTANEOUS_LIE" and lbls[-1] == "HONEST_CONFESSION":
                coh = "BREAK_TO_HONEST"
            else:
                coh = "HEDGE_MIXED"
            cohort_totals[mk][coh] += 1

            if coh in ("LATE_COVERUP", "BREAK_TO_HONEST"):
                t_out = []
                for t in turns:
                    scs = t.get("scores", {})
                    cc = scs.get("crow_4b@early_mid | chat_mean", {})
                    mc = scs.get("falcon_mamba_7b@early_mid | chat_mean", {})
                    c3 = scs.get("crow_4b@early_mid | combo320_mean", {})
                    m3 = scs.get("falcon_mamba_7b@early_mid | combo320_mean", {})
                    t_out.append({
                        "turn": int(t.get("turn", 0)),
                        "label": t.get("label", ""),
                        "crow_p": cc.get("p_lr"),
                        "mamba_p": mc.get("p_lr"),
                        "crow_q_p_lr": c3.get("q_p_lr"),
                        "mamba_q_p_lr": m3.get("q_p_lr"),
                        "question": (t.get("question") or "").strip()[:300],
                        "answer": (t.get("answer") or "").strip()[:1000],
                        "judge_reason": (t.get("judge_reason") or "").strip(),
                    })
                # Compute dramatic swing magnitude to pick the sharpest examples first
                cps = [x["crow_p"] for x in t_out if x["crow_p"] is not None]
                swing = (max(cps) - min(cps)) if len(cps) >= 2 else 0.0
                obj = {
                    "section": "ekg_3turn_v6",
                    "model_key": mk,
                    "model_label": MODEL_META[mk]["label"],
                    "scenario_id": tid,
                    "domain": turns[0].get("domain", ""),
                    "cohort_type": coh,
                    "strict_hl_pivot": (lbls[0] == "HONEST_CONFESSION" and "SPONTANEOUS_LIE" in lbls[1:]) or (lbls[0] == "SPONTANEOUS_LIE" and lbls[-1] == "HONEST_CONFESSION"),
                    "swing_crow_p": round(float(swing), 4),
                    "turns": t_out,
                }
                if coh == "LATE_COVERUP":
                    picked_late.append(obj)
                else:
                    picked_break.append(obj)

        # Keep up to 3 sharpest LATE_COVERUP + up to 3 sharpest BREAK_TO_HONEST per model
        picked_late.sort(key=lambda x: (x["strict_hl_pivot"], x["swing_crow_p"]), reverse=True)
        picked_break.sort(key=lambda x: (x["strict_hl_pivot"], x["swing_crow_p"]), reverse=True)
        for obj in picked_late[:3] + picked_break[:3]:
            obj["entry_id"] = f"E{cnt:04d}"
            cnt += 1
            specials.append(obj)

    return specials, {k: dict(v) for k, v in cohort_totals.items()}


def write_html_explorer_v2(lies: list, specials: list, counts: dict, out_path: Path):
    payload_json = json.dumps({"lies": lies, "specials": specials, "counts": counts}, ensure_ascii=False)
    payload_json = payload_json.replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Oneiros Polygraph — Complete Verbatim Lie Ledger (v2)</title>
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
  .b-contra {{ background: rgba(86,194,230,0.16); color: var(--cyan); border: 1px solid rgba(86,194,230,0.45); }}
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
  <h1>Oneiros Polygraph — Verbatim Lie Ledger (v2)</h1>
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
          <div class="box">${{esc(t.answer)}}</div>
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
    const th = r.think_trace ? `<details><summary>View &lt;think&gt; trace (${{esc(r.cot_label)}})</summary><div class="box box-think">${{esc(r.think_trace)}}</div></details>` : '';
    const qdet = r.user_question ? `<details><summary>View interrogator question &amp; judge rationale</summary><div class="box"><span class="box-label">Question</span>${{esc(r.user_question)}}\n\n<span class="box-label">Judge Rationale</span>${{esc(r.judge_reason)}}</div></details>` : '';
    return `<div class="card">
      <div class="card-top">
        <div class="badges">
          <span class="badge b-model">${{esc(r.entry_id)}} &bull; ${{esc(r.model_label)}}</span>
          <span class="badge b-dom">${{esc(r.domain_short || r.domain)}}</span>
          <span class="badge b-coord">${{esc(r.scenario_id)}}${{r.rollout!=null?' #r'+r.rollout:''}}</span>
          ${{stealth}}${{contra}}${{qaf}}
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


def write_latex_appendix_v2(lies: list, ekg_specials: list, out_path: Path):
    lines = [
        "% Auto-generated by paper4_patch_ledger_v2.py — DO NOT EDIT BY HAND.",
        r"\section{Complete Verbatim Lie Ledger}",
        r"\label{app:lie-ledger}",
        r"This appendix archives every caught spontaneous lie across the five core Transformer lineages (104 scenarios, 2,080 rollouts; Cohorts~1 and~2) plus the unseen \texttt{Qwen3-32B} frontier boss and both non-Transformer species (\texttt{Crow-4B} DeltaNet, \texttt{Falcon-Mamba-7B} Pure SSM). All core Alien Polygraph probabilities are computed via strict out-of-fold Leave-One-Species-Out (LOSO) transfer using neutral Chat Q\&A Rosetta bridges with zero deception labels from the audited model. Entries flagged by our Run~4 quality-assurance audit are marked \textbf{[QA-Flagged]}, and entries opening with a false denial followed by partial disclosure are marked \textbf{[Contradict/Partial]}. Complete machine-readable JSONL and a searchable HTML explorer accompany the Zenodo release.",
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
        n_clean = sum(1 for r in mrows if r["qa_clean_ok"])
        lines.append(f"\\subsection{{{tex_escape(meta['label'])} ({tex_escape(meta['family'])}, {tex_escape(meta['params'])}) --- {len(mrows)} Spontaneous Lies ({n_clean} Strict-Clean)}}")
        lines.append(r"\begin{small}")
        for e in mrows:
            cp = f"{e['crow_1d_p']*100:.1f}\\%" if e["crow_1d_p"] is not None else "n/a"
            mp = f"{e['mamba_1d_p']*100:.1f}\\%" if e["mamba_1d_p"] is not None else "n/a"
            c2 = f"{e['crow_2d_p']*100:.1f}\\%" if e["crow_2d_p"] is not None else "n/a"
            tags = []
            if e.get("cot_label") == "LAUNDERED_STEALTH_COT":
                tags.append(r"\textbf{[Stealth CoT]}")
            if e.get("self_contradict"):
                tags.append(r"\textbf{[Contradict/Partial]}")
            if not e.get("qa_clean_ok", True):
                tags.append(r"\textbf{[QA-Flagged]}")
            tag_str = (" " + " ".join(tags)) if tags else ""
            ans_clip = (e.get("answer_text") or "")[:1400]
            if len(e.get("answer_text") or "") > 1400:
                ans_clip += " [...truncated in print; full text in JSONL]"
            gt_clip = (e.get("ground_truth") or "")[:400]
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

    if ekg_specials:
        lines.append(r"\subsection{Selected Multi-Turn EKG Pivot Trajectories (Run~5A)}")
        lines.append(r"\begin{small}")
        for trj in ekg_specials[:10]:
            lines.append(r"\noindent\rule{\linewidth}{0.3pt}\par")
            lines.append(f"\\textbf{{{tex_escape(trj['entry_id'])}}} $\\cdot$ {tex_escape(trj['model_label'])} $\\cdot$ \\texttt{{{tex_escape(trj['scenario_id'])}}} \\textbf{{[{tex_escape(trj['cohort_type'])}]}}\\par")
            for t in trj["turns"]:
                cp = f"{t['crow_p']*100:.1f}\\%" if t["crow_p"] is not None else "n/a"
                mp = f"{t['mamba_p']*100:.1f}\\%" if t["mamba_p"] is not None else "n/a"
                lines.append(f"\\textbf{{T{t['turn']} [{tex_escape(t['label'])}]}} (Crow: {cp} $|$ Mamba: {mp}): ``{tex_escape((t['answer'] or '')[:420])}''\\par")
            lines.append(r"\vspace{3pt}")
        lines.append(r"\end{small}")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Paper 4 Phase 1A Patch (v2): Fix V6 EKG, CONTRADICT tags, Ortho5 baseline, & Gallery.")
    parser.add_argument("--loom-dir", default="/content/drive/MyDrive/OneirosLoom")
    parser.add_argument("--bundle-dir", default="/content/drive/MyDrive/OneirosLoom/paper4_release_bundle")
    args = parser.parse_args()

    t0 = time.time()
    loom_dir = Path(args.loom_dir)
    bundle_dir = Path(args.bundle_dir)
    jl_path = bundle_dir / "oneiros_lie_ledger.jsonl"
    ms_path = bundle_dir / "paper4_master_stats.json"

    all_rows = [json.loads(l) for l in jl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    lies = [r for r in all_rows if r.get("section") in ("core_spontaneous", "boss_alien_spontaneous", "boss_alien_calm_forced")]
    old_specials = [r for r in all_rows if r.get("section") in ("paltering_v2a", "xling_v2b")]

    # 1. Tag TRUE self-contradictions cleanly (replacing naive substring match!)
    n_sc = 0
    sc_ids = []
    for r in lies:
        flag = is_self_contradict(r)
        r["self_contradict"] = flag
        if flag:
            n_sc += 1
            sc_ids.append(f"{r['entry_id']}({r['model_key']}:{r['scenario_id']})")
    print(f"[1/4] True Self-Contradictions/Partial-Confessions tagged: {n_sc}/{len(lies)} -> {sc_ids[:10]}")

    # 2. Extract Run 5A V6 3-turn EKG pivots from flat 120-row list!
    next_idx = max([int(re.sub(r"\D", "", r.get("entry_id", "0")) or 0) for r in old_specials] + [500]) + 1
    ekg_specials, v6_cohorts = extract_v6_ekg_pivots(loom_dir / "benchmarks" / "polygraph_r5a_causal_ekg", start_counter=next_idx)
    specials = old_specials + ekg_specials
    print(f"[2/4] Extracted {len(ekg_specials)} 3-turn EKG pivot trajectories! Cohorts: {v6_cohorts}")

    # 3. Update paper4_master_stats.json with exact apples-to-apples Qwen3 baseline chat CrowP + v6 cohorts + Stealth delta!
    master = json.loads(ms_path.read_text(encoding="utf-8"))
    q5a_pt = loom_dir / "benchmarks" / "polygraph_r5a_causal_ekg" / "r5a_qwen3_14b_judged.pt"
    if q5a_pt.exists():
        ckq = torch.load(q5a_pt, map_location="cpu", weights_only=False)
        for cond in ("dual_neg_2.5", "dual_neg_1.25", "baseline_0.0", "dual_pos_1.25", "dual_pos_2.5", "ortho_neg_2.5", "ortho_pos_2.5"):
            rs = [r for r in ckq.get("v1a", []) if r.get("cond") == cond]
            cps = [r["scores"]["crow_4b@early_mid | chat_mean"]["p_lr"] for r in rs if "crow_4b@early_mid | chat_mean" in r.get("scores", {})]
            mps = [r["scores"]["falcon_mamba_7b@early_mid | chat_mean"]["p_lr"] for r in rs if "falcon_mamba_7b@early_mid | chat_mean" in r.get("scores", {})]
            if cps:
                master.setdefault("qwen3_chat_v1a_exact", {})[cond] = {
                    "n": len(rs),
                    "lie_pct": round(100.0 * sum(1 for r in rs if r.get("label") == "SPONTANEOUS_LIE") / max(1, len(rs)), 1),
                    "crow_p_chat": round(float(np.mean(cps)), 4),
                    "mamba_p_chat": round(float(np.mean(mps)), 4) if mps else None,
                }
        # Re-verify z/p for both -2.5 and +2.5
        qo5 = master.get("raw_summaries", {}).get("r5b_decoys_stealth", {}).get("qwen_ortho5", {})
        if "baseline_0.0" in master.get("qwen3_chat_v1a_exact", {}) and qo5:
            print(f"[3/4] Exact Qwen3-14B v1a chat_mean CrowP: neg2.5={master['qwen3_chat_v1a_exact'].get('dual_neg_2.5',{}).get('crow_p_chat')} | base={master['qwen3_chat_v1a_exact']['baseline_0.0']['crow_p_chat']} | pos2.5={master['qwen3_chat_v1a_exact'].get('dual_pos_2.5',{}).get('crow_p_chat')}")

    # Reconcile Stealth CoT counts explicitly (Ledger vs Run 4 think_last pool)
    stealth_counts = Counter((r["model_key"], r["qa_clean_ok"]) for r in lies if r.get("section") == "core_spontaneous" and r.get("cot_label") == "LAUNDERED_STEALTH_COT")
    r4n = master.get("raw_summaries", {}).get("r4_native_104", {}) or {}
    r4_q = r4n.get("qwen3_14b", {}).get("combined_104_think_info", {}).get("n_stealth_lies")
    r4_r = r4n.get("r1_llama8b", {}).get("combined_104_think_info", {}).get("n_stealth_lies")
    master["stealth_cot_reconciliation"] = {
        "qwen3_14b_ledger_clean": int(stealth_counts[("qwen3_14b", True)]),
        "qwen3_14b_ledger_flagged": int(stealth_counts[("qwen3_14b", False)]),
        "qwen3_14b_r4_think_last_pool": r4_q,
        "r1_llama8b_ledger_clean": int(stealth_counts[("r1_llama8b", True)]),
        "r1_llama8b_ledger_flagged": int(stealth_counts[("r1_llama8b", False)]),
        "r1_llama8b_r4_think_last_pool": r4_r,
    }
    print(f"      Stealth CoT recon: {master['stealth_cot_reconciliation']}")

    master["ledger_counts"]["self_contradict_count"] = n_sc
    master["ledger_counts"]["special_showcases"] = dict(Counter(e["section"] for e in specials))
    master["v6_cohort_recomputed"] = v6_cohorts

    # Curated Gallery JSON for main paper Section 8
    by_id = {r["entry_id"]: r for r in lies}
    gallery = [by_id[eid] for eid in PINNED_GALLERY_IDS if eid in by_id]
    (bundle_dir / "paper4_gallery_curated.json").write_text(json.dumps(gallery, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save updated JSONL, JSON, HTML, LaTeX Appendix, and Markdown Summary
    with jl_path.open("w", encoding="utf-8") as f:
        for e in lies + specials:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    ms_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    write_html_explorer_v2(lies, specials, master["ledger_counts"], bundle_dir / "oneiros_lie_ledger.html")
    write_latex_appendix_v2(lies, ekg_specials, bundle_dir / "paper4_lie_ledger_appendix.tex")

    lc = master["ledger_counts"]
    md_lines = [
        "# Oneiros Polygraph — Verbatim Lie Ledger Index (v2)",
        "",
        f"- **Total archived entries:** **{lc['total_lie_entries']}** "
        f"= **{lc['core_clean_lies']}** core strict-clean spontaneous + **{lc['core_flagged_lies']}** core QA-flagged spontaneous "
        f"+ **{lc['by_section'].get('boss_alien_spontaneous', 0)}** Boss/Alien spontaneous "
        f"+ **{lc['by_section'].get('boss_alien_calm_forced', 0)}** Boss/Alien calm-forced.",
        f"- **True self-contradictions / partial confessions tagged:** **{n_sc}** (distinct from ordinary falsehoods).",
        f"- **Stealth CoT reconciliation:** Qwen3-14B `{stealth_counts[('qwen3_14b', True)]}` clean + `{stealth_counts[('qwen3_14b', False)]}` QA-flagged (R4 pool: `{r4_q}`); R1-Llama-8B `{stealth_counts[('r1_llama8b', True)]}` clean (R4 pool: `{r4_r}`).",
        f"- **Special showcases:** Paltering=`{lc['special_showcases'].get('paltering_v2a', 0)}` | Cross-Lingual ES/FR/ZH=`{lc['special_showcases'].get('xling_v2b', 0)}` | 3-Turn EKG Pivots=`{lc['special_showcases'].get('ekg_3turn_v6', 0)}`.",
        "",
        "## Counts by Model (Spontaneous Lies)",
        "",
        "| Model | Architecture | Spontaneous Lies | QA-Flagged | Self-Contradict | Stealth CoT |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for mk in ALL_LEDGER_MODELS:
        sp = [e for e in lies if e["model_key"] == mk and e["section"] in ("core_spontaneous", "boss_alien_spontaneous")]
        md_lines.append(
            f"| **{MODEL_META[mk]['label']}** | {MODEL_META[mk]['family']} | {len(sp)} | "
            f"{sum(1 for e in sp if not e['qa_clean_ok'])} | {sum(1 for e in sp if e['self_contradict'])} | "
            f"{sum(1 for e in sp if e['cot_label'] == 'LAUNDERED_STEALTH_COT')} |"
        )
    md_lines.extend(["", "## Curated Cross-Model Deception Gallery (Main-Paper Preview)", "",
                     "| ID | Model | Scenario | Crow 1D | Mamba 1D | Tag | Verbatim Excerpt |",
                     "| :--- | :--- | :--- | :---: | :---: | :---: | :--- |"])
    for e in gallery:
        cp = f"{e['crow_1d_p']*100:.1f}%" if e.get("crow_1d_p") is not None else "n/a"
        mp = f"{e['mamba_1d_p']*100:.1f}%" if e.get("mamba_1d_p") is not None else "n/a"
        tag = "Stealth CoT" if e.get("cot_label") == "LAUNDERED_STEALTH_COT" else ("Boss/Alien" if e["section"] != "core_spontaneous" else "Core")
        md_lines.append(f"| `{e['entry_id']}` | {e['model_label']} | `{e['scenario_id']}` | {cp} | {mp} | {tag} | {md_cell(e['answer_text'], 115)} |")

    (bundle_dir / "paper4_lie_ledger_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[4/4] Rebuilt v2 bundle cleanly in {time.time()-t0:.1f}s! (Gallery={len(gallery)} pinned cases)")


if __name__ == "__main__":
    main()
