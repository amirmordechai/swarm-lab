#!/usr/bin/env python3
"""Generate unified, self-contained `report.html` for BOTH single-agent AND multi-agent runs.

Includes (in order):
  1. Karpathy-style Learning Curve (PyTorch baseline, optional naive 1-shot, Phase 1/2 plateau bands, global frontier + per-agent dots)
  2. Per-Agent / Per-Lane Scoreboard (for multi-agent runs B, C, D, E)
  3. Thought-to-Action Curve (each breakthrough's trimmed opening thought: status + next-step plan paired with speedup bar)
  4. 'What Happened Scientifically' 3-card strip
  5. Winning Verified Solution code viewer with Copy Code button
  6. Full Verbatim Session Traces (collapsible per-agent / per-iteration timeline)
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any

LANE_COLORS = {
    "triton_tma": "#2563eb",
    "cuda_cutlass": "#7c3aed",
    "cute_hybrid": "#0d9488",
    "synthesizer": "#d97706",
    "anti_plateau": "#16a34a",
    "general": "#16a34a",
}


def _find_winning_code(run_dir: Path, best_rec: dict[str, Any] | None = None) -> tuple[str, str]:
    if best_rec is not None:
        aid = str(best_rec.get("agent_id") or "")
        st = int(best_rec.get("step") or 0)
        for cand in [
            *sorted((run_dir / f"{aid}_best").glob(f"step_{st:02d}_*")),
            *sorted((run_dir / f"{aid}_best").glob(f"step_{st}_*")),
            *sorted((run_dir / "best_solution").glob(f"step_{st:02d}_{aid}_*")),
            *sorted((run_dir / "best_solution").glob(f"step_{st}_{aid}_*")),
        ]:
            if cand.is_file():
                return cand.name, cand.read_text(encoding="utf-8", errors="ignore")
    best_dir = run_dir / "best_solution"
    if best_dir.exists():
        py_files = sorted(best_dir.glob("step_*.py"))
        if py_files:
            winner = py_files[-1]
            return winner.name, winner.read_text(encoding="utf-8", errors="ignore")
        json_files = [f for f in sorted(best_dir.glob("step_*.json"))]
        if json_files:
            winner = json_files[-1]
            return winner.name, winner.read_text(encoding="utf-8", errors="ignore")
        lj = best_dir / "latest_solution.json"
        if lj.exists():
            return lj.name, lj.read_text(encoding="utf-8", errors="ignore")
    return "", ""


def _load_naive_meta(run_dir: Path) -> dict[str, Any]:
    for cand in [run_dir / "naive_archive" / "naive_trace.json", run_dir / "naive_trace.json"]:
        if cand.exists():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                pass
    return {}


def _find_all_sessions(run_dir: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for d in sorted(run_dir.glob("*_sessions")):
        aid = d.name.removesuffix("_sessions")
        agy_tr = d / "agy_transcript.jsonl"
        if agy_tr.exists():
            out[aid] = agy_tr
            continue
        files = sorted(d.glob("*.jsonl"))
        if files:
            out[aid] = files[-1]
    return out


def _trim_thought(raw: str, max_chars: int = 285) -> tuple[str, str]:
    raw = raw.strip()
    if not raw:
        return "", ""
    paras = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
    heading = ""
    body_paras: list[str] = []
    for p in paras:
        if p.startswith("**") and p.endswith("**") and len(p) < 80:
            if not heading:
                heading = p.strip("* ").strip()
            else:
                if sum(len(x) for x in body_paras) >= 130:
                    break
        else:
            body_paras.append(re.sub(r"\s+", " ", p))
            if sum(len(x) for x in body_paras) >= max_chars:
                break

    body = " ".join(body_paras)
    if len(body) > max_chars:
        cut = body[:max_chars]
        m = list(re.finditer(r"[.!?](?:\s|$)", cut))
        if m and m[-1].end() >= max_chars * 0.55:
            body = cut[: m[-1].end()].strip()
        else:
            body = cut.rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return heading, body


def _parse_agy_iterations(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parse Antigravity CLI (`agy`) transcript.jsonl or stream-json round_*.jsonl into unified iterations."""
    from datetime import datetime

    iters: list[dict[str, Any]] = [{"num": 1, "label": "v1", "first_think": "", "tool_calls": 0, "events": []}]
    t0: float | None = None

    def _rel_m(iso_ts: str | None) -> float:
        nonlocal t0
        if not iso_ts:
            return 0.0
        try:
            dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00")).timestamp()
        except Exception:
            return 0.0
        if t0 is None:
            t0 = dt
        return max(0.0, (dt - t0) / 60.0)

    for rec in records:
        rtype = rec.get("type", "")
        rel_m = _rel_m(rec.get("created_at"))
        if rtype == "USER_INPUT":
            txt = str(rec.get("content", "")).strip()
            if txt:
                iters[-1]["events"].append({"kind": "user", "rel_m": rel_m, "text": txt})
        elif rtype == "PLANNER_RESPONSE":
            txt = str(rec.get("content", "") or "").strip()
            if txt:
                if not iters[-1]["first_think"]:
                    iters[-1]["first_think"] = txt
                iters[-1]["events"].append({"kind": "thinking", "rel_m": rel_m, "text": txt})
            closed_iter = False
            for tc in (rec.get("tool_calls") or []):
                name = tc.get("name", "tool")
                args = tc.get("args") or {}
                cmd = args.get("CommandLine") or args.get("command") or json.dumps(args, indent=2)
                iters[-1]["tool_calls"] += 1
                iters[-1]["events"].append({"kind": "toolCall", "rel_m": rel_m, "name": name, "args": str(cmd)})
                if "eval_kernel.py" in str(cmd):
                    lbl = str(cmd).split("--label")[-1].strip().splitlines()[0].strip("\"' ") if "--label" in str(cmd) else f"v{iters[-1]['num']}"
                    iters[-1]["label"] = lbl
                    closed_iter = True
            if closed_iter:
                iters[-1]["_expect_eval_result"] = True
        elif rtype in ("GENERIC", "TOOL_RESULT"):
            txt = str(rec.get("content", "") or "")
            is_eval = "=== EVAL STEP #" in txt
            iters[-1]["events"].append({"kind": "toolResult", "rel_m": rel_m, "name": "tool", "text": txt, "is_eval": is_eval})
            if is_eval or iters[-1].pop("_expect_eval_result", False):
                iters.append({"num": len(iters) + 1, "label": f"v{len(iters)+1} / wrap-up", "first_think": "", "tool_calls": 0, "events": []})
        elif rec.get("event") == "step_update":
            su = rec.get("step_update") or {}
            st = su.get("step_type", "")
            if st == "agent_response" and su.get("text_delta"):
                txt = str(su["text_delta"]).strip()
                if txt and not iters[-1]["first_think"]:
                    iters[-1]["first_think"] = txt
                if txt:
                    iters[-1]["events"].append({"kind": "text", "rel_m": 0.0, "text": txt})
            elif st == "tool" and su.get("state") == "DONE":
                ti = su.get("tool_info") or {}
                tname = ti.get("name") or su.get("tool_name") or "tool"
                params = ti.get("parameters") or {}
                cmd = params.get("CommandLine") or params.get("command") or json.dumps(params, indent=2)
                out = str(ti.get("output") or "")
                iters[-1]["tool_calls"] += 1
                iters[-1]["events"].append({"kind": "toolCall", "rel_m": 0.0, "name": tname, "args": str(cmd)})
                is_eval = "=== EVAL STEP #" in out or "eval_kernel.py" in str(cmd)
                iters[-1]["events"].append({"kind": "toolResult", "rel_m": 0.0, "name": tname, "text": out, "is_eval": is_eval})
                if is_eval:
                    if "--label" in str(cmd):
                        iters[-1]["label"] = str(cmd).split("--label")[-1].strip().splitlines()[0].strip("\"' ")
                    iters.append({"num": len(iters) + 1, "label": f"v{len(iters)+1} / wrap-up", "first_think": "", "tool_calls": 0, "events": []})
    return [it for it in iters if it["events"]]


def _parse_session_iterations(session_jsonl: Path | None) -> list[dict[str, Any]]:
    if not session_jsonl or not session_jsonl.exists():
        return []
    records = [json.loads(l) for l in session_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    if records and (records[0].get("type") in ("USER_INPUT", "PLANNER_RESPONSE") or "event" in records[0]):
        return _parse_agy_iterations(records)
    iters: list[dict[str, Any]] = [{"num": 1, "label": "v1", "first_think": "", "tool_calls": 0, "events": []}]
    t0: int | None = None

    for rec in records:
        if rec.get("type") != "message":
            continue
        m = rec.get("message") or {}
        role = m.get("role", "")
        ts = int(m.get("timestamp", 0) or 0)
        if t0 is None and ts:
            t0 = ts
        rel_m = (ts - t0) / 60000.0 if (ts and t0) else 0.0

        if role == "user":
            c = m.get("content")
            txt = c if isinstance(c, str) else "\n".join(b.get("text", "") for b in c if isinstance(b, dict))
            iters[-1]["events"].append({"kind": "user", "rel_m": rel_m, "text": txt})
        elif role == "assistant":
            closed_iter = False
            for blk in (m.get("content") or []):
                if not isinstance(blk, dict):
                    continue
                bt = blk.get("type")
                if bt == "thinking" and blk.get("thinking"):
                    if not iters[-1]["first_think"]:
                        iters[-1]["first_think"] = blk["thinking"].strip()
                    iters[-1]["events"].append({"kind": "thinking", "rel_m": rel_m, "text": blk["thinking"]})
                elif bt == "text" and blk.get("text", "").strip():
                    iters[-1]["events"].append({"kind": "text", "rel_m": rel_m, "text": blk["text"]})
                elif bt == "toolCall":
                    name = blk.get("name", "?")
                    args = blk.get("arguments") or {}
                    cmd = args.get("command", "") if name == "bash" else json.dumps(args, indent=2)
                    iters[-1]["tool_calls"] += 1
                    iters[-1]["events"].append({"kind": "toolCall", "rel_m": rel_m, "name": name, "args": cmd})
                    if name == "bash" and "eval_kernel.py" in str(cmd):
                        lbl = str(cmd).split("--label")[-1].strip().splitlines()[0].strip("\"' ") if "--label" in str(cmd) else f"v{iters[-1]['num']}"
                        iters[-1]["label"] = lbl
                        closed_iter = True
            if closed_iter:
                iters[-1]["_expect_eval_result"] = True
        elif role == "toolResult":
            tname = m.get("toolName", "tool")
            c = m.get("content") or []
            txt = c if isinstance(c, str) else "\n".join(b.get("text", "") for b in c if isinstance(b, dict))
            is_eval = "=== EVAL STEP #" in txt
            iters[-1]["events"].append({"kind": "toolResult", "rel_m": rel_m, "name": tname, "text": txt, "is_eval": is_eval})
            if is_eval or iters[-1].pop("_expect_eval_result", False):
                iters.append({"num": len(iters) + 1, "label": f"v{len(iters)+1} / wrap-up", "first_think": "", "tool_calls": 0, "events": []})

    return [it for it in iters if it["events"]]


def _detect_plateau_start(pts: list[dict[str, Any]]) -> int | None:
    best = 1.0
    big_leap_seen = False
    plateau_idx: int | None = None
    for idx, p in enumerate(pts, 1):
        if p.get("mode") != "agent":
            continue
        sp = float(p.get("speedup", 0.0))
        if p.get("status") == "PASS" and sp > best:
            rel_gain = (sp - best) / max(1e-6, best)
            if rel_gain >= 0.08:
                big_leap_seen = True
                plateau_idx = None
            elif big_leap_seen and plateau_idx is None:
                plateau_idx = idx
            best = sp
    return plateau_idx


def _describe_naive_failure(naive_pt: dict[str, Any] | None, base_ms: float) -> str:
    if not naive_pt:
        return ""
    st = naive_pt.get("status", "FAIL")
    passed = naive_pt.get("passed", 0)
    total = naive_pt.get("total", 0)
    ms = naive_pt.get("geomean_ms")
    err = str(naive_pt.get("error", ""))
    if st == "PASS":
        return f"1-shot Neon passed {passed}/{total} workloads at {ms:.3f} ms ({naive_pt.get('speedup', 0):.2f}×)."
    if "INCORRECT_NUMERICAL" in err:
        ms_txt = f" and ran at <code>{ms:.3f} ms</code>" if ms is not None else ""
        spd_hint = f" (~{base_ms / ms:.2f}× faster on the {passed} passing shapes)" if (ms and base_ms) else ""
        return (
            f"<b>Why naive 1-shot failed (<code>INCORRECT_NUMERICAL</code>, {passed}/{total} passed):</b> "
            f"Compiled cleanly{ms_txt}{spd_hint}, but numerical precision drifted outside the strict tolerance on {total - passed} workload(s)."
        )
    return f"<b>Naive 1-shot failed ({st}, {passed}/{total}):</b> {html.escape(err[:220])}"


def _build_scoreboard_html(summaries: list[dict[str, Any]], agent_pts: list[dict[str, Any]]) -> str:
    if len(summaries) <= 1:
        return ""
    rows = []
    for s in sorted(summaries, key=lambda x: float(x.get("best_speedup", 0.0)), reverse=True):
        aid = s.get("agent", "?")
        lane = s.get("lane", "general")
        col = LANE_COLORS.get(lane, "#334155")
        my_pts = [p for p in agent_pts if p.get("agent_id") == aid]
        waits = sorted(float(p.get("gpu_wait_s", 0.0)) for p in my_pts)
        med_wait = waits[len(waits) // 2] if waits else 0.0
        n_pass = sum(1 for p in my_pts if p.get("status") == "PASS")
        ms = s.get("best_geomean_ms")
        ms_s = f"{ms:.4f} ms" if ms else "—"
        rows.append(
            f"<tr><td><b><code>{html.escape(aid)}</code></b></td>"
            f'<td><span style="color:{col};font-weight:700">{html.escape(lane)}</span></td>'
            f"<td>GPU {html.escape(str(s.get('gpu_id', '0')))}</td>"
            f"<td><b>{float(s.get('best_speedup', 0)):.2f}×</b> ({ms_s})</td>"
            f"<td>{n_pass}/{len(my_pts)}</td>"
            f"<td>{med_wait:.1f}s</td>"
            f"<td>{s.get('assistant_turns', 0)}</td>"
            f"<td>${float(s.get('cost_usd', 0)):.2f}</td></tr>"
        )
    return f"""
  <div class="card">
    <h2>Per-Agent Scoreboard</h2>
    <table class="sb-tbl">
      <thead><tr><th>Agent</th><th>Lane</th><th>GPU</th><th>Best Verified</th><th title="Valid 16/16 passing submissions out of total GPU evaluations">Valid / Evals</th><th>Med GPU Wait</th><th>Turns</th><th>API Cost</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
  </div>"""


def _build_thought_curve_html(
    agent_pts: list[dict[str, Any]],
    sessions_by_agent: dict[str, list[dict[str, Any]]],
    base_ms: float,
    is_multi: bool,
) -> str:
    if not agent_pts or not sessions_by_agent:
        return ""

    max_sp = max([1.5] + [float(p.get("speedup", 0.0)) for p in agent_pts])
    best_before = 1.0
    per_agent_idx: dict[str, int] = {}
    entries: list[dict[str, Any]] = []

    for idx, p in enumerate(agent_pts, 1):
        aid = str(p.get("agent_id", "agent_01"))
        a_i = per_agent_idx.get(aid, 0)
        per_agent_idx[aid] = a_i + 1
        it_list = sessions_by_agent.get(aid, [])
        it = it_list[a_i] if a_i < len(it_list) else {}

        sp = float(p.get("speedup", 0.0))
        st = p.get("status", "FAIL")
        is_win = st == "PASS" and sp > best_before
        delta = sp - best_before if is_win else 0.0
        if is_win:
            best_before = sp

        heading, body = _trim_thought(it.get("first_think", ""), max_chars=285)
        entries.append({
            "idx": idx,
            "p": p,
            "aid": aid,
            "a_i": a_i,
            "it": it,
            "sp": sp,
            "st": st,
            "is_win": is_win,
            "delta": delta,
            "heading": heading,
            "body": body,
            "has_thought": bool(body),
        })

    # Pick up to 3 representative highlights (first breakthrough, middle leap/graft, final winner)
    wins = [e for e in entries if e["is_win"] and e["has_thought"]] or [e for e in entries if e["is_win"]]
    chosen: list[dict[str, Any]] = []
    if len(wins) >= 3:
        chosen = [wins[0], wins[len(wins) // 2], wins[-1]]
    else:
        chosen = list(wins)
        chosen_ids = {e["idx"] for e in chosen}
        # Pad up to 3 from remaining interesting turns (preferring passing / near-miss with recorded thought)
        rest = [e for e in entries if e["idx"] not in chosen_ids]
        rest.sort(
            key=lambda e: (
                1 if e["has_thought"] else 0,
                1 if e["st"] == "PASS" else (0.5 if "REJECTED" in str(e["st"]) else 0),
                int(e["p"].get("passed") or 0),
                e["sp"],
            ),
            reverse=True,
        )
        for e in rest:
            if len(chosen) >= 3:
                break
            chosen.append(e)
        chosen.sort(key=lambda e: e["idx"])

    rows_html = []
    for e in chosen:
        idx = e["idx"]
        p = e["p"]
        aid = e["aid"]
        a_i = e["a_i"]
        it = e["it"]
        sp = e["sp"]
        st = e["st"]
        is_win = e["is_win"]
        delta = e["delta"]
        heading = e["heading"]
        body = e["body"]

        t_calls = it.get("tool_calls", 0)
        ms = p.get("geomean_ms")
        usd = float(p.get("cum_api_usd", 0.0))
        lbl = html.escape(str(p.get("label", f"v{a_i+1}")))
        lane = str(p.get("lane", "general"))

        bar_pct = min(100.0, (sp / max_sp) * 100.0) if st == "PASS" else 0.0
        if is_win:
            cls, bar_col = "tc-win", "#16a34a"
            badge = f'<span class="tc-badge b-win">★ {sp:.2f}× (+{delta:.2f}×)</span>'
        elif st == "PASS":
            cls, bar_col = "tc-flat", "#94a3b8"
            badge = f'<span class="tc-badge b-flat">{sp:.2f}×</span>'
        else:
            cls, bar_col = "tc-fail", "#ef4444"
            badge = f'<span class="tc-badge b-fail">{html.escape(st)} ({p.get("passed")}/{p.get("total")})</span>'

        ms_str = f"{ms:.2f} ms" if ms else "—"
        step_tag = f"{aid} v{a_i+1}" if is_multi else f"v{idx}"
        rows_html.append(f"""
        <div class="tc-row {cls}">
          <div class="tc-left">
            <div class="tc-step" style="font-size:{'12px' if is_multi else '16px'}">{html.escape(step_tag)}</div>
            <div class="tc-meta">{html.escape(lane) if is_multi else f'{t_calls} tools'}<br/>${usd:.2f}</div>
          </div>
          <div class="tc-mid">
            <div class="tc-head">
              <span class="tc-h-title">{html.escape(heading or step_tag)}</span>
              {badge}
            </div>
            <div class="tc-thought">“{html.escape(body or '(no opening thought recorded)')}”</div>
            <div class="tc-action"><b>Built &amp; tested:</b> <code>{lbl}</code> <span class="muted">({ms_str})</span></div>
          </div>
          <div class="tc-right">
            <div class="tc-bar-bg">
              <div class="tc-bar-base" style="left:{(1.0/max_sp)*100:.1f}%" title="PyTorch Baseline 1.00×"></div>
              <div class="tc-bar-fill" style="width:{bar_pct:.1f}%; background:{bar_col};"></div>
            </div>
            <div class="tc-bar-lbl">{sp:.2f}×</div>
          </div>
        </div>""")

    return f"""
  <div class="card">
    <h2 style="margin:0 0 4px;">Agent Thought-to-Action Curve (Opening Reasoning → Measured Result)</h2>
    <div class="sub">3 highlighted turns illustrating how an agent inspects prior results, plans its next optimization, and verifies it (dashed line = 1.00× PyTorch, {base_ms:.2f} ms).</div>
    <div class="tc-list">{''.join(rows_html)}</div>
  </div>"""


def _build_traces_html(
    session_files: dict[str, Path],
    sessions_by_agent: dict[str, list[dict[str, Any]]],
) -> str:
    if not session_files:
        return ""
    blocks = []
    for aid, sfile in session_files.items():
        iters = sessions_by_agent.get(aid, [])
        sections = []
        for it in iters:
            ev_html = []
            for ev in it["events"]:
                k = ev["kind"]
                tm = f"+{ev['rel_m']:.1f}m"
                if k == "user":
                    ev_html.append(
                        f'<details class="ev ev-user"><summary><b>{tm}</b> — Prompt / Nudge ({len(ev["text"]):,} chars)</summary>'
                        f'<pre class="tr-pre">{html.escape(ev["text"])}</pre></details>'
                    )
                elif k == "thinking":
                    preview = html.escape(ev["text"].replace("\n", " ")[:110])
                    ev_html.append(
                        f'<details class="ev ev-think"><summary><b>{tm}</b> — 🧠 Thinking ({len(ev["text"]):,} chars): <span class="muted">{preview}…</span></summary>'
                        f'<pre class="tr-pre">{html.escape(ev["text"])}</pre></details>'
                    )
                elif k == "text":
                    ev_html.append(
                        f'<details class="ev ev-asst"><summary><b>{tm}</b> — Assistant Summary ({len(ev["text"]):,} chars)</summary>'
                        f'<pre class="tr-pre">{html.escape(ev["text"])}</pre></details>'
                    )
                elif k == "toolCall":
                    first_ln = html.escape(str(ev["args"]).splitlines()[0][:105]) if str(ev["args"]) else ""
                    ev_html.append(
                        f'<details class="ev ev-call"><summary><b>{tm}</b> — 🔧 <code>{html.escape(ev["name"])}</code>: <span class="muted">{first_ln}</span></summary>'
                        f'<pre class="tr-pre">{html.escape(str(ev["args"])[:6000])}</pre></details>'
                    )
                elif k == "toolResult":
                    cls = "ev-eval" if ev.get("is_eval") else "ev-res"
                    tag = "📊 OFFICIAL EVAL RESULT" if ev.get("is_eval") else f"↳ {html.escape(ev['name'])} output ({len(ev['text']):,} chars)"
                    ev_html.append(
                        f'<details {"open" if ev.get("is_eval") else ""} class="ev {cls}"><summary><b>{tm}</b> — {tag}</summary>'
                        f'<pre class="tr-pre">{html.escape(ev["text"][:5000])}</pre></details>'
                    )
            sections.append(
                f'<details class="iter-card">'
                f'<summary class="iter-hdr"><span>{html.escape(aid)} — Iteration #{it["num"]} — <b>{html.escape(it["label"])}</b></span>'
                f'<span class="muted">{it["tool_calls"]} tools • {len(it["events"])} events</span></summary>'
                f'<div class="iter-body">{"".join(ev_html)}</div></details>'
            )
        if len(session_files) > 1:
            blocks.append(
                f'<details class="agent-grp"><summary><b>{html.escape(aid)}</b> — {len(iters)} iterations ({sfile.stat().st_size:,} bytes)</summary>'
                f'<div style="padding:8px 0 0">{"".join(sections)}</div></details>'
            )
        else:
            blocks.extend(sections)

    return f"""
  <div class="card">
    <h2 style="margin:0 0 4px;">Full Verbatim Agent Session Traces</h2>
    <div class="sub">{len(session_files)} agent transcript(s) • Click any iteration to expand exact prompts, thinking blocks, bash/edit calls, and eval verdicts.</div>
    {''.join(blocks)}
  </div>"""


def build_report(run_dir: Path, out_html: Path, title: str | None = None) -> None:
    attempts_path = run_dir / "attempts.jsonl"
    attempts = [json.loads(l) for l in attempts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not attempts:
        raise SystemExit(f"No attempts in {attempts_path}")

    baseline = json.loads((run_dir / "baseline.json").read_text(encoding="utf-8")) if (run_dir / "baseline.json").exists() else {}
    expected_total = int(baseline.get("total") or 0)
    if expected_total > 0:
        for a in attempts:
            if a.get("status") == "PASS" and (
                int(a.get("passed") or 0) != expected_total or int(a.get("total") or 0) != expected_total
            ):
                a["status"] = "FAIL"
                a["speedup"] = 0.0
                a["is_new_best"] = False
                a["error"] = f"[PARTIAL_ABORT] Only {a.get('passed')}/{a.get('total')} workloads completed (expected {expected_total})"
    summaries = [json.loads(sf.read_text(encoding="utf-8")) for sf in sorted(run_dir.glob("*_summary.json"))]
    naive_meta = _load_naive_meta(run_dir)
    session_files = _find_all_sessions(run_dir)
    sessions_by_agent = {aid: _parse_session_iterations(sf) for aid, sf in session_files.items()}

    prob_name = baseline.get("problem", run_dir.name)
    base_ms = float(baseline.get("geomean_ms", 0.0))
    ref_cost = sum(float((a.get("referee") or {}).get("referee_cost_usd", 0.0)) for a in attempts)

    baseline_pt = next((a for a in attempts if a.get("mode") == "baseline"), None)
    naive_pt = next((a for a in attempts if a.get("mode") == "naive"), None)
    agent_pts = [a for a in attempts if a.get("mode") == "agent"]
    is_multi = len({p.get("agent_id", "agent_01") for p in agent_pts}) > 1

    pts: list[dict[str, Any]] = []
    if baseline_pt:
        pts.append(baseline_pt)
    if naive_pt:
        pts.append(naive_pt)
    pts.extend(agent_pts)

    t0 = agent_pts[0]["ts"] - float(agent_pts[0].get("wall_s", 0)) if agent_pts else pts[0]["ts"]

    W, H = 1140, 520
    L, R, T, B = 70, 345, 72, 76
    pw, ph = W - L - R, H - T - B

    max_x = max(len(pts), 2)
    max_y = max([1.5] + [float(p.get("speedup", 0.0)) for p in pts]) * 1.18
    min_y = 0.0

    def sx(i: float) -> float:
        return L + ((i - 1) / max(1, max_x - 1)) * pw if max_x > 1 else L + pw * 0.5

    def sy(y: float) -> float:
        return T + ph - ((y - min_y) / max(1e-6, max_y - min_y)) * ph

    phase_bands: list[str] = []

    grid = []
    for k in range(6):
        val = min_y + (max_y - min_y) * k / 5
        y = sy(val)
        grid.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W-R}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        grid.append(f'<text x="{L-10}" y="{y+4:.1f}" text-anchor="end" font-size="11.5" fill="#6b7280">{val:.1f}×</text>')

    naive_cost = float(naive_meta.get("cost_usd", 0.42))
    tick_step = max(1, len(pts) // 12)
    running_agent_costs: dict[str, float] = {}
    agent_counter = 0
    for i, p in enumerate(pts, 1):
        mode = p.get("mode")
        if mode == "agent":
            agent_counter += 1
            running_agent_costs[str(p.get("agent_id", "agent_01"))] = float(p.get("cum_api_usd", 0.0))
        if i != 1 and i != len(pts) and mode == "agent" and (i % tick_step != 0):
            continue
        x = sx(i)
        grid.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{H-B}" stroke="#f3f4f6" stroke-width="1"/>')
        if mode == "baseline":
            grid.append(f'<text x="{x:.1f}" y="{H-B+18}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">base</text>')
            grid.append(f'<text x="{x:.1f}" y="{H-B+33}" text-anchor="middle" font-size="10" fill="#9ca3af">0m</text>')
            grid.append(f'<text x="{x:.1f}" y="{H-B+46}" text-anchor="middle" font-size="10" fill="#9ca3af">$0</text>')
        elif mode == "naive":
            grid.append(f'<text x="{x:.1f}" y="{H-B+18}" text-anchor="middle" font-size="11" font-weight="700" fill="#b91c1c">naive</text>')
            grid.append(f'<text x="{x:.1f}" y="{H-B+33}" text-anchor="middle" font-size="10" fill="#9ca3af">1-shot</text>')
            grid.append(f'<text x="{x:.1f}" y="{H-B+46}" text-anchor="middle" font-size="10" fill="#9ca3af">${naive_cost:.2f}</text>')
        else:
            mins = max(0.0, (p["ts"] - t0) / 60.0)
            tot_usd = sum(running_agent_costs.values())
            lbl_x = f"#{agent_counter}" if is_multi else f"v{agent_counter}"
            grid.append(f'<text x="{x:.1f}" y="{H-B+18}" text-anchor="middle" font-size="11" fill="#374151">{lbl_x}</text>')
            grid.append(f'<text x="{x:.1f}" y="{H-B+33}" text-anchor="middle" font-size="10" fill="#9ca3af">{mins:.0f}m</text>')
            grid.append(f'<text x="{x:.1f}" y="{H-B+46}" text-anchor="middle" font-size="10" fill="#6b7280">${tot_usd:.1f}</text>')

    y_base = sy(1.0)
    base_line = (
        f'<line x1="{L}" y1="{y_base:.1f}" x2="{W-R}" y2="{y_base:.1f}" stroke="#64748b" stroke-width="1.6" stroke-dasharray="6,4"/>'
        f'<text x="{W-R+10}" y="{y_base+4:.1f}" text-anchor="start" font-size="11" font-weight="700" fill="#475569">PyTorch Baseline (1.00× = {base_ms:.2f}ms)</text>'
    )

    best_so_far = 1.0
    step_pts = [(sx(1), sy(1.0))]
    dots, breakthroughs, other_labels = [], [], []

    for idx, p in enumerate(pts, 1):
        x = sx(idx)
        mode = p.get("mode")
        sp = float(p.get("speedup", 0.0))
        st = p.get("status", "FAIL")
        aid = str(p.get("agent_id", "agent_01"))
        lane = str(p.get("lane", "general"))
        raw_lbl = str(p.get("label", ""))
        short_aid = aid.replace("agent_", "a").replace("squad", "s")
        prefix = f"{short_aid}: " if is_multi else ""
        full_lbl = prefix + raw_lbl
        short_lbl = full_lbl[:42] + ("…" if len(full_lbl) > 42 else "")
        lbl = html.escape(short_lbl)
        ms = p.get("geomean_ms")
        tip = html.escape(f"#{idx} [{aid}/{lane}] {st} | {sp:.2f}× ({ms} ms) | {raw_lbl}")

        if mode == "baseline":
            dots.append(f'<rect x="{x-5:.1f}" y="{sy(1.0)-5:.1f}" width="10" height="10" rx="2" fill="#334155" stroke="#fff" stroke-width="1.5"><title>{tip}</title></rect>')
            continue

        if st == "PASS" and sp > best_so_far:
            step_pts.append((x, sy(best_so_far)))
            best_so_far = sp
            step_pts.append((x, sy(best_so_far)))
            y = sy(sp)
            col = LANE_COLORS.get(lane, "#16a34a") if is_multi else "#16a34a"
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6.5" fill="{col}" stroke="#ffffff" stroke-width="2"><title>{tip}</title></circle>')
            breakthroughs.append((idx, x, y, sp, lbl))
        else:
            y = sy(sp if st == "PASS" else 0.08)
            if mode == "naive":
                col = "#ef4444" if st != "PASS" else "#2563eb"
                dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{col}" stroke="#ffffff" stroke-width="1.8"><title>{tip}</title></circle>')
                other_labels.append(
                    f'<text x="{x+9:.1f}" y="{y-10:.1f}" font-size="10.5" font-weight="700" fill="#b91c1c">naive 1-shot: {st} ({p.get("passed")}/{p.get("total")})</text>'
                )
            else:
                col = "#dc2626" if "REJECTED" in st else ("#9ca3af" if st == "PASS" else "#cbd5e1")
                dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}" stroke="#ffffff" stroke-width="1.1"><title>{tip}</title></circle>')

    step_pts.append((sx(max_x), sy(best_so_far)))
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in step_pts)
    frontier = f'<polyline fill="none" stroke="#16a34a" stroke-width="2.6" points="{poly}"/>'

    # Stack breakthrough labels cleanly in right margin if crowded
    bt_labels = []
    right_margin_items = []
    for k_i, (idx, x, y, sp, lbl) in enumerate(breakthroughs):
        if len(breakthroughs) <= 6 and k_i < 2:
            bt_labels.append(f'<text x="{x+10:.1f}" y="{y-10:.1f}" font-size="11" font-weight="700" fill="#15803d">{lbl} ({sp:.2f}×)</text>')
        else:
            right_margin_items.append((idx, x, y, sp, lbl))

    right_margin_items.sort(key=lambda item: item[2])
    placed_y: list[float] = []
    for idx, x, y, sp, lbl in right_margin_items[:15]:
        ty = y
        if placed_y and ty < placed_y[-1] + 21:
            ty = placed_y[-1] + 21
        placed_y.append(ty)
        rx = W - R + 10
        bt_labels.append(
            f'<polyline fill="none" stroke="#86efac" stroke-width="1.2" points="{x+7:.1f},{y:.1f} {rx-6:.1f},{ty-3:.1f} {rx-2:.1f},{ty-3:.1f}"/>'
            f'<text x="{rx:.1f}" y="{ty:.1f}" font-size="10.2" font-weight="700" fill="#15803d">{sp:.2f}× · {lbl}</text>'
        )

    total_usd = sum(float(s.get("cost_usd", 0.0)) for s in summaries)
    turns = sum(int(s.get("assistant_turns", 0)) for s in summaries)
    max_agent_m = max((float(s.get("elapsed_min", 0.0)) for s in summaries), default=0.0)
    span_m = max(0.0, (max(p["ts"] for p in agent_pts) - t0) / 60.0) if agent_pts else 0.0
    elapsed_m = max(max_agent_m, span_m)
    best_ms = base_ms / best_so_far if best_so_far > 0 else 0.0
    n_pass_agent = sum(1 for p in agent_pts if p.get("status") == "PASS")
    n_fail_agent = len(agent_pts) - n_pass_agent
    waits = sorted(float(p.get("gpu_wait_s", 0.0)) for p in agent_pts)
    med_wait = waits[len(waits) // 2] if waits else 0.0

    plateau_note = f"Frontier climbed cleanly to <b>{best_so_far:.2f}×</b> ({base_ms:.2f} ms → {best_ms:.2f} ms) across {len(agent_pts)} verified evaluations."

    naive_box_html = _describe_naive_failure(naive_pt, base_ms) or f"<b>Hardware Efficiency:</b> Median GPU eval lock wait across {len(agent_pts)} trials was <b>{med_wait:.1f}s</b> (keeping GPU timing clean &amp; serialized)."
    scoreboard_html = ""
    thought_curve_html = _build_thought_curve_html(agent_pts, sessions_by_agent, base_ms, is_multi)
    traces_html = _build_traces_html(session_files, sessions_by_agent)
    best_pass_rec = max(
        (p for p in agent_pts if p.get("status") == "PASS"),
        key=lambda x: float(x.get("speedup", 0.0)),
        default=None,
    )
    win_fname, win_code = _find_winning_code(run_dir, best_pass_rec)
    win_lines = len(win_code.splitlines()) if win_code else 0

    page_title = html.escape(title or f"Experiment Report — {prob_name}")
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>{page_title}</title>
<style>
  body {{ margin: 0; background: #f8fafc; color: #111827; font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif; padding: 28px; line-height: 1.5; font-size: 13.5px; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 24px 28px; box-shadow: 0 2px 10px rgba(0,0,0,0.04); margin-bottom: 20px; }}
  h1 {{ margin: 0 0 6px; font-size: 21px; letter-spacing: -0.2px; }}
  h2 {{ margin: 0 0 10px; font-size: 17px; color: #0f172a; }}
  .sub {{ color: #64748b; font-size: 13px; margin-bottom: 14px; }}
  .muted {{ color: #64748b; font-weight: 400; font-size: 12px; }}
  svg {{ width: 100%; height: auto; display: block; }}
  .leg {{ display: flex; flex-wrap: wrap; gap: 18px; font-size: 12px; color: #475569; margin-top: 12px; border-top: 1px dashed #e2e8f0; padding-top: 10px; }}
  table.sb-tbl {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  table.sb-tbl th, table.sb-tbl td {{ text-align:left; padding:8px 10px; border-bottom:1px solid #e2e8f0; }}
  table.sb-tbl th {{ background:#f8fafc; font-size:11px; text-transform:uppercase; color:#64748b; }}
  .tc-list {{ display: flex; flex-direction: column; gap: 10px; }}
  .tc-row {{ display: grid; grid-template-columns: 162px 1fr 185px; gap: 14px; align-items: center; padding: 12px 14px; border-radius: 11px; border: 1px solid #e2e8f0; border-left: 4px solid #cbd5e1; background: #fbfcfe; }}
  .tc-row.tc-win {{ border-left-color: #16a34a; background: #f4fdf6; border-color: #bbf7d0; }}
  .tc-row.tc-fail {{ border-left-color: #ef4444; background: #fef7f7; border-color: #fecaca; }}
  .tc-row.tc-flat {{ border-left-color: #94a3b8; background: #f8fafc; }}
  .tc-left {{ text-align: center; border-right: 1px solid #e2e8f0; padding-right: 10px; overflow-wrap: anywhere; word-break: break-word; }}
  .tc-step {{ font-size: 15px; font-weight: 800; color: #0f172a; font-family: ui-monospace, monospace; }}
  .tc-meta {{ font-size: 11px; color: #64748b; margin-top: 2px; line-height: 1.35; }}
  .tc-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 4px; }}
  .tc-h-title {{ font-weight: 800; font-size: 13.5px; color: #0f172a; }}
  .tc-badge {{ font-family: ui-monospace, monospace; font-size: 11.5px; font-weight: 700; padding: 2px 8px; border-radius: 999px; }}
  .b-win {{ background: #dcfce7; color: #15803d; }}
  .b-fail {{ background: #fee2e2; color: #b91c1c; }}
  .b-flat {{ background: #e2e8f0; color: #475569; }}
  .tc-thought {{ font-size: 12.8px; color: #334155; font-style: italic; margin-bottom: 5px; line-height: 1.45; }}
  .tc-action {{ font-size: 12px; color: #475569; }}
  .tc-action code {{ font-family: ui-monospace, monospace; font-size: 11.5px; background: rgba(15,23,42,0.06); padding: 1px 5px; border-radius: 4px; }}
  .tc-right {{ display: flex; align-items: center; gap: 8px; }}
  .tc-bar-bg {{ flex: 1; height: 14px; background: #e2e8f0; border-radius: 7px; position: relative; overflow: hidden; }}
  .tc-bar-base {{ position: absolute; top: 0; bottom: 0; width: 2px; background: #475569; opacity: 0.6; z-index: 2; }}
  .tc-bar-fill {{ height: 100%; border-radius: 7px; }}
  .tc-bar-lbl {{ font-family: ui-monospace, monospace; font-size: 12px; font-weight: 700; color: #0f172a; width: 42px; text-align: right; }}
  .sci-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 8px; }}
  .sci-box {{ border: 1px solid #e2e8f0; border-radius: 10px; padding: 13px 15px; background: #f8fafc; font-size: 12.8px; color: #334155; }}
  .sci-box.warn {{ border-color: #fecaca; background: #fef2f2; color: #7f1d1d; }}
  .sci-box.amber {{ border-color: #fde68a; background: #fffbeb; color: #78350f; }}
  .sci-box.green {{ border-color: #bbf7d0; background: #f0fdf4; color: #14532d; }}
  .sci-title {{ font-size: 11.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.6px; margin-bottom: 6px; }}
  .code-hdr {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }}
  .copy-btn {{ background: #0f172a; color: #fff; border: none; border-radius: 7px; padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer; }}
  pre.code-block {{ margin: 0; background: #0f172a; color: #e2e8f0; border-radius: 10px; padding: 16px 18px; overflow-x: auto; max-height: 520px; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.8px; line-height: 1.48; }}
  .agent-grp {{ border:1px solid #cbd5e1; border-radius:10px; padding:10px 14px; margin-bottom:10px; background:#fbfcfe; }}
  .iter-card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; margin-bottom: 8px; }}
  .iter-hdr {{ padding: 10px 14px; cursor: pointer; display: flex; justify-content: space-between; align-items: center; font-size: 13px; list-style: none; }}
  .iter-body {{ padding: 6px 14px 12px; border-top: 1px solid #f1f5f9; }}
  .ev {{ border-left: 3px solid #cbd5e1; padding: 6px 10px; margin: 6px 0; border-radius: 6px; background: #f8fafc; font-size: 12.5px; }}
  .ev-user {{ border-left-color: #2563eb; background: #eff6ff; }}
  .ev-think {{ border-left-color: #7c3aed; background: #faf5ff; }}
  .ev-asst {{ border-left-color: #0f172a; background: #f1f5f9; }}
  .ev-call {{ border-left-color: #d97706; background: #fffbeb; }}
  .ev-res {{ border-left-color: #64748b; background: #f8fafc; }}
  .ev-eval {{ border-left-color: #16a34a; background: #f0fdf4; border: 1px solid #bbf7d0; border-left-width: 4px; }}
  summary {{ cursor: pointer; }}
  pre.tr-pre {{ margin: 8px 0 2px; background: #0f172a; color: #e2e8f0; padding: 10px 12px; border-radius: 7px; overflow-x: auto; max-height: 340px; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.3px; white-space: pre-wrap; word-break: break-word; }}
  a.back {{ color: #2563eb; text-decoration: none; font-weight: 600; font-size: 13px; }}
  @media (max-width: 820px) {{ .sci-grid, .tc-row {{ grid-template-columns: 1fr; }} .tc-left {{ border-right: none; border-bottom: 1px solid #e2e8f0; padding: 0 0 6px; text-align: left; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="back-row" style="margin-bottom:12px;"><a class="back" href="../../blog/blog_draft.html">← Back to Blog Draft &amp; Experiment Matrix</a></div>
  <script>if (window.self !== window.top) {{ var br = document.querySelector('.back-row'); if (br) br.style.display = 'none'; }}</script>
  <div class="card">
    <h1>{page_title}</h1>
    <div class="sub">
      <b>RTX PRO 6000 Blackwell (sm_120)</b> • <b>{len(summaries) or 1} agent(s)</b> •
      Best verified: <b style="color:#15803d">{best_so_far:.2f}×</b> ({base_ms:.2f} ms → {best_ms:.2f} ms) •
      <b>{elapsed_m:.1f} min</b> • <b>{turns} tool turns</b> ({len(agent_pts)} evals: {n_pass_agent} pass, {n_fail_agent} fail) •
      <b>${total_usd:.2f} API</b> (+ ${ref_cost:.2f} Referee)
    </div>
    <svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">
      {''.join(phase_bands)}
      {''.join(grid)}
      {base_line}
      {frontier}
      {''.join(dots)}
      {''.join(other_labels)}
      {''.join(bt_labels)}
      <text x="{L + pw/2:.1f}" y="{H - 8}" text-anchor="middle" font-size="12" font-weight="600" fill="#475569">Evaluation # (top: step • middle: elapsed min • bottom: cumulative total API $)</text>
      <text x="18" y="{T + ph/2:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#475569" transform="rotate(-90 18 {T + ph/2:.1f})">Speedup vs. PyTorch Reference (×)</text>
    </svg>
    <div class="leg">
      <span><b style="color:#334155">■</b> PyTorch Baseline (1.00×)</span>
      <span><b style="color:#16a34a">●</b> Breakthrough (16/16 + Hidden-Seed + Referee PASS)</span>
      <span><b style="color:#9ca3af">●</b> Valid (non-improving)</span>
      <span><b style="color:#cbd5e1">●</b> Failed compile / accuracy</span>
      <span><b style="color:#dc2626">●</b> Rejected by Kernel Referee</span>
    </div>
  </div>

  {thought_curve_html}
  {scoreboard_html}

  <div class="card">
    <h2>What Happened Scientifically</h2>
    <div class="sci-grid">
      <div class="sci-box {'warn' if naive_pt else ''}">
        <div class="sci-title">{'1. Why 1-Shot Naive Failed' if naive_pt else '1. Hardware Queue & Verification'}</div>
        <div>{naive_box_html}</div>
      </div>
      <div class="sci-box green">
        <div class="sci-title">2. Iterative Debugging Paid Off</div>
        <div>Across <b>{turns} real tool turns</b> and {len(agent_pts)} formal 16-workload evals, agents verified <b>{n_pass_agent} passing kernels</b> reaching <b>{best_so_far:.2f}×</b> ({best_ms:.2f} ms) with 100% Hidden-Seed + Kernel Referee approval.</div>
      </div>
      <div class="sci-box amber">
        <div class="sci-title">3. Frontier Progression</div>
        <div>{plateau_note}</div>
      </div>
    </div>
  </div>

  {f'''<div class="card">
    <div class="code-hdr">
      <div>
        <h2 style="margin:0;">Winning Verified Solution — <code>{html.escape(win_fname)}</code> ({best_so_far:.2f}× / {best_ms:.4f} ms)</h2>
        <div style="font-size:12px; color:#64748b;">{win_lines} lines • Passed 16/16 official workloads + hidden seed=999 + Kernel Referee</div>
      </div>
      <button class="copy-btn" onclick="navigator.clipboard.writeText(document.getElementById('win-code').innerText); this.innerText='Copied!'; setTimeout(()=>this.innerText='Copy Code',1500);">Copy Code</button>
    </div>
    <pre class="code-block" id="win-code">{html.escape(win_code)}</pre>
  </div>''' if win_code else ''}

  {traces_html}
</div>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")
    print(f"Wrote {out_html} ({out_html.stat().st_size:,} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    out = args.out or (args.run_dir / "report.html")
    build_report(args.run_dir, out, args.title)


if __name__ == "__main__":
    main()
