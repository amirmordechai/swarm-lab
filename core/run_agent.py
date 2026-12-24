#!/usr/bin/env python3
"""Outer runner for a single autonomous research agent (`agy` or `pi`) on SOL-ExecBench.

Supports:
  - `--backend agy` (Google Antigravity CLI `agy` with `AGY_ADC_AUTH=true`, isolated per-agent HOME,
    `--no-server`, `--dangerously-skip-permissions`, `--output-format stream-json`, `--resume <conv_id>`)
  - `--backend pi`  (legacy `@mariozechner/pi-coding-agent` backend)

Enforces wall-clock + API USD caps, nudges the agent with resume/continue if it exits early,
and logs full verbatim stream-JSON + transcript traces.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

NEON_MODELS_JSON = {
    "providers": {
        "google-vertex": {
            "baseUrl": "https://{location}-aiplatform.googleapis.com",
            "api": "google-vertex",
            "apiKey": "<authenticated>",
            "models": [
                {
                    "id": "gemini-4-neon",
                    "name": "Gemini 4 Neon (Vertex)",
                    "api": "google-vertex",
                    "reasoning": True,
                    "thinkingLevelMap": {
                        "off": None,
                        "minimal": None,
                        "low": "LOW",
                        "medium": "MEDIUM",
                        "high": "HIGH",
                    },
                    "input": ["text", "image"],
                    "cost": {
                        "input": 3.0,
                        "output": 15.0,
                        "cacheRead": 0.15,
                        "cacheWrite": 0.0,
                    },
                    "contextWindow": 1048576,
                    "maxTokens": 65536,
                }
            ],
        }
    }
}


def _install_models_json() -> None:
    pi_dir = Path.home() / ".pi" / "agent"
    pi_dir.mkdir(parents=True, exist_ok=True)
    (pi_dir / "models.json").write_text(json.dumps(NEON_MODELS_JSON, indent=2), encoding="utf-8")


def _resolve_agy_model(model: str, thinking: str) -> str:
    """Map ('gemini-4-neon', 'medium') -> 'gemini-4-neon-medium' for `agy --model`."""
    if any(model.endswith(suf) for suf in ("-low", "-medium", "-high", "-xhigh", "-max")):
        return model
    tier = thinking if thinking in ("low", "medium", "high", "xhigh") else "medium"
    return f"{model}-{tier}"


def _extract_agy_conversation_id(session_dir: Path) -> str | None:
    for jf in reversed(sorted(session_dir.glob("round_*.jsonl"))):
        for line in jf.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = rec.get("conversation_id")
            if not cid and isinstance(rec.get("result"), dict):
                cid = rec["result"].get("conversation_id")
            if not cid and isinstance(rec.get("step_update"), dict):
                cid = rec["step_update"].get("conversation_id")
            if cid:
                return str(cid)
    return None


def _sync_agy_transcript(agent_home: Path, conv_id: str | None, session_dir: Path) -> None:
    if not conv_id:
        return
    logs_dir = agent_home / ".gemini" / "antigravity-cli" / "brain" / conv_id / ".system_generated" / "logs"
    for fname in ("transcript.jsonl", "transcript_full.jsonl"):
        src = logs_dir / fname
        if src.exists():
            shutil.copy2(src, session_dir / f"agy_{fname}")


def _parse_session_usage(session_dir: Path) -> dict[str, Any]:
    in_tok = out_tok = cache_tok = turns = 0
    cost_usd = 0.0
    for jf in sorted(session_dir.glob("*.jsonl")):
        # Avoid double-counting agy_transcript*.jsonl alongside round_*.jsonl
        if jf.name.startswith("agy_transcript"):
            continue
        for line in jf.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Format 1: `agy --output-format stream-json`
            if rec.get("event") == "step_update":
                su = rec.get("step_update") or {}
                usage = su.get("usage")
                if isinstance(usage, dict) and su.get("state") == "DONE":
                    turns += 1
                    it = int(usage.get("input_tokens", 0) or 0)
                    ct = int(usage.get("cache_read_tokens", 0) or 0)
                    ot = int(usage.get("output_tokens", 0) or 0)
                    in_tok += it
                    cache_tok += ct
                    out_tok += ot
                    cost_usd += (it * 3.0 + ct * 0.15 + ot * 15.0) / 1_000_000.0
                continue

            # Format 2: legacy `pi` session JSONL
            msg = rec.get("message") if isinstance(rec, dict) else None
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            usage = msg.get("usage") or {}
            turns += 1
            in_tok += int(usage.get("input", 0) or 0)
            out_tok += int(usage.get("output", 0) or 0)
            cache_tok += int(usage.get("cacheRead", 0) or 0)
            c = usage.get("cost")
            if isinstance(c, dict) and c.get("total") is not None:
                cost_usd += float(c["total"])
            else:
                cost_usd += (
                    (int(usage.get("input", 0) or 0) * 3.0)
                    + (int(usage.get("cacheRead", 0) or 0) * 0.15)
                    + (int(usage.get("output", 0) or 0) * 15.0)
                ) / 1_000_000.0
    return {
        "assistant_turns": turns,
        "in_tok": in_tok,
        "cache_tok": cache_tok,
        "out_tok": out_tok,
        "cost_usd": round(cost_usd, 4),
    }


def _best_attempt(run_dir: Path, agent_id: str) -> tuple[int, float, float | None]:
    p = run_dir / "attempts.jsonl"
    if not p.exists():
        return 0, 1.0, None
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    mine = [r for r in rows if r.get("mode") == "agent" and r.get("agent_id", "agent_01") == agent_id]
    valid = [r for r in mine if r.get("status") == "PASS"]
    if not valid:
        return len(mine), 0.0, None
    best = max(valid, key=lambda r: float(r.get("speedup", 0.0)))
    return len(mine), float(best.get("speedup", 0.0)), best.get("geomean_ms")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem-dir", required=True, type=Path)
    ap.add_argument("--problem-name", default=None, help="Override problem name (e.g. HF model ID with '/')")
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--agent-name", default="agent_01")
    ap.add_argument("--lane", default="general")
    ap.add_argument("--prompt-file", required=True, type=Path)
    ap.add_argument("--gpu-lock", type=Path, default=None)
    ap.add_argument("--shared-dir", type=Path, default=None)
    ap.add_argument("--backend", default=os.environ.get("SWARM_AGENT_BACKEND", "agy"), choices=["agy", "pi"])
    ap.add_argument("--model", default="gemini-4-neon")
    ap.add_argument("--thinking", default="medium")
    ap.add_argument("--max-minutes", type=float, default=30.0)
    ap.add_argument("--max-usd", type=float, default=20.0)
    ap.add_argument("--skip-plot", action="store_true")
    args = ap.parse_args()

    if args.backend == "pi":
        _install_models_json()

    workspace = args.run_dir / f"{args.agent_name}_workspace"
    session_dir = args.run_dir / f"{args.agent_name}_sessions"
    agent_home = args.run_dir / f"{args.agent_name}_home"
    workspace.mkdir(parents=True, exist_ok=True)
    session_dir.mkdir(parents=True, exist_ok=True)
    if args.backend == "agy":
        agent_home.mkdir(parents=True, exist_ok=True)

    prob_name = args.problem_name or args.problem_dir.name
    shared_arg = f"--shared-dir {args.shared_dir}" if args.shared_dir else ""
    gpu_lock_str = str(args.gpu_lock) if args.gpu_lock else "/tmp/swarm_gpu_locks/gpu_0.lock"
    prompt_text = (
        args.prompt_file.read_text(encoding="utf-8")
        .replace("{PROBLEM_NAME}", prob_name)
        .replace("{PROBLEM_DIR}", str(args.problem_dir))
        .replace("{WORKSPACE_DIR}", str(workspace))
        .replace("{WORKSPACE}", str(workspace))
        .replace("{RUN_DIR}", str(args.run_dir))
        .replace("{AGENT_ID}", args.agent_name)
        .replace("{LANE}", args.lane)
        .replace("{GPU_LOCK}", gpu_lock_str)
        .replace("{SHARED_DIR}", str(args.shared_dir) if args.shared_dir else "")
        .replace("{SHARED_ARG}", shared_arg)
        .replace("{MAX_MINUTES}", str(int(args.max_minutes)))
        .replace("{MAX_USD}", f"{args.max_usd:g}")
    )
    (args.run_dir / f"{args.agent_name}_rendered_prompt.md").write_text(prompt_text, encoding="utf-8")

    t0 = time.time()
    deadline = t0 + args.max_minutes * 60.0

    env = os.environ.copy()
    env["RUN_START_TS"] = str(t0)
    env["RUN_MAX_MINUTES"] = str(args.max_minutes)
    env["RUN_MAX_USD"] = str(args.max_usd)
    env["PI_SESSION_DIR"] = str(session_dir)
    env["AGENT_ID"] = args.agent_name
    env["AGENT_LANE"] = args.lane
    if args.gpu_lock:
        env["GPU_LOCK_FILE"] = str(args.gpu_lock)
    if args.shared_dir:
        env["SHARED_BOARD_DIR"] = str(args.shared_dir)
    env["GOOGLE_API_USE_CLIENT_CERTIFICATE"] = "false"

    if args.backend == "agy":
        env["HOME"] = str(agent_home)
        env["AGY_ADC_AUTH"] = "true"

    agy_model = _resolve_agy_model(args.model, args.thinking)
    agy_bin = os.environ.get("AGY_BIN", "agy")
    conv_id: str | None = None

    round_idx = 0
    while True:
        remaining_s = deadline - time.time()
        usage = _parse_session_usage(session_dir)
        if remaining_s < 45.0:
            print(f"[{args.agent_name}] Reached wall-clock cap ({args.max_minutes}m). Stopping.", flush=True)
            break
        if usage["cost_usd"] >= args.max_usd:
            print(f"[{args.agent_name}] Reached API cap (${usage['cost_usd']:.2f} >= ${args.max_usd:.2f}). Stopping.", flush=True)
            break

        round_idx += 1
        if round_idx == 1:
            msg = prompt_text
        else:
            n_att, best_sp, best_ms = _best_attempt(args.run_dir, args.agent_name)
            left_m = remaining_s / 60.0
            left_usd = max(0.0, args.max_usd - usage["cost_usd"])
            shared_hint = (
                f" Check {args.shared_dir}/leaderboard.md for verified teammate kernels you can graft from."
                if args.shared_dir
                else ""
            )
            msg = (
                f"Do not stop yet — you still have {left_m:.1f} minutes and ${left_usd:.2f} API budget remaining "
                f"(completed {n_att} evals; your best verified speedup: {best_sp:.2f}x"
                + (f" / {best_ms:.4f} ms" if best_ms else "")
                + f").{shared_hint} Diagnose the remaining GPU bottleneck and push for a faster verified kernel."
            )

        print(
            f"[{args.agent_name}] === Round {round_idx} ({args.backend}) | lane={args.lane} | "
            f"elapsed={(time.time()-t0)/60:.1f}m/{args.max_minutes:.0f}m | spent=${usage['cost_usd']:.2f}/${args.max_usd:.0f} ===",
            flush=True,
        )

        if args.backend == "agy":
            cmd = [
                agy_bin,
                "--no-server",
                "--dangerously-skip-permissions",
                "--disable-slash-commands",
                "--model",
                agy_model,
                "--add-dir",
                str(args.problem_dir),
                "--add-dir",
                str(args.run_dir),
                "--output-format",
                "stream-json",
            ]
            if args.shared_dir:
                cmd.extend(["--add-dir", str(args.shared_dir)])
            if round_idx > 1 and conv_id:
                cmd.extend(["--resume", conv_id])
            cmd.extend(["-p", msg])

            round_jsonl = session_dir / f"round_{round_idx:02d}.jsonl"
            round_err = session_dir / f"round_{round_idx:02d}.stderr"
            try:
                with round_jsonl.open("w", encoding="utf-8") as fout, round_err.open("w", encoding="utf-8") as ferr:
                    proc = subprocess.Popen(cmd, cwd=str(workspace), env=env, stdout=fout, stderr=ferr)
                    while proc.poll() is None:
                        if time.time() >= deadline:
                            print(f"[{args.agent_name}] Hard deadline reached; terminating agy.", flush=True)
                            proc.terminate()
                            try:
                                proc.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                            break
                        cur_u = _parse_session_usage(session_dir)
                        if cur_u["cost_usd"] >= args.max_usd:
                            print(f"[{args.agent_name}] Hard API cap (${cur_u['cost_usd']:.2f}) reached; terminating agy.", flush=True)
                            proc.terminate()
                            try:
                                proc.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                            break
                        time.sleep(5)
                new_cid = _extract_agy_conversation_id(session_dir)
                if new_cid:
                    conv_id = new_cid
                _sync_agy_transcript(agent_home, conv_id, session_dir)
            except Exception as e:
                print(f"[{args.agent_name}] Exception launching agy: {e}", flush=True)
                break
        else:
            cmd = [
                "pi",
                "--provider",
                "google-vertex",
                "--model",
                args.model,
                "--thinking",
                args.thinking,
                "--tools",
                "read,write,edit,bash",
                "--no-extensions",
                "--no-skills",
                "--no-prompt-templates",
                "--no-context-files",
                "--session-dir",
                str(session_dir),
            ]
            if round_idx > 1:
                cmd.append("--continue")
            cmd.extend(["-p", msg])

            try:
                proc = subprocess.Popen(cmd, cwd=str(workspace), env=env)
                while proc.poll() is None:
                    if time.time() >= deadline:
                        print(f"[{args.agent_name}] Hard deadline reached; terminating pi.", flush=True)
                        proc.terminate()
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        break
                    cur_u = _parse_session_usage(session_dir)
                    if cur_u["cost_usd"] >= args.max_usd:
                        print(f"[{args.agent_name}] Hard API cap (${cur_u['cost_usd']:.2f}) reached; terminating pi.", flush=True)
                        proc.terminate()
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        break
                    time.sleep(5)
            except Exception as e:
                print(f"[{args.agent_name}] Exception launching pi: {e}", flush=True)
                break

        if round_idx >= 16:
            break

    if args.backend == "agy":
        _sync_agy_transcript(agent_home, conv_id, session_dir)
        # Clean up per-agent HOME cache after preserving full verbatim transcripts in session_dir
        shutil.rmtree(agent_home, ignore_errors=True)

    final_usage = _parse_session_usage(session_dir)
    n_att, best_sp, best_ms = _best_attempt(args.run_dir, args.agent_name)
    elapsed_m = round((time.time() - t0) / 60.0, 2)
    summary = {
        "agent": args.agent_name,
        "backend": args.backend,
        "lane": args.lane,
        "gpu_id": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "problem": prob_name,
        "model": agy_model if args.backend == "agy" else args.model,
        "thinking": args.thinking,
        "conversation_id": conv_id,
        "elapsed_min": elapsed_m,
        "agent_attempts": n_att,
        "best_speedup": best_sp,
        "best_geomean_ms": best_ms,
        **final_usage,
    }
    (args.run_dir / f"{args.agent_name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{args.agent_name}] DONE ({args.backend}): best={best_sp:.2f}x ({best_ms} ms) | cost=${final_usage['cost_usd']:.2f} | {elapsed_m}m", flush=True)

    if not args.skip_plot:
        subprocess.run(
            [
                sys.executable,
                "/opt/swarm_lab/code/plot_curve.py",
                "--run-dir",
                str(args.run_dir),
            ],
            check=False,
        )


if __name__ == "__main__":
    main()
