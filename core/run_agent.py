#!/usr/bin/env python3
"""Outer runner for a single real `pi` coding agent on SOL-ExecBench.

Used directly for Run A (1x90m) and invoked concurrently by `run_multi.py` for Runs B, C, D, E.
Enforces wall-clock + API caps, nudges `pi` with --continue if it exits early, and logs full verbatim traces.
"""

from __future__ import annotations

import argparse
import json
import os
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


def _parse_session_usage(session_dir: Path) -> dict[str, Any]:
    in_tok = out_tok = cache_tok = turns = 0
    cost_usd = 0.0
    for jf in sorted(session_dir.glob("*.jsonl")):
        for line in jf.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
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
    ap.add_argument("--model", default="gemini-4-neon")
    ap.add_argument("--thinking", default="medium")
    ap.add_argument("--max-minutes", type=float, default=30.0)
    ap.add_argument("--max-usd", type=float, default=20.0)
    ap.add_argument("--skip-plot", action="store_true")
    args = ap.parse_args()

    _install_models_json()

    workspace = args.run_dir / f"{args.agent_name}_workspace"
    session_dir = args.run_dir / f"{args.agent_name}_sessions"
    workspace.mkdir(parents=True, exist_ok=True)
    session_dir.mkdir(parents=True, exist_ok=True)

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
        if round_idx == 1:
            msg = prompt_text
        else:
            n_att, best_sp, best_ms = _best_attempt(args.run_dir, args.agent_name)
            left_m = remaining_s / 60.0
            left_usd = max(0.0, args.max_usd - usage["cost_usd"])
            cmd.append("--continue")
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
        cmd.extend(["-p", msg])

        print(
            f"[{args.agent_name}] === Round {round_idx} | lane={args.lane} | elapsed={(time.time()-t0)/60:.1f}m/{args.max_minutes:.0f}m "
            f"| spent=${usage['cost_usd']:.2f}/${args.max_usd:.0f} ===",
            flush=True,
        )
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

    final_usage = _parse_session_usage(session_dir)
    n_att, best_sp, best_ms = _best_attempt(args.run_dir, args.agent_name)
    elapsed_m = round((time.time() - t0) / 60.0, 2)
    summary = {
        "agent": args.agent_name,
        "lane": args.lane,
        "gpu_id": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "problem": prob_name,
        "model": args.model,
        "thinking": args.thinking,
        "elapsed_min": elapsed_m,
        "agent_attempts": n_att,
        "best_speedup": best_sp,
        "best_geomean_ms": best_ms,
        **final_usage,
    }
    (args.run_dir / f"{args.agent_name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{args.agent_name}] DONE: best={best_sp:.2f}x ({best_ms} ms) | cost=${final_usage['cost_usd']:.2f} | {elapsed_m}m", flush=True)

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
