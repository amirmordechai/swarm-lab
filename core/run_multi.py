#!/usr/bin/env python3
"""Minimal multi-agent orchestrator for Runs A, B, C, D, E on SOL-ExecBench.

Runs:
  A : 1 Agent x 90m (Anti-Plateau prompt)
  B : 3 Independent Agents x 30m (3 lanes, zero sharing)
  C : 3 Connected Agents x 30m (3 lanes + /shared/best_kernels/)
  D : 10 Agents Flat (1x10) x 30m (all 10 share 1 /shared/best_kernels/)
  E : 10 Agents Squads (3x3 isolated 25m + 1 Synthesizer 15m)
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

from benchmarks import get_benchmark
from wave_director import generate_wave_plan


def _compose_prompt_paths(paths: list[Path], out_path: Path) -> Path:
    texts = [p.read_text(encoding="utf-8").strip() for p in paths]
    out_path.write_text("\n\n".join(texts) + "\n", encoding="utf-8")
    return out_path


def _compose_prompt(prompts_dir: Path, parts: list[str], out_path: Path) -> Path:
    return _compose_prompt_paths([prompts_dir / name for name in parts], out_path)


def _seed_baseline(run_dir: Path, baseline_src: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    dst = run_dir / "baseline.json"
    if not dst.exists():
        shutil.copy2(baseline_src, dst)
    att = run_dir / "attempts.jsonl"
    if not att.exists():
        b = json.loads(baseline_src.read_text(encoding="utf-8"))
        rec = {
            "step": 1,
            "ts": round(time.time(), 2),
            "mode": "baseline",
            "agent_id": "baseline",
            "lane": "reference",
            "gpu_id": "0",
            "gpu_wait_s": 0.0,
            "label": "PyTorch Reference Baseline",
            "status": "PASS",
            "passed": b.get("passed", 16),
            "total": b.get("total", 16),
            "geomean_ms": b.get("geomean_ms"),
            "mean_ms": b.get("mean_ms"),
            "baseline_ms": b.get("geomean_ms"),
            "speedup": 1.0,
            "is_new_best": True,
            "is_agent_best": True,
            "shared_file": None,
            "hidden_seed_ok": None,
            "referee": None,
            "wall_s": b.get("wall_s", 0.0),
            "cum_api_usd": 0.0,
            "error": "",
        }
        att.write_text(json.dumps(rec) + "\n", encoding="utf-8")


def _spawn_agent(
    *,
    problem_dir: Path,
    problem_name: str | None = None,
    run_dir: Path,
    agent_name: str,
    lane: str,
    prompt_file: Path,
    gpu_id: str,
    gpu_lock: Path,
    shared_dir: Path | None,
    max_minutes: float,
    max_usd: float,
    log_path: Path,
) -> subprocess.Popen[Any]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_agent.py"),
        "--problem-dir",
        str(problem_dir),
        "--run-dir",
        str(run_dir),
        "--agent-name",
        agent_name,
        "--lane",
        lane,
        "--prompt-file",
        str(prompt_file),
        "--gpu-lock",
        str(gpu_lock),
        "--max-minutes",
        str(max_minutes),
        "--max-usd",
        str(max_usd),
        "--skip-plot",
    ]
    if problem_name:
        cmd.extend(["--problem-name", problem_name])
    if shared_dir is not None:
        shared_dir.mkdir(parents=True, exist_ok=True)
        (shared_dir / "kernels").mkdir(parents=True, exist_ok=True)
        cmd.extend(["--shared-dir", str(shared_dir)])

    lf = log_path.open("w", encoding="utf-8")
    return subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)


def _wait_all(procs: list[tuple[str, subprocess.Popen[Any]]]) -> None:
    for name, p in procs:
        rc = p.wait()
        print(f"[run_multi] {name} exited rc={rc}", flush=True)


def _collect_squad_winners(run_dir: Path, squad_dirs: list[Path], synth_shared: Path) -> None:
    """Gather the top verified kernel from each isolated squad into the Synthesizer's shared board."""
    kdir = synth_shared / "kernels"
    kdir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Squad Winners for Final Cross-Squad Synthesis\n",
        "| Squad | Speedup | Geomean (ms) | Agent | Lane | File | Description |",
        "| --- | ---: | ---: | --- | --- | --- | --- |",
    ]
    att_path = run_dir / "attempts.jsonl"
    rows = [json.loads(l) for l in att_path.read_text().splitlines() if l.strip()] if att_path.exists() else []

    for s_idx, sdir in enumerate(squad_dirs, 1):
        prefix = f"squad{s_idx}_"
        squad_pass = [r for r in rows if r.get("status") == "PASS" and str(r.get("agent_id", "")).startswith(prefix)]
        if not squad_pass:
            continue
        best = max(squad_pass, key=lambda r: float(r.get("speedup", 0.0)))
        aid = best["agent_id"]
        # Find copied file in squad's shared kernels or agent_best
        src_files = sorted((run_dir / f"{aid}_best").glob("step_*"))
        if src_files:
            src = src_files[-1]
            dst_name = f"squad{s_idx}_winner_{aid}_{best['speedup']:.2f}x{src.suffix}"
            shutil.copy2(src, kdir / dst_name)
            lines.append(
                f"| Squad {s_idx} | **{best['speedup']:.2f}×** | {best['geomean_ms']:.4f} | `{aid}` | `{best['lane']}` | `kernels/{dst_name}` | {best['label']} |"
            )

    (synth_shared / "leaderboard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="sol_execbench", choices=["sol_execbench", "sol_nvfp4", "agentx"])
    ap.add_argument("--run", default=None, choices=["A", "B", "C", "D", "E"], help="Preset suite run (A..E)")
    ap.add_argument("--mode", default=None, choices=["serial", "indep", "shared", "waves", "adaptive_waves"], help="Flexible scaling mode")
    ap.add_argument("--waves", default="3,3,4", help="Comma-separated wave sizes (e.g. '10,10,10,10,10,10,10,10,10,10')")
    ap.add_argument("--n-agents", type=int, default=10, help="Agent count when using --mode indep|shared")
    ap.add_argument("--minutes", type=float, default=60.0, help="Per-agent wall-clock cap when using --mode (per wave in waves mode)")
    ap.add_argument("--max-usd", type=float, default=20.0, help="Per-agent API USD cap when using --mode")
    ap.add_argument("--problem-dir", required=True, type=Path)
    ap.add_argument("--problem-name", default=None, help="Optional problem display/model name")
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--baseline-json", required=True, type=Path)
    ap.add_argument("--gpus", default="0", help="Comma-separated GPU indices, e.g. '0' or '0,1'")
    ap.add_argument("--lock-dir", type=Path, default=Path("/tmp/swarm_gpu_locks"))
    ap.add_argument("--gcs-sync-dst", default=None, help="Optional gs://... destination synced after each wave")
    args = ap.parse_args()

    if not args.run and not args.mode:
        ap.error("Provide either --run A..E or --mode serial|indep|shared")

    bench = get_benchmark(args.benchmark)
    prompts_dir = bench.prompts_dir
    lane_cycle = list(bench.lanes)

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    args.lock_dir.mkdir(parents=True, exist_ok=True)
    _seed_baseline(args.run_dir, args.baseline_json)

    pdir = args.run_dir / "_prompts"
    pdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    run_tag = args.run or (
        f"{args.mode}_{len(args.waves.split(','))}waves_x{int(args.minutes)}m"
        if args.mode in ("waves", "adaptive_waves")
        else f"{args.mode}_{args.n_agents}x{int(args.minutes)}m"
    )

    if args.mode == "serial":
        pf = _compose_prompt(prompts_dir, ["base.md", "anti_plateau.md"], pdir / "agent_01.md")
        procs = [
            (
                "agent_01",
                _spawn_agent(
                    problem_dir=args.problem_dir,
                    problem_name=args.problem_name,
                    run_dir=args.run_dir,
                    agent_name="agent_01",
                    lane="anti_plateau",
                    prompt_file=pf,
                    gpu_id=gpus[0],
                    gpu_lock=args.lock_dir / f"gpu_{gpus[0]}.lock",
                    shared_dir=None,
                    max_minutes=args.minutes,
                    max_usd=args.max_usd,
                    log_path=args.run_dir / "agent_01.log",
                ),
            )
        ]
        _wait_all(procs)

    elif args.mode in ("indep", "shared"):
        shared = (args.run_dir / "shared_best_kernels") if args.mode == "shared" else None
        procs = []
        for i in range(args.n_agents):
            aid = f"agent_{i+1:02d}"
            lane, lfile = lane_cycle[i % len(lane_cycle)]
            parts = ["base.md", lfile] + (["shared_board.md"] if shared else [])
            pf = _compose_prompt(prompts_dir, parts, pdir / f"{aid}.md")
            gid = gpus[i % len(gpus)]
            procs.append(
                (
                    aid,
                    _spawn_agent(
                        problem_dir=args.problem_dir,
                        problem_name=args.problem_name,
                        run_dir=args.run_dir,
                        agent_name=aid,
                        lane=lane,
                        prompt_file=pf,
                        gpu_id=gid,
                        gpu_lock=args.lock_dir / f"gpu_{gid}.lock",
                        shared_dir=shared,
                        max_minutes=args.minutes,
                        max_usd=args.max_usd,
                        log_path=args.run_dir / f"{aid}.log",
                    ),
                )
            )
        _wait_all(procs)

    elif args.mode in ("waves", "adaptive_waves"):
        wave_sizes = [int(x.strip()) for x in args.waves.split(",") if x.strip()]
        total_waves = len(wave_sizes)
        shared = args.run_dir / "shared_best_kernels"
        global_idx = 0
        for w_idx, w_size in enumerate(wave_sizes, 1):
            if (args.run_dir / f"_wave_{w_idx:02d}_done").exists():
                print(f"[run_multi] Wave {w_idx}/{total_waves} already completed (_wave_{w_idx:02d}_done), skipping {w_size} agents...", flush=True)
                global_idx += w_size
                continue
            if args.mode == "adaptive_waves" and w_idx >= 2:
                print(f"[run_multi] Calling Wave Director for Wave {w_idx}/{total_waves}...", flush=True)
                dynamic_lanes = generate_wave_plan(args.run_dir, shared, w_idx, total_waves, w_size)
            else:
                dynamic_lanes = None

            print(f"[run_multi] Wave {w_idx}/{total_waves}: launching {w_size} fresh agents ({args.minutes}m each) on shared board...", flush=True)
            procs = []
            for j in range(w_size):
                global_idx += 1
                aid = f"w{w_idx:02d}_a{global_idx:03d}"
                if dynamic_lanes is not None:
                    lane, dyn_md = dynamic_lanes[j]
                    pf = _compose_prompt_paths(
                        [prompts_dir / "base.md", dyn_md, prompts_dir / "shared_board.md"],
                        pdir / f"{aid}.md",
                    )
                else:
                    lane, lfile = lane_cycle[(global_idx - 1) % len(lane_cycle)]
                    pf = _compose_prompt(prompts_dir, ["base.md", lfile, "shared_board.md"], pdir / f"{aid}.md")
                gid = gpus[j % len(gpus)]
                procs.append(
                    (
                        aid,
                        _spawn_agent(
                            problem_dir=args.problem_dir,
                            problem_name=args.problem_name,
                            run_dir=args.run_dir,
                            agent_name=aid,
                            lane=lane,
                            prompt_file=pf,
                            gpu_id=gid,
                            gpu_lock=args.lock_dir / f"gpu_{gid}.lock",
                            shared_dir=shared,
                            max_minutes=args.minutes,
                            max_usd=args.max_usd,
                            log_path=args.run_dir / f"{aid}.log",
                        ),
                    )
                )
            _wait_all(procs)

            # Write wave checkpoint marker & live report after every wave!
            (args.run_dir / f"_wave_{w_idx:02d}_done").write_text(f"wave {w_idx} done at {time.time():.0f}\n", encoding="utf-8")
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parent / "plot_curve.py"),
                    "--run-dir",
                    str(args.run_dir),
                    "--title",
                    f"{bench.title} — Wave {w_idx}/{total_waves} ({args.problem_dir.name})",
                ],
                check=False,
            )

    elif args.run == "A":
        pf = _compose_prompt(prompts_dir, ["base.md", "anti_plateau.md"], pdir / "agent_01.md")
        procs = [
            (
                "agent_01",
                _spawn_agent(
                    problem_dir=args.problem_dir,
                    run_dir=args.run_dir,
                    agent_name="agent_01",
                    lane="anti_plateau",
                    prompt_file=pf,
                    gpu_id=gpus[0],
                    gpu_lock=args.lock_dir / f"gpu_{gpus[0]}.lock",
                    shared_dir=None,
                    max_minutes=90.0,
                    max_usd=30.0,
                    log_path=args.run_dir / "agent_01.log",
                ),
            )
        ]
        _wait_all(procs)

    elif args.run in ("B", "C"):
        lanes = [(f"agent_{i+1:02d}", ln, lf) for i, (ln, lf) in enumerate(lane_cycle[:3])]
        shared = (args.run_dir / "shared_best_kernels") if args.run == "C" else None
        procs = []
        for idx, (aid, lane, lfile) in enumerate(lanes):
            parts = ["base.md", lfile] + (["shared_board.md"] if shared else [])
            pf = _compose_prompt(prompts_dir, parts, pdir / f"{aid}.md")
            gid = gpus[idx % len(gpus)]
            procs.append(
                (
                    aid,
                    _spawn_agent(
                        problem_dir=args.problem_dir,
                        run_dir=args.run_dir,
                        agent_name=aid,
                        lane=lane,
                        prompt_file=pf,
                        gpu_id=gid,
                        gpu_lock=args.lock_dir / f"gpu_{gid}.lock",
                        shared_dir=shared,
                        max_minutes=30.0,
                        max_usd=15.0,
                        log_path=args.run_dir / f"{aid}.log",
                    ),
                )
            )
        _wait_all(procs)

    elif args.run == "D":
        shared = args.run_dir / "shared_best_kernels"
        procs = []
        for i in range(10):
            aid = f"agent_{i+1:02d}"
            lane, lfile = lane_cycle[i % len(lane_cycle)]
            pf = _compose_prompt(prompts_dir, ["base.md", lfile, "shared_board.md"], pdir / f"{aid}.md")
            gid = gpus[i % len(gpus)]
            procs.append(
                (
                    aid,
                    _spawn_agent(
                        problem_dir=args.problem_dir,
                        run_dir=args.run_dir,
                        agent_name=aid,
                        lane=lane,
                        prompt_file=pf,
                        gpu_id=gid,
                        gpu_lock=args.lock_dir / f"gpu_{gid}.lock",
                        shared_dir=shared,
                        max_minutes=30.0,
                        max_usd=7.5,
                        log_path=args.run_dir / f"{aid}.log",
                    ),
                )
            )
        _wait_all(procs)

    elif args.run == "E":
        # 3 Isolated 3-agent Squads (25m each) -> 1 Final Synthesizer (15m)
        lane_defs = lane_cycle[:3]
        squad_dirs: list[Path] = []
        procs = []
        idx = 0
        for sq in range(1, 4):
            sdir = args.run_dir / f"squad{sq}_shared"
            squad_dirs.append(sdir)
            for m_i, (lane, lfile) in enumerate(lane_defs, 1):
                aid = f"squad{sq}_a{m_i}"
                pf = _compose_prompt(prompts_dir, ["base.md", lfile, "shared_board.md"], pdir / f"{aid}.md")
                gid = gpus[idx % len(gpus)]
                idx += 1
                procs.append(
                    (
                        aid,
                        _spawn_agent(
                            problem_dir=args.problem_dir,
                            run_dir=args.run_dir,
                            agent_name=aid,
                            lane=lane,
                            prompt_file=pf,
                            gpu_id=gid,
                            gpu_lock=args.lock_dir / f"gpu_{gid}.lock",
                            shared_dir=sdir,
                            max_minutes=25.0,
                            max_usd=7.0,
                            log_path=args.run_dir / f"{aid}.log",
                        ),
                    )
                )
        print("[run_multi] Wave E-1: 3 isolated squads (9 agents) running for 25m...", flush=True)
        _wait_all(procs)

        synth_shared = args.run_dir / "synthesizer_shared"
        _collect_squad_winners(args.run_dir, squad_dirs, synth_shared)
        pf_synth = _compose_prompt(prompts_dir, ["base.md", "synthesizer.md"], pdir / "synthesizer.md")
        print("[run_multi] Wave E-2: Launching Final Cross-Squad Synthesizer (15m)...", flush=True)
        synth_proc = _spawn_agent(
            problem_dir=args.problem_dir,
            run_dir=args.run_dir,
            agent_name="synthesizer",
            lane="synthesizer",
            prompt_file=pf_synth,
            gpu_id=gpus[0],
            gpu_lock=args.lock_dir / f"gpu_{gpus[0]}.lock",
            shared_dir=synth_shared,
            max_minutes=15.0,
            max_usd=10.0,
            log_path=args.run_dir / "synthesizer.log",
        )
        _wait_all([("synthesizer", synth_proc)])

    elapsed_m = round((time.time() - t0) / 60.0, 2)
    print(f"[run_multi] Run {run_tag} ({bench.name}) finished in {elapsed_m}m! Generating report.html...", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parent / "plot_curve.py"),
            "--run-dir",
            str(args.run_dir),
            "--title",
            f"{bench.title} — {run_tag} ({args.problem_dir.name})",
        ],
        check=False,
    )


if __name__ == "__main__":
    main()
