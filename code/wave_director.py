#!/usr/bin/env python3
"""Adaptive Wave Director for 100-Agent (10 Waves × 10 Agents) Swarm Lab runs.

Between Wave k and Wave k+1, inspects:
  - baseline.json & attempts.jsonl (all passes, breakthroughs, and high-speed near-miss failures)
  - shared_best_kernels/leaderboard.md & top winning source files
  - previous wave plans
Calls `gemini-4-neon` (HIGH thinking, native JSON schema) to synthesize a bespoke 10-agent
lane plan enforcing the 4-3-2-1 Portfolio Split:
  4x exploit_graft   : graft & optimize top verified winners on the #1 bottleneck
  3x stage_specialist: deep-dive specific sub-stages (CUTLASS NVFP4 MMA, QK-Norm+RoPE+GQA, etc.)
  2x unblocker       : rescue the fastest near-miss failed kernels (e.g. 15/16 rounding bug)
  1x contrarian      : forbidden from copying the leader; attempt a radical alternative paradigm
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


FALLBACK_PORTFOLIO: list[dict[str, str]] = [
    {"role": "exploit_graft", "lane_id": "graft_top_gemm_attn", "title": "Graft Fastest NVFP4 GEMM + Fastest GQA Attention", "focus": "Read the top 2 verified kernels in /shared/best_kernels/, profile per-stage latency, and combine the fastest QKV/O-proj implementation with the fastest QK-Norm+RoPE+GQA implementation."},
    {"role": "exploit_graft", "lane_id": "exploit_rmsnorm_quant", "title": "Fuse Input RMSNorm + Dynamic NVFP4 Quantization", "focus": "Start from the global leader in /shared/best_kernels/ and fuse input RMSNorm directly with E2M1/E4M3 16-element block-scale NVFP4 quantization to eliminate HBM round-trips."},
    {"role": "exploit_graft", "lane_id": "exploit_o_proj_epilogue", "title": "Fuse GQA Epilogue + O-Proj NVFP4 Quant + Residual", "focus": "Start from the global leader and fuse FlashGQA output write directly into NVFP4 requantization (or fused O-projection) with zero intermediate BF16 tensor allocation."},
    {"role": "exploit_graft", "lane_id": "exploit_autotune_sched", "title": "Blackwell sm_120 Tile/Stage/Occupancy Micro-Tuning", "focus": "Profile the global leader across all 16 workloads (small vs large batch/seq_len) and add shape-adaptive tiling, TMA prefetch stages, L2 swizzling, and zero-overhead workspace reuse."},
    {"role": "stage_specialist", "lane_id": "spec_cutlass_mxf4", "title": "Pure CUTLASS 4.4 / PTX sm_120 NVFP4 Block-Scaled MMA", "focus": "Implement QKV and O-proj using native Blackwell sm_120 4-bit block-scaled Tensor Core instructions (CUTLASS 4.4.1 / mma.sync.aligned.kind::mxf4nvf4) via solution.json (cuda_cpp)."},
    {"role": "stage_specialist", "lane_id": "spec_flash_gqa_rope", "title": "Fused QK-RMSNorm + RoPE + FlashGQA (40Q/8KV)", "focus": "Build an ultra-fast custom Triton or CUDA kernel fusing per-head QK-RMSNorm, rotary embeddings, and GQA FlashAttention (40 Q / 8 KV heads, d=128) without materializing repeated KV tensors."},
    {"role": "stage_specialist", "lane_id": "spec_cute_persistent", "title": "CuTe DSL / Persistent Multi-Stage Blackwell Pipeline", "focus": "Use CuTe DSL or persistent warp-specialized CUDA kernels to overlap TMA weight loads with FP4/BF16 tensor core compute across QKV and O-projection."},
    {"role": "unblocker", "lane_id": "unblock_near_miss_1", "title": "Rescue Fastest Near-Miss Failed Kernel #1", "focus": "Inspect the fastest failed near-miss attempt in attempts.jsonl (e.g. 14/16 or 15/16 numerical mismatch or compile error), diagnose the exact BF16/FP4 scale rounding discrepancy, and ship a 16/16 passing version."},
    {"role": "unblocker", "lane_id": "unblock_near_miss_2", "title": "Rescue Fastest Near-Miss CUDA/CUTLASS Attempt #2", "focus": "Inspect the strongest failed CUDA C++ / CUTLASS workspace from the previous wave, fix the compilation or numerical precision bug, and beat the current Triton frontier."},
    {"role": "contrarian", "lane_id": "contrarian_radical", "title": "Contrarian Radical Paradigm (Do Not Copy Leader)", "focus": "Explicitly ignore the current leader's code structure. Explore an untested paradigm: e.g., PyTorch C++ extension calling cuBLASLt/CUTLASS NVFP4 + SDPA flash backend, or fused single-kernel QKV+QKNorm+RoPE."},
]


def _gather_wave_context(run_dir: Path, shared_dir: Path, wave_num: int) -> str:
    parts: list[str] = []
    bpath = run_dir / "baseline.json"
    if bpath.exists():
        b = json.loads(bpath.read_text(encoding="utf-8"))
        parts.append(f"## Baseline\nProblem: {b.get('problem')} | PyTorch Reference Geomean: {b.get('geomean_ms'):.4f} ms (1.00×)\n")

    att_path = run_dir / "attempts.jsonl"
    rows = [json.loads(l) for l in att_path.read_text(encoding="utf-8").splitlines() if l.strip()] if att_path.exists() else []
    agent_rows = [r for r in rows if r.get("mode") == "agent"]
    passed = [r for r in agent_rows if r.get("status") == "PASS" and float(r.get("speedup", 0)) > 0]
    failed = [r for r in agent_rows if r.get("status") != "PASS"]

    best_sp = max((float(r["speedup"]) for r in passed), default=1.0)
    parts.append(
        f"## Progress Entering Wave {wave_num}\n"
        f"- Total evals so far: {len(agent_rows)} ({len(passed)} PASS, {len(failed)} FAIL)\n"
        f"- Current Global Best: **{best_sp:.3f}×**\n"
    )

    # Top 8 passing kernels
    top_pass = sorted(passed, key=lambda r: -float(r["speedup"]))[:8]
    if top_pass:
        lines = ["## Top Verified Passing Kernels (in /shared/best_kernels/)"]
        for r in top_pass:
            lines.append(
                f"- step {r['step']} | `{r['agent_id']}` ({r['lane']}): **{r['speedup']:.3f}×** ({r['geomean_ms']:.4f} ms) | file=`{r.get('shared_file')}` | {r.get('label')}"
            )
        parts.append("\n".join(lines))

    # Top 6 near-miss failures (fast latency or high workloads passed!)
    near_miss = sorted(
        failed,
        key=lambda r: (-(int(r.get("passed") or 0)), float(r.get("geomean_ms") or 9999.0)),
    )[:6]
    if near_miss:
        lines = ["## Top Near-Miss Failed Attempts (Prime Candidates for Unblocker Slots!)"]
        for r in near_miss:
            aid = r["agent_id"]
            ws = run_dir / f"{aid}_workspace"
            lines.append(
                f"- step {r['step']} | `{aid}` ({r['lane']}) | {r.get('passed')}/{r.get('total')} passed | "
                f"lat={r.get('geomean_ms')} ms | workspace=`{ws}` | label=`{r.get('label')}` | err=`{str(r.get('error', ''))[:200]}`"
            )
        parts.append("\n".join(lines))

    # Recent wave summaries
    wp_dir = run_dir / "wave_plans"
    if wp_dir.exists():
        prev_summaries = sorted(wp_dir.glob("wave_*_summary.md"))[-2:]
        if prev_summaries:
            lines = ["## Recent Wave Director Decisions"]
            for ps in prev_summaries:
                lines.append(ps.read_text(encoding="utf-8")[:1200])
            parts.append("\n".join(lines))

    # Snippet of top 2 winning source files so Director sees exact implementation techniques used
    kdir = shared_dir / "kernels"
    if top_pass and kdir.exists():
        lines = ["## Excerpts of Top 2 Winning Kernels"]
        seen = set()
        for r in top_pass:
            sf = r.get("shared_file")
            if not sf or sf in seen:
                continue
            seen.add(sf)
            fp = shared_dir / sf
            if fp.exists():
                code = fp.read_text(encoding="utf-8", errors="replace")[:4500]
                lines.append(f"### {sf} ({r['speedup']:.3f}× — {r['label']})\n```\n{code}\n```")
            if len(seen) >= 2:
                break
        parts.append("\n".join(lines))

    return "\n\n".join(parts)


def _call_director_llm(context: str, wave_num: int, total_waves: int, n_agents: int) -> dict[str, Any]:
    from google import genai
    from google.genai import types

    client = genai.Client(
        vertexai=True,
        project=os.environ["GOOGLE_CLOUD_PROJECT"],
        location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
    )

    schema = {
        "type": "OBJECT",
        "properties": {
            "diagnosis": {"type": "STRING"},
            "bottleneck_hypothesis": {"type": "STRING"},
            "wave_strategy": {"type": "STRING"},
            "lanes": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "role": {"type": "STRING", "enum": ["exploit_graft", "stage_specialist", "unblocker", "contrarian"]},
                        "lane_id": {"type": "STRING"},
                        "title": {"type": "STRING"},
                        "target_files": {"type": "STRING"},
                        "instructions": {"type": "STRING"},
                    },
                    "required": ["role", "lane_id", "title", "target_files", "instructions"],
                },
            },
        },
        "required": ["diagnosis", "bottleneck_hypothesis", "wave_strategy", "lanes"],
    }

    if n_agents == 5:
        n_exp, n_spec, n_unb, n_con = 2, 1, 1, 1
    else:
        n_con = 1 if n_agents >= 4 else 0
        n_unb = max(1, round(n_agents * 0.2)) if n_agents >= 5 else 0
        n_spec = max(1, round(n_agents * 0.3)) if n_agents >= 3 else 0
        n_exp = max(1, n_agents - n_spec - n_unb - n_con)

    prompt = f"""You are the Research Director orchestrating Wave {wave_num} of {total_waves} ({n_agents} parallel coding agents) on NVIDIA SOL-ExecBench (`Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention` from Qwen3-14B-NVFP4) running on RTX PRO 6000 Blackwell (`sm_120`, 96GB GDDR7, native NVFP4 Tensor Cores).

Your goal: Design {n_agents} distinct, ultra-specific, actionable engineering briefs for Wave {wave_num} to maximize the final verified speedup over PyTorch while preventing herding.

MANDATORY PORTFOLIO SPLIT for the {n_agents} agents (must return EXACTLY {n_agents} items in `lanes`):
- {n_exp} × `exploit_graft`: Combine/graft the strongest verified sub-kernels from `/shared/best_kernels/` and attack the #1 remaining latency bottleneck. Cite exact `kernels/...` filenames!
- {n_spec} × `stage_specialist`: Deep-dive distinct sub-stages (e.g., native Blackwell `sm_120` CUTLASS 4.4 / PTX `mma.sync.aligned.kind::mxf4nvf4` NVFP4 GEMMs, fused Input RMSNorm+NVFP4 E2M1/E4M3 quantization, fused QK-RMSNorm+RoPE+FlashGQA 40Q/8KV, or CuTe persistent epilogue fusion).
- {n_unb} × `unblocker`: Target the fastest near-miss FAILED attempts from prior waves (cite their exact workspace paths and error messages!) to rescue high-speed broken kernels (e.g., 1-ULP rounding bugs, CUTLASS compile errors).
- {n_con} × `contrarian`: Explicitly FORBIDDEN from copying the current leader — must try a genuinely different architecture/library/fusion topology.

Keep each `instructions` field crisp (4–7 concrete technical bullet points), naming exact files, exact errors to avoid, and exact profiling checks to run.

=== EMPIRICAL RESULTS SO FAR ===
{context}
"""

    resp = client.models.generate_content(
        model="gemini-4-neon",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.4,
            max_output_tokens=32768,
            thinking_config=types.ThinkingConfig(thinking_level="HIGH"),
        ),
    )
    data = json.loads(resp.text)
    if not isinstance(data.get("lanes"), list) or len(data["lanes"]) < n_agents:
        raise ValueError(f"Director returned {len(data.get('lanes', []))} lanes, expected {n_agents}")
    data["lanes"] = data["lanes"][:n_agents]
    return data


def generate_wave_plan(
    run_dir: Path,
    shared_dir: Path,
    wave_num: int,
    total_waves: int,
    n_agents: int = 10,
) -> list[tuple[str, Path]]:
    """Generate `n_agents` lane prompt add-on files for `wave_num` and return [(lane_id, md_path), ...]."""
    wp_dir = run_dir / "wave_plans"
    wp_dir.mkdir(parents=True, exist_ok=True)

    context = _gather_wave_context(run_dir, shared_dir, wave_num)
    source = "director_llm"
    try:
        plan = _call_director_llm(context, wave_num, total_waves, n_agents)
    except Exception as e:
        source = f"fallback ({str(e)[:120]})"
        fb_items = (
            [FALLBACK_PORTFOLIO[0], FALLBACK_PORTFOLIO[1], FALLBACK_PORTFOLIO[4], FALLBACK_PORTFOLIO[7], FALLBACK_PORTFOLIO[9]]
            if n_agents == 5
            else FALLBACK_PORTFOLIO[:n_agents]
        )
        plan = {
            "diagnosis": f"Fallback portfolio used for Wave {wave_num}: {e}",
            "bottleneck_hypothesis": "Balanced exploration across NVFP4 CUTLASS MMA, Triton quant fusion, FlashGQA+RoPE, and near-miss unblocking.",
            "wave_strategy": f"{'2-1-1-1' if n_agents == 5 else '4-3-2-1'} portfolio split.",
            "lanes": [
                {
                    "role": item["role"],
                    "lane_id": item["lane_id"],
                    "title": item["title"],
                    "target_files": str(shared_dir / "leaderboard.md"),
                    "instructions": item["focus"],
                }
                for item in fb_items
            ],
        }

    plan["wave_num"] = wave_num
    plan["source"] = source
    (wp_dir / f"wave_{wave_num:02d}_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    # Human-readable summary for reports & next wave's Director
    sum_lines = [
        f"# Wave {wave_num}/{total_waves} Director Plan (`{source}`)\n",
        f"**Diagnosis:** {plan.get('diagnosis', '')}\n",
        f"**Bottleneck Hypothesis:** {plan.get('bottleneck_hypothesis', '')}\n",
        f"**Wave Strategy:** {plan.get('wave_strategy', '')}\n",
        "| Slot | Role | Lane ID | Mission |",
        "| ---: | --- | --- | --- |",
    ]
    out: list[tuple[str, Path]] = []
    for idx, lane in enumerate(plan["lanes"], 1):
        role = lane["role"]
        lid = lane["lane_id"][:28].replace(" ", "_")
        title = lane["title"]
        tfiles = lane.get("target_files", "")
        instr = lane.get("instructions", "")
        sum_lines.append(f"| {idx} | `{role}` | `{lid}` | {title} |")

        md = (
            f"## Wave {wave_num}/{total_waves} Dynamic Assignment — `{role.upper()}` (`{lid}`)\n"
            f"**Mission:** {title}\n\n"
            f"### Director's Diagnosis of Waves 1–{wave_num - 1}\n"
            f"{plan.get('diagnosis', '')}\n\n"
            f"**Primary Bottleneck:** {plan.get('bottleneck_hypothesis', '')}\n\n"
            f"### Starting References / Files to Inspect First\n"
            f"{tfiles or str(shared_dir / 'leaderboard.md')}\n\n"
            f"### Concrete Engineering Brief\n"
            f"{instr}\n"
        )
        p = wp_dir / f"wave_{wave_num:02d}_slot_{idx:02d}.md"
        p.write_text(md, encoding="utf-8")
        out.append((lid, p))

    (wp_dir / f"wave_{wave_num:02d}_summary.md").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")
    print(f"[wave_director] Generated Wave {wave_num} plan ({source}): {[x[0] for x in out]}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--shared-dir", required=True, type=Path)
    ap.add_argument("--wave", required=True, type=int)
    ap.add_argument("--total-waves", type=int, default=10)
    ap.add_argument("--n-agents", type=int, default=10)
    args = ap.parse_args()
    generate_wave_plan(args.run_dir, args.shared_dir, args.wave, args.total_waves, args.n_agents)


if __name__ == "__main__":
    main()
