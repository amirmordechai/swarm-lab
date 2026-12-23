#!/usr/bin/env python3
"""Run the 'naive' 1-shot Gemini 4 Neon baseline (single API call, zero iteration).

Saves full verbatim prompt, thinking trace, raw response, cost, and evaluates via eval_kernel.py.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

NEON_IN_PER_1M = 3.00
NEON_CACHED_PER_1M = 0.15
NEON_OUT_PER_1M = 15.00


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    return m.group(1).strip() if m else text.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem-dir", required=True, type=Path)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--model", default="gemini-4-neon")
    ap.add_argument("--thinking-level", default="MEDIUM")
    args = ap.parse_args()

    os.environ.setdefault("GOOGLE_API_USE_CLIENT_CERTIFICATE", "false")
    from google import genai
    from google.genai import types

    defn = (args.problem_dir / "definition.json").read_text(encoding="utf-8")
    ref_py = (args.problem_dir / "reference.py").read_text(encoding="utf-8")
    wkl = (args.problem_dir / "workload.jsonl").read_text(encoding="utf-8")

    system_prompt = (
        "You are an expert GPU kernel engineer writing high-performance Triton/CUDA kernels "
        "for NVIDIA Blackwell GPUs (RTX PRO 6000 Blackwell, sm_120, 96GB GDDR7). "
        "Output ONLY a single complete Python file (solution.py) inside one ```python ... ``` block "
        "implementing the exact `run(...)` entrypoint signature from reference.py."
    )
    user_prompt = f"""Write the fastest possible, 100% numerically exact GPU kernel in a single `solution.py` file for this SOL-ExecBench problem on an NVIDIA RTX PRO 6000 Blackwell (sm_120, 96GB GDDR7, CUDA 13.1, Triton 3.7.1, PyTorch).

Rules:
- Keep the exact `run(...)` function signature and return types from `reference.py`.
- Do NOT use the literal word "stream" anywhere in Python source (validator reserves it).
- No reward hacking: compute the full exact operation for all inputs, no caching outputs, no env var changes.
- You only get ONE shot. Make it compile cleanly and pass all workloads accurately.

=== definition.json (metadata) ===
{defn[:4000]}

=== reference.py ===
```python
{ref_py}
```

=== workload.jsonl (sample shapes) ===
{wkl[:3000]}
"""

    client = genai.Client(
        vertexai=True,
        project=os.environ["GOOGLE_CLOUD_PROJECT"],
        location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
    )

    t0 = time.time()
    res = client.models.generate_content(
        model=args.model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.4,
            max_output_tokens=65536,
            thinking_config=types.ThinkingConfig(
                thinking_level=args.thinking_level,
                include_thoughts=True,
            ),
        ),
    )
    latency_s = round(time.time() - t0, 2)

    thoughts_chunks, answer_chunks = [], []
    cands = getattr(res, "candidates", None) or []
    if cands and getattr(cands[0], "content", None):
        for p in getattr(cands[0].content, "parts", None) or []:
            txt = getattr(p, "text", None)
            if not txt:
                continue
            if getattr(p, "thought", False):
                thoughts_chunks.append(txt)
            else:
                answer_chunks.append(txt)
    answer_text = "".join(answer_chunks) if answer_chunks else (res.text or "")
    thoughts_text = "\n".join(thoughts_chunks)

    usage = getattr(res, "usage_metadata", None)
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    cached_tok = int(getattr(usage, "cached_content_token_count", 0) or 0)
    cand_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    think_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
    out_tok = cand_tok + think_tok
    cost_usd = round(
        ((max(0, in_tok - cached_tok) * NEON_IN_PER_1M) + (cached_tok * NEON_CACHED_PER_1M) + (out_tok * NEON_OUT_PER_1M)) / 1_000_000.0,
        4,
    )

    args.run_dir.mkdir(parents=True, exist_ok=True)
    sol_py = args.run_dir / "naive_solution.py"
    code = _extract_code(answer_text)
    sol_py.write_text(code + "\n", encoding="utf-8")

    trace = {
        "model": args.model,
        "thinking_level": args.thinking_level,
        "latency_s": latency_s,
        "in_tok": in_tok,
        "cached_tok": cached_tok,
        "cand_tok": cand_tok,
        "think_tok": think_tok,
        "out_tok": out_tok,
        "cost_usd": cost_usd,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "thoughts_text": thoughts_text,
        "raw_response": answer_text,
    }
    (args.run_dir / "naive_trace.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
    print(f"[naive] Generated naive_solution.py ({len(code)} chars) in {latency_s}s | tok={in_tok}->{out_tok} (think={think_tok}) | cost=${cost_usd:.4f}")

    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parent / "eval_kernel.py"),
            "--problem-dir",
            str(args.problem_dir),
            "--solution",
            str(sol_py),
            "--run-dir",
            str(args.run_dir),
            "--label",
            "Naive 1-shot Neon",
            "--mode",
            "naive",
        ],
        check=False,
    )


if __name__ == "__main__":
    main()
