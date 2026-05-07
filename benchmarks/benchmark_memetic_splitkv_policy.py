#!/usr/bin/env python3
"""Benchmark/prove ROI for opt-in SplitKV policy functions.

Two levels:
1. policy-grid: no CUDA required; compares legacy and candidate split choices.
2. benchmark: CUDA required; compares latency/correctness for legacy, memetic_v0,
   and optionally an oracle sweep over explicit split counts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
import types
from contextlib import contextmanager
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# Load the pure policy module without importing flash_attn/__init__.py, which
# requires compiled CUDA extensions.  Benchmark mode still imports the built
# package when it actually runs kernels.
import importlib.util
_POLICY_PATH = REPO_ROOT / "flash_attn" / "cute" / "splitkv_policy.py"
_spec = importlib.util.spec_from_file_location("flash_attn_cute_splitkv_policy", _POLICY_PATH)
_policy_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _policy_mod
assert _spec.loader is not None
_spec.loader.exec_module(_policy_mod)
SplitKVState = _policy_mod.SplitKVState
legacy_num_splits = _policy_mod.legacy_num_splits
memetic_v0_num_splits = _policy_mod.memetic_v0_num_splits


def _bootstrap_flash_attn_namespace():
    """Import FA4 source without importing the top-level FA2 CUDA package.

    The repository root contains ``flash_attn/__init__.py`` for FA2, and that
    eagerly imports ``flash_attn_2_cuda``.  This benchmark is for the FA4 CuTe
    Python package, so source-tree runs should expose ``flash_attn`` as a
    namespace package rooted at this checkout instead of executing FA2 init.
    """

    flash_attn_root = REPO_ROOT / "flash_attn"
    mod = sys.modules.get("flash_attn")
    if mod is None:
        mod = types.ModuleType("flash_attn")
        mod.__path__ = [str(flash_attn_root)]
        mod.__package__ = "flash_attn"
        sys.modules["flash_attn"] = mod
    elif hasattr(mod, "__path__"):
        paths = list(mod.__path__)
        if str(flash_attn_root) not in paths:
            mod.__path__.insert(0, str(flash_attn_root))


@contextmanager
def splitkv_policy(name: str):
    old = os.environ.get("FLASH_ATTN_SPLITKV_POLICY")
    os.environ["FLASH_ATTN_SPLITKV_POLICY"] = name
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("FLASH_ATTN_SPLITKV_POLICY", None)
        else:
            os.environ["FLASH_ATTN_SPLITKV_POLICY"] = old


def policy_grid(args):
    rows = []
    for total_mblocks in args.total_mblocks:
        for nblocks in args.nblocks:
            st = SplitKVState(total_mblocks, args.num_sms, nblocks, args.max_splits)
            rows.append({
                "total_mblocks": total_mblocks,
                "num_sms": args.num_sms,
                "num_n_blocks": nblocks,
                "max_splits": args.max_splits,
                "legacy": legacy_num_splits(st),
                "memetic_v0": memetic_v0_num_splits(st),
            })
    print(json.dumps({"mode": "policy-grid", "rows": rows}, indent=2))


def _cuda_time_ms(fn, repeats: int, warmup: int):
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return {
        "median_ms": statistics.median(times),
        "mean_ms": statistics.mean(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "samples_ms": times,
    }


def benchmark(args):
    import torch

    device = torch.device("cuda")
    major, minor = torch.cuda.get_device_capability(device)
    arch = major * 10 + minor
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    if arch // 10 not in [10, 11]:
        result = {
            "mode": "benchmark",
            "status": "unsupported",
            "reason": "FA4 SplitKV forward is currently enabled only for SM100/SM110 in interface.py",
            "device": torch.cuda.get_device_name(device),
            "compute_capability": f"{major}.{minor}",
            "num_sms": num_sms,
            "rows": [],
        }
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
        if args.fail_if_unsupported:
            raise SystemExit(2)
        return

    _bootstrap_flash_attn_namespace()
    from flash_attn.cute.interface import flash_attn_func

    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    rows = []

    for b in args.batch:
        for sq in args.seqlen_q:
            for sk in args.seqlen_k:
                for h, hk, d in args.model:
                    q = torch.randn((b, sq, h, d), device=device, dtype=dtype)
                    k = torch.randn((b, sk, hk, d), device=device, dtype=dtype)
                    v = torch.randn((b, sk, hk, d), device=device, dtype=dtype)

                    with torch.no_grad():
                        ref = flash_attn_func(q, k, v, causal=args.causal, num_splits=1)

                        row = {
                            "B": b, "Sq": sq, "Sk": sk, "H": h, "Hk": hk, "D": d,
                            "dtype": args.dtype, "causal": args.causal, "num_sms": num_sms,
                            "policies": {}, "oracle": None,
                        }

                        for policy in ["legacy", "memetic_v0"]:
                            with splitkv_policy(policy):
                                out = flash_attn_func(q, k, v, causal=args.causal, num_splits=0)
                                max_diff = (out - ref).abs().max().item()
                                mean_diff = (out - ref).abs().mean().item()
                                timing = _cuda_time_ms(
                                    lambda: flash_attn_func(q, k, v, causal=args.causal, num_splits=0),
                                    repeats=args.repeats,
                                    warmup=args.warmup,
                                )
                            row["policies"][policy] = {
                                "max_diff_vs_split1": max_diff,
                                "mean_diff_vs_split1": mean_diff,
                                **timing,
                            }

                        if args.sweep_splits:
                            best = None
                            max_split = min(args.max_splits, math.ceil(sk / 64))
                            for r in range(1, max_split + 1):
                                out = flash_attn_func(q, k, v, causal=args.causal, num_splits=r)
                                max_diff = (out - ref).abs().max().item()
                                mean_diff = (out - ref).abs().mean().item()
                                timing = _cuda_time_ms(
                                    lambda r=r: flash_attn_func(q, k, v, causal=args.causal, num_splits=r),
                                    repeats=args.repeats,
                                    warmup=max(1, args.warmup // 2),
                                )
                                candidate = {"num_splits": r, "max_diff_vs_split1": max_diff, "mean_diff_vs_split1": mean_diff, **timing}
                                if best is None or candidate["median_ms"] < best["median_ms"]:
                                    best = candidate
                            row["oracle"] = best

                        legacy_ms = row["policies"]["legacy"]["median_ms"]
                        memetic_ms = row["policies"]["memetic_v0"]["median_ms"]
                        row["memetic_speedup_vs_legacy"] = legacy_ms / memetic_ms if memetic_ms else None
                        rows.append(row)
                        print(json.dumps(row), flush=True)

    summary = {"mode": "benchmark", "rows": rows}
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def parse_model(value: str):
    h, hk, d = value.split(":")
    return int(h), int(hk), int(d)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)

    g = sub.add_parser("policy-grid")
    g.add_argument("--num-sms", type=int, default=132)
    g.add_argument("--max-splits", type=int, default=128)
    g.add_argument("--total-mblocks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    g.add_argument("--nblocks", type=int, nargs="+", default=[8, 16, 64, 128, 256, 512, 1024, 2048])
    g.set_defaults(func=policy_grid)

    b = sub.add_parser("benchmark")
    b.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4])
    b.add_argument("--seqlen-q", type=int, nargs="+", default=[1, 16, 128])
    b.add_argument("--seqlen-k", type=int, nargs="+", default=[4096, 16384, 65536])
    b.add_argument("--model", type=parse_model, nargs="+", default=[(32, 8, 128)])
    b.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    b.add_argument("--causal", action="store_true")
    b.add_argument("--repeats", type=int, default=20)
    b.add_argument("--warmup", type=int, default=5)
    b.add_argument("--max-splits", type=int, default=32)
    b.add_argument("--sweep-splits", action="store_true")
    b.add_argument("--seed", type=int, default=123)
    b.add_argument("--output")
    b.add_argument(
        "--fail-if-unsupported",
        action="store_true",
        help="Exit non-zero instead of writing an unsupported result on non-SM100/SM110 GPUs.",
    )
    b.set_defaults(func=benchmark)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
