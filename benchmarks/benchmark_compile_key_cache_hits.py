#!/usr/bin/env python3
"""Prove host-only logging no longer causes a JIT cache miss.

This benchmark loads the real ``fa_logging.get_kernel_log_level`` and
``cache_utils.make_compile_key`` implementations using tiny dependency stubs so
it can run in restricted OpenShift jobs without installing CuTe/CUDA packages.
It then models the exact cache behavior for one forward kernel shape while
walking FA_LOG_LEVEL=0,1,2,3.

Expected invariant after the fix:
- level 0: miss
- level 1: hit, because it is host-only and maps to kernel log level 0
- level 2: miss, because device printf can affect generated code
- level 3: miss, same reason
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path


class CountingCache:
    def __init__(self) -> None:
        self.seen = set()
        self.hits = 0
        self.misses = 0

    def access(self, key: tuple) -> str:
        if key in self.seen:
            self.hits += 1
            return "hit"
        self.seen.add(key)
        self.misses += 1
        return "miss"


def _install_dependency_stubs(repo_root: Path) -> None:
    cutlass = types.ModuleType("cutlass")
    cutlass.__version__ = "stub"
    cutlass.const_expr = lambda x: x

    cute = types.ModuleType("cutlass.cute")
    runtime = types.SimpleNamespace(find_runtime_libraries=lambda enable_tvm_ffi=False: [])
    cute.runtime = runtime
    cutlass.cute = cute

    cutlass_dsl = types.ModuleType("cutlass.cutlass_dsl")
    cutlass_dsl.JitCompiledFunction = type("JitCompiledFunction", (), {})

    tvm_ffi = types.ModuleType("tvm_ffi")
    tvm_ffi.__version__ = "stub"
    tvm_ffi.Function = type("Function", (), {})

    flash_attn = types.ModuleType("flash_attn")
    flash_attn.__path__ = [str(repo_root / "flash_attn")]
    flash_attn_cute = types.ModuleType("flash_attn.cute")
    flash_attn_cute.__path__ = [str(repo_root / "flash_attn" / "cute")]

    sys.modules.update(
        {
            "cutlass": cutlass,
            "cutlass.cute": cute,
            "cutlass.cutlass_dsl": cutlass_dsl,
            "tvm_ffi": tvm_ffi,
            "flash_attn": flash_attn,
            "flash_attn.cute": flash_attn_cute,
        }
    )


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_real_key_helpers(repo_root: Path):
    _install_dependency_stubs(repo_root)
    fa_logging = _load_module(
        "flash_attn.cute.fa_logging", repo_root / "flash_attn" / "cute" / "fa_logging.py"
    )
    cache_utils = _load_module(
        "flash_attn.cute.cache_utils", repo_root / "flash_attn" / "cute" / "cache_utils.py"
    )
    return fa_logging, cache_utils


def build_new_key(cache_utils, fa_logging, *, shape: tuple) -> tuple:
    return cache_utils.make_compile_key(
        semantic=("fwd", "fp16", shape, False, False),
        schedule=(128, 64, 1, 128, False),
        instrumentation=(fa_logging.get_kernel_log_level(),),
    )


def build_old_key(fa_logging, *, shape: tuple) -> tuple:
    return ("fwd", "fp16", shape, False, False, 128, 64, 1, 128, False, fa_logging.get_fa_log_level())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    fa_logging, cache_utils = load_real_key_helpers(repo_root)

    shape = (1, 128, 32, 128)
    old_cache = CountingCache()
    new_cache = CountingCache()
    events = []
    original_level = fa_logging.get_fa_log_level()
    try:
        for level in (0, 1, 2, 3):
            fa_logging.set_fa_log_level(level)
            old_status = old_cache.access(build_old_key(fa_logging, shape=shape))
            new_status = new_cache.access(build_new_key(cache_utils, fa_logging, shape=shape))
            events.append(
                {
                    "fa_log_level": level,
                    "kernel_log_level": fa_logging.get_kernel_log_level(),
                    "old_cache": old_status,
                    "new_cache": new_status,
                }
            )
    finally:
        fa_logging.set_fa_log_level(original_level)

    result = {
        "events": events,
        "old_misses": old_cache.misses,
        "new_misses": new_cache.misses,
        "old_hits": old_cache.hits,
        "new_hits": new_cache.hits,
        "miss_reduction_pct": 100.0 * (old_cache.misses - new_cache.misses) / old_cache.misses,
        "host_level_1_reuses_level_0": events[1]["new_cache"] == "hit",
        "device_level_2_stays_distinct": events[2]["new_cache"] == "miss",
        "device_level_3_stays_distinct": events[3]["new_cache"] == "miss",
    }
    result["pass"] = (
        result["host_level_1_reuses_level_0"]
        and result["device_level_2_stays_distinct"]
        and result["device_level_3_stays_distinct"]
        and result["old_misses"] == 4
        and result["new_misses"] == 3
    )

    print(json.dumps(result, indent=2, sort_keys=True))
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
