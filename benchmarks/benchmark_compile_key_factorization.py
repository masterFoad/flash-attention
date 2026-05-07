#!/usr/bin/env python3
"""Estimate forward compile-key cardinality before/after key factorization.

This is intentionally pure Python so it can run in restricted OpenShift jobs
before GPU kernels or CuTe dependencies are available. It mirrors the forward
key shape affected by this experiment: host-only FA_LOG_LEVEL=1 now aliases with
level 0, while device logging levels 2/3 remain separate instrumentation keys.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path


def kernel_log_level(level: int) -> int:
    return level if level >= 2 else 0


def old_key(case: dict) -> tuple:
    return (
        case["dtype"],
        case["head_dim"],
        case["head_dim_v"],
        case["qhead_per_kvhead"],
        case["causal"],
        case["score_mod_hash"],
        case["mask_mod_hash"],
        case["use_block_sparsity"],
        case["block_sparse_broadcast_pattern"],
        case["aux_tensor_metadata"],
        case["lse_is_none"],
        case["cu_seqlens_q_is_none"],
        case["cu_seqlens_k_is_none"],
        case["seqused_q_is_none"],
        case["seqused_k_is_none"],
        case["has_page_table"],
        case["has_window_left"],
        case["has_window_right"],
        case["has_learnable_sink"],
        case["has_q_descale"],
        case["has_k_descale"],
        case["has_v_descale"],
        case["has_cu_total_m_blocks"],
        case["has_cu_block_idx_offsets"],
        case["tile_m"],
        case["tile_n"],
        case["q_stage"],
        case["num_threads"],
        case["is_split_kv"],
        case["pack_gqa"],
        case["arch"],
        case["paged_kv_non_tma"],
        case["use_2cta_instrs"],
        case["q_subtile_factor"],
        case["mma_pv_is_rs"],
        case["intra_wg_overlap"],
        case["use_clc_scheduler"],
        case["has_qv"],
        case["gather_kv_length"],
        case["sparse_kv"],
        case["disable_sparse_kv_bitmask"],
        case["fa_log_level"],
    )


def new_key(case: dict) -> tuple:
    semantic = (
        case["dtype"],
        case["head_dim"],
        case["head_dim_v"],
        case["qhead_per_kvhead"],
        case["causal"],
        case["score_mod_hash"],
        case["mask_mod_hash"],
        case["use_block_sparsity"],
        case["block_sparse_broadcast_pattern"],
        case["aux_tensor_metadata"],
        case["lse_is_none"],
        case["cu_seqlens_q_is_none"],
        case["cu_seqlens_k_is_none"],
        case["seqused_q_is_none"],
        case["seqused_k_is_none"],
        case["has_page_table"],
        case["has_window_left"],
        case["has_window_right"],
        case["has_learnable_sink"],
        case["has_q_descale"],
        case["has_k_descale"],
        case["has_v_descale"],
        case["has_cu_total_m_blocks"],
        case["has_cu_block_idx_offsets"],
        case["arch"],
        case["paged_kv_non_tma"],
        case["has_qv"],
        case["gather_kv_length"],
        case["sparse_kv"],
        case["disable_sparse_kv_bitmask"],
    )
    schedule = (
        case["tile_m"],
        case["tile_n"],
        case["q_stage"],
        case["num_threads"],
        case["is_split_kv"],
        case["pack_gqa"],
        case["use_2cta_instrs"],
        case["q_subtile_factor"],
        case["mma_pv_is_rs"],
        case["intra_wg_overlap"],
        case["use_clc_scheduler"],
    )
    instrumentation = (kernel_log_level(case["fa_log_level"]),)
    return (("semantic", semantic), ("schedule", schedule), ("instrumentation", instrumentation))


def generate_cases() -> list[dict]:
    cases = []
    for (
        arch,
        dtype,
        head_dim,
        causal,
        has_mask,
        has_score,
        is_split,
        has_page_table,
        fa_log_level,
    ) in itertools.product(
        (80, 90, 100, 120),
        ("fp16", "bf16"),
        (64, 128, 256),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (0, 1, 2, 3),
    ):
        if head_dim == 256 and arch not in (90, 100):
            continue
        cases.append(
            dict(
                dtype=dtype,
                head_dim=head_dim,
                head_dim_v=head_dim,
                qhead_per_kvhead=4,
                causal=causal,
                score_mod_hash="score_mod" if has_score else False,
                mask_mod_hash="mask_mod" if has_mask else False,
                use_block_sparsity=has_mask,
                block_sparse_broadcast_pattern=("broadcast",) if has_mask else None,
                aux_tensor_metadata=None,
                lse_is_none=False,
                cu_seqlens_q_is_none=True,
                cu_seqlens_k_is_none=True,
                seqused_q_is_none=True,
                seqused_k_is_none=True,
                has_page_table=has_page_table,
                has_window_left=causal,
                has_window_right=False,
                has_learnable_sink=False,
                has_q_descale=False,
                has_k_descale=False,
                has_v_descale=False,
                has_cu_total_m_blocks=False,
                has_cu_block_idx_offsets=False,
                tile_m=128,
                tile_n=64 if head_dim > 64 else 128,
                q_stage=2 if arch == 100 else 1,
                num_threads=128 if arch in (80, 120) else 384,
                is_split_kv=is_split,
                pack_gqa=True,
                arch=arch,
                paged_kv_non_tma=has_page_table,
                use_2cta_instrs=(arch == 100 and head_dim >= 128 and not is_split),
                q_subtile_factor=None,
                mma_pv_is_rs=True,
                intra_wg_overlap=True,
                use_clc_scheduler=(arch == 100 and not causal),
                has_qv=False,
                gather_kv_length=None,
                sparse_kv=None,
                disable_sparse_kv_bitmask=None,
                fa_log_level=fa_log_level,
            )
        )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--min-reduction-pct", type=float, default=20.0)
    args = parser.parse_args()

    cases = generate_cases()
    old_count = len({old_key(case) for case in cases})
    new_count = len({new_key(case) for case in cases})
    reduction_pct = 100.0 * (old_count - new_count) / old_count
    result = {
        "cases": len(cases),
        "old_distinct_keys": old_count,
        "new_distinct_keys": new_count,
        "reduction_pct": reduction_pct,
        "pass": reduction_pct >= args.min_reduction_pct,
        "min_reduction_pct": args.min_reduction_pct,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
