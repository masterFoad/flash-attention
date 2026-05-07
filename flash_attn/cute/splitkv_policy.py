# Copyright (c) 2026, FlashAttention contributors.
"""SplitKV policy helpers.

This module intentionally keeps candidate policies small, pure, bounded, and
inspectable.  The attention math is unchanged: the selected split count only
controls how K/V work is partitioned before the exact LSE combine.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal


SplitKVPolicyName = Literal["legacy", "memetic_v0"]


@dataclass(frozen=True)
class SplitKVState:
    total_mblocks: int
    num_sms: int
    num_n_blocks: int
    max_splits: int


def _clamp_splits(value: int, state: SplitKVState) -> int:
    """Clamp to the safe split domain.

    A split count of at least 1 preserves the existing exact-attention contract;
    larger split counts only affect partitioning and combine overhead.
    """

    upper = max(1, min(state.max_splits, state.num_n_blocks))
    return max(1, min(int(value), upper))


def legacy_num_splits(state: SplitKVState) -> int:
    """Current FA4 SplitKV heuristic, with an empty-work guard.

    The guard makes the helper safe when called from benchmark/discovery tools;
    callers should still preserve their existing early-exit behavior.
    """

    if state.num_n_blocks <= 4 or state.total_mblocks <= 0:
        return 1
    return _clamp_splits(state.num_sms // state.total_mblocks, state)


def memetic_v0_num_splits(state: SplitKVState) -> int:
    """Candidate symbolic policy for ROI testing.

    Hypothesis: the floor division in the legacy heuristic under-schedules some
    long-context, low-query-work decode regimes.  This policy modestly
    overschedules only when K is long and the number of M blocks is small enough
    that combine overhead is likely dominated by K/V streaming work.

    This is *not* assumed correct for performance.  It is an opt-in candidate to
    benchmark against the legacy policy and against an oracle split sweep.
    """

    if state.num_n_blocks <= 4 or state.total_mblocks <= 0:
        return 1

    # Start from ceil(num_sms / total_mblocks) instead of floor to avoid leaving
    # a partial wave of SMs idle when the grid is small.
    target = (state.num_sms + state.total_mblocks - 1) // state.total_mblocks

    # Small, interpretable long-context bump.  Keep it deliberately conservative:
    # the oracle sweep should decide whether this family is worth pursuing.
    if state.num_n_blocks >= 512 and state.total_mblocks * 4 <= state.num_sms:
        target = (target * 3 + 1) // 2
    elif state.num_n_blocks >= 128 and state.total_mblocks * 2 <= state.num_sms:
        target += 1

    return _clamp_splits(target, state)


def select_num_splits(state: SplitKVState, policy: SplitKVPolicyName | None = None) -> int:
    """Select a split count from an explicit or environment policy name."""

    if policy is None:
        policy = os.environ.get("FLASH_ATTN_SPLITKV_POLICY", "legacy").lower()  # type: ignore[assignment]
    if policy in ("", "legacy"):
        return legacy_num_splits(state)
    if policy == "memetic_v0":
        return memetic_v0_num_splits(state)
    raise ValueError(f"Unknown FLASH_ATTN_SPLITKV_POLICY={policy!r}")
