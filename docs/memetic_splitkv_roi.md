# Memetic SplitKV ROI plan

## What this should improve

Target: FA4 SplitKV split-count selection for long-K / small-Q regimes.

Expected improvements if the hypothesis is true:

- lower latency by avoiding under-scheduled K-axis work;
- better SM utilization for decode-like shapes (`S_q` small, `S_k` large);
- evidence for a broader memetic-policy workflow where small state -> policy functions are generated and correctness-gated;
- no attention math changes: only the selected `num_splits` changes, and exact LSE combine remains the correctness boundary.

## ROI expectation

High ROI if an oracle split sweep shows the existing heuristic is frequently >5% slower than the best split on held-out long-context shapes. Medium ROI if the candidate policy wins 2-5% with no regressions. Low ROI if oracle gap is <2% or compile/JIT noise dominates.

Recommended go/no-go gates:

1. Correctness: candidate output max/mean diff vs explicit `num_splits=1` is within current FA tolerance.
2. Candidate win: median latency improves >=3% vs legacy on at least two long-context configs.
3. No broad regression: median latency is not worse than legacy by >1% on any tested config.
4. Oracle gap: if candidate loses, but oracle best split beats legacy by >=5%, continue with actual memetic search over formulas; otherwise drop this lane.

## Branch/worktree

- Remote: `masterfoad https://github.com/masterFoad/flash-attention.git`
- Branch: `foad/memetic-splitkv-roi`
- Worktree: `../flash-attention-memetic-splitkv`
- Push remote: `git@github.com:masterFoad/flash-attention.git`

This worktree is separate from `flash-attention/` to avoid collisions with the other agent. The branch has been pushed via SSH.

## Local non-GPU sanity

```bash
cd ../flash-attention-memetic-splitkv
python benchmarks/benchmark_memetic_splitkv_policy.py policy-grid \
  --num-sms 132 --total-mblocks 8 32 128 --nblocks 4 128 512
```

## OpenShift benchmark

```bash
oc delete job flashattn-bench-memetic-splitkv -n wdu-research --ignore-not-found
oc apply -f examples/yamls/flashattn_bench_memetic_splitkv.yaml
oc logs -n wdu-research -l job-name=flashattn-bench-memetic-splitkv -f
```

The job writes results inside the pod to:

```text
/tmp/flashattn-bench-results/
```

If the cluster has a shared PVC path, set `RESULT_DIR` in the YAML to that path before running.

## How proof works

The benchmark compares:

- `FLASH_ATTN_SPLITKV_POLICY=legacy`
- `FLASH_ATTN_SPLITKV_POLICY=memetic_v0`
- optional oracle sweep over explicit `num_splits=1..N`

This lets us separate three cases:

1. Candidate wins: promote policy work.
2. Candidate loses but oracle wins: run memetic symbolic search to learn a better formula.
3. Oracle does not beat legacy: abandon SplitKV-policy lane and move to layout-contract or compile-key ROI experiments.

## OpenShift without GitHub push credentials

If the branch has not been pushed yet, use a ConfigMap overlay from the local worktree:

```bash
cd ../flash-attention-memetic-splitkv
oc create configmap flashattn-memetic-splitkv-files -n wdu-research \
  --from-file=interface.py=flash_attn/cute/interface.py \
  --from-file=splitkv_policy.py=flash_attn/cute/splitkv_policy.py \
  --from-file=benchmark_memetic_splitkv_policy.py=benchmarks/benchmark_memetic_splitkv_policy.py \
  --dry-run=client -o yaml | oc apply -f -

oc delete job flashattn-bench-memetic-splitkv-local -n wdu-research --ignore-not-found
oc apply -f examples/yamls/flashattn_bench_memetic_splitkv_local_overlay.yaml
oc logs -n wdu-research -l job-name=flashattn-bench-memetic-splitkv-local -f
```
