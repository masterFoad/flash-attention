# Memetic SplitKV ROI plan

## What this should improve

Target: FA4 SplitKV split-count selection for long-K / small-Q regimes.

Expected improvements if the hypothesis is true:

- lower latency by avoiding under-scheduled K-axis work;
- better SM utilization for decode-like shapes (`S_q` small, `S_k` large);
- evidence for a broader memetic-policy workflow where small state -> policy functions are generated and correctness-gated;
- no attention math changes: only the selected `num_splits` changes, and exact LSE combine remains the correctness boundary.

## Important hardware gate

This lane is only benchmark-proofable on FA4 GPUs where SplitKV is implemented. As of this branch, `flash_attn/cute/interface.py` asserts SplitKV is unsupported on SM80 and SM90 and routes SplitKV only through SM100/SM110.

Observed OpenShift node on May 7, 2026: A100 (`compute_capability=8.0`). That can run the policy-grid sanity check but cannot prove SplitKV latency ROI. The benchmark now writes an explicit `unsupported` JSON result instead of spending an hour compiling unrelated FA2 extensions and failing late.

## ROI expectation

High ROI if an oracle split sweep shows the existing heuristic is frequently >5% slower than the best split on held-out long-context shapes. Medium ROI if the candidate policy wins 2-5% with no regressions. Low ROI if oracle gap is <2% or compile/JIT noise dominates.

Recommended go/no-go gates on SM100/SM110:

1. Correctness: candidate output max/mean diff vs explicit `num_splits=1` is within current FA tolerance.
2. Candidate win: median latency improves >=3% vs legacy on at least two long-context configs.
3. No broad regression: median latency is not worse than legacy by >1% on any tested config.
4. Oracle gap: if candidate loses, but oracle best split beats legacy by >=5%, continue with actual memetic search over formulas; otherwise drop this lane.

## Branch/worktree

- Remote: `masterfoad git@github.com:masterFoad/flash-attention.git`
- Branch: `foad/memetic-splitkv-roi`
- Worktree: `flash-attention-memetic-splitkv/`

This worktree is separate from `flash-attention/` to avoid collisions with the other agent. The branch is pushed via SSH.

## Local non-GPU sanity

```bash
cd flash-attention-memetic-splitkv
python benchmarks/benchmark_memetic_splitkv_policy.py policy-grid \
  --num-sms 132 --total-mblocks 8 32 128 --nblocks 4 128 512
```

## OpenShift benchmark without GitHub HTTPS

The OpenShift job consumes a local source archive from a ConfigMap. This avoids GitHub HTTPS tarballs and avoids uploading SSH keys into the cluster.

```bash
cd flash-attention-memetic-splitkv

tar --exclude='__pycache__' --exclude='*.pyc' \
  -czf /tmp/fa4_cute_py.tgz \
  flash_attn/cute benchmarks/benchmark_memetic_splitkv_policy.py

oc delete configmap flashattn-memetic-splitkv-src -n wdu-research --ignore-not-found
oc create configmap flashattn-memetic-splitkv-src -n wdu-research \
  --from-file=fa4_cute_py.tgz=/tmp/fa4_cute_py.tgz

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
4. Hardware unsupported: do not invest more cluster time in this lane until SM100/SM110 is available; use policy-grid only and prioritize a hardware-testable lane.
