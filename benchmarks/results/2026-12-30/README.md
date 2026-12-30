# M4 Max training benchmarks for v0.1.6

On December 30, 2026 (UTC), the v0.1.6 code trained faster than v0.1.5 on **34 of 37 workloads**. The sum of median fit times fell by **16.1%** across the 35 standard cases (3.704 s to 3.106 s) and **11.6%** including the two image datasets (5.438 s to 4.806 s). Serialized models and predictions matched byte for byte across builds on all 37 cases. Both builds achieved 98.00% test accuracy on MNIST and 90.08% on Fashion-MNIST.

## All 37 workloads

The [main comparison](paired-100.json) used an Apple M4 Max with 128 GiB of memory on AC power, macOS 26.6.2 and Python 3.13.3. Each workload ran in two pairs of fresh processes with the build order reversed in the second pair. Each process warmed up for 20 rounds and timed three 100-round fits. Times are medians of six fits per build. Speedup divides the v0.1.5 median by the v0.1.6 median, so values above 1× favor v0.1.6.

Standard cases time `xgb.train` on a prepared matrix. Image cases time `XGBClassifier.fit` at depth 6 including matrix preparation. End-to-end timing includes input preparation, training and the first prediction.

| Workload | v0.1.5 fit (ms) | v0.1.6 fit (ms) | Fit speedup | End-to-end speedup |
|---|---:|---:|---:|---:|
| `categorical` | 200.76 | 39.73 | 5.053× | 4.933× |
| `sparse-wide` | 141.59 | 81.64 | 1.734× | 1.724× |
| `wide-d8` | 218.82 | 136.20 | 1.607× | 1.595× |
| `multi` | 117.10 | 86.74 | 1.350× | 1.335× |
| `sparse` | 121.87 | 94.23 | 1.293× | 1.288× |
| `large-d8` | 142.66 | 111.56 | 1.279× | 1.272× |
| `dense-d10` | 102.59 | 84.14 | 1.219× | 1.214× |
| `binary` | 49.43 | 41.55 | 1.190× | 1.186× |
| `normal` | 44.65 | 38.33 | 1.165× | 1.166× |
| `weighted` | 60.59 | 52.22 | 1.160× | 1.157× |
| `missing-d10` | 117.41 | 102.93 | 1.141× | 1.137× |
| `large-d10` | 230.37 | 201.96 | 1.141× | 1.138× |
| `expectile` | 47.88 | 42.22 | 1.134× | 1.135× |
| `colsample` | 62.31 | 55.20 | 1.129× | 1.133× |
| `small` | 30.72 | 27.29 | 1.126× | 1.122× |
| `sample` | 48.90 | 43.54 | 1.123× | 1.111× |
| `missing-d12` | 229.22 | 204.74 | 1.120× | 1.118× |
| `eval-valid` | 116.02 | 104.37 | 1.112× | 1.111× |
| `dense-d12` | 177.88 | 160.83 | 1.106× | 1.104× |
| `eval` | 111.21 | 100.80 | 1.103× | 1.100× |
| `missing-d6` | 43.26 | 39.23 | 1.103× | 1.101× |
| `dense-d8` | 56.92 | 52.18 | 1.091× | 1.090× |
| `absolute` | 47.31 | 43.39 | 1.090× | 1.086× |
| `missing-d8` | 65.36 | 60.08 | 1.088× | 1.087× |
| `quantile` | 48.31 | 44.45 | 1.087× | 1.083× |
| `quantile-dmatrix` | 40.36 | 37.15 | 1.086× | 1.146× |
| `monotone` | 85.68 | 80.23 | 1.068× | 1.069× |
| `dense-d6` | 38.40 | 36.05 | 1.065× | 1.065× |
| `rank` | 80.03 | 75.53 | 1.060× | 1.058× |
| `aft` | 50.16 | 47.61 | 1.053× | 1.050× |
| `gradient-sample` | 172.28 | 167.86 | 1.026× | 1.027× |
| `mnist` | 660.02 | 645.64 | 1.022× | 1.023× |
| `fashion-mnist` | 1,074.07 | 1,053.46 | 1.020× | 1.021× |
| `cox` | 187.26 | 184.17 | 1.017× | 1.018× |
| `dart` | 62.77 | 63.33 | 0.991× | 0.992× |
| `vector` | 239.03 | 241.58 | 0.989× | 0.989× |
| `linear` | 114.64 | 123.42 | 0.929× | 0.932× |

## Builds and additional checks

The v0.1.5 baseline used the release wheel's native library and the tagged Python adapter. The candidate was a local Release build of `025fd63` with the fixes later committed as [2c3dcbd](https://github.com/tabulai/xgboost-metal/commit/2c3dcbd8e62bde800fbb417487b7afb415ff7d0b). All 115 source hashes in the candidate manifest match the [PR #9](https://github.com/tabulai/xgboost-metal/pull/9) merge commit `928f57b`. Baseline source exports had no Git metadata, so the manifests record their revisions as `null`.

- The [comparison with unmodified PR #8](paired-pr8-100.json) used the same 37 workloads against a clean build of `025fd63`. The fixes changed the sum of the 35 standard fit times by +0.04%.
- A [linear booster repeat](paired-linear-repeat-100.json) against v0.1.5 used six process pairs and 18 timed fits per build. The speedup was 0.994×, compared with 0.929× in the main run. Small differences varied between runs.

## Reproduction

From the repository root, check the timing samples and summaries with the first command. The second reruns the main suite using separate Release builds and the [image inputs described in the benchmark guide](../../../docs/benchmarking.md#comparing-two-metal-builds). Choose a new output directory for each run.

```sh
python3 benchmarks/verify_paired_results.py benchmarks/results/2026-12-30/paired-*.json
python3 benchmarks/paired_metal.py --baseline ../xgboost-metal-v0.1.5 --candidate . \
  --images /path/to/datasets --cycles 2 --repeats 3 --warmup 20 --rounds 100 \
  --output benchmark-results/paired-v0.1.6
```
