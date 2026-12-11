# Scrublet sparse PCA: icloudmmc HPC real-data benchmark

Companion benchmark to [scverse/scanpy#4581](https://github.com/scverse/scanpy/pull/4581).
This document records an independent HPC run on real human lymph-node data; the
validation harness and per-run measurements live on the
`bench/scrublet-validation` branch and are intentionally not part of the pull
request.

## 1. Results

One real dataset, nested cell subsamples (3,000 / 30,000 / 129,062 cells), two
seeds × two fresh-process repeats per variant, alternating AB/BA order, single
thread. Baseline `b9628ff` → candidate `e3f97d77`; only
`preprocessing/_scrublet/__init__.py` and `pipeline.py` differ.

| Tier | Cells | Peak RSS baseline → candidate | Memory cut | End-to-end baseline → candidate | Time cut | Embedding speedup | PCA speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 3,000 | 1.68 → 0.79 GiB | 53.2% | 10.22 → 4.87 s | 52.3% | 7.25× | 4.29× |
| Medium | 30,000 | 13.92 → 4.32 GiB | 69.0% | 193.8 → 101.6 s | 47.6% | 8.87× | 5.36× |
| Large | 129,062 | 58.09 → 20.17 GiB | 65.3% | 1197.1 → 849.1 s | 29.0% | 6.84× | 3.67× |

Incremental peak RSS (excluding the already-loaded counts matrix and
interpreter) falls by 68.6%, 73.7% and 68.5% respectively.

The end-to-end gain at the largest tier is diluted by the unchanged neighbour
search: 660.8 s of the candidate's 849.1 s (77.8%) is neighbour search and
scoring. The modification itself targets the embedding stage, which remains
6.84× faster.

All 12 matched pairs have bitwise-identical observed doublet scores (maximum
absolute error `0.0`), identical predictions, simulated parents and HVG sets,
and manifold coordinates agreeing to ≤ `2.4e-11`.

## 2. Environment

- Scheduler: SGE 8.1.9, `all.q`; single slot, 150G memory reservation.
- Node: `icloud-hnode01`, Intel Xeon Gold 5120 @ 2.20 GHz, CentOS 7.4, glibc 2.17.
- Threads: `OPENBLAS/OMP/MKL/NUMBA=1`, `scanpy.settings.n_jobs=1`.
- Python 3.13.5; scanpy 1.14.0.dev0; numpy 2.2.6; scipy 1.16.3;
  scikit-learn 1.7.2; numba 0.63.0; llvmlite 0.46.0; anndata 0.14.0;
  pandas 2.3.2; h5py 3.14.0; pynndescent 0.8.0; umap-learn 0.6.0; zarr 3.4.2.
- Dependencies were pinned to manylinux2014 builds because the cluster runs
  glibc 2.17; both variants share the same environment.

## 3. Data

- Dataset: **Tabula Sapiens — Lymph_Node** (CELLxGENE), 4,086,623,268 B h5ad.
  - <https://datasets.cellxgene.cziscience.com/6dd28080-1d36-4905-8b44-a9954a4438a2.h5ad>
  - MD5 `5ce1fe0f64a1b0580bd9c1909cedf9df`
  - SHA-256 `b251738b269cf6f2c29ee81375634a633b377375cec501c6a6bafdad230dcba1`
  - DOI `10.1126/science.abl4896` (*Science* 376, 6594, 2022)
  - The CELLxGENE/figshare APIs return no SPDX license field; data are used
    under the Tabula Sapiens data release policy.
- Counts: integer UMI from `raw.X`, 60,606 genes, 129,062 cells. Tiers are
  nested random cell subsets (`numpy.random.default_rng(0)`), genes unchanged:
  - small: 3,000 cells, nnz 7,479,474, counts SHA-256 `e90189fd…`
  - medium: 30,000 cells, nnz 75,058,161, counts SHA-256 `bccc0c5d…`
  - large: 129,062 cells, nnz 322,710,450, counts SHA-256 `b42f1844…`
- Both variants read the same `.npz`; every worker verifies its SHA-256.

## 4. Method

- Fresh process per measurement; imports and counts loading excluded from the
  timing; warmup covers both neighbour backends.
- Parameters: `sim_doublet_ratio=2`, `expected_doublet_rate=0.1`,
  `n_prin_comps=30`, `use_approx_neighbors=None`, Scanpy defaults otherwise.
- Memory: `/proc/self/clear_refs` reset, then kernel `VmHWM`, cross-checked with
  2 ms `VmRSS` sampling.
- Ordering: within a tier, variants alternate AB/BA by `(seed + repeat) % 2`;
  both variants run on the same node with identical environment.

## 5. Reproduction

The runner is [`hpc_bench.py`](hpc_bench.py); the aggregated measurements and
protocol are in [`hpc_results.json`](hpc_results.json). After downloading the
h5ad above and preparing tiers:

```bash
python hpc_bench.py prepare --input ts-lymph-node.h5ad --output data/prepared \
  --meta meta-lymph-node.json --sizes 3000 30000 all
python hpc_bench.py run --baseline /path/to/scanpy-b9628ff \
  --candidate /path/to/scanpy-e3f97d77 --tier-dir data/prepared \
  --output results/hpc --seeds 0 1 --repeats 2
```

Caveats: one real dataset with nested cell subsampling; shared queue so
neighbour-search timings fluctuate; peak RSS includes unchanged preprocessing
and the input matrix.
