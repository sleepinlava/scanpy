"""Real-data HPC benchmark: Scanpy baseline vs sparse-Scrublet-PCA candidate.

Layout on the cluster::

    scrublet-bench/
      bench.py
      data/raw/<dataset>.h5ad
      data/prepared/<tier>/{counts.npz,meta.json}
      results/<run>.json

Modes::

    python bench.py prepare --input RAW --tier-dir DIR --sizes 3000 30000 all
    python bench.py worker --job '<json>'
    python bench.py run --baseline DIR --candidate DIR --tier-dir DIR \
        --output DIR --seeds 0 1 --repeats 2
    python bench.py summarize --output DIR

A worker is always a fresh process.  The measured call excludes imports and
matrix loading; BLAS/OpenMP/Numba and Scanpy neighbour jobs are fixed to one.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
from scipy import sparse

THREADS = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def matrix_digest(matrix) -> str:
    matrix = matrix.tocsr(copy=True)
    matrix.sum_duplicates()
    matrix.sort_indices()
    digest = hashlib.sha256()
    for array, dtype in [
        (matrix.shape, "<i8"),
        (matrix.indptr, "<i8"),
        (matrix.indices, "<i8"),
        (matrix.data, "<f8"),
    ]:
        digest.update(np.asarray(array, dtype=dtype).tobytes())
    return digest.hexdigest()


def status_field(name: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(name):
            return int(line.split()[1]) * 1024
    raise KeyError(name)


def rss_mib() -> float:
    return status_field("VmRSS:") / 1024**2


def clear_peak_rss() -> bool:
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        return False
    return True


# --------------------------------------------------------------------------
# data preparation
# --------------------------------------------------------------------------


def prepare(args) -> None:
    import anndata as ad

    source = Path(args.input)
    target = Path(args.output)
    target.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path(args.meta).read_text()) if args.meta else {}

    print(f"reading {source} ({source.stat().st_size / 1024**3:.2f} GiB)", flush=True)
    adata = ad.read_h5ad(source)
    candidates = [("X", adata.X)]
    if adata.raw is not None:
        candidates.append(("raw.X", adata.raw.X))
    for key in ("counts", "raw_counts"):
        if key in adata.layers:
            candidates.append((f"layers[{key}]", adata.layers[key]))
    x, matrix_source = None, None
    for name, matrix in candidates:
        matrix = sparse.csr_matrix(matrix) if not sparse.issparse(matrix) else matrix.tocsr()  # noqa: TID251
        data = matrix.data
        if data.size and np.all(data == np.rint(data)) and data.min() >= 0:
            x, matrix_source = matrix, name
            break
    if x is None:
        raise SystemExit("no integer-valued count matrix found in X/raw/layers")
    data = x.data
    print(
        f"matrix={matrix_source} shape={x.shape} nnz={x.nnz} dtype={data.dtype} "
        f"max={data.max() if data.size else 0}",
        flush=True,
    )

    n = x.shape[0]
    stages = []
    for label, size in args.sizes:
        size = n if size in (None, "all") else min(int(size), n)
        if size == n:
            cell_idx = np.arange(n)
        else:
            rng = np.random.default_rng(0)
            cell_idx = np.sort(rng.choice(n, size, replace=False))
        sub = x[cell_idx]
        out = target / label
        out.mkdir(parents=True, exist_ok=True)
        npz = out / "counts.npz"
        sparse.save_npz(npz, sub, compressed=False)
        record = dict(
            tier=label,
            cells=int(sub.shape[0]),
            genes=int(sub.shape[1]),
            nnz=int(sub.nnz),
            dtype=str(sub.dtype),
            counts_sha256=sha256_file(npz),
            counts_file_bytes=npz.stat().st_size,
            cell_selection="all cells"
            if size == n
            else f"random subset seed=0 sorted, {size}/{n}",
            matrix_source=matrix_source,
            source=str(meta.get("source_url", source.name)),
            source_dataset=meta.get("dataset", source.stem),
            source_doi=meta.get("doi"),
            license=meta.get("license"),
            source_file_sha256=sha256_file(source),
            full_shape=[n, int(x.shape[1])],
        )
        (out / "meta.json").write_text(json.dumps(record, indent=2) + "\n")
        stages.append(record)
        print(
            f"wrote {out} cells={record['cells']} genes={record['genes']} "
            f"nnz={record['nnz']} GiB={record['counts_file_bytes'] / 1024**3:.2f}",
            flush=True,
        )
        del sub
        gc.collect()
    (target / "tiers.json").write_text(json.dumps(stages, indent=2) + "\n")


# --------------------------------------------------------------------------
# worker
# --------------------------------------------------------------------------


def instrument():
    """Patch Scrublet pipeline stages to time the embedding stage."""
    import scanpy.preprocessing._scrublet as scrublet_module
    from scanpy.neighbors import Neighbors
    from scanpy.preprocessing._scrublet import Scrublet, core, pipeline

    captured: dict = {}
    timings: dict = {}
    peak_state = {"embedding": 0.0}
    begin = [None]
    originals = dict(
        set_manifold=Scrublet.set_manifold,
        neighbors=core._get_indices_distances_from_sparse_matrix,
        pca=pipeline.pca,
        preprocess=scrublet_module._preprocess_and_simulate,
        transformer=Neighbors._handle_transformer,
        score=Scrublet.calculate_doublet_scores,
        zscore=pipeline.zscore,
        mean_center=pipeline.mean_center,
        normalize_variance=pipeline.normalize_variance,
    )

    def preprocess(*a, **kw):
        result = originals["preprocess"](*a, **kw)
        captured["preprocessed_genes"] = result[0].var_names.to_numpy(dtype=str)
        captured["preprocessed_digest"] = matrix_digest(result[0].X)
        return result

    def pca(self, *a, **kw):
        if begin[0] is None:
            begin[0] = time.perf_counter()
        input_nnz = {"obs": int(self._counts_obs_norm.nnz), "sim": int(self._counts_sim_norm.nnz)}
        start = time.perf_counter()
        originals["pca"](self, *a, **kw)
        timings["pca_seconds"] = time.perf_counter() - start
        timings["embedding_seconds"] = time.perf_counter() - begin[0]
        peak_state["embedding"] = max(peak_state["embedding"], rss_mib())
        captured["pca_input_nnz"] = input_nnz
        captured["pca_input_format"] = type(self._counts_obs_norm).__name__

    def reducer(name):
        original = originals[name]

        def wrapped(self, *a, **kw):
            if begin[0] is None:
                begin[0] = time.perf_counter()
            start = time.perf_counter()
            original(self, *a, **kw)
            timings.setdefault("preprocess_seconds", 0.0)
            timings["preprocess_seconds"] += time.perf_counter() - start
            peak_state["embedding"] = max(peak_state.get("embedding", 0.0), rss_mib())

        return wrapped

    def score(self, *a, **kw):
        start = time.perf_counter()
        result = originals["score"](self, *a, **kw)
        timings["neighbors_and_scoring_seconds"] = time.perf_counter() - start
        peak_state["neighbors"] = max(peak_state.get("neighbors", 0.0), rss_mib())
        return result

    def set_manifold(self, obs, sim):
        originals["set_manifold"](self, obs, sim)
        captured["manifold_obs"] = np.asarray(obs)
        captured["manifold_sim"] = np.asarray(sim)

    def neighbors(*a, **kw):
        result = originals["neighbors"](*a, **kw)
        captured["neighbors"] = np.asarray(result[0])
        return result

    def transformer(*a, **kw):
        result = originals["transformer"](*a, **kw)
        captured["backend"] = type(result[1]).__module__ + "." + type(result[1]).__name__
        return result

    Scrublet.set_manifold = set_manifold
    Scrublet.calculate_doublet_scores = score
    core._get_indices_distances_from_sparse_matrix = neighbors
    scrublet_module._preprocess_and_simulate = preprocess
    Neighbors._handle_transformer = transformer
    pipeline.pca = pca
    for name in ["zscore", "mean_center", "normalize_variance"]:
        setattr(pipeline, name, reducer(name))
    return captured, timings, peak_state, begin


def worker(job: dict) -> None:
    import anndata as ad
    import scanpy as sc
    from threadpoolctl import threadpool_info, threadpool_limits

    source = Path(job["source"]).resolve()
    if not Path(sc.__file__).resolve().is_relative_to(source / "src"):
        raise SystemExit(f"imported {sc.__file__} outside {source}")

    tier_dir = Path(job["tier_dir"])
    meta = json.loads((tier_dir / "meta.json").read_text())
    counts = sparse.load_npz(tier_dir / "counts.npz").tocsr()
    if sha256_file(tier_dir / "counts.npz") != meta["counts_sha256"]:
        raise SystemExit("counts checksum mismatch")

    captured, timings, peak_state, begin = instrument()
    sc.settings.verbosity = 0
    sc.settings.n_jobs = THREADS

    def run(matrix, seed: int, *, approx=None):
        adata = ad.AnnData(matrix.copy())
        sc.pp.scrublet(
            adata,
            rng=seed,
            expected_doublet_rate=0.1,
            sim_doublet_ratio=2,
            n_prin_comps=30,
            verbose=False,
            use_approx_neighbors=True if approx else None,
        )
        return adata

    warm = sparse.csr_matrix(
        np.random.default_rng(42).poisson(1.0, (120, 400)).astype(counts.dtype)
    )
    with threadpool_limits(limits=THREADS), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        run(warm, 999, approx=True)
        run(warm, 999)
        warm_seconds = time.perf_counter() - t0
        del warm

        captured.clear()
        timings.clear()
        peak_state.clear()
        begin[0] = None
        gc.collect()
        cleared = clear_peak_rss()
        rss_start = rss_mib()
        peak = [rss_start]
        stop = threading.Event()

        def monitor():
            while not stop.wait(0.002):
                value = rss_mib()
                peak[0] = max(peak[0], value)

        thread = threading.Thread(target=monitor)
        thread.start()
        start = time.perf_counter()
        try:
            model = run(counts, job["seed"])
            elapsed = time.perf_counter() - start
            peak[0] = max(peak[0], rss_mib())
        finally:
            stop.set()
            thread.join()
        pools = [
            {k: p.get(k) for k in ["internal_api", "prefix", "num_threads", "version"]}
            for p in threadpool_info()
        ]

    hwm = status_field("VmHWM:") if cleared else peak[0]
    scores = model.obs["doublet_score"].to_numpy()
    predictions = (
        model.obs["predicted_doublet"].fillna(False).to_numpy(dtype=bool)
        if "predicted_doublet" in model.obs
        else np.empty(0, bool)
    )
    uns = model.uns["scrublet"]
    record = dict(
        **job,
        seconds=elapsed,
        warmup_seconds=warm_seconds,
        peak_rss_mib=max(peak[0], hwm) if cleared else peak[0],
        sampled_peak_rss_mib=peak[0],
        vmhwm_mib=hwm,
        rss_start_mib=rss_start,
        incremental_rss_mib=(max(peak[0], hwm) if cleared else peak[0]) - rss_start,
        embedding_seconds=timings.get("embedding_seconds"),
        preprocess_seconds=timings.get("preprocess_seconds"),
        pca_seconds=timings.get("pca_seconds"),
        neighbors_and_scoring_seconds=timings.get("neighbors_and_scoring_seconds"),
        phase_peak_rss_mib=dict(peak_state),
        cells=int(counts.shape[0]),
        genes=int(counts.shape[1]),
        input_nnz=int(counts.nnz),
        selected_genes=len(captured.get("preprocessed_genes", [])),
        pca_input_format=captured.get("pca_input_format"),
        pca_input_nnz=captured.get("pca_input_nnz"),
        backend=captured.get("backend"),
        threshold=float(uns["threshold"]) if uns.get("threshold") is not None else None,
        predicted_doublets=int(predictions.sum()),
        scores_sha256=hashlib.sha256(scores.tobytes()).hexdigest(),
        predictions_sha256=hashlib.sha256(predictions.tobytes()).hexdigest(),
        preprocessed_digest=captured.get("preprocessed_digest"),
        thread_pools=pools,
        warnings=sorted({str(w.message) for w in caught}),
        versions={
            p: __import__("importlib.metadata", fromlist=["version"]).version(p)
            for p in [
                "scanpy",
                "numpy",
                "scipy",
                "scikit-learn",
                "numba",
                "pynndescent",
                "anndata",
                "threadpoolctl",
            ]
        },
        python=sys.version,
        host=platform.node(),
        cpu=next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
    )
    output = Path(job["output"])
    np.savez_compressed(
        output.with_suffix(".npz"),
        scores=scores,
        sim_scores=np.asarray(uns["doublet_scores_sim"], dtype=float),
        predictions=predictions,
        parents=np.asarray(uns["doublet_parents"]),
        genes=np.asarray(captured.get("preprocessed_genes", []), dtype=str),
        manifold_obs=np.asarray(captured["manifold_obs"], dtype=float),
        manifold_sim=np.asarray(captured["manifold_sim"], dtype=float),
        neighbors=np.asarray(captured["neighbors"]),
    )
    output.write_text(json.dumps(record, indent=2) + "\n")
    print(
        json.dumps({
            k: record[k]
            for k in [
                "variant",
                "tier",
                "seed",
                "repeat",
                "seconds",
                "peak_rss_mib",
                "pca_seconds",
                "selected_genes",
                "backend",
            ]
        }),
        flush=True,
    )


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------


def run(args) -> None:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    baseline = Path(args.baseline).resolve()
    candidate = Path(args.candidate).resolve()
    tiers = [p.name for p in Path(args.tier_dir).iterdir() if (p / "meta.json").exists()]
    tiers = sorted(tiers, key=lambda t: json.loads((Path(args.tier_dir) / t / "meta.json").read_text())["cells"])
    if args.tiers:
        tiers = args.tiers
    protocol = dict(
        baseline_commit=args.baseline_commit,
        candidate_commit=args.candidate_commit,
        baseline_files={p.name: sha256_file(p) for p in (baseline / "src/scanpy/preprocessing/_scrublet").glob("*.py")},
        candidate_files={p.name: sha256_file(p) for p in (candidate / "src/scanpy/preprocessing/_scrublet").glob("*.py")},
        runner_sha256=sha256_file(Path(__file__)),
        seeds=args.seeds,
        repeats=args.repeats,
        threads=THREADS,
        timing="fresh process; imports and counts loading excluded; one dtype-matched warmup",
        memory="VmHWM (kernel high-water mark) after clear_refs reset, plus 2 ms VmRSS sampling",
        tiers={
            t: json.loads((Path(args.tier_dir) / t / "meta.json").read_text())
            for t in tiers
        },
    )
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise SystemExit("protocol changed; use a new output directory")
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")

    for tier in tiers:
        for seed in args.seeds:
            for repeat in range(args.repeats):
                variants = ["scanpy-baseline", "scanpy-candidate"]
                if (seed + repeat) % 2:
                    variants.reverse()
                for variant in variants:
                    source = baseline if variant == "scanpy-baseline" else candidate
                    target = output / f"run-{tier}-{seed}-{repeat}-{variant}.json"
                    if target.exists():
                        continue
                    job = dict(
                        tier=tier,
                        seed=seed,
                        repeat=repeat,
                        variant=variant,
                        source=str(source),
                        tier_dir=str(Path(args.tier_dir) / tier),
                        output=str(target),
                    )
                    env = dict(
                        os.environ,
                        OPENBLAS_NUM_THREADS=str(THREADS),
                        OMP_NUM_THREADS=str(THREADS),
                        MKL_NUM_THREADS=str(THREADS),
                        NUMBA_NUM_THREADS=str(THREADS),
                        MPLCONFIGDIR="/tmp/scrublet-mpl",
                        NUMBA_CACHE_DIR="/tmp/scrublet-numba",
                        PYTHONHASHSEED="0",
                        PYTHONPATH=str(source / "src"),
                    )
                    subprocess.run(
                        [sys.executable, str(Path(__file__).resolve()), "worker", "--job", json.dumps(job)],
                        env=env,
                        check=True,
                    )
    summarize(args)


def summarize(args) -> None:
    output = Path(args.output)
    records = [json.loads(p.read_text()) for p in sorted(output.glob("run-*.json"))]
    summaries = []
    for tier in sorted({r["tier"] for r in records}):
        for variant in ["scanpy-baseline", "scanpy-candidate"]:
            group = [r for r in records if r["tier"] == tier and r["variant"] == variant]
            if not group:
                continue
            summaries.append({
                "tier": tier,
                "variant": variant,
                "runs": len(group),
                "cells": group[0]["cells"],
                "selected_genes": group[0]["selected_genes"],
                **{
                    key: statistics.median(r[key] for r in group)
                    for key in [
                        "seconds",
                        "peak_rss_mib",
                        "incremental_rss_mib",
                        "embedding_seconds",
                        "preprocess_seconds",
                        "pca_seconds",
                        "neighbors_and_scoring_seconds",
                    ]
                },
            })
    paired = []
    for old in records:
        if old["variant"] != "scanpy-baseline":
            continue
        match = [
            r
            for r in records
            if r["variant"] == "scanpy-candidate"
            and (r["tier"], r["seed"], r["repeat"]) == (old["tier"], old["seed"], old["repeat"])
        ]
        if not match:
            continue
        new = match[0]
        a = np.load(Path(old["output"]).with_suffix(".npz"))
        b = np.load(Path(new["output"]).with_suffix(".npz"))
        paired.append({
            "tier": old["tier"],
            "seed": old["seed"],
            "repeat": old["repeat"],
            "speedup": old["seconds"] / new["seconds"],
            "embedding_speedup": old["embedding_seconds"] / new["embedding_seconds"],
            "pca_speedup": old["pca_seconds"] / new["pca_seconds"],
            "rss_reduction": 1 - new["peak_rss_mib"] / old["peak_rss_mib"],
            "genes_identical": bool(np.array_equal(a["genes"], b["genes"])),
            "parents_identical": bool(np.array_equal(a["parents"], b["parents"])),
            "predictions_identical": bool(np.array_equal(a["predictions"], b["predictions"])),
            "scores_max_abs_error": float(np.nanmax(np.abs(a["scores"] - b["scores"]))),
            "manifold_obs_max_abs_error": float(np.nanmax(np.abs(a["manifold_obs"] - b["manifold_obs"]))),
            "manifold_sim_max_abs_error": float(np.nanmax(np.abs(a["manifold_sim"] - b["manifold_sim"]))),
            "changed_scores": int(np.sum(a["scores"] != b["scores"])),
        })
    result = dict(
        environment=records[0]["versions"] if records else {},
        protocol=json.loads((output / "protocol.json").read_text()),
        summary=summaries,
        paired=paired,
        runs=records,
    )
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--meta", type=Path)
    p.add_argument("--sizes", nargs="+", default=["3000", "30000", "all"])
    p.set_defaults(func=prepare)

    w = sub.add_parser("worker")
    w.add_argument("--job", required=True)
    w.set_defaults(func=lambda a: worker(json.loads(a.job)))

    r = sub.add_parser("run")
    r.add_argument("--baseline", type=Path, required=True)
    r.add_argument("--candidate", type=Path, required=True)
    r.add_argument("--tier-dir", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    r.add_argument("--repeats", type=int, default=2)
    r.add_argument("--tiers", nargs="+")
    r.add_argument("--baseline-commit", default="b9628ff")
    r.add_argument("--candidate-commit", default="HEAD")
    r.set_defaults(func=run)

    s = sub.add_parser("summarize")
    s.add_argument("--output", type=Path, required=True)
    s.set_defaults(func=summarize)

    args = parser.parse_args()
    if args.mode == "prepare":
        args.sizes = [
            ("small", 3000) if s == "3000" else ("medium", 30000) if s == "30000" else ("large", None)
            for s in args.sizes
        ]
    args.func(args)


if __name__ == "__main__":
    main()
