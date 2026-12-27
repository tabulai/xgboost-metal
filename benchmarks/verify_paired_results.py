"""Recompute timing summaries from archived paired Metal measurements."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_elapsed(name, timings, arm):
    # These intervals share boundaries. Check each trial before comparing
    # medians, since the median of the sum can differ from the sum of medians.
    steps = ("fit", "first") if "repeat_array" in timings else ("prepare", "fit", "query", "first")
    require(all(k in timings for k in steps), f"Missing stage for {name}")
    parts = [timings[k]["samples_ms"][arm] for k in steps]
    for cycle, samples in enumerate(timings["end_to_end"]["samples_ms"][arm]):
        for trial, elapsed in enumerate(samples):
            total = math.fsum(stage[cycle][trial] for stage in parts)
            require(math.isclose(total, elapsed, rel_tol=1e-12, abs_tol=1e-9),
                    f"Inconsistent elapsed time for {name} {arm} cycle {cycle} trial {trial}")


def verify_startup(path, record):
    reference = json.loads(path.with_name("paired-100.json").read_text())["manifest"]["builds"]
    require(record["native_sha256"] == {arm: build["native_sha256"] for arm, build in reference.items()},
            "Startup and training runs used different libraries")
    require(record["cases"].keys() == {"core", "wrapper"}, "Missing startup case")
    print(path.name)
    for name, case in sorted(record["cases"].items()):
        for key in ("model_ubj_sha256", "prediction_sha256"):
            require(len(bytes.fromhex(case[key])) == 32, f"Invalid {name} {key}")
        require(case["samples_ms"].keys() == reference.keys(), f"Missing build for {name}")
        for arm, samples in sorted(case["samples_ms"].items()):
            imports = samples["import_xgboost"]
            totals = samples["through_first_prediction"]
            require(len(imports) == len(totals) == 10, f"Wrong startup sample count for {name} {arm}")
            require(all(0 < i < t and math.isfinite(t) for i, t in zip(imports, totals)),
                    f"Invalid startup measurements for {name} {arm}")
            print(f"  {name} {arm}  import {statistics.median(imports):.1f} ms, "
                  f"through prediction {statistics.median(totals):.1f} ms")


def verify(path):
    record = json.loads(path.read_text())
    if path.name == "startup.json":
        return verify_startup(path, record)
    manifest = record["manifest"]
    results = record["results"]
    cycles, repeats = manifest["cycles"], manifest["repeats"]
    require(cycles > 0 and cycles % 2 == 0 and repeats > 0, "Invalid sample counts")
    require(set(manifest["cases"]) == results["cases"].keys(), "Workload list changed")
    arms = {"baseline", "candidate"}
    require(manifest["builds"].keys() == results["versions"].keys() == arms, "Missing build")
    for arm, build in manifest["builds"].items():
        info = results["versions"][arm]["build_info"]
        require(info["USE_METAL"] and not info["DEBUG"], f"Expected Release Metal build for {arm}")
        files = json.dumps(build["files"], sort_keys=True).encode()
        require(hashlib.sha256(files).hexdigest() == build["source_sha256"], f"Bad {arm} source manifest")

    for name, profiles in record.get("profile_samples", {}).items():
        require(name in results["cases"] and profiles.keys() == arms, f"Unexpected profiles for {name}")
        for arm, groups in profiles.items():
            require(len(groups) == cycles and all(len(g) == repeats for g in groups),
                    f"Wrong profile count for {name} {arm}")
            for group in groups:
                for profile in group:
                    require(profile["command_buffers"] > 0 and profile["gpu_tree"] in (0, 1),
                            f"Invalid command count or tree mode for {name} {arm}")
                    times = profile["gpu_seconds"]
                    require(times and all(math.isfinite(t) and t >= 0 for t in times.values()),
                            f"Invalid GPU time for {name} {arm}")

    stages = {}
    for name, case in results["cases"].items():
        if "processes" in case:
            require(case["processes"].keys() == arms, f"Missing process data for {name}")
            for arm, processes in case["processes"].items():
                require(len(processes) == cycles, f"Incorrect process count for {name} {arm}")
                for process in processes:
                    require(process["peak_rss_bytes"] > 0, f"Invalid peak RSS for {name} {arm}")
                    if "import_xgboost_ms" in process:
                        elapsed = process["import_xgboost_ms"]
                        require(math.isfinite(elapsed) and elapsed > 0, f"Invalid import time for {name} {arm}")
                    if "get_data_repeat" in case["timings"]:
                        require(isinstance(process["scipy_sparse_loaded_before_export"], bool),
                                f"Missing SciPy import state for {name} {arm}")
                    if "interactions" in case["timings"]:
                        require(0 <= process["interaction_max_scaled_error"] <= 1,
                                f"Interaction tolerance exceeded for {name} {arm}")
                        reference = case["interaction_reference"]
                        require(len(bytes.fromhex(reference["c_order_sha256"])) == 32,
                                f"Invalid interaction reference for {name}")
                    for key in ("load_1min_before", "load_1min_after"):
                        value = process[key]
                        require(math.isfinite(value) and value >= 0, f"Invalid system load for {name} {arm}")
        for field in ("model_ubj_sha256", "model_json_sha256", "history_sha256"):
            require(len(bytes.fromhex(case[field])) == 32, f"Invalid {name} {field}")
        require(len(bytes.fromhex(case["prediction"]["c_order_sha256"])) == 32, f"Invalid {name} prediction hash")
        require({"fit", "first", "end_to_end"} <= case["timings"].keys(), f"Missing timing for {name}")
        for step, timing in case["timings"].items():
            key = f"{name} {step}"
            groups = timing["samples_ms"]
            require(groups.keys() == arms, f"Missing samples for {key}")
            for arm, rows in groups.items():
                require(len(rows) == cycles and all(len(r) == repeats for r in rows), f"Wrong counts for {key}")
                values = [ms for row in rows for ms in row]
                require(all(math.isfinite(v) and v > 0 for v in values), f"Invalid sample for {key}")
                stats = dict(count=len(values), minimum=min(values), maximum=max(values), median=statistics.median(values))
                require(stats == timing["ms"][arm], f"Incorrect {arm} summary for {key}")
            pairs = [statistics.median(a) / statistics.median(b)
                     for a, b in zip(groups["baseline"], groups["candidate"])]
            require(pairs == timing["paired_speedups"], f"Incorrect paired ratios for {key}")
            ratio = timing["ms"]["baseline"]["median"] / timing["ms"]["candidate"]["median"]
            require(ratio == timing["speedup"], f"Incorrect speedup for {key}")
            stages.setdefault(step, []).append(ratio)
        for arm in arms:
            verify_elapsed(name, case["timings"], arm)

    require(results["speedups"].keys() == stages.keys(), "Stage list changed")
    print(f"{path.name}  {len(results['cases'])} workloads, {cycles * repeats} runs per build")
    for step, ratios in sorted(stages.items()):
        summary = results["speedups"][step]
        expected = dict(count=len(ratios), faster=sum(r > 1 for r in ratios),
                        minimum=min(ratios), maximum=max(ratios), median=statistics.median(ratios),
                        geomean=statistics.geometric_mean(ratios))
        require(all(math.isclose(summary[k], v, rel_tol=1e-12) for k, v in expected.items()),
                f"Incorrect aggregate for {step}")
        saved = 100 * (1 - 1 / expected["median"])
        target = sum(r >= 1.30 for r in ratios)
        print(f"  {step:20s} median {expected['median']:.3f}x, time saved {saved:.1f}%, "
              f"faster in {expected['faster']}/{len(ratios)}, at least 1.30x in {target}/{len(ratios)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", type=Path)
    results = Path(__file__).with_name("results")
    files = parser.parse_args().archives or sorted([*results.glob("*/paired-*.json"), *results.glob("*/startup.json")])
    require(files, "No paired results found")
    for archive in files:
        verify(archive)
