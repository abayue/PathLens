"""Rerun the 45 controlled Viettel trials from Section 5.3."""

import argparse
import hashlib
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys
import sysconfig
from datetime import datetime, timezone

from io_helpers import read_json, save_json, write_csv


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
FROZEN = EXPERIMENTS / "frozen"
SEED = 20261202
ROUNDS = 3
RATES = {"typical": 1071, "historical_peak": 66187, "twice_peak": 132374}
METRICS = (
    "actual_input_per_second", "actual_output_per_second", "p50_ms", "p95_ms",
    "p99_ms", "labeled_alert_latency_samples", "alerts_after_window",
    "cpu_mean_percent", "rss_mean_mib", "rss_sampled_peak_mib",
    "dropped", "drop_percent", "backlog_at_deadline", "drain_seconds",
)


def physical_core(cpu):
    topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    return tuple((topology / name).read_text().strip() for name in ("physical_package_id", "core_id"))


def cpus(requested):
    allowed = sorted(os.sched_getaffinity(0))
    if requested:
        a, b = requested
        if {a, b} <= set(allowed) and physical_core(a) != physical_core(b):
            return a, b
        raise ValueError("Select two available logical CPUs on different physical cores")
    first = 2 if 2 in allowed else allowed[0]
    rest = ([3] if 3 in allowed else []) + allowed
    for cpu in rest:
        if physical_core(first) != physical_core(cpu):
            return first, cpu
    raise ValueError("E7 requires two available physical cores")


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def prepare_engine(engine):
    shutil.copytree(FROZEN / "pathlens-release-20261030", engine, dirs_exist_ok=True)
    subprocess.run([sys.executable, str(engine / "build.py")], check=True)
    comparison = FROZEN / "pathtree-new-tests-20261028/frozen/comparison_vf.cpp"
    subprocess.run([sys.executable, str(EXPERIMENTS / "build_baseline.py"), str(comparison), str(engine)], check=True)
    includes = subprocess.check_output([sys.executable, "-m", "pybind11", "--includes"], text=True).split()
    output = engine / ("paper_normalize" + sysconfig.get_config_var("EXT_SUFFIX"))
    subprocess.run(
        ["c++", "-O3", "-std=c++17", "-shared", "-fPIC", *includes, str(HERE / "paper_normalize.cpp"), "-o", str(output)],
        check=True,
    )


def import_measure():
    sys.path.insert(0, str(EXPERIMENTS))
    import measure
    return measure


def check_input(measure):
    from inputs import DATASET, CASE

    archived = read_json(DATASET / "verified-input.json")
    source = DATASET / f"{CASE}.tsv.gz"
    if digest(source) != archived["compressed_event_sha256"]:
        raise ValueError("Viettel replay archive checksum does not match the 237 receipt")
    rows, selected = measure.select_input()
    checksum = hashlib.sha256()
    for row in rows:
        checksum.update(row)
    start, end = (datetime.fromisoformat(archived[key]).timestamp() for key in ("window_start_utc", "window_end_utc"))
    if (
        len(rows) != archived["window_announcements"]
        or checksum.hexdigest() != archived["window_raw_sha256"]
        or (selected["window_start_utc_epoch"], selected["window_end_utc_epoch"]) != (start, end)
        or selected["rates"] != RATES
        or selected["rates"] != archived["rates"]
        or selected["queue_capacity"] != archived["runtime_inputs"]["queue_capacity"]
        or selected["controlled_seconds"] != archived["runtime_inputs"]["measure_seconds"]
    ):
        raise ValueError("The selected replay window does not match the 237 receipt")
    return selected


def emit_state(out, state, total, **details):
    save_json(out / "state.json", {
        "state": state, "utc": datetime.now(timezone.utc).isoformat(), "total": total, **details,
    })


def run_worker(out, detector_cpu, method, level, rate, seconds):
    (out / "load").mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["taskset", "-c", str(detector_cpu), sys.executable, str(Path(__file__)),
         "worker", str(out), method, level, str(rate), str(seconds)],
        check=True,
    )


def validated_trial(out, round_number, method, level):
    import csv

    stem = out / "load" / f"{level}__{method}"
    row = read_json(stem.with_suffix(".json"))
    with stem.with_name(stem.name + "_resources.csv").open(encoding="utf-8-sig", newline="") as stream:
        series = list(csv.DictReader(stream))
    rate = RATES[level]
    if (
        row["seconds"] != 60 or row["target_announcements_per_second"] != rate
        or len(series) < 55 or row["parity_mismatches"] != 0
        or row["arrivals_attempted"] != row["accepted"] + row["dropped"]
        or row["accepted"] != row["completed_in_window"] + row["backlog_at_deadline"]
        or row["labeled_alert_latency_samples"] == 0
        or abs(row["actual_input_per_second"] - rate) > rate * 0.01
    ):
        raise ValueError(f"Failed checks for round {round_number} {method} {level}")
    sample_times = [float(sample["run_seconds"]) for sample in series]
    if sample_times != sorted(set(sample_times)) or sample_times[-1] > 60:
        raise ValueError(f"Invalid resource sample times for round {round_number} {method} {level}")
    cpu = [float(sample["cpu_percent"]) for sample in series]
    rss = [float(sample["rss_mib"]) for sample in series]
    return {
        "round": round_number, **row, "resource_samples": len(series),
        "cpu_mean_percent": statistics.mean(cpu), "rss_mean_mib": statistics.mean(rss),
        "rss_sampled_peak_mib": max(rss),
        "alerts_after_window": row["true_alerts_processed"] - row["labeled_alert_latency_samples"],
        "drop_percent": 100 * row["dropped"] / row["arrivals_attempted"],
    }


def summarize(trials, methods):
    groups = []
    for level, rate in RATES.items():
        for method in methods:
            group = [trial for trial in trials if trial["method"] == method and trial["level"] == level]
            if len(group) != ROUNDS:
                raise ValueError(f"Wrong repeat count for {method} {level}")
            summary = {"method": method, "level": level, "target_announcements_per_second": rate, "repeats": len(group)}
            for key in METRICS:
                values = [trial[key] for trial in group]
                summary.update({f"{key}_median": statistics.median(values),
                                f"{key}_min": min(values), f"{key}_max": max(values)})
            groups.append(summary)
    return groups


def run_all(args):
    out = args.out.resolve()
    (out / "results").mkdir(parents=True, exist_ok=True)
    engine = out / "detector"
    detector_cpu, producer_cpu = cpus(args.cpus)
    os.environ.update(
        PATHLENS_INPUTS=str(args.data_dir.resolve()), PATHLENS_ENGINE=str(engine),
        PATHLENS_DETECTOR_CPU=str(detector_cpu), PATHLENS_PRODUCER_CPU=str(producer_cpu),
        PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
    )
    measure = import_measure()
    from inputs import METHODS

    total = ROUNDS * len(METHODS) * len(RATES)
    try:
        selected = check_input(measure)
        config = {
            "input": selected, "rounds": ROUNDS, "seed": SEED, "python": sys.version,
            "machine": platform.node(), "platform": platform.platform(),
            "source_sha256": {
                str(path.relative_to(EXPERIMENTS)): digest(path)
                for path in (
                    Path(__file__), HERE / "inputs.py", HERE / "measure.py", HERE / "paper_normalize.cpp", HERE / "route_server_asns.json",
                    FROZEN / "pathlens-release-20261030/model.json", FROZEN / "pathlens-release-20261030/config.json",
                    FROZEN / "pathlens-release-20261030/engine.cpp",
                    FROZEN / "pathtree-new-tests-20261028/frozen/original_pathprob.py",
                    FROZEN / "pathtree-new-tests-20261028/frozen/comparison_vf.cpp",
                )
            },
        }
        manifest = out / "manifest.json"
        if manifest.is_file() and read_json(manifest) != config:
            raise ValueError("Trial settings changed. Use a new output directory")
        save_json(manifest, config)
        save_json(out / "input.json", selected)
        prepare_engine(engine)
        emit_state(out, "pilot", total, completed=0)
        for method, rate in (("PathLens", RATES["twice_peak"]), ("PathProb", RATES["typical"])):
            run_worker(out / "pilot", detector_cpu, method, "pilot", rate, 3)
        if args.pilot_only:
            emit_state(out, "pilot_complete", total, completed=0)
            return
        trials = []
        rng = random.Random(SEED)
        for round_number in range(1, ROUNDS + 1):
            directory = out / "results" / f"round_{round_number}"
            pairs = [(method, level) for method in METHODS for level in RATES]
            rng.shuffle(pairs)
            for method, level in pairs:
                stem = directory / "load" / f"{level}__{method}"
                emit_state(out, "running", total, completed=len(trials), round=round_number, method=method, level=level)
                if not (stem.with_suffix(".json").is_file() and stem.with_name(stem.name + "_resources.csv").is_file()):
                    run_worker(directory, detector_cpu, method, level, RATES[level], 60)
                trials.append(validated_trial(directory, round_number, method, level))
                write_csv(out / "results" / "trials.csv", trials)
        write_csv(out / "results" / "summary.csv", summarize(trials, METHODS))
        emit_state(out, "complete", total, completed=len(trials))
    except Exception as error:
        emit_state(out, "failed", total, error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        _, _, output, method, level, rate, seconds = sys.argv
        measure = import_measure()
        measure.RESULTS = Path(output)
        rows, _ = measure.select_input()
        measure.test(method, level, int(rate), rows, int(seconds))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--data-dir", type=Path, required=True)
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--cpus", type=int, nargs=2, metavar=("DETECTOR", "PRODUCER"))
        parser.add_argument("--pilot-only", action="store_true")
        run_all(parser.parse_args())
