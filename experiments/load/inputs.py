"""Resolve and decode the verified Viettel replay input."""

import importlib.util
import os
from pathlib import Path
import sys

from pathlens_inputs import DATA, ENGINE, FROZEN_SRC, resolve


ROOT = Path(__file__).resolve().parent
DATASET = DATA / "pathlens-load"
COHORTS = DATA / "pathtree-supplement-5cases-20261029/cohorts"
CASE = "viettel_20200405"
METHODS = ("PathLens", "PathProb", "AS-Rank", "ProbLink", "TopoScope")
CPU = int(os.environ["PATHLENS_DETECTOR_CPU"])
PRODUCER_CPU = int(os.environ["PATHLENS_PRODUCER_CPU"])

sys.path.insert(0, str(ENGINE))


def legacy(method):
    return "PathTree" if method == "PathLens" else method


def link_table(method):
    from json import loads

    cohort = loads((COHORTS / CASE / "manifest.json").read_text(encoding="utf-8"))
    return resolve(cohort["input_artifacts"][legacy(method)]["file"])


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def predictor(method):
    filename = str(link_table(method))
    if method == "PathLens":
        detector = load_module("pathlens_detector", ENGINE / "detect.py").Detector(filename)
        return lambda route: bool(detector.predict((route,))[0])
    if method == "PathProb":
        path = FROZEN_SRC / "pathtree-new-tests-20261028/frozen/original_pathprob.py"
        original = load_module("original_pathprob_detector", path)
        if original.TH != 0.35:
            raise ValueError("The original PathProb threshold must be 0.35")
        table = original._read_prob(filename)

        def detect(route):
            return original._partical_detect_by_prob_mintriple(list(map(str, route)), table) < original.TH

        return detect
    from comparison_vf import VF

    codes = {-1: 2, 0: 0} if method == "AS-Rank" else {-1: 2, 0: 0, 1: 3}
    rows = []
    with open(filename, encoding="utf-8") as stream:
        for line in stream:
            if line.strip() and not line.startswith("#"):
                a, b, relationship = map(int, line.split("|")[:3])
                rows.append((a, b, codes[relationship]))
    engine = VF(rows)
    return lambda route: bool(engine.predict((route,))[0])


def parse_path(field):
    raw = tuple(map(int, field.split()))
    if not raw or any(a <= 0 or a >= 4294967295 for a in raw):
        return ()
    return tuple(a for i, a in enumerate(raw) if i == 0 or a != raw[i - 1])


def new_detector(case, method):
    from json import loads
    from paper_normalize import Normalizer

    if case != CASE:
        raise ValueError(f"E7 uses the frozen Viettel input, got {case}")
    predict_one = predictor(method)
    servers = loads((ROOT / "route_server_asns.json").read_text(encoding="utf-8"))
    normalize = Normalizer(servers).normalize

    def detect(row):
        stamp, index, label, raw = row.split(b"\t", 3)
        path = parse_path(raw)
        clean = normalize([path])
        assert len(clean) == 1
        alert = bool(predict_one(tuple(clean[0])))
        return alert, index, label

    return detect
