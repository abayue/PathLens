from sortedcontainers import SortedDict
import os
import numpy as np
import json
import time
from multiprocessing import Pool

CLOUDFLARE_DIR = "test_data/leak_detection/cloudflare_data"
ASREL_DIR = "test_data/prob_inference/result/202506"
RESULT_DIR = "test_data/leak_detection/result"
TH = 0.35
test_list = [f"202506{i:02d}" for i in [16, 17, 18, 19, 20]]

NUM_PROCESSES = 5

ASN_DIR = "test_data/leak_detection/as_role"
ROLES = ["tier1", "stub", "transit", "content", "high_impact"]
LINKS = ["sibling", "partial_transit", "hybrid"]

rrcs = [
    "rrc00",
    "rrc01",
    "rrc03",
    "rrc04",
    "rrc06",
    "rrc10",
    "rrc11",
    "rrc13",
    "rrc16",
    "rrc20",
    "rrc05",
    "rrc07",
    "rrc12",
    "rrc14",
    "rrc15",
    "rrc18",
    "rrc19",
    "rrc21",
    "route-views.eqix",
    "route-views.isc",
    "route-views.kixp",
    "route-views.linx",
    "route-views.napafrica",
    "route-views.nwax",
    "route-views.perth",
    "route-views2",
    "route-views3",
    "route-views.sfmix",
    "route-views.soxrs",
    "route-views.sg",
    "route-views.sydney",
    "route-views.telxatl",
    "route-views.wide",
]


def _read_asn_set(asn_set_file):
    asn_set = set()
    with open(asn_set_file, "r", encoding="utf-8") as infile:
        for line in infile:
            if line and not line.startswith("#"):
                asn_set.add(line.strip().split(" ")[0])
    return asn_set


def _read_link_set(link_set_file):
    link_set = set()
    if "partial_transit" in link_set_file:
        with open(link_set_file, "r", encoding="utf-8") as infile:
            for line in infile:
                if line and not line.startswith("#"):
                    as1, as2 = line.strip().split(" ")
                    link_set.add((as1, as2))
                    link_set.add((as2, as1))
    else:
        with open(link_set_file, "r", encoding="utf-8") as infile:
            for line in infile:
                if line and not line.startswith("#"):
                    as1, as2 = line.strip().split("|")[:2]
                    link_set.add((as1, as2))
                    link_set.add((as2, as1))
    return link_set


def _path_contains_role(path, role_asn_set):
    for asn in path:
        if asn in role_asn_set:
            return True
    return False


def _path_contains_link(path, link_set):
    for i in range(len(path) - 1):
        link = tuple(path[i : i + 2])
        if link in link_set:
            return True
    return False


def _read_asrel(asrelfile):
    asrel = SortedDict()
    with open(asrelfile) as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            as1, as2, rel = line.strip().split("|")[:3]
            rel = int(rel)
            if rel == 1:
                continue
            asrel[(min(as1, as2), max(as1, as2))] = rel if as1 < as2 else -rel
    return asrel


def _read_prob(probfile):
    prob = SortedDict()
    with open(probfile) as f:
        for line in f:
            if line and not line.startswith("#"):
                as1, as2, p2c, p2p, c2p = line.strip().split("|")
                probs = [float(p2c), float(p2p), float(c2p)]
                if as1 > as2:
                    probs = [float(c2p), float(p2p), float(p2c)]
                prob[(min(as1, as2), max(as1, as2))] = probs
    return prob


def _read_path(pathfiles):
    files = pathfiles if isinstance(pathfiles, list) else [pathfiles]
    for file in files:
        with open(file, "r") as f:
            for line in f:
                line = line.strip().split(" ")
                yield line[0].split("|"), int(line[1]) if len(line) == 2 else 1


def _partical_detect_by_asrel(path, asrel):
    state = "p"
    for i in range(len(path) - 1):
        as1, as2 = path[i : i + 2]
        if (as1, as2) not in asrel and (as2, as1) not in asrel:
            continue
        rel = asrel[(as1, as2)] if (as1, as2) in asrel else -asrel[(as2, as1)]
        if state == "p" and rel != 1:
            state = "c"
        elif state == "c" and rel != -1:
            return "leak"
    return "valid"


def _partical_detect_by_prob_mintriple(path, asrelprob):
    prob = 1.0
    c2p0 = 1.0
    for i in range(len(path) - 1):
        link = tuple(path[i : i + 2])
        if link in asrelprob:
            p2c, _, c2p = asrelprob[link]
        elif link[::-1] in asrelprob:
            c2p, _, p2c = asrelprob[link[::-1]]
        else:
            continue
        prob = min(p2c + c2p0 - p2c * c2p0, prob)
        c2p0 = c2p
    return prob


def _load_asrels():
    asrels = {}
    asrels["pathprob"] = _read_prob(f"{ASREL_DIR}/pathprob.txt")

    return asrels


def _calculate_final_metrics(tp, fp, tn, fn):
    recall = tp / (tp + fn) if tp + fn != 0 else 0
    fpr = fp / (fp + tn) if fp + tn != 0 else 0

    weigh_for_n = (tp + fn) / (tn + fp) if (tn + fp) > 0 else 1.0
    fp_weighted = fp * weigh_for_n
    tn_weighted = tn * weigh_for_n

    precision = tp / (tp + fp_weighted) if (tp + fp_weighted) > 0 else 0

    return {"recall": recall * 100, "fpr": fpr * 100, "precision": precision * 100}


def _init_counter():
    return {"tp": 0, "fp": 0, "tn": 0, "fn": 0}


def _merge_counter(dst, src):
    for k in ("tp", "fp", "tn", "fn"):
        dst[k] += src[k]
    return dst


def _load_role_asn_sets():
    role_asn_sets = {}
    for role in ROLES:
        role_file = f"{ASN_DIR}/{role}.txt"
        role_asn_sets[role] = _read_asn_set(role_file)

    for link in LINKS:
        link_file = f"{ASN_DIR}/{link}.txt"
        role_asn_sets[link] = _read_link_set(link_file)

    return role_asn_sets


def _process_date_all(args):
    date, asrel, role_asn_sets = args
    st = time.time()
    time_counter = _init_counter()
    collector_counter = {rrc: _init_counter() for rrc in rrcs}
    role_counter = {role: _init_counter() for role in role_asn_sets}

    for rrc in rrcs:
        validfile = f"{CLOUDFLARE_DIR}/{date}/valid_path/{rrc}.txt"
        leakfile = f"{CLOUDFLARE_DIR}/{date}/leak_path/{rrc}.txt"

        for path, num in _read_path(validfile):
            prob = _partical_detect_by_prob_mintriple(path, asrel)
            is_valid = prob >= TH
            if is_valid:
                time_counter["tn"] += num
                collector_counter[rrc]["tn"] += num
            else:
                time_counter["fp"] += num
                collector_counter[rrc]["fp"] += num
            for role in ROLES:
                if _path_contains_role(path, role_asn_sets[role]):
                    if is_valid:
                        role_counter[role]["tn"] += num
                    else:
                        role_counter[role]["fp"] += num
            for link in LINKS:
                if _path_contains_link(path, role_asn_sets[link]):
                    if is_valid:
                        role_counter[link]["tn"] += num
                    else:
                        role_counter[link]["fp"] += num

        for path, num in _read_path(leakfile):
            prob = _partical_detect_by_prob_mintriple(path, asrel)
            is_valid = prob >= TH
            if is_valid:
                time_counter["fn"] += num
                collector_counter[rrc]["fn"] += num
            else:
                time_counter["tp"] += num
                collector_counter[rrc]["tp"] += num
            for role in ROLES:
                if _path_contains_role(path, role_asn_sets[role]):
                    if is_valid:
                        role_counter[role]["fn"] += num
                    else:
                        role_counter[role]["tp"] += num
            for link in LINKS:
                if _path_contains_link(path, role_asn_sets[link]):
                    if is_valid:
                        role_counter[link]["fn"] += num
                    else:
                        role_counter[link]["tp"] += num

    duration = time.time() - st
    print(f"[{date}] Processing completed in {duration:.2f} seconds.")
    return date, time_counter, collector_counter, role_counter


def compute_all_metrics():
    asrels = _load_asrels()
    role_asn_sets = _load_role_asn_sets()
    asrel = asrels["pathprob"]

    args_list = [(date, asrel, role_asn_sets) for date in test_list]

    time_result = {
        "pathprob": {
            "tp": [],
            "fp": [],
            "tn": [],
            "fn": [],
            "recall": [],
            "fpr": [],
            "precision": [],
        }
    }
    collector_totals = {rrc: _init_counter() for rrc in rrcs}
    role_totals = {role: _init_counter() for role in role_asn_sets}

    with Pool(processes=NUM_PROCESSES) as pool:
        results = pool.map(_process_date_all, args_list)

    for date, time_counter, collector_counter, role_counter in results:
        time_result["pathprob"]["tp"].append(time_counter["tp"])
        time_result["pathprob"]["fp"].append(time_counter["fp"])
        time_result["pathprob"]["tn"].append(time_counter["tn"])
        time_result["pathprob"]["fn"].append(time_counter["fn"])
        metrics = _calculate_final_metrics(
            time_counter["tp"],
            time_counter["fp"],
            time_counter["tn"],
            time_counter["fn"],
        )
        time_result["pathprob"]["recall"].append(metrics["recall"])
        time_result["pathprob"]["fpr"].append(metrics["fpr"])
        time_result["pathprob"]["precision"].append(metrics["precision"])

        for rrc in rrcs:
            _merge_counter(collector_totals[rrc], collector_counter[rrc])
        for role in role_totals:
            _merge_counter(role_totals[role], role_counter[role])

    collector_result = {"pathprob": {}}
    for rrc in rrcs:
        counter = collector_totals[rrc]
        metrics = _calculate_final_metrics(
            counter["tp"], counter["fp"], counter["tn"], counter["fn"]
        )
        collector_result["pathprob"][rrc] = {**counter, **metrics}

    role_result = {"pathprob": {}}
    for role in role_totals:
        counter = role_totals[role]
        metrics = _calculate_final_metrics(
            counter["tp"], counter["fp"], counter["tn"], counter["fn"]
        )
        role_result["pathprob"][role] = {**counter, **metrics}

    precision_arr = np.array(time_result["pathprob"]["precision"])
    recall_arr = np.array(time_result["pathprob"]["recall"])
    fpr_arr = np.array(time_result["pathprob"]["fpr"])

    collector_precision_arr = np.array(
        [collector_result["pathprob"][rrc]["precision"] for rrc in rrcs]
    )
    collector_recall_arr = np.array(
        [collector_result["pathprob"][rrc]["recall"] for rrc in rrcs]
    )
    collector_fpr_arr = np.array(
        [collector_result["pathprob"][rrc]["fpr"] for rrc in rrcs]
    )

    role_precision_arr = np.array(
        [role_result["pathprob"][role]["precision"] for role in role_asn_sets]
    )
    role_recall_arr = np.array(
        [role_result["pathprob"][role]["recall"] for role in role_asn_sets]
    )
    role_fpr_arr = np.array(
        [role_result["pathprob"][role]["fpr"] for role in role_asn_sets]
    )

    os.makedirs(RESULT_DIR, exist_ok=True)

    with open(f"{RESULT_DIR}/time.json", "w") as f:
        json.dump(time_result, f, indent=4)

    with open(f"{RESULT_DIR}/collector.json", "w") as f:
        json.dump(collector_result, f, indent=4)

    with open(f"{RESULT_DIR}/role.json", "w") as f:
        json.dump(role_result, f, indent=4)

    print("-" * 56)
    print(f"{'Category':<14} {'Precision':>12} {'Recall':>12} {'FPR':>12}")
    print("-" * 56)
    print(
        f"{'time':<14} {np.mean(precision_arr):>11.2f}% {np.mean(recall_arr):>11.2f}% {np.mean(fpr_arr):>11.2f}%"
    )
    print(
        f"{'collector':<14} {np.mean(collector_precision_arr):>11.2f}% {np.mean(collector_recall_arr):>11.2f}% {np.mean(collector_fpr_arr):>11.2f}%"
    )
    print(
        f"{'role':<14} {np.mean(role_precision_arr):>11.2f}% {np.mean(role_recall_arr):>11.2f}% {np.mean(role_fpr_arr):>11.2f}%"
    )
    print("-" * 56)

    print(f"Details are saved to {RESULT_DIR}.")


if __name__ == "__main__":
    compute_all_metrics()
