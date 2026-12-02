"""Draw Figure 10 from three independent trials per method and input rate."""

import argparse
import csv
import math
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from plot_fonts import LATIN


METHODS = ("PathLens", "PathProb", "AS-Rank", "ProbLink", "TopoScope")
LEVELS = {"typical": 1071, "historical_peak": 66187, "twice_peak": 132374}
COLORS = ("#287DE0", "#C96915", "#008A88", "#8346AF", "#C44383")
LINES = ("-", (0, (4, 1.7)), (0, (2.8, 1.9)), (0, (4.6, 1.6, 1, 1.6)), (0, (1, 1.6)))
MARKERS = ("o", "v", "s", "^", "D")
PANELS = (
    ("(a) Throughput", "$10^4$ announcements/s", "actual_output_per_second", 10000),
    ("(b) P95 alert latency", "ms", "p95_ms", 1),
    ("(c) CPU utilization", "%", "cpu_mean_percent", 1),
    ("(d) Resident memory", "MiB", "rss_mean_mib", 1),
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def aggregate(trials):
    groups = {}
    for row in trials:
        key = (row["method"], row["level"])
        rate = LEVELS[key[1]]
        if (int(row["seconds"]) != 60 or int(row["target_announcements_per_second"]) != rate
                or int(row["parity_mismatches"]) != 0):
            raise ValueError(f"Invalid Figure 10 trial for {key}")
        groups.setdefault(key, []).append(row)
    expected = {(method, level) for method in METHODS for level in LEVELS}
    if groups.keys() != expected:
        raise ValueError("Figure 10 requires exactly the five methods at all three rates")
    data = {}
    for key, rows in groups.items():
        if sorted(int(row["round"]) for row in rows) != [1, 2, 3]:
            raise ValueError(f"Figure 10 requires three distinct repeats for {key}")
        data[key] = {}
        for _, _, metric, _ in PANELS:
            values = [float(row[metric]) for row in rows]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Figure 10 contains a non-finite value for {key}, {metric}")
            data[key][metric] = (min(values), statistics.median(values), max(values))
    return data


def verify_reference(data, summary_path):
    stored = {(row["method"], row["level"]): row for row in read_csv(summary_path)}
    if stored.keys() != data.keys():
        raise ValueError("Archived Figure 10 summary is incomplete")
    for key, metrics in data.items():
        for metric, figures in metrics.items():
            for flavor, value in zip(("min", "median", "max"), figures):
                expected = float(stored[key][f"{metric}_{flavor}"])
                if not math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-9):
                    raise ValueError(f"Archived Figure 10 value differs for {key}, {metric}_{flavor}")


def draw(trials_path, output, archived_summary=None):
    data = aggregate(read_csv(trials_path))
    if archived_summary is not None:
        verify_reference(data, archived_summary)
    font_manager.fontManager.addfont(str(LATIN))
    font = font_manager.FontProperties(fname=LATIN).get_name()
    with plt.rc_context({"font.family": font, "font.size": 7.2, "pdf.fonttype": 42, "axes.linewidth": .55}):
        fig, axes = plt.subplots(1, 4, figsize=(7.05, 1.96))
        fig.subplots_adjust(left=.057, right=.991, bottom=.220, top=.762, wspace=.37)
        for ax, (title, unit, metric, divisor) in zip(axes, PANELS):
            ax.set_title(title, fontsize=8.3, pad=4)
            ax.set_ylabel(unit, fontsize=7.2, labelpad=1.0)
            ax.set_xlim(-.34, 2.34)
            ax.set_xticks(range(3), [f"{rate:,}" for rate in LEVELS.values()], fontsize=6.2)
            ax.grid(axis="y", color="#E2E7EC", linewidth=.38)
            ax.set_axisbelow(True)
            ax.tick_params(length=1.9, width=.55, pad=1.6)
            max_value = max(group[metric][2] / divisor for group in data.values())
            if metric == "p95_ms":
                ax.set_yscale("log")
                ax.set_ylim(.014, max(2000, 1.15 * max_value))
                ax.set_yticks((.1, 1, 10, 100, 1000), ("0.1", "1", "10", "100", "1,000"))
                ax.yaxis.set_minor_locator(NullLocator())
            elif metric == "actual_output_per_second":
                ax.hlines([rate / divisor for rate in LEVELS.values()], [-.21, .79, 1.79],
                          [.21, 1.21, 2.21], linestyles=":", linewidth=.7, color="#777")
                ax.set_ylim(-.24, max(14.7, 1.05 * max_value))
                ax.set_yticks((0, 4, 8, 12))
                ax.text(.06, .93, "Input rate", transform=ax.transAxes, fontsize=5.85, color="#5b5b5b", va="top")
            elif metric == "cpu_mean_percent":
                ax.set_ylim(0, max(107, 1.04 * max_value))
                ax.set_yticks((0, 25, 50, 75, 100))
            else:
                ax.set_ylim(0, max(420, 1.05 * max_value))
                ax.set_yticks((0, 100, 200, 300, 400))
            for i, (method, color, style, marker) in enumerate(zip(METHODS, COLORS, LINES, MARKERS)):
                rows = [data[method, level][metric] for level in LEVELS]
                y = [item[1] / divisor for item in rows]
                low = [(item[1] - item[0]) / divisor for item in rows]
                high = [(item[2] - item[1]) / divisor for item in rows]
                x = [j + (i - 2) * .053 for j in range(3)]
                ax.errorbar(x, y, yerr=(low, high), color=color, linestyle=style, marker=marker,
                            markerfacecolor="white", markeredgewidth=.55, markersize=2.6,
                            linewidth=.85, elinewidth=.62, capsize=1.2)
        handles = [
            Line2D([], [], label=method, color=color, linestyle=style, marker=marker,
                   markersize=3.10, markerfacecolor="white", markeredgewidth=.60, linewidth=.85)
            for method, color, style, marker in zip(METHODS, COLORS, LINES, MARKERS)
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.515, .995), fontsize=8.0,
                   frameon=False, ncol=5, columnspacing=1.45, handlelength=2.5)
        fig.supxlabel("Input rate (announcements/s)", y=.035, fontsize=7.3)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, bbox_inches="tight", pad_inches=.025)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(args.trials, args.out)
