from collections import defaultdict
import json
from pathlib import Path
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, PercentFormatter
from plot_fonts import CJK
data_dir = Path(__file__).with_name('data')
names = json.loads((data_dir/'figure5_titles.json').read_text(encoding='utf-8'))
plot_path = data_dir/'figure5.png'
def draw_distributions():
    records = defaultdict(dict)
    for filename in ("分布差异较明显.json", "分布重叠较多.json"):
        for row in json.loads((data_dir / filename).read_text(encoding="utf-8")):
            key, label = row["paper_id"], row["label"]
            assert label not in records[key]
            records[key][label] = row
    order = (1, 2, 3, 10, 11, 12, 13, 14, 15, 4, 5, 6, 7, 8, 9)
    assert len(records) == len(order) == 15
    figure, axes = plt.subplots(5, 3, figsize=(9, 8.16))
    font = font_manager.FontProperties(fname=CJK, size=11)
    tick_font = font_manager.FontProperties(family="DejaVu Serif", size=9.5)
    series = (
        (0, "未发生泄露组", "#287DE0", "--", "o", 264895),
        (1, "发生泄露组", "#DB4F97", "-", "s", 6271),
    )
    handles = [
        Line2D([0], [0], color=color, linestyle=line, marker=marker, mfc="white",
               markersize=3.3, linewidth=1.5, label=label)
        for _, label, color, line, marker, _ in series
    ]
    for index, (axis, old_number) in enumerate(zip(axes.flat, order, strict=True), start=1):
        pair = records[f"F{old_number:02d}"]
        name = pair[0]["paper_name"]
        assert set(pair) == {0, 1} and pair[1]["paper_name"] == name
        name = names[index-1]

        ticks = (0, .25, .5, .75, 1)
        if index in (10, 11):
            ticks = (0, 5, 10, 15)
        elif index == 12:
            ticks = (0, 1, 2, 3, 4)
        elif index in (14, 15):
            ticks = (0, 1)
        else:
            axis.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        extent = ticks[-1]
        xmin, xmax = -0.032 * extent, 1.032 * extent
        for label, _, color, line, marker, size in series:
            row = pair[label]
            values, probabilities = row["x"], row["cdf"]
            assert row["rows"] == size and len(values) == len(probabilities) == 401
            assert 0 <= values[0] <= values[-1] <= extent and probabilities[-1] == 1
            # Collapse repeated quantile values to their last cumulative proportion.
            cdf = dict(zip(values, probabilities, strict=True))
            axis.step([xmin, *cdf, xmax], [0.0, *cdf.values(), 1.0], where="post",
                      color=color, linestyle=line, linewidth=1.5, zorder=4 - label)
            marker_x = list(cdf)
            stride = max(1, (len(marker_x) + 8) // 9)
            markers = marker_x[::stride]
            if markers[-1] != marker_x[-1]:
                markers.append(marker_x[-1])
            axis.plot(markers, [cdf[v] for v in markers], linestyle="none",
                      color=color, marker=marker, markersize=3.0 + .65 * label, mfc="white",
                      markeredgewidth=.82, zorder=6 - label)

        letter = chr(ord("a") + index - 1)
        axis.set_title(f"({letter}) F{index:02d} {name}", fontproperties=font, pad=4.5)
        axis.set_xticks(ticks)
        axis.set_xlim(xmin, xmax)
        axis.set_yticks((0, .25, .5, .75, 1))
        axis.set_ylim(-.03, 1.04)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.tick_params(axis="both", length=2.5, width=.60, pad=2.2)
        for label in [*axis.get_xticklabels(), *axis.get_yticklabels()]:
            label.set_fontproperties(tick_font)
        for spine in axis.spines.values():
            spine.set_linewidth(.64)
        axis.grid(color="#DCE2EB", linewidth=.55)
        axis.set_axisbelow(True)

    figure.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
                  bbox_to_anchor=(.525, .998), prop=font)
    figure.supxlabel("特征取值", fontproperties=font, y=.012)
    figure.supylabel("累计比例", fontproperties=font, x=.015)
    figure.subplots_adjust(left=.098, right=.98, top=.927, bottom=.065,
                           wspace=.32, hspace=.68)
    assert len(figure.axes) == 15
    figure.savefig(plot_path, dpi=400, facecolor="white")
    figure.savefig(plot_path.with_suffix(".svg"))
    plt.close(figure)
