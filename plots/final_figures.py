import csv
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
from plot_fonts import FONT_FAMILY


WORK = Path(__file__).resolve().parents[1]
FIGURES = WORK / 'out' / 'figures'
RESULTS = WORK / 'data' / 'stats'
INK = '#172433'
BLUE = '#174D78'
GREEN = '#137A76'
RED = '#9C4637'

plt.rcParams.update({
    'font.family': [FONT_FAMILY, 'DejaVu Sans'],
    'font.size': 8,
    'pdf.fonttype': 42,
    'axes.linewidth': .55,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'hatch.linewidth': .42,
})


def probability_diagram():
    """Lay out both original triplet matrices in one 250-point column."""
    fig = plt.figure(figsize=(250 / 72, 180 / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 250), ylim=(0, 180))
    ax.axis('off')
    labels = ('c2p', 'p2c', 'p2p')
    probabilities = np.array([[.90, .05, .05], [.70, .20, .10], [.80, .10, .10]])
    patterns = (('#4E8ABF', '///'), ('#9260B5', chr(92) * 3), ('#A87520', 'xxx'))
    nodes = (9, 86, 164, 241)

    for index, distribution in enumerate(probabilities):
        start, end = nodes[index:index + 2]
        midpoint = (start + end) / 2
        ax.annotate('', (end - 5, 149), (start + 5, 149),
                    arrowprops={'arrowstyle': '-|>', 'color': INK, 'linewidth': .62,
                                'mutation_scale': 7, 'shrinkA': 0, 'shrinkB': 0})
        ax.text(midpoint, 173, '(' + ', '.join(f'{val:.2f}' for val in distribution) + ')',
                color=INK, ha='center', va='center', fontsize=7.8)
        bar_start = midpoint - 25
        for (color, hatch), probability in zip(patterns, distribution, strict=True):
            bar_width = 50 * probability
            ax.add_patch(Rectangle((bar_start, 159), bar_width, 5, facecolor='white',
                                   edgecolor=color, hatch=hatch, linewidth=.44))
            bar_start += bar_width

    for x, label in zip(nodes, 'ABCD', strict=True):
        ax.add_patch(Circle((x, 149), 4.8, facecolor='white', edgecolor=INK, linewidth=.65))
        ax.text(x, 149, label, ha='center', va='center', color=INK, fontsize=7.2)

    for x, (color, hatch), label in zip((76, 111, 146), patterns, labels, strict=True):
        ax.add_patch(Rectangle((x, 131), 9, 6, facecolor='white', edgecolor=color,
                               hatch=hatch, linewidth=.44))
        ax.text(x + 12, 134, label, ha='left', va='center', color=INK, fontsize=7.5)

    scores = []
    for i, (left, triplet) in enumerate(((6, 'A–B–C'), (133, 'B–C–D'))):
        values = np.outer(probabilities[i], probabilities[i + 1])
        allowed = np.indices(values.shape)
        valid = (allowed[0] == 0) | (allowed[1] == 1)
        score = values[valid].sum()
        scores.append(score)
        ax.text(left + 55.5, 116, f'{triplet} joint probabilities', ha='center',
                va='center', fontsize=8.2, color=INK)
        for col, label in enumerate(labels):
            ax.text(left + 33 + col * 30, 100, label, ha='center', va='center',
                    fontsize=7.5, color=INK)
        for row, label in enumerate(labels):
            y = 83 - row * 16
            ax.text(left + 7, y, label, ha='center', va='center', fontsize=7.5, color=INK)
            for col in range(3):
                x = left + 18 + col * 30
                accepted = valid[row, col]
                shade = '#EEFAF8' if accepted else '#F5F5F5'
                ax.add_patch(Rectangle((x, y - 7), 29, 14, facecolor=shade,
                                       edgecolor='#D6E1E6', linewidth=.35))
                ax.text(x + 11, y, f'{values[row, col]:.3f}', ha='center',
                        va='center', color=INK, fontsize=7.8)
                ax.text(x + 24.5, y, '✓' if accepted else '×', ha='center',
                        va='center', color=GREEN if accepted else RED,
                        fontfamily='DejaVu Sans', fontsize=6.5)
        ax.text(left + 55.5, 31, f'Local path score = {score:.2f}', ha='center',
                va='center', fontsize=8.2, color=BLUE)

    assert np.allclose(scores, (.92, .73))
    for start, end in [((74, 24), (105, 17)), ((176, 24), (145, 17))]:
        ax.annotate('', end, start, arrowprops={'arrowstyle': '-|>', 'color': '#657283',
                    'linewidth': .55, 'mutation_scale': 6, 'shrinkA': 0, 'shrinkB': 0})
    ax.text(125, 8, 'Minimum path score = min(0.92, 0.73) = 0.73',
            ha='center', va='center', fontsize=8.6, color=RED)
    fig.savefig(FIGURES / 'figure02.pdf')
    plt.close(fig)


def framework_diagram():
    import framework
    import localize as english

    original_save = Figure.savefig
    annotation_positions = {
        'Look up relationship table': ((6.18, 8.02), 9.15),
        'Use the trained feature tree': ((10.41, 8.02), 9.15),
        'No direct alert': ((6.70, 4.24), 9.3),
        'Candidate paths': ((10.06, 4.24), 9.3),
        'Review score ≥ 0.80': ((13.60, 4.40), 8.55),
        'Review score < 0.80': ((13.60, 3.71), 8.55),
        'Path-level leak decision': ((15.20, 2.88), 10.15),
        'Record the detection version\nfor operator review': ((15.20, 2.37), 9.30),
        'Stop scanning early if the minimum score is below the threshold': ((8.88, 1.44), 9.55),
        'Path fails candidate screening': ((11.38, 2.14), 9.55),
    }
    detail_lines = {
        'Score links and track missing relationships\nUpdate the minimum path score\nSelect threshold by link count':
            'Score links and track\nmissing relationships\nUpdate the minimum path score\nSelect threshold by link count',
        'Record the detection version\nfor operator review':
            'Record the detection\nversion for operator review',
    }

    def save_localized(fig, filename, *args, **kwargs):
        if Path(filename).suffix != '.svg':
            return
        english.localize(fig, 6)
        fig.set_size_inches(10.5, 5.02)
        ax = fig.axes[0]
        for label in ax.texts:
            value = label.get_text()
            if value in annotation_positions:
                position, size = annotation_positions[value]
                label.set(position=position, fontsize=size, bbox=None)
            if value in detail_lines:
                label.set(text=detail_lines[value], linespacing=1.15)
        original_save(fig, FIGURES / 'figure06.pdf')

    with patch.object(Figure, 'savefig', save_localized):
        framework.draw()


COLORS = ('#287DE0', '#C96915', '#008A88', '#8346AF', '#C44383')
METHODS = ('PathLens', 'PathProb', 'AS-Rank', 'ProbLink', 'TopoScope')
DASHES = ('-', (0, (4.0, 1.7)), (0, (2.8, 1.9)),
          (0, (4.6, 1.6, 1, 1.6)), (0, (1, 1.6)))
MARKERS = ('o', 'v', 's', '^', 'D')
METRICS = (('accuracy', 'Accuracy'), ('false_positive_rate', 'False positive rate'),
           ('false_negative_rate', 'False negative rate'))
CONDITIONS = {
    10: (('probability_away', 'Toward the\nmost likely\nrelationship'),
         ('probability_toward', 'Toward the\nuniform\ndistribution')),
    11: (('score_up', 'Increase one\nlocal score'), ('score_down', 'Decrease one\nlocal score')),
    12: (('deletion', ''),),
}
X_LABELS = {10: 'Mixing weight', 11: 'Change in local score',
            12: 'Fraction of relationships removed'}


def robustness_figures():
    records = defaultdict(list)
    with (RESULTS / 'macro.csv').open(encoding='utf-8-sig') as source:
        for row in csv.DictReader(source):
            if row['scope'] == 'comparison':
                records[row['family'], row['method']].append(row)
    for measures in records.values():
        measures.sort(key=lambda row: float(row['level']))
    for number, conditions in CONDITIONS.items():
        two_rows = len(conditions) == 2
        fig, axes = plt.subplots(len(conditions), 3, figsize=(6.90, 2.78 if two_rows else 1.58),
                                 squeeze=False)
        fig.subplots_adjust(left=.147 if two_rows else .075, right=.981,
                            bottom=.168 if two_rows else .253, top=.812 if two_rows else .700,
                            wspace=.32, hspace=.45)
        handles = []
        for k, method in enumerate(METHODS):
            handles.append(Line2D([], [], label=method, color=COLORS[k], linestyle=DASHES[k],
                                  marker=MARKERS[k],
                                  markerfacecolor='white', markeredgewidth=.60,
                                  markersize=3.10, linewidth=.85))
        fig.legend(handles=handles, ncol=5, loc='upper center', bbox_to_anchor=(.515, .993),
                   frameon=False, fontsize=8.0, handlelength=2.5, columnspacing=1.45)
        for row, (family, direction) in enumerate(conditions):
            for col, (metric, title) in enumerate(METRICS):
                ax = axes[row, col]
                extent = []
                for k, method in enumerate(METHODS):
                    series = records[family, method]
                    assert len(series) == 6
                    x = [float(item['level']) for item in series]
                    y = [float(item[metric]) for item in series]
                    low = [float(item[f'{metric}_min']) for item in series]
                    high = [float(item[f'{metric}_max']) for item in series]
                    fixed = any(item['mode'].startswith('fixed') for item in series)
                    assert fixed == (two_rows and k >= 2)
                    extent.extend(low + high)
                    if low != high:
                        ax.fill_between(x, low, high, color=COLORS[k], alpha=.095, linewidth=0)
                    ax.plot(x, y, color=COLORS[k], linestyle=DASHES[k],
                            marker=MARKERS[k],
                            markevery=(k % 2, 2) if k < 2 else ([k-2+1] if fixed else (k % 3, 3)),
                            markersize=3.25, markerfacecolor='white', markeredgewidth=.7,
                            linewidth=1.1 if k < 2 else .82, zorder=5 if k < 2 else 3)
                lo, hi = min(extent), max(extent)
                pad = max((hi - lo) * .16, .003)
                ax.set_ylim(max(0, lo - pad), min(1.01, hi + pad))
                ax.set_xlim(x[0] - .035 * (x[-1] - x[0]), x[-1] + .035 * (x[-1] - x[0]))
                ax.set_xticks(x, [f'{val:.2f}' if number == 11 else f'{val:.0%}' for val in x])
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1 if hi-lo < .06 else 0))
                ax.yaxis.set_major_locator(MaxNLocator(4 if two_rows else 3))
                ax.set_axisbelow(True)
                ax.grid(color='#E2E7EC', linewidth=.40)
                ax.tick_params(length=2, width=.50, pad=2, labelsize=7.35)
                if row == 0:
                    ax.set_title(title, fontsize=9.4, pad=4)
            if direction:
                box = axes[row, 0].get_position()
                fig.text(.014, (box.y0 + box.y1) / 2, direction, ha='left', va='center',
                         fontsize=8.0, linespacing=1.10, color=INK)
        fig.supxlabel(X_LABELS[number], x=.552, y=.038, fontsize=8.7)
        fig.savefig(FIGURES / f'figure{number+1:02}.pdf', bbox_inches='tight', pad_inches=.026)
        plt.close(fig)
