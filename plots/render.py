"""Rebuild the figures in the final English TDSC layout from their source data."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib

matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.figure import Figure

import final_figures
import load_figure
import localize
from plot_fonts import LATIN
import plot_draft3
import single_column
import validation


ROOT = Path(__file__).resolve().parents[1]


def render(output, stats, analysis=None, thresholds=None):
    output.mkdir(parents=True, exist_ok=True)
    final_figures.RESULTS = stats
    final_figures.FIGURES = single_column.ASSETS = output
    if thresholds is not None:
        single_column.THRESHOLDS = thresholds
    if analysis is not None:
        plot_draft3.DATA = validation.data_dir = single_column.DIAGNOSTICS = analysis
    font_manager.fontManager.addfont(str(LATIN))
    with (stats / 'per_seed.csv').open(encoding='utf-8-sig') as file:
        baselines = [row for row in csv.DictReader(file) if row['family'] == 'deletion'
                     and row['scope'] == 'comparison' and row['level_int'] == '0']
    assert len(baselines) == 25
    original_save = Figure.savefig

    def save_vector(figure, filename, *args, **kwargs):
        path = Path(filename)
        result = localize.savefig(original_save, figure, path, *args, **kwargs)
        if path.suffix == '.svg':
            number = int(localize.ASSET_NUMBER.search(path.stem)[1])
            number = {'图3_': 4, '图8_': 9}.get(path.stem[:3], number)
            sizes = {1: (5.6, 2.34), 3: (5.5, 2.36), 4: (5.6, 2.25), 5: (9, 6.7)}
            if number in sizes:
                figure.set_size_inches(*sizes[number])
            if number == 3:
                kwargs = dict(kwargs, bbox_inches='tight', pad_inches=.045)
            with plt.rc_context({'pdf.fonttype': 42}):
                original_save(figure, output / f'figure{number:02}.pdf', *args, **kwargs)
        return result

    with TemporaryDirectory(prefix='pathlens-plots-', dir=output.parent) as directory:
        plot_draft3.OUTPUT = Path(directory)
        validation.plot_path = Path(directory) / 'figure5.png'
        with patch.object(Figure, 'savefig', save_vector), plt.rc_context({
            'font.family': [font_manager.FontProperties(fname=LATIN).get_name(), 'DejaVu Sans'],
            'svg.fonttype': 'none',
        }):
            plot_draft3.legacy_figures(baselines)
            plot_draft3.missing_distribution()
            validation.draw_distributions()

    final_figures.probability_diagram()
    final_figures.framework_diagram()
    single_column.draw_threshold_geometry()
    single_column.draw_branch()
    archived_load = ROOT / 'data' / 'stats' / 'load-237'
    load_figure.draw(archived_load / 'trials.csv', output / 'figure10.pdf',
                     archived_load / 'summary.csv')
    with plt.rc_context({'font.size': 8, 'axes.linewidth': .55}):
        final_figures.robustness_figures()
    assert {path.name for path in output.glob('figure*.pdf')} >= {
        f'figure{n:02}.pdf' for n in range(1, 14)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'out' / 'figures')
    parser.add_argument('--stats', type=Path, default=ROOT / 'data' / 'stats')
    parser.add_argument('--analysis', type=Path)
    parser.add_argument('--thresholds', type=Path)
    options = parser.parse_args()
    render(options.out, options.stats, options.analysis, options.thresholds)
