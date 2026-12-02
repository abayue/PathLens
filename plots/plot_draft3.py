"""Regenerate the twelve figures of Draft 3 using the frozen or rerun inputs."""
import csv
from math import isclose
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np

from plot_fonts import CJK, LATIN


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE/'data'
OUTPUT = ROOT/'redrawn_figures'
METHODS = ('PathLens','PathProb','AS-Rank','ProbLink','TopoScope')
METRICS = ('accuracy','false_positive_rate','false_negative_rate')


def export(fig, number):
    fig.savefig(OUTPUT/f'figure{number}.png', dpi=260, facecolor='white')
    fig.savefig(OUTPUT/f'figure{number}.svg')
    plt.close(fig)


def legacy_figures(baselines):
    import legacy_diagrams as legacy

    legacy.FIGURE_PALETTES['1'][:2] = ['#EE6C12','#71AFE8']
    legacy.FIGURE_PALETTES['3'][:2] = ['#67A9DA','#B47EE5']
    styles = [('#72ACE8','///'),('#B287DB','\\\\\\'),('#E5B04D','xxx')]
    original_save = legacy.save
    legacy.F = legacy.D = OUTPUT
    legacy.BASE = baselines

    def key(ax, x, y, width, index):
        color,hatch = styles[index]
        ax.add_patch(Rectangle((x,y),width,.2,facecolor='white',edgecolor=color,linewidth=.44,hatch=hatch))

    def save_revised(fig, num, name, points=None):
        ax=fig.axes[0]
        if str(num)=='2':
            bars=[p for p in ax.patches if isinstance(p, Rectangle) and isclose(p.get_y(),5.59)]
            assert len(bars)==9
            for index, bar in enumerate(bars):
                key(ax, bar.get_x(),5.53,bar.get_width(),index%3)
                bar.remove()
            bands=[l for l in ax.lines if all(isclose(v,4.82) for v in l.get_ydata())]
            assert len(bands)==3
            for index,line in enumerate(bands):
                x1,x2=line.get_xdata()
                key(ax,x1,4.72,x2-x1,index)
                line.remove()
        if str(num)=='3':
            for label in ax.texts:
                if label.get_color() == legacy.RED and label.get_fontsize()<12:
                    label.set_color('#427CA7')
            for line in ax.lines:
                if line.get_color()==legacy.RED:
                    line.set_linewidth(line.get_linewidth()*.90)
        original_save(fig,num,name,points)

    legacy.save=save_revised
    for number,draw in [(1,legacy.relations),(2,legacy.probability),(4,legacy.coverage),(9,legacy.means)]:
        draw()
        record=legacy.MAN[-1]
        for suffix in ('png','svg'):
            file=OUTPUT/Path(record[suffix]).name
            file.replace(OUTPUT/f'figure{number}.{suffix}')


@matplotlib.rc_context({'hatch.linewidth': .58})
def missing_distribution():
    records=list(csv.DictReader((DATA/'figure3_counts.csv').open(encoding='utf-8-sig')))
    groups=('全部记录','发生泄露组','未发生泄露组')
    labels=('全部记录','已标记泄露','未标记泄露')
    thresholds=np.arange(0,36,5)
    fig,ax=plt.subplots(figsize=(8.6,3.52))
    for index,(label,name,color,style) in enumerate(zip(labels,groups,('#287DE0','#F18B25','#00A6A6'),('///',chr(92)*3,'xxx'))):
        points = sorted((int(row['缺失比例阈值（%）']), float(row['组内占比（%）'])) for row in records if row['分组']==label)
        assert [p[0] for p in points]==thresholds.tolist()
        ax.bar(thresholds+(index-1)*1.08, [p[1] for p in points], width=.94, facecolor='white',
               edgecolor=color,hatch=style,linewidth=1.14,label=name,zorder=3)
    ax.set(xlim=(-2.35,37.35),ylim=(0,10.38),xticks=thresholds,xlabel='路径关系缺失比例',ylabel='组内记录占比')
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    labels_font = font_manager.FontProperties(fname=CJK, size=12)
    ticks_font = font_manager.FontProperties(fname=LATIN, size=12)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontproperties(ticks_font)
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set_fontproperties(labels_font)
    ax.xaxis.labelpad = ax.yaxis.labelpad = 6
    ax.tick_params(direction='in',length=3.9,width=.78,pad=4,top=True,right=True)
    for spine in ax.spines.values():
        spine.set_linewidth(.87)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#D8DDE1',linewidth=.62)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.018),ncol=3,frameon=False,
              prop=labels_font,columnspacing=2.35,handlelength=1.68,handleheight=1.08,borderaxespad=.03)
    fig.subplots_adjust(left=.098,right=.989,bottom=.169,top=.862)
    export(fig,3)
