import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle
import numpy as np
from plot_fonts import FONT_FAMILY


WORK = Path(__file__).resolve().parent
THRESHOLDS = WORK.parent/'data'/'thresholds'
ASSETS = WORK.parent/'out'/'figures'
DIAGNOSTICS = WORK/'data'
plt.rcParams.update({'font.family':[FONT_FAMILY,'DejaVu Sans'],
                     'font.size':7,'axes.linewidth':.46,'pdf.fonttype':42,
                     'xtick.direction':'out','ytick.direction':'out'})


def threshold_data():
    evidence = THRESHOLDS
    rows=json.loads((evidence/'joint_candidates.json').read_text(encoding='utf-8-sig'))
    selection=json.loads((evidence/'joint_selection.json').read_text(encoding='utf-8-sig'))
    baseline = selection['baseline']
    days = ('june_20250616','june_20250617','june_20250618')
    extra = set(baseline)-set(days)
    val = days[-1]
    chosen = selection['selected']['metrics'][val]
    base_avg = statistics.mean(baseline[day]['false_positive_rate'] for day in days)
    def val_metrics(item):
        return item['metrics'][val]
    miss=lambda item: val_metrics(item)['fn']
    rate=lambda item: 100*val_metrics(item)['false_positive_rate']
    one=[r for r in rows if miss(r)==1]
    train=[r for r in one
           if all(r['metrics'][day]['fn']<=baseline[day]['fn'] for day in days)
           and r['mean_june_fpr']<=base_avg+1e-15]
    final=[r for r in train if all(r['metrics'][event]['fn']<=baseline[event]['fn'] for event in extra)]
    stages=(one,train,final)
    below=[sum(val_metrics(r)['fp']<chosen['fp'] for r in group) for group in stages]
    bins=sorted({miss(r) for r in rows})
    edges=np.arange(1.25,4.051,.05)
    a=np.array([np.histogram([rate(r) for r in rows if miss(r)==n],edges)[0] for n in bins])
    b=np.array([np.histogram([rate(r) for r in group],edges)[0] for group in stages])
    assert a.sum()==2278 and b.sum(axis=1).tolist()==[849,150,50] and below==[356,74,0]
    assert round(chosen['false_positive_rate']*100,2)==2.56
    assert round(chosen['fn']/6271*100,3)==.016
    return a,b,bins,edges,below,chosen['false_positive_rate']*100


def draw_threshold_geometry():
    a, b, bins, edges, counts, selected = threshold_data()
    fig = plt.figure(figsize=(3.46,3.52))
    top = fig.add_axes([.184,.631,.702,.305])
    bottom = fig.add_axes([.221,.209,.615,.289])
    palette = ListedColormap(["#F2F4F7","#D8EBFE","#B5D9FA","#82C4F4","#4BA1EA","#2186E4","#1763B1"])
    norm = BoundaryNorm([0,1,5,10,20,40,80,104],len(palette.colors))
    star = "#C74585"
    for ax, data in ((top,a),(bottom,b)):
        ax.imshow(data,origin="lower",aspect="auto",extent=(edges[0],edges[-1],-.5,len(data)-.5),
                  interpolation="none",cmap=palette,norm=norm)
        ax.set_xticks(np.arange(1.5,4.01,.5))
        ax.tick_params(axis="both",labelsize=6.1,length=1.5,pad=1.2)
        ax.set_xlabel("Validation FPR on June 18, 2025 (%)",fontsize=6.1,labelpad=1.9)
        for spine in ax.spines.values():
            spine.set_color("#78899B")
            spine.set_linewidth(.43)
    top.set_yticks(range(len(bins)),[f"{n/6271*100:.3f}" for n in bins])
    top.set_ylabel("Validation FNR on June 18, 2025 (%)",fontsize=6.1,labelpad=1.7)
    top.set_title("(a) All parameter sets (2,278)",fontsize=7.0,pad=2.9)
    top.add_patch(Rectangle((edges[0],-.5),edges[-1]-edges[0],1,
                            fill=False,edgecolor=star,linewidth=.65))
    bottom.set_yticks(range(3),["One missed leak\n849 sets","Training and\nvalidation checks\n150 sets",
                                "Two-event check\n50 sets"])
    bottom.set_ylim(2.5,-.5)
    bottom.tick_params(axis="y",labelsize=5.7,length=0,pad=2.2)
    bottom.set_title("(b) Screening sets with one missed leak",fontsize=6.8,pad=3)
    bottom.axvline(selected,color=star,linestyle="--",lw=.64)
    for ax,y in ((top,0),(bottom,2)):
        ax.scatter(selected,y,marker="*",s=31,color=star,edgecolors="white",linewidths=.45,zorder=5)
    bottom.text(1.115,.975,"FPR below ★",transform=bottom.transAxes,ha="center",
                va="top",fontsize=5.55,color="#35485A")
    for i,count in enumerate(counts):
        bottom.text(1.115,1-(i+.5)/3,f"{count} sets",transform=bottom.transAxes,
                    ha="center",va="center",fontsize=6.05,color=star if count==0 else "#35485A")
    fig.text(.028,.109,"Parameter sets per cell",ha="left",fontsize=5.8,color="#35485A")
    fig.text(.97,.109,"Blank: 0 sets",ha="right",fontsize=5.8,color="#35485A")
    legend=fig.add_axes([.067,.083,.866,.015])
    legend.imshow([range(1,7)],aspect="auto",cmap=palette,vmin=0,vmax=6,interpolation="none")
    legend.set_xticks(range(6),["1–4","5–9","10–19","20–39","40–79","80–103"],fontsize=5.8)
    legend.set_yticks([])
    legend.tick_params(axis="x",length=0,pad=1.3)
    for spine in legend.spines.values():
        spine.set_linewidth(.4)
        spine.set_color("#6D829A")
    fig.text(.5,.026,"★ Selected set (FPR 2.56%, FNR 0.016%)",
             ha="center",fontsize=6.0,color="#35485A")
    fig.savefig(ASSETS / "figure07.pdf",bbox_inches="tight",pad_inches=.016)
    plt.close(fig)


def draw_branch():
    source=DIAGNOSTICS/"图7_判定树实际分支.json"
    reading=json.loads(source.read_text(encoding="utf-8"))
    assert [r["feature"] for r in reading["conditions"]]==[1,12,4,10]
    assert round(reading["score"],3)==.851
    fig,ax=plt.subplots(figsize=(3.42,.94))
    fig.subplots_adjust(left=.012,right=.988,bottom=.02,top=.98)
    ax.set(xlim=(-.493,4.493),ylim=(0,1.02))
    ax.axis("off")
    titles=("F06\nMinimum AS\ntriplet score","F04\nMin. score\nposition","F12\nLinks missing\nrelationships",
            "F13\nFraction of\nevaluable triplets","Alert leaf")
    colors=("#FFBA49","#FFA52B","#FF8F17","#F7770B","#EA6108")
    for i,(title,color) in enumerate(zip(titles,colors)):
        ax.text(i,.985,title,ha="center",va="top",fontsize=6.18,linespacing=1.08,
                color="#863817" if i==4 else "#223247")
        ax.plot(i,.435,marker="s" if i==4 else "D",ms=3.9,color=color)
        if i==4:
            ax.text(i,.205,f'Review score\n{reading["score"]:.3f}',ha="center",va="center",fontsize=6.15,color="#863817")
            continue
        item=reading["conditions"][i]
        ax.text(i+.50,.555,f'{item["operator"]} {item["threshold"]:.4f}',ha="center",
                va="center",fontsize=6.1,color="#863817")
        ax.annotate("",xy=(i+.93,.435),xytext=(i+.08,.435),
                    arrowprops={"arrowstyle":"-|>","color":color,"lw":.76,"mutation_scale":5.2})
        for side in (-1,1):
            ax.plot((i,i,i+side*.16),(.39,.265,.157),
                    ls="--",lw=.41,color="#8793A0")
        ax.text(i,.065,"Other branches",ha="center",va="center",fontsize=5.7,color="#515865")
    fig.savefig(ASSETS/"figure08.pdf",pad_inches=.02,bbox_inches="tight")
    plt.close(fig)
