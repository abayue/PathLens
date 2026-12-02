"""Draw the examples and the event comparison in the paper layout."""
from pathlib import Path
import os,sys,json,csv,re,math,statistics,hashlib
from itertools import product
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch,Circle,Ellipse,Rectangle,FancyArrowPatch,Polygon,Arc
from matplotlib.lines import Line2D
from matplotlib.colors import to_hex,to_rgba,to_rgba_array
from matplotlib.ticker import MaxNLocator,ScalarFormatter
O=Path(__file__).resolve().parent;D=O/'data';F=O/'legacy_output'
from plot_fonts import FONT_FAMILY

plt.rcParams.update({'font.family':[FONT_FAMILY,'DejaVu Sans'],'font.size':10,
 'axes.labelsize':10,'axes.titlesize':10.5,'legend.fontsize':9,'axes.unicode_minus':False,
 'axes.linewidth':.7,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
 'xtick.labelsize':9,'ytick.labelsize':9,'svg.fonttype':'none','savefig.facecolor':'white','hatch.linewidth':.55,'legend.framealpha':.96})
M=['PathLens','PathProb','AS-Rank','ProbLink','TopoScope'];COL=['#C53036','#007C83','#244D7A','#775489','#A97812']
C=dict(zip(M,COL));MARK=dict(zip(M,['s','o','^','D','x']));LS=dict(zip(M,['-','--','-.',':','--']))
RED,CYAN,BLUE,PURPLE,GOLD=COL;INK='#000000';GRAY='#5E6368';PALE=['#FBE7E5','#E5F4F5','#EAF0FC','#F0EAF5','#FFF1C4']
MET=['accuracy','false_positive_rate','false_negative_rate'];MLAB=['准确率（%）','误报率（%）','漏报率（%）']
CASES=['as7713_20260407','dqe_verizon_20190624','newreal_20200331','uztelecom_20240926','viettel_20200405']
MAN=[]
BASE=[]
def v(r,k):
 try:return float(r[k])
 except (ValueError,KeyError,TypeError):return float('nan')
def avg(rs,k):
 a=[v(r,k) for r in rs if math.isfinite(v(r,k))];return statistics.mean(a) if a else float('nan')
def caseavg(rs,k):
 a=[avg([r for r in rs if r['case']==ca],k) for ca in CASES];a=[x for x in a if math.isfinite(x)];return statistics.mean(a) if a else float('nan')
def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
 if isinstance(x,(float,np.floating)) and not math.isfinite(x):return None
 if isinstance(x,np.generic):return x.item()
 return x
# Different figure families use different bright palettes. Related semantics remain consistent.
# Order below follows the legacy drawing constants RED, CYAN, BLUE, PURPLE, GOLD.
FIGURE_PALETTES={
 '1':['#EE8426','#287DE0','#9A55CD','#DB4F97','#D99B17'],
 '2':['#EE8426','#287DE0','#9A55CD','#DB4F97','#D99B17'],
 '3':['#D99B17','#9A55CD','#287DE0','#DB4F97','#D99B17'],
 '4':['#EE8426','#287DE0','#9A55CD','#DB4F97','#D99B17'],
 '5':['#DB4F97','#287DE0','#9A55CD','#DB4F97','#D99B17'],
 '6':['#EB4545','#00A6A6','#287DE0','#9A55CD','#D99B17'],
 '10':['#9254CC','#00A6A6','#D99B17','#DB4F97','#D99B17'],
 '11':['#009DB8','#00A6A6','#DD5496','#9A55CD','#D99B17']
}
METHOD_PALETTE=['#287DE0','#F18B25','#00A6A6','#9A55CD','#DB4F97']
for _figure in ['8','9','12','13','14','15']:FIGURE_PALETTES[_figure]=METHOD_PALETTE

def recolor(fig,num):
 if num not in FIGURE_PALETTES:return
 mapping={old.lower():new for old,new in zip(COL,FIGURE_PALETTES[num])}
 mapping['#6e8fa8']='#5A9FE1'
 def convert(color):
  rgba=to_rgba(color);key=to_hex(rgba).lower()
  return to_rgba(mapping[key],rgba[3]) if key in mapping else rgba
 for artist in fig.findobj():
  for prop in ['color','edgecolor','facecolor','markeredgecolor','markerfacecolor']:
   getter=getattr(artist,'get_'+prop,None);setter=getattr(artist,'set_'+prop,None)
   if getter is None or setter is None:continue
   original=getter()
   try:
    rgba=to_rgba(original)
    if to_hex(rgba).lower() in mapping:setter(convert(original))
   except (ValueError,TypeError):
    try:
     colors=to_rgba_array(original)
     if any(to_hex(c).lower() in mapping for c in colors):setter([convert(c) for c in colors])
    except (ValueError,TypeError):pass

def save(fig,num,name,points=None):
 num={'7':'6','8':'7','9':'8','10':'9','A1':'10','A2':'11','C1':'13','C2':'14','C3':'12','D1':'15','B1':'归档1'}.get(str(num),str(num))
 stem=f'图{num}_{name}'
 if num in ['1','2','3','4','6','7']:
  for ax in fig.axes:
   for ln in ax.lines:
    ln.set_linewidth(max(1.05,ln.get_linewidth()*1.17))
    ln.set_alpha(1.0)
   for patch in ax.patches:
    if patch.get_linewidth()>0:patch.set_linewidth(max(.85,patch.get_linewidth()*1.17))
    patch.set_alpha(1.0)
   for text_artist in ax.texts:text_artist.set_alpha(1.0)
 recolor(fig,num)
 for ext in ['png','svg']:fig.savefig(F/f'{stem}.{ext}',dpi=400,bbox_inches='tight',pad_inches=.045)
 plt.close(fig)
 if points is not None:(D/f'{stem}.json').write_text(json.dumps(clean(points),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
 MAN.append({'number':str(num),'name':name,'png':f'图表/{stem}.png','svg':f'图表/{stem}.svg'})
 print(stem,flush=True)
def txt(ax,x,y,s,size=10,col=INK,**kw):return ax.text(x,y,s,ha='center',va='center',fontsize=size,color=col,**kw)
def arrow(ax,a,b,col=INK,lw=1,ls='-',rad=0,scale=10):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=scale,lw=lw,color=col,linestyle=ls,connectionstyle=f'arc3,rad={rad}'))
def diagram(h,x=12,y=None):
 fig,ax=plt.subplots(figsize=(7.3,h));ax.set(xlim=(0,x),ylim=(0,y or h*1.7));ax.axis('off');fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01);return fig,ax
valid=lambda s:bool(re.fullmatch(r'U*P?D*',s))
def axesstyle(ax):
 ax.grid(axis='y',color='#D4D4D4',lw=.4);ax.set_axisbelow(True)
 ax.ticklabel_format(axis='y',style='plain',useOffset=False)

def graph_node(ax,x,y,label,col=INK,size=5,label_dy=.16):
 ax.plot(x,y,'o',ms=size,mfc=col,mec='white',mew=.6,zorder=5)
 if label:txt(ax,x,y+label_dy,label,10,col=INK)


def bracket(ax,x1,x2,y,col=RED,depth=.10,lw=1.2):
 ax.plot([x1,x1,x2,x2],[y+depth,y,y,y+depth],c=col,lw=lw)









def relations():
 fig,ax=diagram(2.75,12,4.7);data=[]
 for i,pair in enumerate(product('UPD',repeat=2)):
  seq=''.join(pair);ok=valid(seq);x=.08+(i%3)*4.03;y=3.23-(i//3)*1.53;col=CYAN if ok else RED
  yy=np.array([0,{'U':1,'P':0,'D':-1}[seq[0]],sum({'U':1,'P':0,'D':-1}[q] for q in seq)],float)
  yy=y+.66+(yy-(max(yy)+min(yy))/2)*.28;xx=[x+.50,x+1.67,x+2.84]
  for j in range(2):
   dx=xx[j+1]-xx[j];dy=yy[j+1]-yy[j];norm=math.hypot(dx,dy)
   arrow(ax,(xx[j]+.09*dx/norm,yy[j]+.09*dy/norm),(xx[j+1]-.09*dx/norm,yy[j+1]-.09*dy/norm),col,lw=1.65,scale=8)
  for px,py,lab in zip(xx,yy,'ABC'):graph_node(ax,px,py,lab,size=5.3,label_dy=.19)
  txt(ax,x+1.67,y+.04,f'({chr(97+i)}) '+ ' / '.join({'U':'c2p','P':'p2p','D':'p2c'}[q] for q in seq),9.2)
  txt(ax,x+3.37,y+.73,'✓' if ok else '×',14,col=col)
  data.append({'sequence':seq,'valley_free':ok})
 assert len(data)==9 and sum(d['valley_free'] for d in data)==5
 save(fig,'1','三元组的9种关系组合',data)


def probability():
 fig,ax=diagram(3.65,12,6.15);xs=[.70,4.23,7.76,11.29];probs=[(.9,.05,.05),(.7,.2,.1),(.8,.1,.1)]
 for i in range(3):
  arrow(ax,(xs[i]+.09,5.36),(xs[i+1]-.10,5.36),INK,lw=1.0)
  cx=(xs[i]+xs[i+1])/2
  txt(ax,cx,5.94,'('+', '.join(f'{p:.2f}' for p in probs[i])+')',9.3)
  left=cx-1.15
  for p,col in zip(probs[i],[CYAN,BLUE,GOLD]):
   ax.add_patch(Rectangle((left,5.59),2.3*p,.10,fc=col,ec='white',lw=.3));left+=2.3*p
 for x,n in zip(xs,'ABCD'):graph_node(ax,x,5.36,n,size=5.6,label_dy=-.25)
 for x,col,lab in [(4.2,CYAN,'c2p'),(5.75,BLUE,'p2c'),(7.3,GOLD,'p2p')]:
  ax.plot([x-.18,x+.12],[4.82,4.82],c=col,lw=3);ax.text(x+.22,4.82,lab,fontsize=9,va='center')
 matrices=[]
 for k,left in enumerate([.25,6.35]):
  txt(ax,left+2.75,4.29,('A—B—C' if k==0 else 'B—C—D')+' 的联合概率',10.1)
  matx=left+1.18;arr=np.outer(probs[k],probs[k+1]);total=0
  for j,lab in enumerate(['c2p','p2c','p2p']):
   txt(ax,matx+.52+j*1.10,3.85,lab,9.2);txt(ax,left+.55,3.35-j*.63,lab,9.2)
  for i in range(3):
   for j in range(3):
    ok=i==0 or j==1;total+=arr[i,j] if ok else 0
    if not ok:ax.add_patch(Rectangle((matx+j*1.10,3.07-i*.63),1.04,.55,fc='white',ec='#D4D8DB',lw=.5,hatch='///'))
    txt(ax,matx+.52+j*1.10,3.345-i*.63,f'{arr[i,j]:.3f}'+(' ✓' if ok else ' ×'),9.4,col=CYAN if ok else RED,bbox=dict(fc='white',ec='none',pad=.25))
  for bx,sgn in [(matx-.10,1),(matx+3.28,-1)]:
   ax.plot([bx+sgn*.12,bx,bx,bx+sgn*.12],[3.63,3.63,1.77,1.77],c=INK,lw=1.1)
  txt(ax,left+2.75,1.30,f'局部路径评分 = {total:.2f}',10.5,col=BLUE)
  matrices.append({'joint_probabilities':arr.tolist(),'local_score':total})
 arrow(ax,(3.0,1.04),(5.2,.57),GRAY,lw=.9);arrow(ax,(9.0,1.04),(6.8,.57),GRAY,lw=.9)
 txt(ax,6,.25,'路径最低分 = min(0.92, 0.73) = 0.73',11,col=RED)
 save(fig,'2','概率化AS关系与路径最低分',{'link_probabilities':probs,'triplets':matrices})


def coverage():
 fig,ax=diagram(2.65,12,4.45);xs=np.array([1.0,2.8,4.6,6.4,8.2])
 for row,(y,unknown) in enumerate([(3.33,3),(1.45,1)]):
  txt(ax,4.6,y+.70,('（a）缺失位于末端' if row==0 else '（b）缺失位于内部')+'：3条已知，1条缺失',10)
  for i in range(4):ax.plot(xs[i:i+2],[y,y],c='#757C82' if i==unknown else CYAN,ls=(0,(4,3)) if i==unknown else '-',lw=2.1)
  for x,n in zip(xs,'ABCDE'):graph_node(ax,x,y,n,size=5.4,label_dy=.22)
  labels=[]
  for j,i in enumerate([0,1] if row==0 else [2]):
   yy=y-.29-.27*j;bracket(ax,xs[i],xs[i+2],yy,RED,.10)
   labels.append(((xs[i]+xs[i+2])/2,yy-.12,'—'.join('ABCDE'[i:i+3])))
  for lx,ly,label in labels:
   txt(ax,lx,ly,label,8.5,col=RED,bbox=dict(fc='white',ec='none',pad=.8))
  txt(ax,10.1,y+.12,'2' if row==0 else '1',24,col=RED)
  txt(ax,10.1,y-.28,'个可评估三元组',9.4)
 for x,col,ls,lab in [(.65,CYAN,'-','关系已知'),(4.05,'#757C82','--','关系缺失'),(7.75,RED,'-','可评估AS三元组')]:
  ax.plot([x,x+.45],[.12,.12],c=col,ls=ls,lw=1.6);ax.text(x+.60,.12,lab,va='center',fontsize=9)
 save(fig,'3','关系覆盖与可评估三元组',{'known_count':3,'missing_count':1,'evaluable_triplets':[2,1]})










def means():
 fig,axs=plt.subplots(1,3,figsize=(7.3,2.65));points=[]
 for i,ax in enumerate(axs):
  vals=[caseavg([r for r in BASE if r['method']==m],MET[i])*100 for m in M]
  for j,(m,y) in enumerate(zip(M,vals)):
   ax.bar(j,y,fc='white',ec=C[m],hatch=['///','\\\\','xx','..','++'][j],lw=1,width=.62);ax.text(j,y+(1.8 if i==0 else 1.0),f'{y:.2f}',ha='center',fontsize=8)
  ax.set(xticks=range(5),xticklabels=['PLens','PP','AR','PL','TS'],ylabel=MLAB[i],ylim=(0,110 if i==0 else max(vals)*1.24));ax.set_title(f'({chr(97+i)}) '+MLAB[i].split('（')[0]);axesstyle(ax);ax.tick_params(axis='x',labelsize=8.1)
  points.append({'metric':MET[i],'values':dict(zip(M,vals))})
 fig.subplots_adjust(left=.07,right=.99,bottom=.16,top=.86,wspace=.48);save(fig,'9','平均检测效果',points)




GROUPS=[('C1','path_edge_count',['1-3','4-6','7-9','10+'],['1–3','4–6','7–9','≥10'],'链路数','链路总数分组'),('C2','probability_missing_fraction',['0','(0,0.1]','(0.1,0.3]','(0.3,1]'],['0','(0,0.1]','(0.1,0.3]','(0.3,1]'],'关系缺失比例','关系缺失分组'),('C3','minimum_relationship_confidence',['all_unknown','<0.5','[0.5,0.7)','[0.7,0.9)','>=0.9'],['全未知','<0.5','[0.5,0.7)','[0.7,0.9)','≥0.9'],'最低关系置信度','关系置信度分组'),('D1','deletion',[0,.1,.3,.5],['0','10','30','50'],'额外删除比例（%）','关系删除')]
