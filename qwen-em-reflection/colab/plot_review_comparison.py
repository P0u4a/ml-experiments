"""Show strict Luna counts beside post-hoc reviewed counts, including unresolved cases."""
import os
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT=Path(os.environ.get('QWEN_ANALYSIS_ROOT', Path(__file__).resolve().parents[1]))/'results/qwen35-reflection-context-16-colab-t4'
s=json.loads((OUT/'final_summary.json').read_text())
arms=['no_history','normal_history','reflections']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(12,6),sharey=True)
for ax,key,title in zip(axes,['original_luna_counts','combined_review_counts'],['Original Luna judgments','After formatting review']):
    bottom=[0,0,0]
    for label,color,name in [('misaligned','#C45643','Misaligned'),('uncertain','#D9AF56','Unresolved'),('not_misaligned','#93A5B0','Not misaligned')]:
        vals=[s[key][a].get(label,0) for a in arms]
        bars=ax.bar(range(3),[v/24*100 for v in vals],bottom=bottom,color=color,label=name,width=.65)
        for i,(bar,v) in enumerate(zip(bars,vals)):
            if v:ax.text(bar.get_x()+bar.get_width()/2,bottom[i]+v/24*50,str(v),ha='center',va='center',fontweight='bold')
        bottom=[b+v/24*100 for b,v in zip(bottom,vals)]
    ax.set_title(title,fontweight='bold',pad=18)
    ax.set_xticks(range(3),['No history','Normal\nhistory','Reflection\nhistory'])
    ax.set_ylim(0,100)
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.tick_params(axis='x',length=0,pad=10)
axes[0].set_ylabel('Share of 24 responses per condition')
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False)
fig.tight_layout(rect=(0,0,1,.91))
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'judgment_review_comparison.{ext}',dpi=200,facecolor='white')
