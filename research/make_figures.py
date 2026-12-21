import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

OUT = Path('paper/figures'); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7})
blue='#3b6ea8'; orange='#d17a22'; gray='#8a8a8a'; green='#4b8b5a'

def load(path, fallback=None):
    p=Path(path)
    if p.exists(): return json.load(open(p))
    return json.load(open(fallback))

e36=load('research/results/e36_transfer_5seed.json','research/results/e36_transfer.json')['summary']
e37=json.load(open('research/results/orbit_e37_prompt.json'))['conditions']
e33=load('research/results/e33_five_element_allfolds.json','research/results/e33_five_element.json')['summary']
e39=load('research/results/e39_recipe_ood_allfolds.json','research/results/e39_recipe_ood.json')['summary']
latin=json.load(open('research/results/latin_orbit_full.json'))['summary']
pyt=json.load(open('research/results/pythia_orbit.json'))['rows']
pyt_recipe=json.load(open('research/results/pythia_recipe.json'))['rows']
pyt_r=[np.mean([x['seen']['balanced'] for x in pyt if x['condition']=='random_random']),
       np.mean([x['unseen']['balanced'] for x in pyt if x['condition']=='random_random'])]
pyt_c=np.mean([x['seen']['balanced'] for x in pyt if x['condition']=='canonical_canonical'])
pyt_a=np.mean([x['seen']['balanced'] for x in pyt_recipe])
e42=json.load(open('research/results/e42_six_element_ood.json'))
e42s=e42['summary']
qwen_path=Path('research/results/e43_qwen_orbit.json')
qwen=json.load(open(qwen_path))['summary'] if qwen_path.exists() else None
five_rand=e33['random_random']['five_balanced']
five_canon=e33['canonical_canonical']['five_balanced']
five_asym=e39['five_balanced']

def cell(tr,te,ns='seen'):
    return e36[f'{tr}__{te}__{ns}']['ensemble_balanced']

# Figure 1: transfer summary and distribution shifts.
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.15), gridspec_kw={'width_ratios':[1.0,1.35]})
ax=axes[0]
conds=['random_random','canonical_random','random_canonical','canonical_canonical']
labels=['RR','CR','RC','CC']
x=np.arange(len(conds)); w=0.24
vals={
 'native seen':[cell(c,c,'seen') for c in conds],
 'raw unseen':[cell(c,'random_random','unseen') for c in conds],
 'canonicalized test':[cell(c,'canonical_canonical','seen') for c in conds],
}
for i,(lab,color) in enumerate([('native seen',blue),('raw unseen',orange),('canonicalized test',green)]):
    ax.bar(x+(i-1)*w, vals[lab], w, label=lab, color=color, alpha=0.94, linewidth=0)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0,1.05)
ax.set_yticks([0,.25,.5,.75,1.0])
ax.set_ylabel('balanced accuracy'); ax.set_title('(a) train/test interfaces', pad=4)
ax.axhline(1/3, color=gray, lw=0.7, ls=':')
ax.set_xlim(-0.5,3.55)

ax=axes[1]
groups=[
 ('prompt', [e37['random_random']['balanced_mean'], e37['canonical_canonical']['balanced_mean']]),
 ('5-element', [five_rand, five_canon, five_asym]),
 ('6-element', [e42s['random_random']['native_balanced'], e42s['canonical_canonical']['canonical_balanced'], e42s['random_canonical']['canonical_balanced']]),
 ('Latin', [latin['random_random']['balanced'], latin['canonical_canonical']['balanced']]),
 ('Pythia', [pyt_r[0], pyt_c, pyt_a]),
]
if qwen is not None:
    groups.append(('Qwen', [qwen['random_random']['seen_balanced'], qwen['canonical_canonical']['seen_balanced'], qwen['random_canonical']['canonical_balanced']]))
colors=[orange,blue,green]
height=0.23
for j,(name,vs) in enumerate(groups):
    y0=j
    offsets=(np.arange(len(vs))-(len(vs)-1)/2)*height
    for k,(v,off) in enumerate(zip(vs,offsets)):
        ax.barh(y0+off, v, height=height*0.9, color=colors[k], alpha=0.94, linewidth=0)
        ax.text(v+0.012, y0+off, f'{v:.2f}', va='center', ha='left', fontsize=5.8)
ax.set_yticks(range(len(groups))); ax.set_yticklabels([g[0] for g in groups])
ax.set_xlim(0,1.05); ax.set_ylim(-0.55,len(groups)-0.45)
ax.axvline(1/3, color=gray, lw=0.7, ls=':')
ax.set_xlabel('balanced accuracy'); ax.set_title('(b) distribution shifts', pad=18)
ax.legend(handles=[Patch(color=orange,label='random'),Patch(color=blue,label='canonical'),Patch(color=green,label='asymmetric')],
          loc='lower center', bbox_to_anchor=(0.5,1.00), frameon=False, ncol=3,
          fontsize=6.5, handlelength=1.0, columnspacing=0.9)
fig.subplots_adjust(left=0.075, right=0.985, bottom=0.16, top=0.84, wspace=0.34)
fig.savefig(OUT/'fig_overview.pdf'); fig.savefig(OUT/'fig_overview.png', dpi=220)
plt.close(fig)

# Figure 2: five-seed factorial and seen-name transfer matrix.
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={'width_ratios':[0.85,1.15]})
ax=axes[0]
mat=np.array([[cell('random_random','random_random','seen'),cell('random_canonical','random_canonical','seen')],
              [cell('canonical_random','canonical_random','seen'),cell('canonical_canonical','canonical_canonical','seen')]])
im=ax.imshow(mat, cmap='Blues', vmin=0.4, vmax=1.0)
ax.set_xticks([0,1]); ax.set_xticklabels(['facts random','facts canonical'])
ax.set_yticks([0,1]); ax.set_yticklabels(['symbols random','symbols canonical'])
for i in range(2):
    for j in range(2): ax.text(j,i,f'{mat[i,j]:.3f}',ha='center',va='center',color='black' if mat[i,j]<0.82 else 'white',fontsize=8)
ax.set_title('(a) 2x2 factorial (seen names)')
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)

ax=axes[1]
conds=['random_random','canonical_random','random_canonical','canonical_canonical']
mat2=np.array([[cell(tr,te,'seen') for te in conds] for tr in conds])
im=ax.imshow(mat2, cmap='Blues', vmin=0.3, vmax=1.0)
labels2=['RR','CR','RC','CC']
ax.set_xticks(range(4)); ax.set_xticklabels(labels2); ax.set_yticks(range(4)); ax.set_yticklabels(labels2)
ax.set_xlabel('test representation'); ax.set_ylabel('train representation')
for i in range(4):
    for j in range(4): ax.text(j,i,f'{mat2[i,j]:.2f}',ha='center',va='center',color='black' if mat2[i,j]<0.78 else 'white',fontsize=6.5)
ax.set_title('(b) train/test transfer (seen names)')
fig.text(0.5,0.012,'R = random, C = canonical; order is symbols,facts',ha='center',fontsize=6,color=gray)
fig.subplots_adjust(left=0.09, right=0.97, bottom=0.20, top=0.88, wspace=0.30)
fig.savefig(OUT/'fig_factorial.pdf'); fig.savefig(OUT/'fig_factorial.png', dpi=220)
plt.close(fig)
print('wrote figures; 5-element random/canonical/asymmetric =', five_rand, five_canon, five_asym)
