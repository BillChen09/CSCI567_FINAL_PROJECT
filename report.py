"""Verify the paired runs and save an offline report alongside the CSVs."""
import csv
from pathlib import Path
from collections import Counter
from itertools import product
from math import isclose
from statistics import mean
from experiment import SEEDS,SHOTS,METHODS

def report(folder):
    def read(name):
        with (folder/(name+'.csv')).open(encoding='utf-8',newline='') as stream:
            return list(csv.DictReader(stream))
    labels={'dtd':'DTD','pets':'OxfordPets','caltech':'Caltech101'}
    raw=read('accuracy')
    settings={(r['dataset'],int(r['shot']),int(r['seed']),r['method']):float(r['accuracy']) for r in raw}
    datasets=[k for k in labels if any(d==k for d,*rest in settings)]
    assert len(settings)==len(raw) and set(settings)==set(product(datasets,SHOTS,SEEDS,METHODS))
    assert all(0<=a<=100 for a in settings.values())
    repeats=read('shuffles')
    counts=Counter((r['dataset'],int(r['shot']),int(r['seed']),r['method']) for r in repeats)
    assert set(counts)==set(product(datasets,SHOTS,SEEDS,'EF')) and set(counts.values())=={10}
    for d,s in product(datasets,SEEDS):
        for a,b in ['AB','CD','CE']:
            assert isclose(settings[d,1,s,a],settings[d,1,s,b],abs_tol=1e-6)
    stats={(r['dataset'],int(r['shot']),r['method']):r for r in read('summary')}
    effects={(r['dataset'],int(r['shot']),r['contrast']):r for r in read('effects')}
    grr={(r['dataset'],int(r['shot'])):r['grr'] for r in read('grr')}
    names=['Zero-shot CLIP','Tip-Adapter','Local residual','Local class mean','ProKeR',
           'Global class mean','Within-class shuffle','Confusion shuffle']
    lines=['# Few-shot visual classification with CLIP RN50','',
           'Top-1 accuracy in percent, mean ± sample SD over five paired draws. '
           'Every draw uses the same test set. The intervals quantify variation from '
           'support and validation sampling, with ten shuffle repeats averaged per draw.','']
    brief=[]
    for d in datasets:
        lines+=['## '+labels[d],'','|Method|1-shot|2-shot|4-shot|8-shot|16-shot|','|---|---:|---:|---:|---:|---:|']
        for m,name in zip(METHODS,names):
            line=[f'{m} · {name}']
            for k in SHOTS:
                t=stats[d,k,m]
                line.append(f"{float(t['mean']):.2f} ± {float(t['sd']):.2f}")
            lines.append('|'+'|'.join(line)+'|')
        lines+=['','Paired differences in percentage points with 95% t intervals','',
                '|Contrast|1-shot|2-shot|4-shot|8-shot|16-shot|','|---|---:|---:|---:|---:|---:|']
        for m in ['C-T','B-T','C-B','C-A','D-B','A-B','C-D','C-E','B-F','interaction']:
            items=[m]
            for k in SHOTS:
                t=effects[d,k,m]
                items.append('%+.2f [%.2f, %.2f]'%tuple(float(t[v]) for v in ['mean','ci_low','ci_high']))
            lines.append('|'+'|'.join(items)+'|')
        lines+=['|GRR|'+'|'.join(f'{float(grr[d,k]):.1%}' if grr[d,k] else '—' for k in SHOTS)+'|','']
        brief.append(d+' '+ ' '.join(m+'='+format(float(stats[d,16,m]['mean']),'.2f') for m in METHODS))
        for k in SHOTS:
            brief.append(f'{d} k{k} '+ ' '.join(m+'='+format(float(stats[d,k,m]['mean']),'.2f') for m in 'TBCDEFA'))
    lines+=['GRR uses (B − T) / (C − T) computed from seed means. A dash marks C − T below 1 pp. '
            'Interaction equals (C − D) − (A − B). E shares parameters with C and F with B. '
            'Hyperparameters were chosen on validation data only. The 1-shot A/B and C/D/E checks passed.','']
    (folder/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Verified:', len(settings),'scores and',len(repeats),'repeated evaluations')
    print('\n'.join(brief),flush=True)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,len(datasets),figsize=(5.1*len(datasets),8),squeeze=False)
    for j,d in enumerate(datasets):
        a,b=axes[:,j]
        for m,c in zip('ZTABCD',['#79828f','#cf7217','#9654af','#008377','#124ba0','#b63155']):
            a.plot(range(5),[float(stats[d,k,m]['mean']) for k in SHOTS],marker='o',label=m,
                   color=c,linestyle='--' if m in 'ZAD' else '-',lw=2 if m in 'BC' else 1.4)
        a.set_title(labels[d])
        a.set_ylabel('Top-1 accuracy (%)')
        b.axhline(0,lw=.8,color='grey')
        for h,m in enumerate(['C-B','C-D','C-E','B-F']):
            rows=[effects[d,k,m] for k in SHOTS]
            b.errorbar([i+(h-1.5)*.09 for i in range(5)],[float(r['mean']) for r in rows],
                       yerr=[float(r['ci_high'])-float(r['mean']) for r in rows],fmt='o',label=m,capsize=2)
        b.set_ylabel('Paired difference (pp), 95% CI')
        for ax in [a,b]:
            ax.set_xticks(range(5),[str(k) for k in SHOTS])
            ax.set_xlabel('Shots per class')
            ax.grid(axis='y',alpha=.18)
            ax.legend(ncol=3 if ax is a else 2,fontsize=8)
    fig.tight_layout()
    fig.savefig(folder/'comparison.png',dpi=160)
    plt.close(fig)

if __name__=='__main__':
    report(Path(__file__).resolve().parent/'results')
