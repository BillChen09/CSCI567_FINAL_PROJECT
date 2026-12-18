"""Aggregate by paired seed and check endpoint replication."""
from analyze import HERE, DS, stats, np, t, json
from collections import defaultdict
import csv,sys
def write(name,rows):
    with (HERE/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def main(shots):
    rows=[]; summary=[]; pairs=[]; tests=[]; checks=[]
    tags=set()
    contrasts=['G-C','G-T','G-M','C-T','C-A','C-KRR','G-KRR','C-N','G@C-C','G-C@G','G-M@G','G@C-KRR@C','C-N@C','N@C-KRR@C','G@C-M@C','C-KRR@C','G-Z','C-Z','M-T','C@G-N@G','G-KRR@G']
    margins={'G-C':-1.,'G-T':0.,'G-M':0.}
    for ds in DS:
        for k in shots:
            groups=defaultdict(list)
            for seed in [6,*range(46,86)]:
                f=HERE/'rho_matched'/f'{ds}_k{k}_s{seed}.json'
                r=json.loads(f.read_text())
                tags.add(r['tag'])
                assert (r['dataset'],r['shot'],r['seed'])==(ds,k,seed)
                nt,ns,zero=r['n_test'],r['n_train'],r['zero']
                assert len(r['rows'])==len(set((x[0],x[1]) for x in r['rows']))==70
                assert ns==len(set(r['support'])) and len(set(r['validation']))*k==4*ns
                if seed==6:ref=json.loads((HERE/'episodes'/f.name).read_text())
                for v,m,b,h,hits,ok,lost,fixed,train,disagree in r['rows']:
                    assert zero-lost+fixed==ok and 0<=ok<=nt and 0<=train<=ns
                    if seed==6:
                        if m in ('T','A','C','G','KRR'):
                            label=('GY' if m=='G' else m)+('_full' if v=='full' else '')
                            diff=ok-round(ref['metrics'][label]['acc']*nt/100)
                            assert abs(diff)<=1 and [b,h,hits]==ref['hp'][label]
                            checks.append(dict(dataset=ds,shot=k,validation=v,method=m,diff=diff))
                        continue
                    a=dict(dataset=ds,shot=k,seed=seed,validation=v,method=m,beta=b,scale=h,val_hits=hits,
                        acc=100*ok/nt,train=100*train/ns,lost=100*lost/zero,fixed=100*fixed/(nt-zero),vs_C=100*disagree/nt,zero=100*zero/nt)
                    rows.append(a);groups[v,m].append(a)
            for v in ['small','full']:
                vals={}
                for (vv,m),g in groups.items():
                    if vv!=v:continue
                    assert [r['seed'] for r in g]==list(range(46,86))
                    def vec(key):return np.array([r[key] for r in g])
                    vals[m]=vec('acc')
                    u=stats(vals[m])
                    summary.append(dict(dataset=ds,shot=k,validation=v,method=m,mean=u['mean'],sd=u['sd'],lo=u['lo'],hi=u['hi'],
                                    train=vec('train').mean(),gap=(vec('train')-vals[m]).mean(),lost=vec('lost').mean(),fixed=vec('fixed').mean(),
                                    vs_C=vec('vs_C').mean(),zero=g[0]['zero']))
                vals['Z']=vec('zero')
                assert np.all(vals['G']==vals['G@G']) and np.all(vals['C']==vals['C@C'])
                for pair in contrasts:
                    l,r=pair.split('-')
                    x=vals[l]-vals[r]
                    a=dict(dataset=ds,shot=k,validation=v,contrast=pair,**stats(x),wins=int((x>1e-8).sum()),ties=int((np.abs(x)<1e-8).sum()),threshold=None,p_one=None,holm=None)
                    if k==16 and v=='small' and pair in margins:
                        a['threshold']=margins[pair]
                        a['p_one']=float(t.sf((a['mean']-margins[pair])*np.sqrt(len(x))/a['sd'],len(x)-1))
                        tests.append(a)
                    pairs.append(a)
    assert len(tags)==1 and len(tests)==9
    adj=0.
    for i,a in enumerate(sorted(tests,key=lambda a:a['p_one'])):
        adj=max(adj,min(1.,a['p_one']*(9-i)))
        a['holm']=adj
    for a in tests:print(a['dataset'],a['contrast'],'%.3f [%.3f, %.3f] adj=%.4g'%(a['mean'],a['lo'],a['hi'],a['holm']))
    print(len(rows),'rows',len(checks),'checks, count mismatches',sum(a['diff']!=0 for a in checks))
    if len(shots)==3:
        assert len(rows)==25200
        for name,a in [('rho_scores',rows),('rho_summary',summary),('rho_contrasts',pairs),('rho_checks',checks)]:write(name,a)
if __name__=='__main__':main([16] if '--preview' in sys.argv else [16,8,4])
