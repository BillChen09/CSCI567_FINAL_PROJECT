"""Aggregate held-out seed IDs and perform independent protocol and bias checks."""
from pathlib import Path
import csv, json, math
import numpy as np
from scipy.stats import t
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DS=['dtd','pets','caltech']
SHOTS=[1,2,4,8,16]
PRIMARY=['C-T','C-A','D-B','C-D','H80']
PAIRS=PRIMARY+['B-T','C-B','A-B','C-D_at_C','C-E','B-F','B-B_flat','B-Y_at_B',
               'D_at_C-G_shuffle_at_C','D_at_C-D_flat_at_C','C-KRR_at_C','C-KRR',
               'C-GY_at_C','C-GY','GY-T','C-A_at_beta','C-A_rms','strong-C','weak-C',
               'C_full-C','T_full-T','C_full-T_full','D_full-B_full','C_full-D_full',
               'C_full-A_full','B_full-T_full','C-Z','T-Z','B-Z','D-Z','C_full-Z','interaction']
def export(name,rows):
    with (HERE/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def stats(x):
    n=len(x)
    m=np.mean(x)
    sd=np.std(x,ddof=1)
    se=sd/np.sqrt(n)
    u,v=t.ppf([.95,.975],n-1)*se
    p=2*t.sf(abs(m)/se,n-1) if se>1e-12 else float(abs(m)<1e-10)
    return dict(mean=m,sd=sd,lo=m-v,hi=m+v,lo90=m-u,hi90=m+u,
                equivalent_1pp=bool(m-u>-1 and m+u<1),p=p)

def bias(X,y,V,z,W,si):
    # Remove the overall popularity of each text class and the row offset.
    # Study off-diagonal class structure without the one-hot label term.
    N=len(W)
    mask=~np.eye(N,dtype=bool)
    def structure(feat,labels):
        h=np.eye(N)[labels]
        mu=(h.T@feat/h.sum(0)[:,None])@W.T
        a=mu*mask
        for _ in range(6):
            a=(a-a.sum(0,keepdims=True)/(N-1))*mask
            a=(a-a.sum(1,keepdims=True)/(N-1))*mask
        return a[mask]
    return np.corrcoef(structure(X[si],y[si]),structure(V,z))[0,1]

def main():
    summary=[]; contrasts=[]; tests=[]; long=[]; hp=[]; diag=[]; raw_reps=[]
    rep_checks=[]; codes=set()
    for ds in DS:
        folder=next((ROOT/'features'/ds).glob('*/train.npz')).parent
        with np.load(folder/'train.npz') as pack:
            X,y,W=pack['x'].astype(float),pack['y'],pack['w'].astype(float)
        with np.load(folder/'val.npz') as pack:
            V,z=pack['x'].astype(float),pack['y']
        for k in SHOTS:
            records=[]
            for s in range(1,26):
                r=json.loads((HERE/'episodes'/f'{ds}_k{k}_s{s}.json').read_text())
                assert (ds,k,s)==(r['dataset'],r['shot'],r['seed'])
                codes.add(r['code'])
                assert folder.name==r['cache'][:64]
                assert len(set(r['support']))==len(W)*k and len(set(r['validation']))==len(W)*min(k,4)
                assert np.all(y[r['support']]==np.repeat(np.arange(len(W)),k))
                assert np.all(z[r['validation']]==np.repeat(np.arange(len(W)),min(k,4)))
                if s<=5:
                    old=json.loads((ROOT/'results'/f'{ds}_k{k}_s{s}.json').read_text())
                    for rr in old['rows']:
                        m=rr['method']
                        diff=r['metrics'][m]['acc']-rr['accuracy']
                        rep_checks.append(dict(dataset=ds,shot=k,seed=s,method=m,difference=diff))
                    continue
                records.append(r)
                meta=dict(dataset=ds,shot=k,seed=s)
                for m,x in r['metrics'].items():
                    assert 0<=x['acc']<=100
                    row=dict(**meta,method=m,acc=x['acc'],train=x.get('train'),lost_pct=None,
                             fixed_pct=None,change_pct=None,drift=x.get('drift'))
                    if 'lost' in x:
                        row.update(lost_pct=x['lost']*100/r['zero_correct'],
                                   fixed_pct=x['fixed']*100/(r['n_test']-r['zero_correct']),
                                   change_pct=x['changed']*100/r['n_test'])
                        assert abs((r['zero_correct']+x['fixed']-x['lost'])*100/r['n_test']-x['acc'])<1e-7
                    else:
                        assert len(x['reps'])==10 and abs(np.mean(x['reps'])-x['acc'])<1e-7
                        raw_reps.extend(dict(**meta,method=m,repeat=i+1,acc=v) for i,v in enumerate(x['reps']))
                    long.append(row)
                for m,(b,h,hits) in r['hp'].items():
                    hp.append(dict(**meta,method=m,beta=b,scale=h,correct=hits,
                                   n_val=len(z) if m.endswith('_full') else len(r['validation'])))
            meta=dict(dataset=ds,shot=k,n=len(records))
            assert len(records)==20
            data={}
            for m in records[0]['metrics']:
                sub=[row for row in long if row['dataset']==ds and row['shot']==k and row['method']==m]
                a=data[m]=np.array([row['acc'] for row in sub])
                def avg(key):
                    return None if sub[0][key] is None else np.mean([row[key] for row in sub])
                train=avg('train')
                summary.append(dict(**meta,method=m,mean=a.mean(),sd=a.std(ddof=1),
                    train=train,gap=None if train is None else train-a.mean(),
                    lost_pct=avg('lost_pct'),fixed_pct=avg('fixed_pct'),
                    change_pct=avg('change_pct'),drift=avg('drift')))
            for name in PAIRS:
                if name=='H80':
                    delta=(data['B']-data['T'])-.8*(data['C']-data['T'])
                elif name=='interaction':
                    delta=(data['C']-data['D'])-(data['A']-data['B'])
                else:
                    left,right=name.split('-')
                    delta=data[left]-data[right]
                rec=dict(**meta,contrast=name,**stats(delta),wins=int(np.sum(delta>1e-8)),
                         ties=int(np.sum(abs(delta)<=1e-8)),holm=None)
                contrasts.append(rec)
                if k>=4 and name in PRIMARY: tests.append(rec)
            c_t=np.mean(data['C']-data['T'])
            b_t=np.mean(data['B']-data['T'])
            corrs=[bias(X,y,V,z,W,r['support']) for r in records]
            diag.append(dict(**meta,C_T=c_t,B_T=b_t,GRR=b_t/c_t if c_t>=1 else None,
                H80=b_t-.8*c_t,offdiag_corr=np.mean(corrs),offdiag_sd=np.std(corrs,ddof=1),
                C_beta_min=sum(r['hp']['C'][0]==.5 for r in records),
                C_beta_max=sum(r['hp']['C'][0]==32 for r in records),
                C_reg_max=sum(r['hp']['C'][1]==3 for r in records),
                C_full_reg_max=sum(r['hp']['C_full'][1]==3 for r in records),
                sample_fraction=np.mean([r['centered_individual_fraction'] for r in records])))
    assert len(tests)==45 and len(codes)==1 and len(rep_checks)==600
    adj=0
    for j,row in enumerate(sorted(tests,key=lambda row:row['p'])):
        adj=max(adj,min(1,row['p']*(len(tests)-j)))
        row['holm']=adj
    for name,rows in [('accuracy',long),('hyperparameters',hp),('summary',summary),
                      ('contrasts',contrasts),('diagnostics',diag),('shuffles',raw_reps),
                      ('replication',rep_checks)]:
        export(name,rows)
    print('Unique implementation:',codes,'scores',len(long),'shuffles',len(raw_reps))
    print('Old results max abs diff',max(abs(r['difference']) for r in rep_checks))
    for row in diag:
        print(row['dataset'],row['shot'],*(f'{k}={v:.3f}' for k,v in row.items() if k not in meta and v is not None))

if __name__=='__main__':
    main()
