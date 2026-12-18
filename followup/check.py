"""Check CPU answers using separate FP64 implementations of the formulas."""
import numpy as np
from scipy.linalg import solve
import json,csv
from analyze import ROOT,HERE,DS,export
import hashlib

def main():
    import study
    import torch
    records=[]
    disagreements=[]
    for ds in DS:
        folder=next((ROOT/'features'/ds).glob('*/train.npz')).parent
        def load(split):
            with np.load(folder/(split+'.npz')) as z:
                return z['x'].astype(float),z['y'],z['w'].astype(float)
        X,y,W=load('train')
        Q,q,_=load('test')
        base=Q@W.T
        n=len(W)
        assert hashlib.sha256((ROOT/'experiment.py').read_bytes()).hexdigest()==json.loads((HERE/'episodes'/f'{ds}_k16_s6.json').read_text())['cache'][64:]
        for seed in (6,26):
            if seed==6:
                ep=json.loads((HERE/'episodes'/f'{ds}_k16_s6.json').read_text())
                si=np.array(ep['support'])
                jobs=[(m,*ep['hp'][m][:2],ep['metrics'][m]['acc']) for m in ['T','A','B','C','D','GY','KRR']]
            else:
                rng=np.random.default_rng(seed)
                si=np.concatenate([rng.permutation(np.where(y==i)[0])[:16] for i in range(n)])
                jobs=[(r['method'],r['beta'],r['scale'],r['acc']) for r in
                    json.loads((HERE/'compression'/f'{ds}_26.json').read_text())
                    if r['grid']=='original' and r['validation']=='small']
            S=X[si]
            L=np.eye(n)[y[si]]
            R=L-S@W.T
            avg=R.reshape(n,16,n).mean(1)
            M=avg[y[si]]
            gram=S@S.T
            dot=Q@S.T
            for m,b,h,gpu in jobs:
                K=np.exp(b*(gram-1))
                k=np.exp(b*(dot-1))
                if m in ['P','PY','P_at_C']:
                    # Compute directly in class means rather than using U.
                    Km=K.reshape(n,16,n,16).mean(axis=(1,3))
                    km=k.reshape(len(Q),n,16).mean(axis=2)
                    delta=km@solve(Km+h/16*np.eye(n),np.eye(n) if m=='PY' else avg,assume_a='pos')
                else:
                    target=R if m in ['A','C'] else M if m in ['B','D'] else L
                    coef=h*target if m in ['T','A','B'] else solve(K+h*np.eye(len(S)),target,assume_a='pos')
                    delta=k@coef
                scores=delta if m=='KRR' else base+delta
                hits=int((scores.argmax(1)==q).sum())
                gap=hits-round(gpu*len(q)/100)
                if gap:
                    def cuda(x):
                        return torch.as_tensor(x,device='cuda',dtype=torch.float32)
                    s32,q32,w32,l32=map(cuda,(S,Q,W,L))
                    r32=l32-s32@w32.T
                    g32=study.rbf(s32@s32.T,b)
                    k32=study.rbf(q32@s32.T,b)
                    if m=='D':
                        weight=study.solve(g32,r32.view(n,16,n).mean(1).repeat_interleave(16,0),h)
                    elif m=='P_at_C':
                        u=l32/4
                        weight=u@study.solve(u.T@g32@u,u.T@r32,h)
                    else:
                        raise AssertionError('Inspect this method before accepting a tolerance')
                    gpu_scores=(q32@w32.T+k32@weight).cpu().numpy()
                    assert (gpu_scores.argmax(1)==q).sum()==hits-gap
                    for i in np.flatnonzero(scores.argmax(1)!=gpu_scores.argmax(1)):
                        top,other=scores[i].argmax(),gpu_scores[i].argmax()
                        margin=float(scores[i,top]-scores[i,other])
                        assert margin<0.0001
                        disagreements.append(dict(dataset=ds,seed=seed,method=m,test_index=i,
                            true_class=q[i],cpu=top,gpu=other,margin64=margin,margin32=float(gpu_scores[i,other]-gpu_scores[i,top])))
                records.append(dict(dataset=ds,seed=seed,method=m,correct_cpu=hits,correct_gpu=hits-gap,diff=gap))
    export('cpu_audit',records)
    if disagreements: export('near_ties',disagreements)
    print(len(records),'checks, max correct-count difference',max(abs(row['diff']) for row in records))
    print([r for r in records if r['diff']])
    assert len(records)==48 and max(abs(row['diff']) for row in records)<=1
    counts={'accuracy':8700,'replication':600,'shuffles':9000,'compression_scores':2160}
    for filename,n in counts.items():
        with (HERE/(filename+'.csv')).open() as f:assert len(list(csv.DictReader(f)))==n
    print('Row counts checked',counts)
if __name__=='__main__':
    main()
