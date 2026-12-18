"""Residual-strength sweep and query/class ablations. See rho_protocol.md."""
from study import HERE, load, sample, rbf, solve, one_hot, DATASETS, BETAS, GRID, CODE
import torch, numpy as np, json, hashlib, time
from pathlib import Path
DEST=HERE/'rho_matched'
TAG=hashlib.sha256(Path(__file__).read_bytes()+CODE.encode()).hexdigest()
RS=(0.,.25,.5,.75,1.,1.25,1.5,2.)
RN=['G','r25','r50','r75','C','r125','r150','r200']
ALL=RN+['T','A','KRR','N','M']
PARAMS=[(b,h) for b in BETAS for h in GRID]
def byclass(w,n,s):
    return w.view(n,s,n).mean(1).repeat_interleave(s,0)
def blend(g,c,r):
    if r==0:return g
    if r==1:return c
    return g*(1-r)+c*r
@torch.inference_mode()
def run(ds,data,s,seed):
    X,y,V,z,Q,q,W=data
    n=len(W)
    si=sample(y.cpu().numpy(),s,seed,n)
    vi=sample(z.cpu().numpy(),4,seed+10000,n)
    S=X[si]
    assert torch.equal(y[si],torch.arange(n,device=W.device).repeat_interleave(s))
    Y=one_hot(y[si],n).float()
    base=S@W.T
    R=Y-base
    # Match study.py's FP32 matrix layout, including its third target.
    mu=R.reshape(n,s,n).mean(1).repeat_interleave(s,0)
    rhs=torch.cat([R,mu,Y],1)
    gram=S@S.T
    vd=V@S.T
    vb=V@W.T
    vals=[]
    for b in BETAS:
        K,k=rbf(gram,b),rbf(vd,b)
        t,a,_=(k@torch.cat([Y,R,mu],1)).chunk(3,1)
        for h in GRID:
            w=solve(K,rhs,h)
            c,_,g=(k@w).chunk(3,1)
            m=k@byclass(w.chunk(3,1)[2],n,s)
            scores=torch.stack([vb+blend(g,c,r) for r in RS]+[vb+h*t,vb+h*a,g,c,vb+m])
            ok=scores.argmax(-1)==z
            vals.append(torch.stack([ok[:,vi].sum(1),ok.sum(1)]))
    val=torch.stack(vals).cpu().numpy()
    assert val.shape==(56,2,len(ALL))
    jobs={}
    for j,v in enumerate(['small','full']):
        hp=dict(zip(ALL,val[:,j].argmax(axis=0).tolist()))
        for m,h in hp.items(): jobs[v,m]=(m,h)
        for anchor in ('C','G'):
            for m in RN+['KRR','N','M']:
                jobs[v,m+'@'+anchor]=(m,hp[anchor])
    qb=Q@W.T
    qd=Q@S.T
    orig=qb.argmax(1)==q
    preds={}
    raw={}
    for ix in sorted(set(h for m,h in jobs.values())):
        b,h=PARAMS[ix]
        K,k=rbf(gram,b),rbf(qd,b)
        wc,_,wg=solve(K,rhs,h).chunk(3,1)
        wm=byclass(wg,n,s)
        g,c,m=(k@torch.cat([wg,wc,wm],1)).chunk(3,1)
        sg,sc,sm=(K@torch.cat([wg,wc,wm],1)).chunk(3,1)
        for name in sorted(set(m for m,i in jobs.values() if i==ix)):
            if name in RN:
                r=RS[RN.index(name)]
                out=qb+blend(g,c,r)
                train=base+blend(sg,sc,r)
            elif name in ['T','A']:
                w=h*(Y if name=='T' else R)
                out,train=qb+k@w,base+K@w
            else:
                out,train={'KRR':(g,sg),'N':(c,sc),'M':(qb+m,base+sm)}[name]
            pred=out.argmax(1)
            ok=pred==q
            preds[name,ix]=pred
            raw[name,ix]=torch.stack([ok.sum(),(orig&~ok).sum(),(~orig&ok).sum(),(train.argmax(1)==y[si]).sum()])
    tensors=[]
    for (v,m),key in jobs.items():
        anchor=jobs[v,'C']
        tensors.append(torch.cat([raw[key],(preds[key]!=preds[anchor]).sum().view(1)]))
    records=[]
    for ((v,m),(name,ix)),obs in zip(jobs.items(),torch.stack(tensors).tolist()):
        b,h=PARAMS[ix]
        records.append([v,m,b,h,int(val[ix,int(v=='full'),ALL.index(name)]),*obs])
    return dict(dataset=ds,seed=seed,shot=s,support=si.tolist(),validation=vi.tolist(),
                n_test=len(q),n_train=len(si),zero=int(orig.sum()),rows=records)
def main():
    DEST.mkdir(exist_ok=True)
    print(torch.cuda.get_device_name(),TAG,flush=True)
    for s in [16,8,4]:
        for ds in DATASETS:
            data,cache=load(ds)
            t=time.perf_counter()
            for seed in [6,*range(46,86)]:
                f=DEST/f'{ds}_k{s}_s{seed}.json'
                if f.exists():
                    rec=json.loads(f.read_text())
                    assert rec['tag']==TAG and rec['cache']==cache
                    continue
                rec=run(ds,data,s,seed)
                if seed==6:
                    ref=json.loads((HERE/'episodes'/f.name).read_text())
                    assert rec['support']==ref['support'] and rec['validation']==ref['validation']
                    for v,m,b,h,hits,ok,*_ in rec['rows']:
                        if m in ('G','C','T','A','KRR'):
                            label=('GY' if m=='G' else m)+('_full' if v=='full' else '')
                            assert [b,h,hits]==ref['hp'][label],(ds,s,label,[b,h,hits],ref['hp'][label])
                            assert abs(ok-ref['metrics'][label]['acc']*rec['n_test']/100)<1.001,(ds,s,label,ok)
                tmp=f.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(tag=TAG,cache=cache,**rec),allow_nan=False))
                tmp.replace(f)
                if seed in [6,55,65,75,85]:print(ds,s,seed,round(time.perf_counter()-t,2),flush=True)
            del data
            torch.cuda.empty_cache()
if __name__=='__main__':main()
