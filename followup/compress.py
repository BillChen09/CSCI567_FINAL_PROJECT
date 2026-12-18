"""Exploratory class-subspace projection, independent seed IDs 26--45 at 16 shots."""
from study import *
from analyze import export,stats
from math import sqrt
Bs=(.125,.25,*BETAS,64.)
Hs=(*GRID,10.,30.,100.)
METHODS=['T','B','C','D','GY','KRR','P','PY']
@torch.inference_mode()
def one(data,seed,s=16):
    X,y,V,z,Q,q,W=data
    n=len(W)
    si=sample(y.cpu().numpy(),s,seed,n)
    vi=sample(z.cpu().numpy(),min(s,4),seed+10000,n)
    S=X[si]
    Y=one_hot(y[si],n).float()
    U=Y/sqrt(s)
    R=Y-S@W.T
    M=U@(U.T@R)
    gram=S@S.T
    raw=torch.cat((R,M,Y),dim=1)
    rhs=U.T@torch.cat((R,Y),dim=1)
    vdot=V@S.T
    base=V@W.T
    table=[]
    for b in Bs:
        K=rbf(gram,b)
        Kc=U.T@K@U
        vk=rbf(vdot,b)
        lY,lM=(vk@torch.cat((Y,M),1)).chunk(2,1)
        vkU=vk@U
        for h in Hs:
            c,d,gy=(vk@solve(K,raw,h)).chunk(3,1)
            p,py=(vkU@solve(Kc,rhs,h)).chunk(2,1)
            all_scores=torch.stack([base+h*lY,base+h*lM,base+c,base+d,base+gy,gy,base+p,base+py])
            ok=all_scores.argmax(2)==z
            table.append(torch.stack([ok[:,vi].sum(1),ok.sum(1)]))
    search=torch.stack(table).cpu().numpy()
    grid=[(b,h) for b in Bs for h in Hs]
    chosen={}
    for j,m in enumerate(METHODS):
        for v,name in enumerate(['small','full']):
            for wide,tag in [(False,'original'),(True,'wide')]:
                allowed=[i for i,(b,h) in enumerate(grid) if wide or b in BETAS and h in GRID]
                idx=max(allowed,key=lambda i:search[i,v,j])
                chosen[m,name,tag]=(*grid[idx],int(search[idx,v,j]))
    # Evaluate selected parameters only. Add matched projection at C's parameters.
    for v in ['small','full']:
        for t in ['original','wide']:
            chosen['P_at_C',v,t]=chosen['C',v,t]
    qbase=Q@W.T
    qdot=Q@S.T
    scores={}
    rows=[]
    for (m,v,t),(b,h,hits) in chosen.items():
        method='P' if m=='P_at_C' else m
        key=method,b,h
        if key not in scores:
            if method in ('T','B'):
                delta=rbf(qdot,b)@(h*(Y if method=='T' else M))
            else:
                target=R if method in ['C','P'] else M if method=='D' else Y
                K=rbf(gram,b)
                if method in ['P','PY']:
                    weight=U@solve(U.T@K@U,U.T@target,h)
                else:
                    weight=solve(K,target,h)
                delta=rbf(qdot,b)@weight
            pred=delta if method=='KRR' else qbase+delta
            scores[key]=int((pred.argmax(1)==q).sum())*100/len(q)
        rows.append(dict(seed=seed,method=m,validation=v,grid=t,beta=b,scale=h,
                         val_correct=hits if m!='P_at_C' else None,acc=scores[key]))
    return rows

def main():
    dest=HERE/'compression'
    dest.mkdir(exist_ok=True)
    rows=[]
    checks=[]
    for ds in DATASETS:
        data,cache=load(ds)
        for seed in [6,*range(26,46)]:
            f=dest/f'{ds}_{seed}.json'
            if not f.exists():
                r=one(data,seed)
                tmp=f.with_suffix('.tmp')
                tmp.write_text(json.dumps(r))
                tmp.replace(f)
            r=json.loads(f.read_text())
            if seed==6:
                ref=json.loads((OUT/f'{ds}_k16_s6.json').read_text())
                for row in r:
                    if row['grid']=='original' and row['method'] in METHODS[:6]:
                        key=row['method']+('_full' if row['validation']=='full' else '')
                        assert abs(row['acc']-ref['metrics'][key]['acc'])<1e-6,(ds,key)
                print(ds,'old grid verified',flush=True)
                continue
            rows.extend(dict(dataset=ds,**row) for row in r)
            if seed%5==0: print(ds,seed,flush=True)
        del data
        torch.cuda.empty_cache()
    export('compression_scores',rows)
    out=[]
    for ds in DATASETS:
        for v in ['small','full']:
            for grid in ['original','wide']:
                a={m:np.array([r['acc'] for r in rows if (r['dataset'],r['validation'],r['grid'],r['method'])==(ds,v,grid,m)]) for m in METHODS+['P_at_C']}
                assert all(len(ar)==20 for ar in a.values())
                print(ds,v,grid,' '.join(f'{m}={ar.mean():.2f}' for m,ar in a.items()))
                for left,right in [('P','C'),('P','D'),('P','B'),('PY','P'),('GY','C'),('C','T'),('P_at_C','C'),('P_at_C','P'),('C','KRR'),('P','T')]:
                    out.append(dict(dataset=ds,validation=v,grid=grid,contrast=left+'-'+right,**stats(a[left]-a[right])))
    export('compression_contrasts',out)
if __name__=='__main__':
    main()
