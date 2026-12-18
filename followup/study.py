"""Paired mechanism tests. Reads only existing RN50 caches and old episodes."""
from pathlib import Path
import sys, json, hashlib, time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.nn.functional import one_hot
from experiment import BETAS, GRID, sample, rbf, solve, shuffled, REPEATS, SHOTS
torch.set_num_threads(2)
DEVICE='cuda'
DATASETS=['dtd','pets','caltech']
OUT=HERE/'episodes'
CODE=hashlib.sha256(Path(__file__).read_bytes()+(ROOT/'experiment.py').read_bytes()).hexdigest()

def load(ds):
    key=json.loads((ROOT/'results'/f'{ds}_k4_s1.json').read_text())['fingerprint']
    assert key[64:]==hashlib.sha256((ROOT/'experiment.py').read_bytes()).hexdigest()
    folder=ROOT/'features'/ds/key[:64]
    assert hashlib.sha256((folder/'split.json').read_bytes()).digest()==hashlib.sha256(
        (ROOT/'downloads'/('split_zhou_'+dict(dtd='DescribableTextures',pets='OxfordPets',caltech='Caltech101')[ds]+'.json')).read_bytes()).digest()
    tensors=[]
    for split in ['train','val','test']:
        with np.load(folder/(split+'.npz'),allow_pickle=False) as f:
            x,y,w=[torch.as_tensor(f[n],device=DEVICE) for n in ('x','y','w')]
        if tensors: assert torch.equal(prev,w)
        prev=w
        tensors.extend((x,y))
    return (*tensors,w),key

def center(a):
    return a-a.mean(dim=-1,keepdim=True)

def tune(X,V,vlabels,W,vi,Y,R,M):
    # Choose all hyperparameters before accessing test features.
    g=X@X.T
    vdot=V@X.T
    baseline=V@W.T
    local=torch.cat([Y,R,M],1)
    target=torch.cat([R,M,Y],1)
    grid=[]
    for b in BETAS:
        K=rbf(g,b)
        k=rbf(vdot,b)
        loc=k@local
        for h in GRID:
            cr,dm,ky=(k@solve(K,target,h)).chunk(3,1)
            t,a,m=(h*loc).chunk(3,1)
            pred=torch.stack([baseline+t,baseline+a,baseline+m,baseline+cr,baseline+dm,ky,baseline+ky]).argmax(2)
            ok=pred==vlabels
            grid.append(torch.stack([ok[:,vi].sum(1),ok.sum(1)]))
    scores=torch.stack(grid).cpu().numpy()
    hp={}
    for n,name in enumerate(['T','A','B','C','D','KRR','GY']):
        for i,suffix in enumerate(['','_full']):
            ix=int(scores[:,i,n].argmax())
            hp[name+suffix]=(BETAS[ix//len(GRID)],GRID[ix%len(GRID)],int(scores[ix,i,n]))
    cb=hp['C'][0]
    bidx=BETAS.index(cb)
    for name,j in [('A_at_beta',1),('T_at_beta',0)]:
        sc=scores[bidx*len(GRID):(bidx+1)*len(GRID),0,j]
        hp[name]=(cb,GRID[int(sc.argmax())],int(sc.max()))
    return hp

@torch.inference_mode()
def episode(ds,data,shot,seed):
    train,y,V,z,Q,q,W=data
    N=len(W)
    si=sample(y.cpu().numpy(),shot,seed,N)
    vi=sample(z.cpu().numpy(),min(shot,4),seed+10000,N)
    X=train[si]
    Y=one_hot(y[si],N).float()
    baseS=X@W.T
    R=Y-baseS
    mu=R.reshape(N,shot,N).mean(1)
    M=mu.repeat_interleave(shot,0)
    hp=tune(X,V,z,W,vi,Y,R,M)
    g=X@X.T
    dot=Q@X.T
    base=Q@W.T
    orig=base.argmax(1)==q
    metrics={}
    def save(m,pred,support=None):
        ok=pred.argmax(1)==q
        vals=torch.stack([ok.sum(),(orig&~ok).sum(),(~orig&ok).sum(),(pred.argmax(1)!=base.argmax(1)).sum()])
        n,lost,fixed,changed=map(int,vals.tolist())
        assert n==zero-lost+fixed
        met=dict(acc=100*n/len(q),lost=lost,fixed=fixed,changed=changed,
                 drift=float(center(pred-base).square().mean().sqrt()))
        if support is not None:
            met['train']=100*int((support.argmax(1)==y[si]).sum())/len(si)
        metrics[m]=met
    zero=int(orig.sum())
    save('Z',base,baseS)
    for label,(b,h,_) in hp.items():
        m=label.split('_')[0]
        target=dict(T=Y,A=R,B=M,C=R,D=M,KRR=Y,GY=Y)[m]
        K,k=rbf(g,b),rbf(dot,b)
        weight=h*target if m in ['T','A','B'] else solve(K,target,h)
        add=m!='KRR'
        save(label,(base if add else 0)+k@weight,(baseS if add else 0)+K@weight)
    b,h,_=hp['C']
    K,k=rbf(g,b),rbf(dot,b)
    wt=solve(K,torch.cat([R,M,Y],1),h)
    wC,wD,wY=wt.chunk(3,1)
    save('D_at_C',base+k@wD,baseS+K@wD)
    save('KRR_at_C',k@wY,K@wY)
    save('GY_at_C',base+k@wY,baseS+K@wY)
    # Match validation RMS in class-centered scores, without reading validation labels.
    vk=rbf(V[vi]@X.T,b)
    alpha=float(center(vk@wC).norm()/center(vk@R).norm().clamp_min(1e-12))
    save('A_rms',base+alpha*(k@R),baseS+alpha*(K@R))
    for fac,name in [(.2,'weak'),(5.,'strong')]:
        weight=solve(K,R,fac*h)
        save(name,base+k@weight,baseS+K@weight)
    bb,hh,_=hp['B']
    kb=rbf(dot,bb)
    save('Y_at_B',base+hh*(kb@Y))
    diag=mu.diag()
    off=(mu.sum(1)-diag)/(N-1)
    flat=(diag-off)[:,None]*torch.eye(N,device=DEVICE)+off[:,None]
    Mflat=flat.repeat_interleave(shot,0)
    save('B_flat',base+hh*(kb@Mflat))
    save('D_flat_at_C',base+k@solve(K,Mflat,h))
    rng=np.random.default_rng([seed,shot,2026])
    es,fs=zip(*(shuffled(R,mu,shot,rng) for _ in range(REPEATS)))
    E,F=torch.cat(es,1),torch.cat(fs,1)
    def random_scores(name,delta):
        values=(delta.reshape(len(q),REPEATS,N)+base[:,None,:]).argmax(-1)
        reps=(values==q[:,None]).sum(0).cpu().numpy().astype(float)*100/len(q)
        metrics[name]=dict(acc=float(reps.mean()),reps=reps.tolist())
    random_scores('E',k@solve(K,E,h))
    random_scores('F',kb@(hh*F))
    random_scores('G_shuffle_at_C',k@solve(K,F,h))
    if shot==1:
        for a,b0 in [('A','B'),('C','D'),('C','E')]:
            assert abs(metrics[a]['acc']-metrics[b0]['acc'])<1e-6
    if seed<=5:
        ref=json.loads((ROOT/'results'/f'{ds}_k{shot}_s{seed}.json').read_text())
        assert ref['support']==si.tolist() and ref['validation']==vi.tolist()
        for rr in ref['rows']:
            name=rr['method']
            if name in hp:
                assert hp[name][:2]==(rr['beta'],rr['reg'] or rr['alpha']),(ds,shot,seed,name,'hp')
            assert abs(rr['accuracy']-metrics[name]['acc'])<=100/len(q)+1e-8,(ds,shot,seed,name,rr,metrics[name])
    return dict(dataset=ds,shot=shot,seed=seed,n_test=len(q),zero_correct=zero,
                hp=hp,metrics=metrics,alpha_rms=alpha,support=si.tolist(),validation=vi.tolist(),
                centered_individual_fraction=float(center(R-M).square().sum()/center(R).square().sum()))

def main():
    OUT.mkdir(exist_ok=True)
    print('GPU:',torch.cuda.get_device_name(),CODE,flush=True)
    for ds in DATASETS:
        data,cache=load(ds)
        for k in [16,8,4,2,1]:
            start=time.perf_counter()
            for seed in range(1,26):
                path=OUT/f'{ds}_k{k}_s{seed}.json'
                if path.exists():
                    old=json.loads(path.read_text())
                    assert old['code']==CODE and old['cache']==cache
                    continue
                rec=episode(ds,data,k,seed)
                tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(code=CODE,cache=cache,**rec),allow_nan=False))
                tmp.replace(path)
                if seed in [1,5,15,25]:
                    print(ds,k,seed,'elapsed %.1f'%(time.perf_counter()-start),flush=True)
        del data
        torch.cuda.empty_cache()

if __name__=='__main__':
    main()
