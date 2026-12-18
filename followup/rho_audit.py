"""Recompute new-seed scores from original features, with independent FP64 solves."""
from rho_stats import write,HERE,DS,np,json
from scipy.linalg import solve
from pathlib import Path

def main():
    audits=[]
    for ds in DS:
        for k in (16,8,4):
            rec=json.loads((HERE/'rho_matched'/f'{ds}_k{k}_s46.json').read_text())
            root=HERE.parent/'features'/ds/rec['cache'][:64]
            def data(part):
                with np.load(root/(part+'.npz'),allow_pickle=False) as f:
                    return f['x'].astype('float64'),f['y'],f['w'].astype('float64')
            x,y,w=data('train')
            q,z,_=data('test')
            n=len(w)
            rng=np.random.default_rng(46)
            ix=np.concatenate([rng.permutation(np.where(y==c)[0])[:k] for c in range(n)])
            assert ix.tolist()==rec['support']
            S=x[ix];Y=np.eye(n)[y[ix]];F=S@w.T;f=q@w.T
            assert (f.argmax(1)==z).sum()==rec['zero']
            a=S@S.T-1
            d=q@S.T-1
            bank={}
            for v,m,b,h,hit,cnt,*_ in rec['rows']:
                if v!='small' or '@' in m:continue
                if (b,h) not in bank:
                    kk=np.exp(b*d)
                    gy,gs=np.split(solve(np.exp(b*a)+h*np.eye(len(S)),np.hstack((Y,F)),assume_a='pos'),2,axis=1)
                    bank[b,h]=(kk,gy,gs)
                kk,gy,gs=bank[b,h]
                if m=='M': u=np.repeat(gy.reshape(n,k,n).mean(1),k,axis=0)
                elif m in ('T','A'):u=h*(Y if m=='T' else Y-F)
                else:
                    rho={'G':0,'C':1,'KRR':0,'N':1}.get(m)
                    if rho is None:rho=int(m[1:])/100
                    u=gy-rho*gs
                pred=kk@u
                if m not in ('KRR','N'):pred+=f
                got=int((pred.argmax(1)==z).sum())
                audits.append(dict(dataset=ds,shot=k,seed=46,method=m,gpu=cnt,cpu=got,difference=got-cnt))
    write('rho_audit',audits)
    print('FP64 checks',len(audits),'diffs',[a for a in audits if a['difference']])
    assert len(audits)==117 and max(abs(a['difference']) for a in audits)<=1
if __name__=='__main__':main()
