"""Independent post-run checks. Only reads cached data and completed results."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from scipy.linalg import solve
from collections import Counter
from statistics import mean, stdev
from itertools import product
from math import isclose
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'
SHOTS = (1,2,4,8,16)
SEEDS = range(1,6)
NAMES = dict(dtd=47,pets=37,caltech=100)


def verify(ds):
    count=NAMES[ds]
    records=[]
    vals={}
    with (OUT/'summary.csv').open() as file:
        table={(int(r['shot']),r['method']):r for r in csv.DictReader(file) if r['dataset']==ds}
    for k,s in product(SHOTS,SEEDS):
        rec=json.loads((OUT/f'{ds}_k{k}_s{s}.json').read_text())
        assert (rec['dataset'],rec['shot'],rec['seed'])==(ds,k,s)
        assert len(rec['search'])==280 and len(rec['repetitions'])==20
        assert len(set(rec['support']))==count*k and len(set(rec['validation']))==count*min(k,4)
        rows={r['method']:r for r in rec['rows']}
        assert list(rows)==list('ZTABCDEF')
        for m,r in rows.items():
            vals.setdefault((k,m),[]).append(r['accuracy'])
            if m in 'TABCD':
                grid=[x for x in rec['search'] if x['method']==m]
                assert len(set((x['beta'],x['scale']) for x in grid))==56
                winner=max(grid,key=lambda x:x['val_correct'])
                assert winner['val_size']==len(rec['validation'])
                assert r['beta']==winner['beta'] and (r['alpha'] or r['reg'])==winner['scale']
            if m in 'EF':
                ref=rows[{'E':'C','F':'B'}[m]]
                assert all(ref[key]==r[key] for key in ('beta','alpha','reg'))
                repeats=[x for x in rec['repetitions'] if x['method']==m]
                assert sorted(x['repeat'] for x in repeats)==list(range(1,11))
                assert isclose(mean(x['accuracy'] for x in repeats),r['accuracy'],abs_tol=1e-8)
        if k==1:
            for a,b in ['AB','CD','CE']:
                assert isclose(rows[a]['accuracy'],rows[b]['accuracy'],abs_tol=1e-8)
        records.append(rec)
    for key,seq in vals.items():
        assert len(seq)==5
        assert isclose(mean(seq),float(table[key]['mean']),abs_tol=1e-8)
        assert isclose(stdev(seq),float(table[key]['sd']),abs_tol=1e-8)
    assert len(set(r['fingerprint'] for r in records))==1
    fingerprint=records[0]['fingerprint']
    assert fingerprint[64:]==hashlib.sha256((ROOT/'experiment.py').read_bytes()).hexdigest()
    where=ROOT/'features'/ds/fingerprint[:64]
    def load(split):
        with np.load(where/(split+'.npz'),allow_pickle=False) as d:
            return d['x'].astype('float64'),d['y'],d['w'].astype('float64')
    X,y,W=load('train')
    V,z,Wv=load('val')
    Q,q,Wq=load('test')
    assert np.array_equal(W,Wv) and np.array_equal(W,Wq)
    for rec in records:
        k=rec['shot']
        assert np.array_equal(y[rec['support']],np.repeat(np.arange(count),k))
        assert np.array_equal(z[rec['validation']],np.repeat(np.arange(count),min(4,k)))
        assert all(r['n_test']==len(q) for r in rec['rows'])
    # Cross-check 4-shot seed 1 using independent CPU float64 solves.
    rec=next(r for r in records if r['shot']==4 and r['seed']==1)
    si=rec['support']
    S=X[si]
    Y=np.eye(count)[y[si]]
    residual=Y-S@W.T
    avg=Y@((Y.T@residual)/4.0)
    base=Q@W.T
    errors={}
    for row in rec['rows'][:6]:
        m=row['method']
        scores=base
        if m!='Z':
            beta=row['beta']
            target={'T':Y,'A':residual,'B':avg,'C':residual,'D':avg}[m]
            if m in 'CD':
                gram=np.exp((S@S.T-1)*beta)
                weights=solve(gram+row['reg']*np.eye(len(S)),target,assume_a='pos')
            else:
                weights=target*row['alpha']
            scores=base+np.exp((Q@S.T-1)*beta)@weights
        hits=np.sum(scores.argmax(axis=1)==q)
        errors[m]=int(hits-round(len(q)*row['accuracy']/100))
    print(ds,'25 episodes, grid choices, paired labels, repeats, summaries OK. CPU FP64 minus GPU FP32 correct counts:',errors)
    assert max(map(abs,errors.values()))<=1


if __name__=='__main__':
    for name in sys.argv[1:] or NAMES:
        verify(name)
