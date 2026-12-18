"""Read-only validation of the distributed snapshot with Python 3.9+."""
import csv, json, hashlib, math, statistics as st
from pathlib import Path
from collections import defaultdict
P=Path(__file__).resolve().parent
F=P/'followup'
def read(n):
    with (F/(n+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def check(ok,detail):
    if not ok: raise ValueError(detail)
def main():
    items=(P/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
    for line in items:
        key,name=line.split('  ',1)
        f=P/name
        check(f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest()==key,'Missing or changed: '+name)
    print('Verified SHA-256 for',len(items),'files')
    for d,count in [('results',75),('followup/episodes',375),('followup/compression',63),('followup/rho_matched',369)]:
        check(len(list((P/d).glob('*.json')))==count,d)
    for file,n in [('accuracy',8700),('replication',600),('compression_scores',2160),('rho_scores',25200),('rho_audit',117),('rho_checks',90)]:
        check(len(read(file))==n,file)
    scores=defaultdict(dict)
    for r in read('rho_scores'):
        key=(r['dataset'],r['shot'],r['validation'],r['method'])
        scores[key][int(r['seed'])]=float(r['acc'])
    check(len(scores)==630,'number of conditions')
    for r in read('rho_summary'):
        key=(r['dataset'],r['shot'],r['validation'],r['method'])
        g=scores[key]
        check(set(g)==set(range(46,86)) and abs(st.mean(g.values())-float(r['mean']))<1e-9,key)
    tests=0
    for r in read('rho_contrasts'):
        if not r['holm']: continue
        tests+=1
        a,b=r['contrast'].split('-')
        def v(m,i):return scores[r['dataset'],'16','small',m][i]
        xs=[v(a,i)-v(b,i) for i in range(46,86)]
        e=st.stdev(xs)*2.02269092/math.sqrt(len(xs))
        mu=st.mean(xs)
        for k,x in [('mean',mu),('lo',mu-e),('hi',mu+e)]:check(abs(float(r[k])-x)<1e-7,r['contrast'])
        print(r['dataset'],r['contrast'],f'{mu:+.2f} [{mu-e:+.2f}, {mu+e:+.2f}]')
    check(tests==9,'primary test count')
    check(len(list((P/'features').glob('*/*/*.npz')))==9,'frozen feature count')
    print('Verified 630 means and nine 95% paired intervals. Frozen feature cache:',(P/'features').exists())
if __name__=='__main__': main()