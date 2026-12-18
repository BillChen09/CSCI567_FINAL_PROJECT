"""Paired few-shot study. All scores are unscaled cosines or additive corrections."""
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as fn
from scipy.stats import t

BETAS = (.5, 1., 2., 4., 8., 16., 32.)
GRID = (.001, .003, .01, .03, .1, .3, 1., 3.)
SEEDS = (1, 2, 3, 4, 5)
SHOTS = (1, 2, 4, 8, 16)
METHODS = 'ZTABCDEF'
REPEATS = 10
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(min(4, os.cpu_count() or 1))


def csv_out(path, rows):
    if not rows:
        return
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def sample(labels, count, seed, classes):
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(labels == c))[:count] for c in range(classes)]
    if min(map(len, groups)) < count:
        raise ValueError('Not enough examples per class')
    return np.concatenate(groups)


def rbf(dot, beta):
    return (beta * (dot - 1)).exp()


def solve(K, target, reg):
    return torch.cholesky_solve(target, torch.linalg.cholesky(
        K + reg * torch.eye(len(K), device=K.device, dtype=K.dtype)))


def tune(s, v, vy, base, targets):
    # Evaluation never receives the test data here. First maximum wins ties.
    best, history = {}, []
    gram, dot = s @ s.T, v @ s.T
    local = torch.cat(targets, 1)
    global_targets = torch.cat(targets[1:], 1)
    for beta in BETAS:
        k, K = rbf(dot, beta), rbf(gram, beta)
        L = k @ local
        for h in GRID:
            G = k @ solve(K, global_targets, h)
            scores = torch.stack((*((h*L).chunk(3, 1)), *G.chunk(2, 1))) + base
            hits = (scores.argmax(-1) == vy).sum(1).tolist()
            for m, n in zip('TABCD', hits):
                history.append(dict(method=m, beta=beta, scale=h, val_correct=n, val_size=len(v)))
                if m not in best or n > best[m][0]:
                    best[m] = (n, beta, h)
    return best, history


def shuffled(r, means, shots, rng):
    classes = len(means)
    order = np.concatenate([c*shots+rng.permutation(shots) for c in range(classes)])
    offdiag = np.array([rng.permutation(np.delete(np.arange(classes), c))
                        for c in range(classes)])
    col = np.tile(np.arange(classes), (classes, 1))
    col[~np.eye(classes, dtype=bool)] = offdiag.ravel()
    f = means.gather(1, torch.as_tensor(col, dtype=torch.long, device=r.device)).repeat_interleave(shots, 0)
    return r[order], f


@torch.inference_mode()
def episode(data, shot, seed):
    x, y, v, vy, q, qy, w = data
    classes = len(w)
    si = sample(y.cpu().numpy(), shot, seed, classes)
    vi = sample(vy.cpu().numpy(), min(shot, 4), seed+10000, classes)
    s, v, vy = x[si], v[vi], vy[vi]
    Y = fn.one_hot(y[si], classes).float()
    R = Y - s @ w.T
    means = R.reshape(classes, shot, classes).mean(1)
    M = means.repeat_interleave(shot, 0)
    best, history = tune(s, v, vy, v @ w.T, [Y, R, M])
    best.update(E=best['C'], F=best['B'])
    rng = np.random.default_rng([seed, shot, 2026])
    es, fs = zip(*(shuffled(R, means, shot, rng) for _ in range(REPEATS)))
    targets = dict(T=Y, A=R, B=M, C=R, D=M, E=torch.cat(es, 1), F=torch.cat(fs, 1))
    base, dot, gram = q @ w.T, q @ s.T, s @ s.T
    scores = dict(Z=[base])
    for m, target in targets.items():
        _, beta, h = best[m]
        weights = solve(rbf(gram, beta), target, h) if m in 'CDE' else h * target
        # Validation and test must both add each correction to the CLIP logits.
        # E/F contain ten concatenated correction matrices, one per shuffle.
        corrections = (rbf(dot, beta) @ weights).split(classes, 1)
        scores[m] = tuple(base + delta for delta in corrections)
    if shot == 1:
        for a, b in [('A', 'B'), ('C', 'D'), ('C', 'E')]:
            assert best[a] == best[b]
            for sc in scores[b]:
                torch.testing.assert_close(scores[a][0], sc, rtol=1e-5, atol=1e-5)
    rows, reps = [], []
    for m in METHODS:
        accs = [(sc.argmax(1) == qy).sum().item() * 100 / len(qy) for sc in scores[m]]
        if m in 'EF':
            reps += [dict(method=m, repeat=i+1, accuracy=a) for i,a in enumerate(accs)]
        n,b,h = best.get(m, (None,None,None))
        rows.append(dict(method=m, accuracy=float(np.mean(accs)), beta=b,
                         alpha=h if m in 'TABF' else None, reg=h if m in 'CDE' else None,
                         tuned_on={'E':'C','F':'B'}.get(m,m), val_accuracy=(
                             n*100/len(v) if m in 'TABCD' else None), n_test=len(qy)))
    return dict(rows=rows, repetitions=reps, search=history, support=si.tolist(),
                validation=vi.tolist(), residual_fraction=float(((R-M)**2).sum()/(R**2).sum()))


def stats(a):
    a = np.asarray(a, dtype=float)
    avg = a.mean()
    if len(a) == 1:
        return dict(n=1, mean=avg, sd=None, ci_low=None, ci_high=None)
    sd = a.std(ddof=1)
    margin = t.ppf(.975,len(a)-1)*sd/math.sqrt(len(a))
    return dict(n=len(a), mean=avg, sd=sd, ci_low=avg-margin, ci_high=avg+margin)


def aggregate(folder):
    rows, reps, hist, summary, effects, ratios = [], [], [], [], [], []
    groups = {}
    for file in sorted(folder.glob('*_k*_s*.json')):
        d = json.loads(file.read_text())
        meta = {k:d[k] for k in ['dataset','shot','seed']}
        for out, key in [(rows,'rows'),(reps,'repetitions'),(hist,'search')]:
            out.extend({**meta, **r} for r in d[key])
        groups.setdefault((d['dataset'],d['shot']),[]).append(
            [r['accuracy'] for r in d['rows']])
    for (ds,shot), results in sorted(groups.items()):
        meta = dict(dataset=ds,shot=shot)
        Z,T,A,B,C,D,E,F = np.array(results).T
        for m,a in zip(METHODS,np.array(results).T):
            summary.append(dict(**meta,method=m,**stats(a)))
        for label,a in [('C-T',C-T),('B-T',B-T),('C-B',C-B),('C-A',C-A),('D-B',D-B),
                        ('A-B',A-B),('C-D',C-D),('C-E',C-E),('B-F',B-F),
                        ('interaction',(C-D)-(A-B))]:
            effects.append(dict(**meta,contrast=label,**stats(a)))
        gain = (C-T).mean()
        ratios.append(dict(**meta, n=len(C), gain_pp=gain,
                           grr=(B-T).mean()/gain if gain>=1 else None,
                           usable=bool(gain>=1)))
    for name, items in [('accuracy',rows),('shuffles',reps),('validation_grid',hist),
                        ('summary',summary),('effects',effects),('grr',ratios)]:
        csv_out(folder/(name+'.csv'),items)
    return summary


def run(ds, data, folder, fingerprint, shots=SHOTS, seeds=SEEDS):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    for shot in shots:
        for seed in seeds:
            out = folder/f'{ds}_k{shot}_s{seed}.json'
            if out.exists():
                if json.loads(out.read_text())['fingerprint'] != fingerprint:
                    raise ValueError('Inputs changed. Use a fresh output folder.')
                continue
            result = episode(data, shot, seed)
            tmp = out.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(dataset=ds, shot=shot, seed=seed,
                                           fingerprint=fingerprint, **result),allow_nan=False))
            tmp.replace(out)
            print(ds,shot,seed,' '.join('%s %.2f'%(a['method'],a['accuracy'])
                                       for a in result['rows']),flush=True)
        aggregate(folder)
