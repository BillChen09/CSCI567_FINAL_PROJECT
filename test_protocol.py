"""Synthetic tests use temporary directories and never write benchmark results."""
import tempfile
import numpy as np
import torch
from experiment import episode, run, aggregate, fn, solve, shuffled, sample, stats, Path

def mock(classes, dim, device):
    g = torch.Generator().manual_seed(28)
    def rand(n):
        return torch.randn(n, dim, generator=g)
    w = rand(classes)
    proto = w + rand(classes)
    out = []
    for count in [16,4,10]:
        labels = torch.arange(classes).repeat_interleave(count)
        out += [fn.normalize(proto[labels]+rand(len(labels))*2),labels]
    return tuple(z.to(device) for z in out+[fn.normalize(w)])

def check():
    torch.manual_seed(3)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data = mock(7,32,device)
    z = data[0][:20]
    K = torch.exp(2*(z@z.T-1))
    Y = torch.eye(20, device=device)
    torch.testing.assert_close(solve(K,Y,.03),torch.linalg.solve(K+.03*Y,Y))
    r = torch.randn(28,7)
    m = r.view(7,4,7).mean(1)
    e,f = shuffled(r,m,4,np.random.default_rng(17))
    torch.testing.assert_close(e.view(7,4,7).mean(1),m)
    torch.testing.assert_close(f[::4].diag(),m.diag())
    torch.testing.assert_close(f[::4].sort().values,m.sort().values)
    a = episode(data,4,1)
    b = episode((*data[:5],data[5].roll(6),data[6]),4,1)
    assert a['search']==b['search'] and len(a['search'])==280
    assert len(a['repetitions'])==20
    assert a==episode(data,4,1)
    # Orthogonal queries have equal kernel weights against orthonormal supports.
    # With all support text scores zero the correction is class-constant.
    # All eight methods must retain the zero-shot decision, including shuffles.
    eye = torch.eye(8, device=device)
    labels = torch.arange(4,device=device)
    aligned = eye[:4]
    flat = eye[4:]
    check_base = episode((flat,labels,aligned,labels,aligned,labels,aligned),1,1)
    assert all(abs(row['accuracy']-100)<1e-8 for row in check_base['rows'])
    assert set(sample(data[1].cpu().numpy(),2,1,7)) < set(a['support'])
    assert stats([0,1,2])['sd']==1
    with tempfile.TemporaryDirectory() as d:
        run('mock',data,d,'test',seeds=(1,2))
        run('mock',data,d,'test',seeds=(1,2))
        assert len(aggregate(Path(d)))==40
    print('Test full dimensions on',device)
    for n in [37,47,100]:
        big = mock(n,1024,device)
        for k in [1,16]:
            result=episode(big,k,5)
            assert len(result['rows'])==8
            print('PASS',n,k)
    print('PASS synthetic protocol checks')

if __name__ == '__main__':
    check()
