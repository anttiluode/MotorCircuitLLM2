import torch,math
from itertools import permutations
def unit(x):
    return torch.nn.functional.normalize(x,dim=-1)
theta=torch.arange(8)*math.pi/4
circle=torch.stack([theta.cos(),theta.sin()],1)
def plane(X):
    # Fixed orthonormal map, no free axis rescaling on transfer cases.
    a,s,b=torch.linalg.svd((X-X.mean(0)).T@circle,full_matrices=False)
    return a@b
def polar(X,B):
    return (X-X.mean(0))@B
def align(P,offset=0):
    return float((unit(P)*circle.roll(-offset,0)).sum(1).mean())
def harmonic(X):
    X=X-X.mean(0)
    return float((circle.T@X).square().sum()/(4*X.square().sum()).clamp_min(1e-20))
def geometry(X):
    b=plane(X['anchor'])
    out={'anchor_harmonic':harmonic(X['anchor'])}
    for task,offset in [('transfer',0),('left',-2),('right',2)]:
        P=polar(X[task],b)
        a=unit(P)@circle.T
        out[task]=dict(target=align(P,offset),start=align(P),mirror=align(P,-offset),
            closest=int((a.argmax(1)==(torch.arange(8)+offset)%8).sum()),
            xy=P.tolist(),energy=float(P.square().sum()/(X[task]-X[task].mean(0)).square().sum().clamp_min(1e-20)))
    return out
def null(P,offset):
    scores=(unit(torch.tensor(P))@circle.roll(-offset,0).T)
    ix=torch.tensor(list(permutations(range(8))))
    totals=scores[torch.arange(8),ix].sum(1)
    return float((totals>=totals[0]-1e-6).float().mean())
