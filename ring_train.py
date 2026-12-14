"""A final-token, rank-eight update to block 21's MLP down projection."""
import torch
from geometry import circle

def adapt(x,z,y,b,radius,seed,shuffle,steps=400):
    # x: final-token features entering down_proj. z: unedited heading projection.
    # Only the 48 training examples enter data-dependent fitting.
    n=48
    scale=x[:n].norm(dim=1).mean().clamp_min(1e-8)
    features=x/scale
    gen=torch.Generator().manual_seed(seed)
    left=(torch.randn(x.shape[1],8,generator=gen)*.1).requires_grad_()
    right=torch.zeros(8,b.shape[0],requires_grad=True)
    labels=y[:n]
    if shuffle:labels=labels[torch.randperm(n,generator=gen)]
    membership=torch.nn.functional.one_hot(labels,8).float().T
    membership=membership/membership.sum(1,keepdim=True)
    def spread(u):
        return ((u-(membership@u)[labels]).square().sum(1).mean()+1e-10).sqrt()
    base=spread(z[:n])
    opt=torch.optim.AdamW([left,right],lr=.006,weight_decay=.01)
    for step in range(steps):
        coords=z[:n]+features[:n]@left@(right@b)
        loss=(membership@coords-circle).square().sum(1).mean()+.5*(spread(coords)/base-.5).square()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        A=left.T.contiguous()/scale
        B=right.T.contiguous()*radius
        return x@A.T@B.T,dict(A=A,B=B,block=21,seed=seed,geometry_loss=loss.item())
