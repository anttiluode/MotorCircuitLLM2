import argparse,torch,time,json,transformers
from pathlib import Path
from transformers import AutoTokenizer,AutoModelForCausalLM
from scenes import compass,sides,encode,variants,FIT,OLD,NEW,COMPASS
from geometry import geometry,plane,unit,null
MODEL='Qwen/Qwen3-1.7B'
REV='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
SIDE=['left','right']
def save(name,x):
    (dest/(name+'.json')).write_text(json.dumps(x,indent=1)+'\n')
def pack(tok,rows,device):
    ids=[encode(tok,r) for r in rows]
    n=max(map(len,ids))
    ids=torch.tensor([[tok.pad_token_id]*(n-len(z))+z for z in ids],device=device)
    return ids,ids.ne(tok.pad_token_id).long()
def score(logits,words):
    z=logits.float()
    aliases=[variants(tok,w) for w in words]
    assert all(aliases)
    top=z.argmax(1).tolist()
    vals=torch.stack([torch.logsumexp(z[:,a],dim=1) for a in aliases],1).cpu()
    return dict(logits=vals.tolist(),native=[tok.decode([j]) for j in top],
                ids=[next((i for i,a in enumerate(aliases) if j in a),-1) for j in top])
def baseline(rows,words,keep=False):
    captured={};kv=[];pred=[]
    for start in range(0,len(rows),args.batch):
        part=rows[start:start+args.batch]
        ids,mask=pack(tok,part,args.device)
        def record(i):
            def hook(_,inp,y):
                captured.setdefault(i,[]).append(y[:,-1].float().cpu().clone())
            return hook
        hooks=[l.register_forward_hook(record(i)) for i,l in enumerate(m.layers) if 14<=i<=23]
        try: out=m(ids,attention_mask=mask,use_cache=keep)
        finally:
            for h in hooks:h.remove()
        pred.append(model.lm_head(out.last_hidden_state[:,-1]).cpu())
        if keep:
            kv.append((mask,[(l.keys,l.values) for l in out.past_key_values.layers[15:]]))
        print(f'{time.monotonic()-begin:.1f}s {start+len(part)}/{len(rows)}',flush=True)
    return {i:torch.cat(v) for i,v in captured.items()},kv,score(torch.cat(pred),words)
def summarize(scores):
    z=torch.tensor(scores['logits'])
    margin=(z[:,1]-z[:,0])*torch.tensor([-1.,1.]).repeat(len(z)//2)
    hit=margin>0
    return dict(correct=int(hit.sum()),both=int(hit.reshape(-1,2).all(1).sum()),
                native=sum(i%2==v for i,v in enumerate(scores['ids'])),margin=round(float(margin.mean()),4))
def subset(scores,a,b):
    return {k:x[a:b] for k,x in scores.items() if isinstance(x,list)}
def run():
    global tok,model,m,begin
    begin=time.monotonic()
    torch.set_num_threads(args.threads)
    tok=AutoTokenizer.from_pretrained(args.model,revision=REV)
    model=AutoModelForCausalLM.from_pretrained(args.model,revision=REV,dtype=torch.bfloat16,
                     attn_implementation='eager').eval().to(args.device)
    m=model.model
    assert len(m.layers)==28 and model.config.hidden_size==2048
    if args.resume:
        cfg=json.loads((dest/'config.json').read_text())
        assert cfg['batch']==args.batch and cfg['revision']==REV
        edits(*torch.load(dest/'cache.pt',map_location='cpu',weights_only=True))
        return
    save('config',dict(model=MODEL,revision=REV,torch=torch.__version__,transformers=transformers.__version__,
         device=args.device,batch=args.batch,dtype='bfloat16',fit=FIT,replay=OLD,new=NEW))
    rows=list(compass())
    save('prompts',dict(compass=rows,fit=list(sides(FIT)),test=list(sides(OLD+NEW))))
    print('Compass',flush=True)
    x,_,pred=baseline(rows,COMPASS)
    groups={i:{key:h[[j for j,r in enumerate(rows) if r[0]==key]] for key in ['anchor','transfer','relative','left','right']} for i,h in x.items()}
    curves={i:geometry(g) for i,g in groups.items()}
    for k in ('left','right','transfer'):
        u=curves[19][k]
        u['permutation_p']=null(u['xy'],dict(left=-2,right=2,transfer=0)[k])
    save('compass',dict(pred=pred,curves=curves))
    print('Block 19',[(k,v['target'],v['start']) for k,v in curves[19].items() if isinstance(v,dict)],flush=True)
    print('Fit',flush=True)
    fit,_,fitpred=baseline(list(sides(FIT)),SIDE)
    save('fit',fitpred)
    print('Test',flush=True)
    rows=list(sides(OLD+NEW))
    assert all(len(encode(tok,a))==len(encode(tok,b)) for a,b in zip(rows[:32],rows[32:]))
    test,kv,ref=baseline(rows,SIDE,True)
    save('baseline',ref)
    print([summarize(subset(ref,i,i+16)) for i in range(0,64,16)],flush=True)
    torch.save((groups,fit,test,[(mask.cpu(),[(k.cpu(),v.cpu()) for k,v in cache]) for mask,cache in kv],ref),dest/'cache.pt')
    if not args.capture_only: edits(groups,fit,test,kv,ref)
def change_keys(k,mode):
    # Rephase previous keys to the final token's position on the selected planes.
    # Cache contains post-RoPE K. No query or V is edited.
    n=k.shape[-2]
    inv=m.rotary_emb.inv_freq.float()
    idx=torch.arange(len(inv),device=k.device)
    band={'fast':idx<32,'slow':idx>=32,'all':idx>=0,'even':idx%2==0}[mode]
    phase=torch.arange(n,0,-1,device=k.device)[:,None]*(inv*band)
    a,b=k.float().chunk(2,-1)
    c,s=phase.cos(),phase.sin()
    return torch.cat([a*c-b*s,b*c+a*s],-1).to(k.dtype)

class Replay:
    def __init__(self,layers,modes):
        self.layers=layers
        self.modes=modes
    def update(self,k,v,layer_idx,*args):
        keys,vals=self.layers[layer_idx-15]
        prefix=keys[:,:,:-1]
        prev=torch.cat([change_keys(prefix,mode) if mode and layer_idx<=19 else prefix for mode in self.modes])
        return (torch.cat([prev,k],2),torch.cat([vals[:,:,:-1].repeat(len(self.modes),1,1,1),v],2))

def replay(kv,layer,arms):
    names=list(arms)
    scores=[]
    for j,(mask,cache) in enumerate(kv):
        cache=[(k.to(args.device),v.to(args.device)) for k,v in cache]
        b=mask.shape[0]
        a=j*args.batch
        h=torch.cat([arms[k][a:a+b] for k in names]).to(args.device,torch.bfloat16)[:,None]
        rep=Replay(cache,[k[5:] if k.startswith('rope_') else None for k in names])
        pos=torch.tensor([[mask.shape[1]-1]],device=h.device)
        emb=m.rotary_emb(h,pos)
        bias=(1-mask.to(h.device).repeat(len(names),1)[:,None,None,:]).to(h.dtype)*torch.finfo(h.dtype).min
        for block in m.layers[layer+1:]:
            h=block(h,attention_mask=bias,position_embeddings=emb,past_key_values=rep)
        logits=model.lm_head(m.norm(h[:,0]))
        scores.append(logits.reshape(len(names),b,-1).cpu())
    z=torch.cat(scores,1)
    return {name:score(v,SIDE) for name,v in zip(names,z)}

def reflect(x,center,d):
    d=unit(d)
    return x-2*((x-center)@d)[:,None]*d
def edits(groups,fit,test,kv,ref):
    assert len(kv)*args.batch==64
    for i in [19,18,14]:
        x=test[i]
        arms={'identity':x}
        if i==14:
            arms.update({'rope_'+key:x for key in ['fast','slow','all','even']})
        else:
            c=fit[i][:16].mean(0)
            d=(fit[i][1:16:2]-fit[i][:16:2]).mean(0)
            for name,key in [('east','anchor'),('relative','relative')]:
                B=plane(groups[i][key])
                arms[name]=reflect(x,c,B[:,1])
            arms['side']=reflect(x,c,d)
            arms['donor']=x.roll(32,0)
            delta=(fit[i][16:]-fit[i][:16]).mean(0)
            sign=torch.tensor([1.]*32+[-1.]*32)[:,None]
            arms['prefix_mean']=x+sign*delta
            arms['prefix_reverse']=x-sign*delta
            arms['prefix_projection']=x+((arms['donor']-x)@unit(delta))[:,None]*unit(delta)
            for seed in range(3):
                random=unit(torch.randn(d.shape,generator=torch.Generator().manual_seed(436+seed)))
                arms['noise'+str(seed)]=x+sign*delta.norm()*random
            arms['side_noise']=x-2*((x-c)@unit(d))[:,None]*random
            arms['east_noise']=x+(arms['east']-x).norm(dim=-1,keepdim=True)*random
        results=replay(kv,i,arms)
        for k,r in results.items():
            r['rms_edit']=float((arms[k]-x).square().sum(1).mean().sqrt())
            print(i,k,[(z['correct'],z['native'],z['margin']) for z in
                     [summarize(subset(r,j,j+32)) for j in (0,32)]],flush=True)
        save('patch'+str(i),results)
        print('identity logit max error',float((torch.tensor(results['identity']['logits'])-torch.tensor(ref['logits'])).abs().max()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--model',default=MODEL)
    p.add_argument('--out',default='results')
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--capture-only',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    assert args.batch in [1,2,4,8,16]
    dest=Path(args.out);dest.mkdir(exist_ok=True,parents=True)
    with torch.inference_mode():run()
