"""One heading port, frozen Qwen3. Clockwise positive. No target-dependent steering."""
import argparse,time,json,math,random
from pathlib import Path
import torch
import run as r
from geometry import plane,circle,unit
from scenes import COMPASS as D, compass
from transformers import AutoModelForCausalLM,AutoTokenizer
L=21
actions=['left','stay','right']

def spin(p,steps):
    a=steps*math.pi/4
    return p@torch.tensor([[math.cos(a),math.sin(a)],[-math.sin(a),math.cos(a)]],dtype=p.dtype)

def trial(kind,i,question,prefix):
    return kind,i,question,prefix

def turns(style,i,t):
    s='left' if t<0 else 'right'
    q=[f'I face {D[i]}. I turn 90 degrees {s}. What is my new heading?',
       f'My heading is {D[i]}. After a quarter turn to the {s}, which way do I face?',
       f'Start facing {D[i]}. Rotate 90 degrees to the {s}. Give the final compass direction.',
       f'The robot initially points {D[i]}. It makes a {s} turn of 90 degrees. Where does it point now?'][style]
    return trial('turn',i,q,'The final heading is **')
def goal(g,heading=None):
    s='My heading is unknown.' if heading is None else f'I am facing {D[heading]}.'
    return trial('goal',g,s+f' My target is {D[g]}. Turn 45 degrees left or right by the shortest route, or stay if aligned. Reply left, stay or right.', 'My action is **')

def walk(i,shuffled):
    rng=random.Random(921+i)
    moves=[rng.choice([-1,1]) for _ in range(6)]
    h=i-sum(moves)
    log=[]
    for j in moves:
        log.append(D[h%8]+' '+('left' if j<0 else 'right'))
        h+=j
    if shuffled:rng.shuffle(log)
    return trial('walk',i,'My last six headings and turns were '+', '.join(log)+f'. I now face {D[i]}. Repeat my current heading.', 'I am facing')

def capture(rows,words,save=False):
    a=[]
    def hook(_,args):a.append(args[0][:,-1].detach().cpu().float().clone())
    handle=r.m.layers[L].mlp.down_proj.register_forward_pre_hook(hook)
    try: h,kv,scores=r.baseline(rows,words,save)
    finally:handle.remove()
    return h[L],torch.cat(a),kv,scores

def shoot(kv,arms,words):
    # Reuse the exact causal prefix KV. Each arm changes only the final token.
    out={}
    original=r.score
    r.score=lambda logits,_:original(logits,words)
    try:
        for i in range(0,len(arms),8):
            out.update(r.replay(kv,L,dict(list(arms.items())[i:i+8])))
    finally:r.score=original
    return out

def predict(s):
    return torch.tensor(s['logits']).argmax(1).tolist()
def report(s,y):
    return {'correct':sum(a==b for a,b in zip(predict(s),y)),
            'native':sum(a==b for a,b in zip(s['ids'],y)), 'n':len(y)}

def put(h,b,center,v):
    return h+(v-(h-center)@b)@b.T

def save(k,v):
    (dest/(k+'.json')).write_text(json.dumps(v,indent=1)+'\n')

@torch.no_grad()
def experiment():
    rows=list(compass())
    x,_,_,_=capture(rows,D)
    get=lambda k:x[[j for j,z in enumerate(rows) if z[0]==k]]
    anchor=get('anchor')
    b=plane(anchor)
    center=anchor.mean(0)
    radius=((anchor-center)@b).norm(dim=1).mean()
    offset=(get('transfer')-center)@b
    sensor=unit(offset)
    calibration={}
    for k,h in [('robot',get('transfer')),('walk',capture([walk(i,False) for i in range(8)],D)[0]),
                ('shuffled',capture([walk(i,True) for i in range(8)],D)[0])]:
        v=(h-center)@b
        calibration[k]={}
        for mode,raw in [('fixed',v),('balanced',v-v.mean(0))]:
            p=unit(raw)
            calibration[k][mode]=dict(phase=p.tolist(),cos=float((p*circle).sum(1).mean()),
                         decoded=(p@circle.T).argmax(1).tolist())
    print('sensor',[(k,v['fixed']['decoded']) for k,v in calibration.items()])
    save('sensor',dict(radius=float(radius),reads=calibration,walks=[walk(i,False) for i in range(8)]))
    # Same blank prompt and same residual in every heading condition.
    neutral=trial('blank',0,'What is my current compass heading?','I am facing **')
    h,_,kv,base=capture([neutral]*8,D,True)
    arms=dict(raw=h,erase=put(h,b,center,circle*0))
    for scale in [1,2,4,8]:
        arms['gain'+str(scale)]=put(h,b,center,circle*radius*scale)
    arms['sensor']=put(h,b,center,sensor*radius)
    arms['opposite']=put(h,b,center,-circle*radius)
    q=torch.randn(2048,2,generator=torch.Generator().manual_seed(88))
    rnd=torch.linalg.qr(q-b@(b.T@q)).Q
    arms['random']=h+((arms['gain1']-h)@b)@rnd.T
    results=shoot(kv,arms,D)
    assert results['raw']['ids']==base['ids']
    print('Recall',[(k,report(v,range(8))) for k,v in results.items()])
    save('recall',dict(prompt=neutral,arms=results))
    # Heading h indexes rows, target g columns. At read time no turn sign is supplied.
    goals=[goal(g) for g in range(8)]
    h,_,kv,base=capture(goals,actions,True)
    arms={'raw':h}
    for i in range(8):
        v=circle[i]*radius
        arms[str(i)]=put(h,b,center,v)
        arms['four'+str(i)]=put(h,b,center,4*v)
        arms['random'+str(i)]=h+((arms[str(i)]-h)@b)@rnd.T
    results=shoot(kv,arms,actions)
    assert results['raw']['ids']==base['ids']
    textrows=[goal(g,i) for i in range(8) for g in range(8)]
    text=capture(textrows,actions)[3]
    save('policy',dict(prompts=goals,arms=results,text=text,text_prompts=textrows))
    # Test the actual continuous phase from eight robot prompts, with all possible
    # numbers of signed steps modulo 8. Deduplicate model calls via a lookup table.
    table={}
    for i,p in enumerate(sensor):
        table[str(i)]=shoot(kv,{str(t):put(h,b,center,spin(p,t)*radius) for t in range(8)},actions)
        print('trajectory bank',i)
    save('continuous',table)
    # Training labels are endpoints in compass coordinates only.
    specs=[(s,i,t) for s in range(4) for i in range(8) for t in (-2,2)]
    rows=[turns(*z) for z in specs]
    h,x,kv,base=capture(rows,D,True)
    labels=torch.tensor([(i+t)%8 for s,i,t in specs])
    torch.save(dict(h=h,x=x,b=b,center=center,radius=radius,y=labels,
            kv=[(mask.cpu(),[(k.cpu(),v.cpu()) for k,v in cache]) for mask,cache in kv],
            base=base,rows=rows,batch=r.args.batch),dest/'features.pt')
    train_and_check()

def train_and_check():
    data=torch.load(dest/'features.pt',map_location='cpu',weights_only=True)
    assert data['batch']==r.args.batch
    h,x,b,c,rad,y=[data[k] for k in ('h','x','b','center','radius','y')]
    z=(h-c)@b/rad
    arms={'raw':h,'external':put(h,b,c,circle[y]*rad)}
    starts=torch.tensor([row[1] for row in data['rows']])
    arms['integrated']=put(h,b,c,torch.stack([spin(unit(z[j]),-2 if j%2==0 else 2) for j in range(len(h))])*rad)
    arms['wrong_sign']=put(h,b,c,torch.stack([spin(unit(z[j]),2 if j%2==0 else -2) for j in range(len(h))])*rad)
    from ring_train import adapt
    for seed in [11,29,53]:
        for ctrl in ['true','permuted']:
            name=ctrl+str(seed)
            with torch.enable_grad():
                delta,weights=adapt(x,z,y,b,rad,seed,ctrl=='permuted')
            arms[name]=h+delta
            if seed==11 and ctrl=='true':torch.save(weights,dest/'adapter.pt')
    results=shoot(data['kv'],arms,D)
    assert results['raw']['ids']==data['base']['ids']
    metrics={}
    for k,v in results.items():
        p=unit((arms[k]-c)@b)
        metrics[k]={}
        for start,end,split in [(0,48,'train'),(48,64,'test')]:
            obs={key:val[start:end] for key,val in v.items()}
            a=report(obs,y[start:end].tolist())
            a['phase']=int(((p[start:end]@circle.T).argmax(1)==y[start:end]).sum())
            a['start']=int(((p[start:end]@circle.T).argmax(1)==starts[start:end]).sum())
            metrics[k][split]=a
        print(k,metrics[k])
    save('learning',dict(rows=data['rows'],endpoints=y.tolist(),metrics=metrics,arms=results))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--model',default=r.MODEL)
    p.add_argument('--out',default='ring')
    p.add_argument('--batch',type=int,choices=[1,2,4,8],default=8)
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--train-only',action='store_true')
    a=p.parse_args();dest=Path(a.out);dest.mkdir(exist_ok=True,parents=True)
    r.args=a;r.begin=time.monotonic()
    torch.set_num_threads(a.threads)
    r.tok=AutoTokenizer.from_pretrained(a.model,revision=r.REV)
    r.model=AutoModelForCausalLM.from_pretrained(a.model,revision=r.REV,dtype=torch.bfloat16,
                     attn_implementation='eager').eval().to(a.device)
    r.m=r.model.model
    with torch.no_grad():
        if a.train_only:train_and_check()
        else:experiment()
