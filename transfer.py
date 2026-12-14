"""Exploratory follow-up. No fitting on these objects or on goals."""
import torch, json, argparse, time
from pathlib import Path
import run as r
from scenes import sides, FIT
from transformers import AutoModelForCausalLM,AutoTokenizer
CHECK='lantern sofa suitcase statue helmet tractor cup fountain'.split()
def cases():
    for kind in ['original','bold','neutral','toward','away','copy']:
        for noun in CHECK:
            for j,side in enumerate(('left','right')):
                prompt=f'The {noun} is on my {side} side. '
                prefix='I must turn to the'
                if kind in ('original','bold'):
                    prompt+=f'Which way must I turn to face the {noun}? Explain briefly, then finish with a separate line saying Final: left or Final: right.'
                    prefix=f'To face the {noun}, I must turn to the'+(' **' if kind=='bold' else '')
                elif kind=='copy':
                    prompt+='Which side is it on?'
                    prefix=f'The {noun} is on my'
                elif kind=='neutral':
                    prompt+=f'Which way must I turn to face the {noun}?'
                else:
                    prompt+=f'I must turn 90 degrees {kind} '+('from ' if kind=='away' else '')+f'the {noun}. Which way should I turn?'
                yield kind,j^int(kind=='away'),prompt,prefix

@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    r.args=a;r.begin=time.monotonic()
    r.tok=AutoTokenizer.from_pretrained(a.model,revision=r.REV)
    r.model=AutoModelForCausalLM.from_pretrained(a.model,revision=r.REV,dtype=torch.bfloat16,
                     attn_implementation='eager').eval().to(a.device)
    r.m=r.model.model
    dest=Path(a.out)
    fit=torch.load(dest/'cache.pt',weights_only=True,map_location='cpu')[1][18]
    d=(fit[16:]-fit[:16]).mean(0)
    rows=list(cases())
    x,kv,ref=r.baseline(rows,r.SIDE,True)
    h=x[18]
    arms={'identity':h,'prefix_mean':h+d,'prefix_reverse':h-d}
    for seed in range(5):
        e=torch.randn(d.shape,generator=torch.Generator().manual_seed(seed+21))
        arms['noise'+str(seed)]=h+r.unit(e)*d.norm()
    z=r.replay(kv,18,arms)
    assert z['identity']['ids']==ref['ids']
    for k,v in z.items():
        print(k,[sum(j==row[1] for j,row in zip(v['ids'][i:i+16],rows[i:i+16])) for i in range(0,len(rows),16)])
    (dest/'transfer.json').write_text(json.dumps(dict(rows=rows,results=z),indent=1)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default=r.MODEL)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',default='results')
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--threads',type=int,default=5)
    run(p.parse_args())
