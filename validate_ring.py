"""Fresh read ports, typed goals, and noisy transport controls after the first sweep."""
from compass_loop import D,L,trial,capture,shoot,plane,unit,circle,put,compass
from transformers import AutoModelForCausalLM,AutoTokenizer
import torch,time,json,argparse,math
from pathlib import Path
import run as r

PORTS=[
 ('Name the heading of the vehicle.','The vehicle is pointing **'),
 ('Which way is the traveler looking?','The traveler faces **'),
 ('State the current direction of the boat.','Its compass heading is **'),
 ('In which direction do I face?','I am facing **')]
@torch.no_grad()
def main(a):
    torch.set_num_threads(a.threads)
    r.args=a;r.begin=time.monotonic()
    r.tok=AutoTokenizer.from_pretrained(a.model,revision=r.REV)
    r.model=AutoModelForCausalLM.from_pretrained(a.model,revision=r.REV,dtype=torch.bfloat16,
                     attn_implementation='eager').eval().to(a.device)
    r.m=r.model.model
    anchor=[z for z in compass() if z[0]=='anchor']
    sensor=[trial('body',i,f'The rover currently faces {d}. What is its heading?', 'It points') for i,d in enumerate(D)]
    goal=[trial('target',i,f'The beacon is due {d} of us. Give the direction to the beacon.', 'It points') for i,d in enumerate(D)]
    h=capture(anchor+sensor+goal,D)[0]
    b=plane(h[:8]);c=h[:8].mean(0);radius=((h[:8]-c)@b).norm(dim=1).mean()
    out={'sensor_prompts':sensor,'goal_prompts':goal,'ports':[]}
    for k,H in [('body',h[8:16]),('target',h[16:])]:
        v=(H-c)@b
        out[k]={label:unit(p).tolist() for label,p in [('fixed',v),('balanced',v-v.mean(0))]}
    # Interleaved angles test the channel between directions. The matched random
    # arm adds the same rotation energy in an orthogonal two-plane to the erased state.
    rand=torch.randn(len(c),2,generator=torch.Generator().manual_seed(961))
    rnd=torch.linalg.qr(rand-b@(b.T@rand)).Q
    t=torch.arange(8)*math.pi/4+math.pi/8
    half=torch.stack([t.cos(),t.sin()],1)
    for question,prefix in PORTS:
        rows=[trial('port',0,question,prefix)]*8
        X,_,kv,_=capture(rows,D,True)
        erase=put(X,b,c,circle*0)
        arms={'erase':erase,'gain1':erase+radius*circle@b.T,'gain2':erase+2*radius*circle@b.T,
              'random':erase+2*radius*circle@rnd.T,'half':erase+2*radius*half@b.T}
        scores=shoot(kv,arms,D)
        out['ports'].append(dict(question=question,prefix=prefix,scores=scores))
    Path(a.out).mkdir(exist_ok=True,parents=True)
    (Path(a.out)/'validation.json').write_text(json.dumps(out,indent=1)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--model',default=r.MODEL)
    p.add_argument('--out',default='ring')
    p.add_argument('--batch',type=int,choices=[1,2,4,8],default=8)
    p.add_argument('--threads',type=int,default=5)
    main(p.parse_args())
