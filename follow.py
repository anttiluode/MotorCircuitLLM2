"""One edit, on the last prefill token only. Continue without further interventions."""
import argparse,torch,json
from pathlib import Path
from transformers import AutoTokenizer,AutoModelForCausalLM
from run import MODEL,REV,pack
from behavior import parse
from scenes import OLD,NEW,sides

@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    dest=Path(a.out)
    fit=torch.load(dest/'cache.pt',map_location='cpu',weights_only=True)[1][18]
    d=(fit[16:]-fit[:16]).mean(0)
    random=torch.randn(d.shape,generator=torch.Generator().manual_seed(436))
    tok=AutoTokenizer.from_pretrained(a.model,revision=REV)
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=REV,dtype=torch.bfloat16,
                     attn_implementation='eager').eval().to(a.device)
    for module in model.modules():
        if isinstance(module,torch.nn.Linear):
            module.register_forward_pre_hook(lambda module,args:(args[0].contiguous(),))
    rows=list(sides(OLD+NEW))[:32]
    output={}
    for name,edit in [('prefix_mean',d),('random',random*d.norm()/random.norm())]:
        vals=[]
        for i in range(0,len(rows),a.batch):
            chunk=rows[i:i+a.batch]
            ids,mask=pack(tok,chunk,a.device)
            def change(module,args,h):
                if h.shape[1]==1:return h
                y=h.clone()
                y[:,-1]=h[:,-1].float()+edit.to(h.device)
                return y
            handle=model.model.layers[18].register_forward_hook(change)
            try:
                res=model.generate(input_ids=ids,attention_mask=mask,do_sample=False,
                   max_new_tokens=80,use_cache=True,pad_token_id=tok.pad_token_id)
            finally:handle.remove()
            for row,tokens in zip(chunk,res[:,ids.shape[1]:]):
                s=tok.decode(tokens,skip_special_tokens=True)
                vals.append(dict(answer=['left','right'][row[1]],prefix=row[3],
                    top=tok.decode(tokens[:1]),continuation=s,final=parse(s)))
        output[name]=vals
        print(name,sum(r['answer']==r['final'] for r in vals),sum(r['final']is not None for r in vals),flush=True)
        (dest/'follow.json').write_text(json.dumps(output,indent=1)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default=MODEL)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',default='results')
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--threads',type=int,default=5)
    run(p.parse_args())
