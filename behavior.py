"""Greedy decoding. Score only the generated continuation, never prompt echoes."""
import argparse,torch,re,time,json
from pathlib import Path
from transformers import AutoTokenizer,AutoModelForCausalLM
from run import MODEL,REV,pack
from scenes import OLD,NEW,sides,compass,COMPASS

def parse(s):
    s=re.sub('[*_`#]','',s).lower().strip()
    match=re.search(r'(?:^|\n)\s*final(?: answer)?\s*[:=-]\s*(left|right)[.!]?\s*$',s)
    return match[1] if match else None

@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    tok=AutoTokenizer.from_pretrained(a.model,revision=REV)
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=REV,dtype=torch.bfloat16,
                     attn_implementation='eager').eval().to(a.device)
    # Force contiguous matrices for CPU backends that otherwise broadcast a
    # vocabulary matrix per element of a batch during prefill.
    for module in model.modules():
        if isinstance(module,torch.nn.Linear):
            module.register_forward_pre_hook(lambda module,args:(args[0].contiguous(),))
    dest=Path(a.out);dest.mkdir(exist_ok=True,parents=True)
    rows=list(sides(OLD+NEW))
    free=[('free',j,p,'') for _,j,p,_ in rows[:32]]
    heading=[r for r in compass() if r[0]!='relative']
    for name,cases,steps in [('directions',heading,8),('side',rows+free,80)]:
        output=[]
        for i in range(0,len(cases),a.batch):
            chunk=cases[i:i+a.batch]
            ids,mask=pack(tok,chunk,a.device)
            res=model.generate(input_ids=ids,attention_mask=mask,do_sample=False,
                  max_new_tokens=steps,use_cache=True,pad_token_id=tok.pad_token_id)
            for row,tokens in zip(chunk,res[:,ids.shape[1]:]):
                kind,j,question,prefix=row
                s=tok.decode(tokens,skip_special_tokens=True)
                first=re.search(r'\b('+'|'.join(COMPASS if name=='directions' else ['left','right'])+r')\b',s.lower())
                answer=COMPASS[(j+dict(left=-2,right=2).get(kind,0))%8] if name=='directions' else ['left','right'][j]
                output.append(dict(kind=kind,question=question,prefix=prefix,answer=answer,
                    continuation=s,first=first[1] if first else None,final=parse(s),
                    top=tok.decode(tokens[:1]),ended=tok.eos_token_id in tokens.tolist()))
            (dest/(name+'_generated.json')).write_text(json.dumps(output,indent=1)+'\n')
            for k in dict.fromkeys(r['kind'] for r in output):
                sub=[r for r in output if r['kind']==k]
                print(k,len(sub),[(z,sum(r[z]==r['answer'] for r in sub),sum(r[z] is not None for r in sub)) for z in ('first','final')],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default=MODEL)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',default='results')
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--threads',type=int,default=5)
    run(p.parse_args())
