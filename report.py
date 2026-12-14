"""Summarize committed rows. Python standard library only."""
import json,sys
from pathlib import Path
from statistics import mean
root=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
def read(name):return json.loads((root/(name+'.json')).read_text())
def stats(r,a,b,labels):
    m=[z[j]-z[1-j] for z,j in zip(r['logits'][a:b],labels)]
    native=[j==v for j,v in zip(labels,r['ids'][a:b])]
    forced=[v>0 for v in m]
    pairs=lambda v:sum(i and j for i,j in zip(v[::2],v[1::2]))
    return f'{sum(forced):2} {pairs(forced):2} | {sum(native):2} {pairs(native):2} | {mean(m):+6.2f}'
def main():
    print('Compass: held-out alignment, then left / right alignment with start and target')
    for i,r in read('compass')['curves'].items():
        print(i,*(f"{r[k][s]:+.3f}" for k,s in [('transfer','target'),('left','start'),('left','target'),('right','start'),('right','target')]))
    print('Side: forced correct and complete pairs | native correct and complete pairs | signed margin')
    for i in [14,18,19]:
        patch=read('patch'+str(i))
        base=read('baseline')
        assert patch['identity']['logits']==base['logits'] and patch['identity']['native']==base['native']
        print('Block',i,'         to the /32                    toward the /32')
        for k,r in patch.items():
            print(f'{k:20}',stats(r,0,32,[0,1]*16),'    ',stats(r,32,64,[0,1]*16))
    print('Transfer /16 per cell')
    tr=read('transfer')
    for i in range(0,len(tr['rows']),16):
        rows=tr['rows'][i:i+16]
        print(rows[0][0])
        for k,r in tr['results'].items():
            print(f'{k:20}',stats(r,i,i+16,[x[1] for x in rows]))
    for name in ['directions','side']:
        rows=read(name+'_generated')
        for kind in dict.fromkeys(r['kind'] for r in rows):
            part=[r for r in rows if r['kind']==kind]
            assert len(part)==(32 if name=='side' else 8)
            print(kind,len(part),'(correct, parsable)',[(k,sum(r[k]==r['answer'] for r in part),
                    sum(bool(r[k]) for r in part)) for k in ['first','final']])
    conditions=read("follow")
    for k in ("free","to","toward"):
        conditions[k]=[r for r in read("side_generated") if r["kind"]==k]
    for k,rows in conditions.items():
        hit=[r['answer']==r['final'] for r in rows]
        print(k,'final',sum(hit),'left',sum(hit[::2]),'right',sum(hit[1::2]),'pairs',sum(a and b for a,b in zip(hit[::2],hit[1::2])))
if __name__=='__main__':main()
