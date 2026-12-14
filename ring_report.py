"""Audit saved Qwen responses and close the deterministic feedback loop offline."""
import json,sys,math
from pathlib import Path
from collections import Counter
root=Path(sys.argv[1] if len(sys.argv)>1 else 'ring')
def load(name):return json.loads((root/(name+'.json')).read_text())
def pick(z):return max(range(len(z)),key=z.__getitem__)
def shifted(s,blank):return [pick([a-b for a,b in zip(u,v)]) for u,v in zip(s['logits'],blank['logits'])]
def hit(v):return sum(i==j for i,j in enumerate(v))
def nearest(x):return round(math.atan2(x[1],x[0])*4/math.pi)%8
def main():
    sensor=load('sensor')
    for key,reads in sensor['reads'].items():
        print(key,'fixed / batch centered',*[hit(reads[m]['decoded']) for m in ['fixed','balanced']])
    v=load('validation')
    for key in ['body','target']:
        print(key,'fixed / batch centered',*[hit(list(map(nearest,v[key][m]))) for m in ['fixed','balanced']])
    print('Heading recall: native / restricted / erase-subtracted')
    arms=load('recall')['arms']
    for k,s in arms.items():
        print(k,hit(s['ids']),hit(list(map(pick,s['logits']))),hit(shifted(s,arms['erase'])))
    for k in ['gain1','gain2','random']:
        cells=[]
        for port in v['ports']:
            z=port['scores']
            s=z[k]
            cells.append([hit(s['ids']),hit(list(map(pick,s['logits']))),hit(shifted(s,z['erase']))])
        print(k,cells,'total',[sum(c) for c in zip(*cells)])
    p=load('policy')
    bank=load('continuous')
    print('Actions: native choices over 64 starts, first optimal, stopped at goal, shortest stops')
    def vote(mode,start,t,goal):
        now=(start+t)%8
        if mode=='text':return p['text']['ids'][now*8+goal]
        if mode=='sensor':return bank[str(start)][str(t%8)]['ids'][goal]
        if mode=='external':
            gap=(goal-now)%8
            return 1 if not gap else 2 if gap<=4 else 0
        key='raw' if mode=='raw' else mode+str(now)
        return p['arms'][key]['ids'][goal]
    for mode in ['raw','','sensor','random','four','text','external']:
        first=Counter()
        good=ok=optimal=right=0
        for start in range(8):
            for goal in range(8):
                gap=(goal-start)%8
                distance=min(gap,8-gap)
                t=0
                for n in range(8):
                    choice=vote(mode,start,t,goal)
                    if n==0:
                        first[['left','stay','right'][choice] if choice>=0 else 'other']+=1
                        good+=((choice==1 and gap==0) or (choice==2 and 1<=gap<=4) or (choice==0 and 4<=gap<=7))
                        right+=int(choice==2 and 1<=gap<=3)
                    if choice<0:break
                    if choice==1:
                        if (start+t)%8==goal:
                            ok+=1
                            optimal+=int(n==distance)
                        break
                    t+=choice-1
        print(mode or 'exact',dict(first),good,ok,optimal,'right-only',right,'/24')
    print('Sensor-phase native actions, all 8 x 8 x 8 conditions:',
          Counter(word for phases in bank.values() for case in phases.values() for word in case['native']))
    print('Quarter-turn transfer: training phase and native / test phase and native')
    for k,s in load('learning')['metrics'].items():
        print(k,*[s[split][metric] for split in ['train','test'] for metric in ['phase','native']])
if __name__=='__main__':main()
