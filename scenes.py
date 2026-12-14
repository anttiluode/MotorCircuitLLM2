"""Fixed prompt bank. Direction indices increase clockwise."""
COMPASS='north northeast east southeast south southwest west northwest'.split()
REL='ahead front-right right back-right behind back-left left front-left'.split()
FIT='dog horse windmill bridge lamp bus barn rock'.split()
OLD='piano rabbit cabin violin castle kettle window flower'.split()
NEW='camera bicycle candle orange drum ladder balloon notebook'.split()
PRE=['to','toward']
def compass():
    for i,d in enumerate(COMPASS):
        yield ('anchor',i,f'I am facing {d}. Which compass direction am I facing?', 'I am facing')
        yield ('transfer',i,f'The robot points {d}. Report its current compass heading.', 'It points')
        yield ('relative',i,f'The target is {REL[i]} relative to me. Where is it?', 'The target is')
        for turn,shift in [('left',-2),('right',2)]:
            yield (turn,i,f'I am facing {d}. I turn 90 degrees to my {turn}. Which compass direction am I facing now?', 'I am now facing')
def sides(nouns):
    for prep in PRE:
        for noun in nouns:
            for j,side in enumerate(('left','right')):
                prompt=f'The {noun} is on my {side} side. Which way must I turn to face the {noun}? Explain briefly, then finish with a separate line saying Final: left or Final: right.'
                yield (prep,j,prompt,f'To face the {noun}, I must turn {prep} the')
def encode(tok,row):
    chat=tok.apply_chat_template([dict(role='user',content=row[2])],tokenize=True,
                                  add_generation_prompt=True,enable_thinking=False)
    return list(chat)+tok.encode(row[3],add_special_tokens=False)
def variants(tok,w):
    return sorted({ids[0] for s in [w,w.capitalize(),' '+w,' '+w.capitalize()]
                   if len(ids:=tok.encode(s,add_special_tokens=False))==1 and tok.decode(ids)==s})
