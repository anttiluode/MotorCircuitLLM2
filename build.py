"""Bundle recorded trials into a fully offline HTML viewer."""
from pathlib import Path
import json,sys
root=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
def load(name):return json.loads((root/(name+'.json')).read_text())
data={str(i):load('patch'+str(i)) for i in [14,18,19]}
data.update(compass=load('compass'),config=load('config'),directions=load('directions_generated'),
            side=load('side_generated'),follow=load('follow'))
assert len(data['side'])==96 and len(data['follow']['random'])==32
Path('index.html').write_text(Path('page.html').read_text(encoding='utf8').replace('DATA_HERE',json.dumps(data,separators=(',',':')).replace('<','\\u003c')),encoding='utf8')
