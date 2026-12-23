import json, pathlib, os
p=json.load(open('plan.json')); out=pathlib.Path('ordered');out.mkdir();seen=set()
for bin in p['bins']:
    for b in bin['blocks']:
        for i in range(b['count']):
            n=b['start']+i
            assert n not in seen
            seen.add(n)
            os.link(pathlib.Path('segments')/str(b['id'])/f'f{i:04d}.png',out/f'f{n:08d}.png')
assert seen==set(range(p['frames']))
