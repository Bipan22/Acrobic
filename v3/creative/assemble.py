import json, pathlib, subprocess
p=json.load(open('plan.json')); blocks=sorted((b for bin in p['bins'] for b in bin['blocks']),key=lambda b:b['start']); n=0; lines=[]
for b in blocks:
    assert b['start']==n
    f=pathlib.Path('segments')/f"{b['id']}.mp4"
    q=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height,r_frame_rate','-of','json',str(f)]))['streams'][0]
    assert int(q['nb_read_frames'])==b['count'] and q['width']==p['width'] and q['height']==p['width']*16//9 and q['r_frame_rate']=='30/1'
    lines.append(f"file '{f}'\n");n+=b['count']
assert n==p['frames'];pathlib.Path('concat.txt').write_text(''.join(lines))
