# Join: blocks -> picture (concat, stream copy) -> final H.264 crf 16 yuv420p + AAC 320k, faststart -> 540x960 preview
# -> QA (contact sheet, 3 key frames per shot, motion strips) -> video gate -> costs.json for the next run's shard plan.
# usage: join.py BLOCKS_DIR AUDIO_DIR OUT_DIR
import os, sys, json, glob, subprocess, time, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg
import numpy as np
from PIL import Image, ImageDraw

J = jobcfg.load(); BL, A, O = [p.rstrip('/') + '/' for p in sys.argv[1:4]]
os.makedirs(O + 'qa', exist_ok=True)
FPS, W, H, NFR = J['fps'], J['width'], J['height'], J['frames']
T = {}


def sh(name, cmd):
    t0 = time.time(); print('+', ' '.join(cmd)[:300], flush=True); subprocess.run(cmd, check=True); T[name] = round(time.time() - t0, 1)


# ---- picture: every block in frame order, all present, stream copy
plan = json.load(open(BL + 'plan.json'))
starts = sorted(s for sh_ in plan['assign'] for s, e in sh_)
miss = [s for s in starts if not os.path.exists(BL + 'b_%05d.mp4' % s)]
if miss: sys.exit('::error::missing blocks: %s' % miss[:20])
open(BL + 'list.txt', 'w').write(''.join("file 'b_%05d.mp4'\n" % s for s in starts))
sh('concat', ['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', BL + 'list.txt', '-c', 'copy', O + 'picture_raw.mkv'])
final = O + J.get('final_name', J['slug'] + '.mp4')
sh('encode', ['ffmpeg', '-v', 'error', '-y', '-i', O + 'picture_raw.mkv', '-i', A + 'master.wav', '-map', '0:v', '-map', '1:a',
              '-c:v', 'libx264', '-preset', J.get('final_preset', 'medium'), '-crf', '16', '-pix_fmt', 'yuv420p', '-r', str(FPS),
              '-c:a', 'aac', '-b:a', '320k', '-ar', '48000', '-movflags', '+faststart', final])
sh('preview', ['ffmpeg', '-v', 'error', '-y', '-i', final, '-vf', 'scale=%d:%d' % (W // 2, H // 2), '-c:v', 'libx264', '-crf', '23',
               '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', O + 'preview_540p.mp4'])

# ---- QA sheets from the final
S = jobcfg.load_shots(); SH = [(t0, nm) for t0, fn, nm in S.SHOTS]; END = NFR / FPS
keys, mot = [], []
for i, (t0, nm) in enumerate(SH):
    t1 = SH[i + 1][0] if i + 1 < len(SH) else END
    keys.append((nm, [int((t0 + .08) * FPS), int((t0 + t1) / 2 * FPS), min(NFR - 1, int((t1 - .12) * FPS))]))
    mid = (t0 + t1) / 2; mot.append((nm, [min(NFR - 1, max(0, int((mid - .5 + .2 * k) * FPS))) for k in range(6)]))
contact = list(range(0, NFR, FPS))
want = sorted({f for _, fs in keys + mot for f in fs} | set(contact))
tw, th = 360, 640
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', final, '-vf', 'scale=%d:%d' % (tw, th), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
FR = {}; n = 0; fs = tw * th * 3; ws = set(want)
while True:
    b = p.stdout.read(fs)
    if len(b) < fs: break
    if n in ws: FR[n] = np.frombuffer(b, np.uint8).reshape(th, tw, 3)
    n += 1
p.wait(); decoded = n


def sheet(rows, name, per):
    I = Image.new('RGB', (per * tw + 90, len(rows) * (th + 20)), (0, 0, 0)); d = ImageDraw.Draw(I)
    for r, (nm, fr) in enumerate(rows):
        d.text((6, r * (th + 20) + th // 2), nm, fill=(255, 255, 0))
        for c, f in enumerate(fr):
            if f in FR: I.paste(Image.fromarray(FR[f]), (90 + c * tw, r * (th + 20) + 18))
            d.text((92 + c * tw, r * (th + 20) + 2), 'f%d %.2fs' % (f, f / FPS), fill=(255, 255, 255))
    I.save(name, quality=82)


for k in range(0, len(keys), 6): sheet(keys[k:k + 6], O + 'qa/keys_%d.jpg' % (k // 6), 3)
for k in range(0, len(mot), 4): sheet(mot[k:k + 4], O + 'qa/motion_%d.jpg' % (k // 4), 6)
cw = 10; rows = [contact[i:i + cw] for i in range(0, len(contact), cw)]
I = Image.new('RGB', (cw * 216, len(rows) * 404), (0, 0, 0)); d = ImageDraw.Draw(I)
for r, row in enumerate(rows):
    for c, f in enumerate(row):
        I.paste(Image.fromarray(FR[f]).resize((216, 384)), (c * 216, r * 404 + 20)); d.text((c * 216 + 4, r * 404 + 4), '%ds' % (f // FPS), fill=(255, 255, 0))
I.save(O + 'qa/contact_sheet.jpg', quality=82)

# ---- video gate
pr = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-count_packets', '-show_entries',
                                'stream=codec_type,codec_name,width,height,r_frame_rate,pix_fmt,nb_read_packets,duration,sample_rate,channels',
                                '-show_entries', 'format=duration', '-of', 'json', final], capture_output=True, text=True).stdout)
v = [s for s in pr['streams'] if s['codec_type'] == 'video'][0]; a = [s for s in pr['streams'] if s['codec_type'] == 'audio'][0]
with open(final, 'rb') as fh: head = fh.read(4096)
moov_first = head.find(b'moov') != -1 and (head.find(b'mdat') == -1 or head.find(b'moov') < head.find(b'mdat'))
f0 = FR[0].astype(np.float32); fl = None
# loop check for shorts: last frame vs frame 0 (decoded at sheet size)
p = subprocess.run(['ffmpeg', '-v', 'error', '-sseof', '-0.2', '-i', final, '-vf', 'scale=%d:%d' % (tw, th), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                   capture_output=True).stdout
if len(p) >= fs: fl = np.frombuffer(p[-fs:], np.uint8).reshape(th, tw, 3).astype(np.float32)
loop_diff = float(np.abs(fl - f0).mean()) if fl is not None else None
ag = json.load(open(A + 'audio_gate.json'))
checks = {
    'frames_%d' % NFR: int(v['nb_read_packets']) == NFR == decoded,
    'size_%dx%d' % (W, H): (int(v['width']), int(v['height'])) == (W, H),
    'fps_%d' % FPS: v['r_frame_rate'] == '%d/1' % FPS,
    'h264_yuv420p': v['codec_name'] == 'h264' and v['pix_fmt'] == 'yuv420p',
    'aac_48k_stereo': a['codec_name'] == 'aac' and int(a['sample_rate']) == 48000 and int(a['channels']) == 2,
    'faststart_moov_first': moov_first,
    'av_length_match_1frame': abs(float(a.get('duration', 0)) - NFR / FPS) <= 1.5 / FPS,
    'audio_gate_pass': ag['result'] == 'PASS',
}
if J.get('format', 'short') == 'short': checks['loop_last_frame_close_to_frame0'] = loop_diff is not None and loop_diff < 12
gate = dict(result='PASS' if all(checks.values()) else 'FAIL', checks=checks, frames=int(v['nb_read_packets']),
            duration_s=float(pr['format']['duration']), loop_last_vs_first_mean_abs=loop_diff, timings_s=T)
json.dump(gate, open(O + 'video_gate.json', 'w'), indent=1)

# ---- render cost per frame for the next shard plan (LPT by cost)
spf = [None] * NFR
for tf in glob.glob(BL + 'timing_*.json'):
    for s, ts in json.load(open(tf))['blocks'].items():
        for i, t in enumerate(ts): spf[int(s) + i] = t
if all(x is not None for x in spf):
    json.dump(dict(sec_per_frame=spf, note='measured by render_shard.py; copy to jobs/<slug>/costs.json to balance shards by cost'),
              open(O + 'costs.json', 'w'))
print(json.dumps(gate, indent=1))
if gate['result'] != 'PASS':
    print('::error::VIDEO GATE FAILED: ' + ', '.join(k for k, v in checks.items() if not v)); sys.exit(1)
