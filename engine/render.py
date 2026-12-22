# Render one shard: graphics frames (headless Chrome, transparent PNG, sub-frame motion blur) composited over the shot
# clips, one H.264 block per `block` frames, each published to the content-hash cache (blk-<key>.tar holds blk.mp4).
# The footage is never graded or filtered: base pixels pass through untouched wherever no graphic is drawn.
# usage: render.py PLAN.json SHARD OUT_DIR [--workers N]
import json, os, shutil, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg

YUV_OUT = 'scale=out_color_matrix=bt709:out_range=tv'


def base_frames(J, s0, s1):
    """BGR uint8 frames s0..s1-1 of the edit, decoded from the prepared shot clips"""
    D = cfg.work_dir() + 'shots/'; out = []
    for s, a, b in cfg.shot_frames(J):
        if b <= s0 or a >= s1: continue
        la, lb = max(s0, a) - a, min(s1, b) - a; n = lb - la
        r = subprocess.run(['ffmpeg', '-v', 'error', '-i', D + s['id'] + '.mp4', '-vf',
                            "select='between(n\\,%d\\,%d)',setpts=N/30/TB,scale=in_color_matrix=bt709:in_range=tv,format=bgr24" % (la, lb - 1),
                            '-fps_mode', 'passthrough', '-frames:v', str(n), '-f', 'rawvideo', '-'], capture_output=True, check=True)
        f = np.frombuffer(r.stdout, np.uint8).reshape(-1, cfg.H, cfg.W, 3)
        if len(f) != n: raise SystemExit('shot %s: decoded %d of %d frames' % (s['id'], len(f), n))
        out += list(f)
    return out


def overlay(base, gdir, f, idx):
    import cv2
    info = idx.get(str(f), {'empty': True})
    if info.get('empty'): return base
    n = info.get('samples', 1)
    names = ['g_%05d.png' % f] if n == 1 else ['g_%05d_s%02d.png' % (f, k) for k in range(n)]
    P = np.zeros((cfg.H, cfg.W, 3), np.float32); A = np.zeros((cfg.H, cfg.W, 1), np.float32)
    for nm in names:                                     # average premultiplied samples = real shutter blur
        g = cv2.imread(os.path.join(gdir, nm), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0
        a = g[:, :, 3:4]; P += g[:, :, :3] * a; A += a
    P /= len(names); A /= len(names)
    out = base.astype(np.float32) / 255.0 * (1 - A) + P
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def encode(frames, out):
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (cfg.W, cfg.H), '-r', str(cfg.FPS), '-i', '-',
                          '-vf', YUV_OUT, '-c:v', 'libx264', '-preset', 'fast', '-crf', '8', '-pix_fmt', 'yuv420p', '-g', str(len(frames)),
                          '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', out], stdin=subprocess.PIPE)
    for f in frames: p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()
    if p.returncode: raise SystemExit('block encode failed: ' + out)


def main():
    J = cfg.load(); P = json.load(open(sys.argv[1])); shard = int(sys.argv[2]); OUT = sys.argv[3].rstrip('/') + '/'
    wk = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else max(1, (os.cpu_count() or 2))
    os.makedirs(OUT, exist_ok=True); blocks = P['assign'][shard]; W_ = cfg.work_dir(); t0 = time.time()
    gdir = OUT + 'gfx/'; os.makedirs(gdir, exist_ok=True)
    rng = ','.join('%d:%d' % (a, b) for a, b in blocks)
    for k in range(3):
        r = subprocess.run(['node', cfg.REPO + '/engine/gfx/frames.mjs', '--data', W_ + 'gfx.json', '--out', gdir, '--frames', rng, '--workers', str(wk)])
        if r.returncode == 0: break
        cfg.log('graphics capture retry', k)
    else: raise SystemExit('graphics capture failed for ' + rng)
    t1 = time.time(); idx = json.load(open(gdir + 'gfx_index.json'))
    C = None
    if os.environ.get('SLUG') and os.environ.get('NO_CACHE') != '1':
        import cachestore as C
    rep = []
    for a, b in blocks:
        tb = time.time()
        frames = [overlay(fr, gdir, a + i, idx) for i, fr in enumerate(base_frames(J, a, b))]
        out = OUT + 'b_%05d.mp4' % a; encode(frames, out)
        if C:
            key = P['keys'][str(a)]; d = '/tmp/blk_%d/' % a; os.makedirs(d, exist_ok=True); shutil.copy(out, d + 'blk.mp4')
            try: C.put('blk-%s.tar' % key, ['blk.mp4'], cwd=d)
            except Exception as e: cfg.log('cache put failed (not fatal):', e)
            shutil.rmtree(d, ignore_errors=True)
        rep.append(dict(block=[a, b], seconds=round(time.time() - tb, 2), drawn=sum(1 for f in range(a, b) if not idx.get(str(f), {}).get('empty', True))))
    shutil.rmtree(gdir, ignore_errors=True)
    json.dump(dict(shard=shard, graphics_s=round(t1 - t0, 1), composite_s=round(time.time() - t1, 1), blocks=rep), open(OUT + 'shard_%02d.json' % shard, 'w'))
    cfg.log('shard %d: %d blocks, graphics %.1fs, composite+encode %.1fs' % (shard, len(blocks), t1 - t0, time.time() - t1))


if __name__ == '__main__':
    main()
