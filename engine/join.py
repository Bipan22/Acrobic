# Join: rendered + cached blocks -> one picture, muxed with the mastered audio -> final.mp4 (H.264 yuv420p crf 16, AAC
# 320k 48 kHz, faststart, exact frame count), preview_540p.mp4, qa/contact_sheet.jpg (one frame per second, 100 % crops
# of a graphics frame in qa/). Gates run after (gates.py final).
# usage: join.py BLOCKS_DIR AUDIO_DIR OUT_DIR
import json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg


def main():
    J = cfg.load(); B, A, OUT = [x.rstrip('/') + '/' for x in sys.argv[1:4]]; os.makedirs(OUT + 'qa', exist_ok=True)
    N = cfg.total_frames(J); blk = J['block']
    files = [B + 'b_%05d.mp4' % s for s in range(0, N, blk)]
    miss = [f for f in files if not os.path.exists(f)]
    if miss: raise SystemExit('missing blocks: ' + ', '.join(os.path.basename(m) for m in miss[:10]))
    open('/tmp/concat.txt', 'w').write(''.join("file '%s'\n" % f for f in files))
    cfg.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', '/tmp/concat.txt', '-i', A + 'master.wav', '-map', '0:v', '-map', '1:a',
             '-frames:v', str(N), '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p', '-r', str(J['fps']),
             '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
             '-c:a', 'aac', '-b:a', '320k', '-ar', '48000', '-af', 'apad', '-shortest', '-movflags', '+faststart', OUT + 'final.mp4'], timeout=1800)
    cfg.run(['ffmpeg', '-v', 'error', '-y', '-i', OUT + 'final.mp4', '-vf', 'scale=540:960', '-c:v', 'libx264', '-crf', '23', '-preset', 'veryfast',
             '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', OUT + 'preview_540p.mp4'])
    secs = int(N / J['fps'])
    cfg.run(['ffmpeg', '-v', 'error', '-y', '-i', OUT + 'final.mp4', '-vf', "select='not(mod(n\\,%d))',scale=270:480,tile=%dx%d" % (J['fps'], min(10, secs + 1), (secs + 10) // 10),
             '-frames:v', '1', OUT + 'qa/contact_sheet.jpg'])
    for f in sorted({0, N // 2} | set(J.get('qa_frames', []))):          # full-size stills for the 100 % check
        cfg.run(['ffmpeg', '-v', 'error', '-y', '-i', OUT + 'final.mp4', '-vf', 'select=eq(n\\,%d)' % f, '-frames:v', '1', OUT + 'qa/frame_%05d.png' % f])
    cfg.log('final.mp4: %d frames, %.2f s' % (N, N / J['fps']))


if __name__ == '__main__':
    main()
