# Runs the QA gates registered for a phase (each gate = its own script), honouring job.json "gates": {"disable": [...]}.
# Every gate runs even if an earlier one failed, so one run reports all problems. Exit 1 if any enabled gate fails.
# usage: run_gates.py PHASE OUT_DIR [BLOCKS_DIR] [AUDIO_DIR]
import os, sys, json, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg
from registry import register, REG

E = jobcfg.ENGINE; py = sys.executable


def gate(name, phase, argv):
    register('gate', name)(dict(phase=phase, argv=argv))


#     name             phase    command ({JOB} {OUT} {BLOCKS} {AUDIO} are filled in)
gate('cutout_edges', 'prep', [py, E + '/qa_sprites.py', '{JOB}sprites', '{OUT}', 'REST'])
gate('headlines', 'prep', [py, E + '/qa_text.py', 'headlines', '{OUT}/text_headlines.json'])
gate('audio', 'audio', [py, E + '/audio_gate.py', '{AUDIO}'])
gate('puppet_poses', 'final', [py, E + '/qa_sprites.py', '{JOB}sprites', '{OUT}', '{BLOCKS}'])
gate('drawn_text', 'final', [py, E + '/qa_text.py', 'drawn', '{BLOCKS}', '{OUT}/text_drawn.json'])

if __name__ == '__main__':
    J = jobcfg.load(); phase = sys.argv[1]; out = sys.argv[2]
    sub = dict(JOB=jobcfg.job_dir(), OUT=out, BLOCKS=sys.argv[3] if len(sys.argv) > 3 else '', AUDIO=sys.argv[4] if len(sys.argv) > 4 else '')
    off = set(J.get('gates', {}).get('disable', []))
    os.makedirs(out, exist_ok=True); res = {}
    for name, g in sorted(REG['gate'].items()):
        if g['phase'] != phase: continue
        if name in off: res[name] = 'disabled'; continue
        t0 = time.time(); print('::group::gate ' + name, flush=True)
        r = subprocess.run([a.format(**sub) for a in g['argv']])
        print('::endgroup::', flush=True)
        res[name] = 'PASS' if r.returncode == 0 else 'FAIL'
        print('gate %-14s %s (%.1fs)' % (name, res[name], time.time() - t0), flush=True)
    json.dump(res, open(os.path.join(out, 'gates_%s.json' % phase), 'w'), indent=1)
    bad = [k for k, v in res.items() if v == 'FAIL']
    if bad: print('::error::GATES FAILED (%s): %s' % (phase, ', '.join(bad))); sys.exit(1)
    print('gates %s: %s' % (phase, res))
