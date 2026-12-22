# Audio gate (v2). Reads AUDIO/master.wav + stems + mix_report.json, writes AUDIO/audio_gate.json, exits 1 on FAIL.
#  master -14 +-0.5 LUFS, true peak <= -1 dBTP, 48 kHz stereo, exact length; VO -15 +-1; music -27 +-1.5 before ducking,
#  ducked 5-11 dB under the voice; SFX >= 8 dB under the VO in every 0.5 s VO window; music audible at frame 0;
#  one SFX per graphic event; VO starts <= 1 s and no silence > 0.6 s inside the voice.
# usage: audio_gate.py AUDIO_DIR
import json, os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg

J = cfg.load(); A = sys.argv[1].rstrip('/') + '/'; W_ = cfg.work_dir()
R = json.load(open(A + 'mix_report.json')); M = J.get('audio', {}).get('master', {}); I0, TP0 = M.get('I', -14), M.get('TP', -1)
st = json.loads(cfg.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=sample_rate,channels,duration_ts', '-of', 'json', A + 'master.wav']).stdout)['streams'][0]
eb = subprocess.run(['ffmpeg', '-hide_banner', '-i', A + 'master.wav', '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr
s = eb[eb.rindex('Summary:'):]
I = float(re.search(r'I:\s+(-?[\d.]+) LUFS', s).group(1)); TP = float(re.search(r'Peak:\s+(-?[\d.]+) dBFS', s).group(1))
NS = int(round(cfg.total_frames(J) / J['fps'] * 48000))
Wd = json.load(open(W_ + 'words.json')); gaps = [b['start'] - a['end'] for a, b in zip(Wd, Wd[1:])]
checks = {
    'integrated_%g_lufs_pm0.5' % I0: abs(I - I0) <= 0.5,
    'true_peak_le_%g_dbtp' % TP0: TP <= TP0,
    '48k_stereo': int(st['sample_rate']) == 48000 and int(st['channels']) == 2,
    'exact_length': int(st['duration_ts']) == NS == R['samples'],
    'vo_-15_lufs_pm1': abs(R['vo_lufs'] + 15) <= 1,
    'music_-27_lufs_pm1.5_before_duck': abs(R['music_lufs_preduck'] + 27) <= 1.5,
    'music_ducked_5_to_11_db': 5 <= R['music_duck_measured_db'] <= 11,
    'sfx_8db_under_vo_every_0.5s': R['gate_fail_windows'] == 0 and R['gate_min_margin_db'] >= 8,
    'sfx_for_every_graphic_event': R['sfx_events'] >= R['graphic_events'],
    'music_audible_frame0': R['music_first_100ms_stem_dbfs'] > -45,
    'vo_starts_by_1s_no_gap_over_0.6s': Wd[0]['start'] <= 1.0 and (max(gaps) if gaps else 0) <= 0.6,
}
out = dict(result='PASS' if all(checks.values()) else 'FAIL', checks=checks,
           master=dict(integrated_lufs=I, true_peak_dbtp=TP, samples=int(st['duration_ts']), expected=NS), mix=R)
json.dump(out, open(A + 'audio_gate.json', 'w'), indent=1); print(json.dumps(out, indent=1))
if out['result'] != 'PASS':
    print('::error::AUDIO GATE FAILED: ' + ', '.join(k for k, v in checks.items() if not v)); sys.exit(1)
