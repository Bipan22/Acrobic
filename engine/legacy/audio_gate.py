# Audio gate (generic port of gymbans/audio/gate.py). Reads AUDIO/master.wav + stems + mix_report.json (written by the
# job's mix.py), writes AUDIO/audio_gate.json, exits 1 on FAIL.
# mix_report.json contract: samples, vo_lufs, music_lufs, sfx_lufs, music_duck_db, sfx_duck_db, music_duck_measured_db,
#   gate_fail_windows, gate_min_margin_db, hero[{name,peak,in_gap}], music_first_100ms_stem_dbfs,
#   speech_band_vo_minus_music_median_db, optional loop_bed_last50ms_dbfs/loop_bed_first50ms_dbfs, optional extra_checks{}.
# usage: audio_gate.py AUDIO_DIR
import json, subprocess, re, sys, os, wave, numpy as np
from scipy import signal
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg

J = jobcfg.load(); A = sys.argv[1].rstrip('/') + '/'
R = json.load(open(A + 'mix_report.json')); SR = 48000
G = J.get('audio', {}).get('gate', {})
NS_EXP = int(round(J['frames'] / J['fps'] * SR))
st = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=sample_rate,channels,duration_ts,codec_name', '-of', 'json',
                                A + 'master.wav'], capture_output=True, text=True).stdout)['streams'][0]
eb = subprocess.run(['ffmpeg', '-hide_banner', '-i', A + 'master.wav', '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr
summ = eb[eb.rindex('Summary:'):]
I = float(re.search(r'I:\s+(-?[\d.]+) LUFS', summ).group(1)); LRA = float(re.search(r'LRA:\s+(-?[\d.]+) LU', summ).group(1))
TP = float(re.search(r'Peak:\s+(-?[\d.]+) dBFS', summ).group(1))
x = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', A + 'master.wav', '-f', 'f32le', '-'], capture_output=True).stdout, np.float32).reshape(-1, 2)
db = lambda y: float(20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-9))


def rd(f):
    w = wave.open(f); n = w.getnframes(); b = np.frombuffer(w.readframes(n), np.uint8).reshape(-1, 3)
    v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)); v = np.where(v >= 2 ** 23, v - 2 ** 24, v)
    return v.reshape(-1, 2).mean(1) / 2 ** 23


_m = rd(A + 'stem_music.wav')
bb, ab = signal.butter(2, [250 / 24000, 5000 / 24000], 'band'); mb = signal.lfilter(bb, ab, _m)
fb = [db(_m[i:i + SR]) for i in range(0, len(_m) - SR, SR // 2)]; bd = [db(mb[i:i + SR]) for i in range(0, len(_m) - SR, SR // 2)]
pres = [i for i, v in enumerate(fb) if v > -60]
band_med = float(np.median([bd[i] for i in pres])); full_med = float(np.median([fb[i] for i in pres]))
short = J.get('format', 'short') == 'short'
checks = {
    'integrated_lufs_%g_pm0.5' % J.get('audio', {}).get('master', {}).get('I', -14): abs(I - J.get('audio', {}).get('master', {}).get('I', -14)) <= 0.5,
    'true_peak_le_%g' % J.get('audio', {}).get('master', {}).get('TP', -1): TP <= J.get('audio', {}).get('master', {}).get('TP', -1),
    'format_48k_stereo_pcm': int(st['sample_rate']) == 48000 and int(st['channels']) == 2,
    'exact_length_%df' % J['frames']: int(st['duration_ts']) == NS_EXP == len(x) == R['samples'],
    'vo_lufs_-15_pm1': abs(R['vo_lufs'] + 15) <= 1,
    'music_lufs_-27_pm1.5': abs(R['music_lufs'] + 27) <= 1.5,
    'music_ducked_about_8db_measured': 5 <= R['music_duck_measured_db'] <= 11,
    'sfx_8db_under_vo_every_0.5s_window': R['gate_fail_windows'] == 0 and R['gate_min_margin_db'] >= 8,
    'hero_hits_only_in_sentence_gaps': all(h['in_gap'] for h in R.get('hero', [])),
    'music_audible_frame0': R['music_first_100ms_stem_dbfs'] > -35,
    'music_speech_band_250_5k_under_vo_median_ge_12db': R['speech_band_vo_minus_music_median_db'] >= 12,
    'music_band_250_5000_audible': band_med > -45 and (full_med - band_med) <= 6,
}
# VO coverage: the voice runs through the whole video - no long silent stretch (words.json + the measured VO stem)
_vo = rd(A + 'stem_vo.wav'); hop = SR // 20
_e = np.array([db(_vo[i:i + hop]) for i in range(0, len(_vo) - hop, hop)]); act = np.where(_e > -45)[0]
WJ = json.load(open(jobcfg.job_dir() + 'words.json')); off = float(J.get('vo', {}).get('offset', 0.))
END = J['frames'] / J['fps']
gaps = [b_['start'] - a_['end'] for a_, b_ in zip(WJ, WJ[1:])]
runs = np.diff(act) if len(act) > 1 else np.array([0])
vo_cov = dict(first_word_s=round(WJ[0]['start'] + off, 3), last_word_end_s=round(WJ[-1]['end'] + off, 3),
              max_word_gap_s=round(max(gaps), 3) if gaps else 0, max_silence_stem_s=round(float(runs.max() * hop / SR), 3),
              voiced_fraction=round(float(len(act) * hop / SR / END), 3))
G_ = dict(vo_max_silence_s=1.6, vo_max_lead_s=1.5, vo_max_tail_s=2.0 if short else 6.0); G_.update(G)
checks['vo_runs_through_video_no_long_silence'] = (vo_cov['first_word_s'] <= G_['vo_max_lead_s'] and END - vo_cov['last_word_end_s'] <= G_['vo_max_tail_s']
                                                    and vo_cov['max_word_gap_s'] <= G_['vo_max_silence_s'] and vo_cov['max_silence_stem_s'] <= G_['vo_max_silence_s'])
if short and 'loop_bed_last50ms_dbfs' in R:
    step = float(np.abs(x[0] - x[-1]).max()); typ = float(np.percentile(np.abs(np.diff(x[:, 0])), 99.9))
    checks['loop_seam_smooth'] = abs(R['loop_bed_last50ms_dbfs'] - R['loop_bed_first50ms_dbfs']) <= 3 and step <= max(0.05, 3 * typ)
for k, v in R.get('extra_checks', {}).items(): checks[k] = bool(v)
for k in G.get('skip', []): checks.pop(k, None)
out = dict(result='PASS' if all(checks.values()) else 'FAIL', checks=checks,
           master=dict(integrated_lufs=I, true_peak_dbtp=TP, lra_lu=LRA, sample_rate=int(st['sample_rate']), channels=int(st['channels']),
                       samples=int(st['duration_ts']), length_s=round(int(st['duration_ts']) / SR, 6), first_50ms_dbfs=round(db(x[:2400]), 1),
                       last_50ms_dbfs=round(db(x[-2400:]), 1)),
           stems_premaster={k: R.get(k) for k in ('vo_lufs', 'music_lufs', 'sfx_lufs', 'music_duck_db', 'sfx_duck_db', 'music_duck_measured_db')},
           music=dict(band_250_5000_median_dbfs=round(band_med, 1), full_band_median_dbfs=round(full_med, 1),
                      first_100ms_stem_dbfs=R['music_first_100ms_stem_dbfs'], speech_band_vo_minus_music_median_db=R['speech_band_vo_minus_music_median_db']),
           vo_vs_sfx=dict(min_margin_db=R['gate_min_margin_db'], fail_windows=R['gate_fail_windows']),
           vo_coverage=dict(vo_cov, limits=G_),
           hero=R.get('hero', []),
           mastering='alimiter -> two-pass linear loudnorm, exact sample count, 48 kHz 24-bit stereo')
json.dump(out, open(A + 'audio_gate.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'hero'}, indent=1))
if out['result'] != 'PASS':
    print('::error::AUDIO GATE FAILED: ' + ', '.join(k for k, v in checks.items() if not v)); sys.exit(1)
