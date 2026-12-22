#!/bin/bash
# Master: alimiter (latency-compensated) + two-pass LINEAR loudnorm to I/TP, exact sample length, 48 kHz 24-bit stereo.
# usage: master.sh AUDIO_DIR   (reads mix_raw.wav + mix_report.json[samples]; job.json audio.master overrides)
set -euo pipefail
A=${1%/}
read -r I TP LRA PRE LIM < <(python3 - <<EOF
import json,os
J=json.load(open(os.environ.get('JOB_DIR','.')+'/job.json')).get('audio',{}).get('master',{})
print(J.get('I',-14),J.get('TP',-1),J.get('LRA',11),J.get('pre_gain_db',2.6),J.get('limit',0.79))
EOF
)
NS=$(python3 -c "import json;print(json.load(open('$A/mix_report.json'))['samples'])")
ffmpeg -v error -y -i $A/mix_raw.wav -af "volume=${PRE}dB,alimiter=limit=${LIM}:attack=5:release=60:level=disabled:latency=1" -ar 48000 -c:a pcm_f32le $A/lim.wav
J=$(ffmpeg -hide_banner -i $A/lim.wav -af loudnorm=I=$I:TP=$TP:LRA=$LRA:print_format=json -f null - 2>&1 | sed -n '/^{/,/^}/p')
get(){ echo "$J" | python3 -c "import json,sys;print(json.load(sys.stdin)['$1'])"; }
MI=$(get input_i); MT=$(get input_tp); ML=$(get input_lra); MH=$(get input_thresh)
echo "loudnorm pass1: I=$MI TP=$MT LRA=$ML thresh=$MH"
ffmpeg -v info -y -i $A/lim.wav -af "loudnorm=I=$I:TP=$TP:LRA=$LRA:measured_I=$MI:measured_TP=$MT:measured_LRA=$ML:measured_thresh=$MH:linear=true:print_format=json,volume=-0.18dB,aresample=48000,apad=whole_len=$NS,atrim=end_sample=$NS" \
  -ar 48000 -ac 2 -c:a pcm_s24le $A/master.wav 2> $A/ln2.log
grep -E '"normalization_type"|"output_i"|"output_tp"' $A/ln2.log || true
grep -q '"normalization_type" : "linear"' $A/ln2.log || echo "WARNING: loudnorm fell back to dynamic mode"
ffmpeg -hide_banner -i $A/master.wav -af ebur128=peak=true -f null - 2>&1 | grep -A14 "Summary:" > $A/ebur.txt; cat $A/ebur.txt
