# Encoders, registered by name; job.json "encode" picks them (defaults below). Each returns ffmpeg output args.
from registry import register, get


@register('encoder', 'intermediate_hq')
def intermediate_hq(J): return ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '6', '-pix_fmt', 'yuv444p']


@register('encoder', 'intermediate_lossless')
def intermediate_lossless(J): return ['-c:v', 'libx264', '-preset', 'ultrafast', '-qp', '0', '-pix_fmt', 'yuv444p']


@register('encoder', 'final_h264')
def final_h264(J):
    return ['-c:v', 'libx264', '-preset', J.get('final_preset', 'medium'), '-crf', '16', '-pix_fmt', 'yuv420p', '-r', str(J['fps']),
            '-c:a', 'aac', '-b:a', '320k', '-ar', '48000', '-movflags', '+faststart']


@register('encoder', 'preview_540p')
def preview_540p(J):
    return ['-vf', 'scale=%d:%d' % (J['width'] // 2, J['height'] // 2), '-c:v', 'libx264', '-crf', '23', '-preset', 'veryfast',
            '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart']


DEFAULTS = {'intermediate': 'intermediate_hq', 'final': 'final_h264', 'preview': 'preview_540p'}


def pick(J, role):
    name = J.get('encode', {}).get(role) or ('intermediate_' + J['intermediate'] if role == 'intermediate' and J.get('intermediate') else DEFAULTS[role])
    return get('encoder', name)(J)
