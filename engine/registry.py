# Plugin registry: every swappable part is a named entry, chosen in job.json / style.json, never by editing callers.
#   kind        examples                                   chosen by
#   style       arena                                      job.json "style"        (engine/styles/<name>.py + <name>.json)
#   device      timeline, calendar, stamp, chip, strobe    job.json "devices": {"timeline": "<plugin name>"}
#   stage       tts, upscale, depth, cutout                job.json "prep" (order) / "disable_stages"
#   gate        cutout_edges, headlines, audio, ...        job.json "gates": {"disable": [...]}
#   encoder     intermediate_hq, final_h264, preview_540p  job.json "encode": {"intermediate", "final", "preview"}
# Job-local plugins: jobs/<slug>/plugins/*.py run after the style loads, with register() and the style module G, so one
# job can replace a device or add a transition without touching the engine (they are part of every block's hash).
REG = {}


def register(kind, name):
    def deco(obj):
        REG.setdefault(kind, {})[name] = obj; return obj
    return deco


def get(kind, name):
    try: return REG[kind][name]
    except KeyError: raise KeyError('no %s plugin named %r (have: %s)' % (kind, name, sorted(REG.get(kind, {}))))


def names(kind): return sorted(REG.get(kind, {}))
