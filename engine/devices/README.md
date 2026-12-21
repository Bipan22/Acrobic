Drop-in device plugins. Each file registers alternatives by name, e.g.

    @register('device', 'timeline_minimal')
    def timeline_minimal(f, t, t_in, cur, **kw): ...

and a job selects it with `"devices": {"timeline": "timeline_minimal"}` in job.json. The style's own devices
(timeline, calendar, stamp, chip, label, strobe, ink, rot_arrow, twist_helix, page_card, flashbulbs, haze ...) stay the
default when nothing is selected. Device files are part of every block's content hash.
