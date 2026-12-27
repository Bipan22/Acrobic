"""Small helpers Hark uses when writing a plan.

  python -m acro5.cli plan-hash videos/<id>/plan.json   -> sha256 for approval.plan_sha256
  python -m acro5.cli file-hash <path>                  -> sha256 for an asset or the approved still
  python -m acro5.cli schema > docs/plan.schema.json    -> JSON Schema of acrobic.plan/5
  python -m acro5.cli words videos/<id>/plan.json       -> numbered narration words (for w:N anchors)
"""
from __future__ import annotations

import json
import sys

from .schema import Plan
from .validate import canonical_sha, file_sha


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == 'plan-hash':
        print(canonical_sha(json.load(open(rest[0]))))
    elif cmd == 'file-hash':
        print(file_sha(rest[0]))
    elif cmd == 'schema':
        print(json.dumps(Plan.model_json_schema(by_alias=True), indent=1))
    elif cmd == 'words':
        p = Plan.model_validate(json.load(open(rest[0])))
        for i, w in enumerate(p.voice.words()):
            print(f'w:{i}\t{w}')
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
