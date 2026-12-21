"""Optional Python audit guard against accidental reads from historical project roots.

This is a diagnostic guard, not a security sandbox; native extension I/O may
bypass Python audit events.
"""
import json
import os
import sys

roots = tuple(os.path.normcase(os.path.abspath(p))
              for p in json.loads(os.environ.get("PMEGSD_DENY_ROOTS", "[]")))

def guard(event, args):
    if event not in ("open", "os.listdir", "os.scandir") or not args or not roots:
        return
    path = args[0]
    if not isinstance(path, (str, bytes, os.PathLike)):
        return
    target = os.path.normcase(os.path.abspath(os.fsdecode(path)))
    for root in roots:
        try:
            forbidden = os.path.commonpath((root, target)) == root
        except ValueError:
            forbidden = False
        if forbidden:
            raise PermissionError("Historical project access refused by reproduction audit guard: " + target)

if roots:
    sys.addaudithook(guard)
