"""S8 child-process Python-level guard, not an OS sandbox."""
import json
import os
import sys
from pathlib import Path

_roots = json.loads(os.environ.get("PMEGSD_S8_DENY_ROOTS", "[]"))
_norm = lambda p: os.path.normcase(os.path.abspath(os.fsdecode(p)))
_roots = [_norm(p) for p in _roots]

def denied(path):
    if not isinstance(path, (str, bytes, os.PathLike)):
        return False
    try:
        x = _norm(path)
        return any(x == r or x.startswith(r.rstrip(os.sep) + os.sep) for r in _roots)
    except (OSError, ValueError, TypeError):
        return False

# Frozen io.benchmark_file tries the old recorded absolute path first.
# Make that path unavailable so its existing verified workspace fallback is used.
_orig_is_file = Path.is_file
def is_file(self, *args, **kwargs):
    if denied(self):
        return False
    return _orig_is_file(self, *args, **kwargs)
Path.is_file = is_file

def check_open(event, args):
    if event == "open" and args and denied(args[0]):
        raise PermissionError("S8 replay attempted an external protected-path read/write: " + str(args[0]))
sys.addaudithook(check_open)
os.environ["PMEGSD_S8_GUARD_ACTIVE"] = "1"
