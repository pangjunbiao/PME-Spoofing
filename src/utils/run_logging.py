"""Timestamped console/file transcripts, without changing the root logger."""
from __future__ import annotations

import logging
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path


class _Tee:
    def __init__(self, original, transcript, lock):
        self.original, self.transcript, self.lock = original, transcript, lock

    def detach(self):
        # Third-party loggers can retain this stream after RunLog.close().
        with self.lock:
            self.transcript = None

    def write(self, text):
        with self.lock:
            if self.transcript is not None:
                # A live transcript error must still be reported to the caller.
                self.transcript.write(text)
                self.transcript.flush()
            try:
                self.original.write(text)
                self.original.flush()
            except (OSError, ValueError, UnicodeEncodeError):
                # Console streams may already be closed during interpreter exit.
                pass
        return len(text)

    def flush(self):
        with self.lock:
            if self.transcript is not None:
                self.transcript.flush()
            try:
                self.original.flush()
            except (OSError, ValueError):
                pass

    def isatty(self):
        return bool(getattr(self.original, "isatty", lambda: False)())

    def __getattr__(self, name):
        return getattr(self.original, name)


class _TimeFormatter(logging.Formatter):
    def __init__(self, run_id, offset_minutes):
        super().__init__("%(asctime)s %(levelname)s run=" + run_id + " %(message)s")
        self.offset_minutes = offset_minutes

    def formatTime(self, record, datefmt=None):
        zone = timezone(timedelta(minutes=self.offset_minutes))
        return datetime.fromtimestamp(record.created, timezone.utc).astimezone(zone).isoformat(timespec="milliseconds")


class RunLog:
    def __init__(self, path: Path, run_id: str, offset_minutes=480):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8", buffering=1)
        self._out, self._err = sys.stdout, sys.stderr
        self._lock = threading.RLock()
        self._closed = False
        self._tee_out = _Tee(self._out, self._file, self._lock)
        self._tee_err = _Tee(self._err, self._file, self._lock)
        sys.stdout, sys.stderr = self._tee_out, self._tee_err
        self.logger = logging.getLogger("gnss.stage." + run_id)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self._handler = logging.StreamHandler(self._tee_out)
        self._formatter = _TimeFormatter(run_id, offset_minutes)
        self._handler.setFormatter(self._formatter)
        self.logger.addHandler(self._handler)

    def set_offset(self, offset_minutes):
        self._formatter.offset_minutes = offset_minutes

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._handler.flush()
            self.logger.removeHandler(self._handler)
            self._handler.close()
            if sys.stdout is self._tee_out:
                sys.stdout = self._out
            if sys.stderr is self._tee_err:
                sys.stderr = self._err
            self._tee_out.detach()
            self._tee_err.detach()
            self._file.flush()
            self._file.close()
            self._closed = True


def append_project_summary(path: Path, run_id: str, status: str, detail: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    # One bounded append operation; each run keeps its own independent transcript.
    line = "{} run={} status={} {}\n".format(stamp, run_id, status, detail.replace("\n", " "))
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line)
