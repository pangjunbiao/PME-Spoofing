"""Regression checks for cached streams at interpreter shutdown; no training."""
import contextlib
import hashlib
import importlib.util
import io
import logging
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest


SOURCE = Path(__file__).resolve().parents[1] / 'src/utils/run_logging.py'
SPEC = importlib.util.spec_from_file_location('gnss_logging_under_test', SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ShutdownTests(unittest.TestCase):
    def test_cached_handler_and_stream_after_close_do_not_change_transcript(self):
        console = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'transcript.txt'
            with contextlib.redirect_stdout(console), contextlib.redirect_stderr(console):
                run = MODULE.RunLog(path, 'LOGGING_REGRESSION')
                cached = sys.stdout
                handler = logging.StreamHandler(cached)
                run.logger.info('saved before close')
                run.close()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                handler.emit(logging.LogRecord('cached', logging.WARNING, '', 0,
                                               'late library message', (), None))
                cached.write('late direct write\n')
                cached.flush()
                run.close()
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
                self.assertIs(sys.stdout, console)
                self.assertIs(sys.stderr, console)
                self.assertNotIn('late library', path.read_text(encoding='utf-8'))
            self.assertIn('late library message', console.getvalue())
            self.assertIn('late direct write', console.getvalue())

    def test_shutdown_callback_using_cached_stream_exits_cleanly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'transcript.txt'
            program = '''
import atexit, importlib.util, logging, pathlib, sys
spec=importlib.util.spec_from_file_location('runtime_log',sys.argv[1])
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
run=m.RunLog(pathlib.Path(sys.argv[2]),'EXIT_CALLBACK')
cached=sys.stdout
handler=logging.StreamHandler(cached)
def late():
    handler.emit(logging.LogRecord('library',logging.WARNING,'',0,'late callback',(),None))
    cached.flush()
atexit.register(late)
run.logger.info('complete before shutdown')
run.close()
'''
            result = subprocess.run([sys.executable, '-c', program, str(SOURCE), str(path)],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('late callback', result.stdout)
            self.assertNotIn('Traceback', result.stderr)
            self.assertNotIn('late callback', path.read_text(encoding='utf-8'))

    def test_close_preserves_a_later_redirect(self):
        with tempfile.TemporaryDirectory() as directory:
            console, later = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(console):
                run = MODULE.RunLog(Path(directory) / 'transcript.txt', 'REDIRECT')
                sys.stdout = later
                run.close()
                self.assertIs(sys.stdout, later)
                sys.stdout = console

    def test_active_transcript_failure_is_not_hidden(self):
        class BrokenTranscript:
            def write(self, value):
                raise OSError('disk write failed')
        tee = MODULE._Tee(io.StringIO(), BrokenTranscript(), threading.RLock())
        with self.assertRaisesRegex(OSError, 'disk write failed'):
            tee.write('important data')

    def test_closed_console_after_detachment_is_safe(self):
        console, transcript = io.StringIO(), io.StringIO()
        tee = MODULE._Tee(console, transcript, threading.RLock())
        tee.detach()
        console.close()
        self.assertEqual(tee.write('shutdown text'), len('shutdown text'))
        tee.flush()
        self.assertEqual(transcript.getvalue(), '')


if __name__ == '__main__':
    unittest.main(verbosity=2)
