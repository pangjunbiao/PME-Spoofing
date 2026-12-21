"""Regression checks for Windows sharing locks and immutable progress records."""
import errno
import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock
from src.experiments.gsd_validation import record_decision_progress
from src.utils.provenance import write_json


class AtomicRecordTests(unittest.TestCase):
    def test_transient_denial_preserves_old_record_and_then_succeeds(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'progress.json';write_json(path,{'old':True})
            replace=os.replace;attempts=[]
            def temporarily_locked(source,destination):
                attempts.append(source)
                if len(attempts)<=3:
                    self.assertEqual(json.loads(path.read_text()),{'old':True})
                    error=PermissionError(errno.EACCES,'temporary sharing lock');error.winerror=5;raise error
                return replace(source,destination)
            with mock.patch('src.utils.provenance.os.replace',side_effect=temporarily_locked),mock.patch('src.utils.provenance.time.sleep') as sleep:
                write_json(path,{'new':'complete'})
            self.assertEqual(json.loads(path.read_text()),{'new':'complete'})
            self.assertEqual(len(attempts),4);self.assertEqual(sleep.call_count,3)

    def test_permanent_lock_is_bounded_and_preserves_target(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'progress.json';write_json(path,{'old':True})
            unrelated=Path(d)/'unrelated.tmp';unrelated.write_text('keep')
            with mock.patch('src.utils.provenance.os.replace',side_effect=PermissionError('locked')) as replace,mock.patch('src.utils.provenance.time.sleep') as sleep:
                with self.assertRaises(PermissionError):write_json(path,{'new':True})
            self.assertEqual(replace.call_count,20)
            self.assertLess(sum(x.args[0] for x in sleep.call_args_list),5.)
            self.assertEqual(json.loads(path.read_text()),{'old':True})
            self.assertEqual(unrelated.read_text(),'keep');self.assertEqual(list(Path(d).glob('.json-*.tmp')),[])

    def test_unrelated_error_is_not_retried(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'progress.json';write_json(path,{'old':True})
            with mock.patch('src.utils.provenance.os.replace',side_effect=OSError(errno.ENOSPC,'disk full')) as replace,mock.patch('src.utils.provenance.time.sleep') as sleep:
                with self.assertRaises(OSError):write_json(path,{'new':True})
            self.assertEqual(replace.call_count,1);sleep.assert_not_called()
            self.assertEqual(json.loads(path.read_text()),{'old':True})

    def test_bad_serialization_does_not_touch_existing_data(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'progress.json';write_json(path,{'old':True})
            with mock.patch('src.utils.provenance.tempfile.mkstemp') as create:
                with self.assertRaises(ValueError):write_json(path,{'bad':float('nan')})
            create.assert_not_called();self.assertEqual(json.loads(path.read_text()),{'old':True})

    def test_concurrent_writers_use_separate_temporary_files(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'progress.json';write_json(path,{'index':-1})
            create=tempfile.mkstemp;names=[];lock=threading.Lock()
            def record(*args,**kwargs):
                descriptor,name=create(*args,**kwargs)
                with lock:names.append(name)
                return descriptor,name
            with mock.patch('src.utils.provenance.tempfile.mkstemp',side_effect=record):
                with ThreadPoolExecutor(max_workers=8) as pool:
                    list(pool.map(lambda i:write_json(path,{'index':i,'payload':str(i)*500}),range(32)))
            self.assertEqual(len(set(names)),32)
            result=json.loads(path.read_text());self.assertEqual(result['payload'],str(result['index'])*500)
            self.assertEqual(list(Path(d).glob('.json-*.tmp')),[])

    def test_unicode_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'nested/record.json';value={'message':'محفوظ记录','values':[None,True,1.25]}
            write_json(path,value);self.assertEqual(json.loads(path.read_text(encoding='utf-8')),value)

    def test_progress_entries_are_separate_and_immutable(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);entries=[dict(role='VALIDATION',method='GSD',file='decisions/VALIDATION/GSD_%02d.npz'%i,multiplier=float(i+1),sha256='fixed') for i in range(2)]
            for entry in entries:record_decision_progress(root,entry)
            files=sorted((root/'audit/decision_records/VALIDATION').glob('*.json'))
            self.assertEqual([json.loads(p.read_text()) for p in files],entries)
            with self.assertRaises(ValueError):record_decision_progress(root,entries[0])
            self.assertFalse((root/'audit/COMPLETED_DECISION_STREAMS.json').exists())


if __name__=='__main__':unittest.main()
