import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
from remote_hdf5 import RangeFile, DownloadBudgetExceeded


class Response(io.BytesIO):
    def __init__(self,data,status,headers):
        super().__init__(data);self.status=status;self.headers=headers


class Server:
    def __init__(self):
        self.data=bytes(range(251))*13;self.etag='"fixed"';self.ignore_range=False;self.ranges=[]
    def __call__(self,req,timeout):
        if req.get_method()=='HEAD':
            return Response(b'',200,{'Content-Length':str(len(self.data)),'ETag':self.etag,'Last-Modified':'fixed-date'})
        a,b=map(int,re.search(r'bytes=(\d+)-(\d+)',req.headers['Range']).groups());self.ranges.append((a,b))
        if self.ignore_range:return Response(self.data,200,{'ETag':self.etag})
        return Response(self.data[a:b+1],206,{'Content-Range':'bytes %d-%d/%d'%(a,b,len(self.data)),'ETag':self.etag})


class RangeTests(unittest.TestCase):
    def test_random_reads_and_atomic_cache_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=Server();f=RangeFile('https://fixture/input.h5',tmp,block_size=256,transport=s)
            self.assertEqual(f.read(19),s.data[:19]);f.seek(900);self.assertEqual(f.read(700),s.data[900:1600])
            f.seek(-13,2);self.assertEqual(f.read(),s.data[-13:]);f.close()
            previous=len(s.ranges)
            resumed=RangeFile('https://fixture/input.h5',tmp,block_size=256,transport=s)
            resumed.seek(900);self.assertEqual(resumed.read(700),s.data[900:1600]);self.assertEqual(previous,len(s.ranges))
            self.assertFalse(list(Path(tmp).rglob('*.partial.*')))
    def test_contiguous_prefetch_reduces_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=Server();f=RangeFile('https://fixture/input.h5',tmp,block_size=256,transport=s)
            f.prefetch(260,2200);self.assertEqual(len(s.ranges),1)
            f.seek(260);self.assertEqual(f.read(1940),s.data[260:2200]);self.assertEqual(len(s.ranges),1)
    def test_ignored_range_is_rejected_before_body_read(self):
        with tempfile.TemporaryDirectory() as tmp,patch('remote_hdf5.time.sleep'):
            s=Server();s.ignore_range=True;f=RangeFile('https://fixture/input.h5',tmp,block_size=256,transport=s)
            with self.assertRaisesRegex(IOError,'exact byte range'):f.read(1)
            self.assertEqual(f.downloaded,0)
    def test_budget_prevents_fetch(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=Server();f=RangeFile('https://fixture/input.h5',tmp,max_download_bytes=100,block_size=256,transport=s)
            with self.assertRaises(DownloadBudgetExceeded):f.read(1)
            self.assertEqual(s.ranges,[])
    def test_corrupt_cache_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=Server();f=RangeFile('https://fixture/input.h5',tmp,block_size=256,transport=s);f.read(1);f.close()
            next(Path(tmp).rglob('*.bin')).write_bytes(b'corrupt')
            other=RangeFile('https://fixture/input.h5',tmp,block_size=256,transport=s)
            with self.assertRaisesRegex(IOError,'integrity'):other.read(1)
    def test_changed_remote_identity_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=Server();f=RangeFile('https://fixture/input.h5',tmp,block_size=256,transport=s);f.close();s.etag='"changed"'
            with self.assertRaisesRegex(IOError,'identity'):RangeFile('https://fixture/input.h5',tmp,block_size=256,transport=s)

    def test_coalesced_image_ranges_preserve_requested_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=Server();f=RangeFile('https://fixture/input.h5',tmp,block_size=256,transport=s)
            ranges=[(500,599),(100,299),(350,450)]
            observed=f.read_ranges(ranges)
            self.assertEqual(observed,[s.data[a:b+1] for a,b in ranges])
            self.assertEqual(s.ranges,[(100,599)])


if __name__=='__main__':unittest.main()
