"""Bounded, read-only HTTP byte-range access with a persistent verified cache."""
from __future__ import annotations
import collections
import email.parser
import email.policy
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
import urllib.request
import uuid


class DownloadBudgetExceeded(RuntimeError):
    pass


class RangeFile(io.RawIOBase):
    def __init__(self, url, cache, max_download_bytes=1024**3, block_size=262144,
                 timeout=30, transport=None):
        super().__init__()
        self.url = url
        self.transport = transport or urllib.request.urlopen
        self.timeout = timeout
        self.block_size = int(block_size)
        self.limit = int(max_download_bytes)
        self.downloaded = 0
        self.requests = 0
        self.http_elapsed_s = 0.
        self.position = 0
        self.memory = collections.OrderedDict()
        self.token = uuid.uuid4().hex[:12]
        self.cache = Path(cache) / hashlib.sha256(url.encode()).hexdigest()[:16]
        self.cache.mkdir(parents=True, exist_ok=True)
        with self.transport(urllib.request.Request(url, method='HEAD'), timeout=timeout) as response:
            if response.status != 200:
                raise IOError('Unexpected HEAD status: %s' % response.status)
            self.size = int(response.headers['Content-Length'])
            self.etag = response.headers.get('ETag')
            self.modified = response.headers.get('Last-Modified')
        self.identity = dict(url=url, size_bytes=self.size, etag=self.etag,
                             last_modified=self.modified, block_size=self.block_size)
        metadata = self.cache / 'IDENTITY.json'
        if metadata.exists():
            if json.loads(metadata.read_text()) != self.identity:
                raise IOError('Remote identity or cache block size changed; use a new cache directory')
        else:
            metadata.write_text(json.dumps(self.identity, indent=2), encoding='utf-8')

    def readable(self):
        return True

    def seekable(self):
        return True

    def writable(self):
        return False

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        pos = offset if whence == os.SEEK_SET else self.position + offset if whence == os.SEEK_CUR else self.size + offset
        if whence not in (os.SEEK_SET, os.SEEK_CUR, os.SEEK_END) or pos < 0:
            raise ValueError('Invalid seek')
        self.position = int(pos)
        return self.position

    def _block(self, index):
        if index in self.memory:
            self.memory.move_to_end(index)
            return self.memory[index]
        start = index * self.block_size
        end = min(self.size, start + self.block_size) - 1
        expected_size = end - start + 1
        target = self.cache / ('%012x.bin' % index)
        digest_file = target.with_suffix('.sha256')
        if target.exists() and digest_file.exists():
            data = target.read_bytes()
            if len(data) != expected_size or hashlib.sha256(data).hexdigest() != digest_file.read_text().strip():
                raise IOError('Cached byte range failed integrity check: ' + str(target))
        else:
            data = self._request_range(start, end)
            self._store(index, data)
        self.memory[index] = data
        if len(self.memory) > 32:
            self.memory.popitem(last=False)
        return data

    def _store(self, index, data):
        target = self.cache / ('%012x.bin' % index)
        digest_file = target.with_suffix('.sha256')
        tmp = target.with_name(target.name + '.partial.' + self.token)
        tmp_digest = digest_file.with_name(digest_file.name + '.partial.' + self.token)
        tmp.write_bytes(data)
        tmp_digest.write_text(hashlib.sha256(data).hexdigest(), encoding='ascii')
        tmp_digest.replace(digest_file)
        tmp.replace(target)

    def _request_range(self, start, end):
        expected_size = end - start + 1
        headers = {'Range': 'bytes=%d-%d' % (start, end), 'Accept-Encoding': 'identity'}
        if self.etag:
            headers['If-Range'] = self.etag
        for attempt in range(3):
            if self.downloaded + expected_size > self.limit:
                raise DownloadBudgetExceeded('Remote download budget reached (%d bytes)' % self.limit)
            try:
                self.requests += 1
                started = time.perf_counter()
                with self.transport(urllib.request.Request(self.url, headers=headers), timeout=self.timeout) as response:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                    if response.status != 206 or match is None or tuple(map(int, match.groups())) != (start, end, self.size):
                        raise IOError('Server did not honor the exact byte range; full-file download refused')
                    if self.etag and response.headers.get('ETag') != self.etag:
                        raise IOError('Remote identity changed during range reading')
                    data = response.read(expected_size + 1)
                self.http_elapsed_s += time.perf_counter() - started
                self.downloaded += len(data)
                if len(data) != expected_size:
                    raise IOError('Incomplete or excessive range response')
                return data
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(.25 * (attempt + 1))

    def prefetch(self, start, stop):
        """Fetch bounded contiguous image storage in fewer HTTP round trips."""
        if start < 0 or stop > self.size or stop <= start:
            raise ValueError('Invalid prefetch extent')
        indices = range(start // self.block_size, (stop - 1) // self.block_size + 1)
        missing = [i for i in indices if not (self.cache / ('%012x.bin' % i)).is_file()]
        while missing:
            first = last = missing.pop(0)
            while missing and missing[0] == last + 1 and (missing[0] - first + 1) * self.block_size <= 4 * 1024**2:
                last = missing.pop(0)
            begin = first * self.block_size
            end = min(self.size, (last + 1) * self.block_size) - 1
            data = self._request_range(begin, end)
            for i in range(first, last + 1):
                part = data[(i - first) * self.block_size:(i - first + 1) * self.block_size]
                self._store(i, part)

    def read_ranges(self, extents):
        """Fetch a bounded set of exact compressed chunks in one multipart GET."""
        extents = [(int(a), int(b)) for a, b in extents]
        if not extents or any(a < 0 or b < a or b >= self.size for a, b in extents):
            raise ValueError('Invalid compressed-chunk extents')
        expected = sum(b-a+1 for a,b in extents)
        first=min(a for a,b in extents);last=max(b for a,b in extents)
        if last-first+1 <= 4*1024**2 and last-first+1 <= 3*expected:
            # Native stereo chunks are interleaved in a small extent. One
            # bounded coalesced range is faster than hundreds of tiny reads.
            data=self._request_range(first,last)
            return [data[a-first:b-first+1] for a,b in extents]
        cap = expected + 4096*len(extents)
        if self.downloaded+cap > self.limit:
            raise DownloadBudgetExceeded('Compressed image would exceed the reader download budget')
        headers = {'Range': 'bytes='+','.join('%d-%d'%(a,b) for a,b in extents), 'Accept-Encoding':'identity'}
        if self.etag:headers['If-Range']=self.etag
        self.requests += 1
        started=time.perf_counter()
        with self.transport(urllib.request.Request(self.url,headers=headers),timeout=self.timeout) as response:
            if response.status!=206 or (self.etag and response.headers.get('ETag')!=self.etag):
                raise IOError('Exact multipart byte ranges unavailable; full download refused')
            ctype=response.headers.get('Content-Type','')
            if 'multipart/byteranges' not in ctype.lower():
                raise IOError('Server did not return multipart byte ranges')
            body=response.read(cap+1)
        self.http_elapsed_s += time.perf_counter()-started
        self.downloaded += len(body)
        if len(body)>cap:raise IOError('Excessive multipart response')
        message=email.parser.BytesParser(policy=email.policy.default).parsebytes(
            ('Content-Type: '+ctype+'\r\nMIME-Version: 1.0\r\n\r\n').encode('ascii')+body)
        parts=[]
        for part in message.iter_parts():
            match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',part.get('Content-Range',''))
            if not match or int(match.group(3))!=self.size:raise IOError('Malformed multipart source range')
            a,b=map(int,match.groups()[:2]);data=part.get_payload(decode=True)
            if len(data)!=b-a+1:raise IOError('Incomplete multipart chunk')
            parts.append((a,b,data))
        values=[]
        for a,b in extents:
            matching=[data[a-start:b-start+1] for start,end,data in parts if start<=a and end>=b]
            if len(matching)!=1 or len(matching[0])!=b-a+1:raise IOError('Missing or duplicate image chunk')
            values.append(matching[0])
        return values
    def read(self, size=-1):
        if self.closed:
            raise ValueError('File is closed')
        end = self.size if size is None or size < 0 else min(self.size, self.position + int(size))
        if end <= self.position:
            return b''
        if end - self.position > self.block_size:
            self.prefetch(self.position, end)
        pieces = []
        while self.position < end:
            index, offset = divmod(self.position, self.block_size)
            data = self._block(index)
            take = min(end - self.position, len(data) - offset)
            pieces.append(data[offset:offset + take])
            self.position += take
        return b''.join(pieces)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def statistics(self):
        return dict(**self.identity, network_bytes_read=self.downloaded,
                    HTTP_range_requests=self.requests, HTTP_elapsed_s=self.http_elapsed_s,
                    cache_directory=str(self.cache))


def prefetch_dataset(raw, dataset):
    """Use HDF5 chunk offsets; never read the enclosing full image archive."""
    if dataset.chunks is None:
        start = dataset.id.get_offset()
        if start is not None:
            raw.prefetch(int(start), int(start) + dataset.size * dataset.dtype.itemsize)
        return
    chunks = [dataset.id.get_chunk_info(i) for i in range(dataset.id.get_num_chunks())]
    chunks = [c for c in chunks if c.byte_offset is not None and c.size > 0]
    if chunks:
        start = min(c.byte_offset for c in chunks)
        stop = max(c.byte_offset + c.size for c in chunks)
        if stop - start <= 8 * 1024**2:
            raw.prefetch(start, stop)
