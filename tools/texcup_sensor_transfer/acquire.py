"""Bounded, resumable image acquisition. Selection uses fixed time windows only."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import cv2
import numpy as np
from camera_data import StereoSource


def frame_at_time(source, target_ns):
    first = source.observation(1, pixels=False)
    guess = max(1, 1+int(round((target_ns-first['available_ns'])/1e8)))
    for _ in range(5):
        if not source.exists(guess):
            choices = [guess+d for d in range(-10, 11) if guess+d >= 1 and source.exists(guess+d)]
            if not choices:
                raise RuntimeError('No stereo observations near requested recording time')
            guess = min(choices, key=lambda v: abs(v-guess))
        obs = source.observation(guess, pixels=False)
        correction = int(round((target_ns-obs['available_ns'])/1e8))
        if abs(target_ns-obs['available_ns']) <= 100000000:
            return guess, obs
        guess = max(1, guess+correction)
    raise RuntimeError('Could not locate the requested camera timestamp')


def _acquire_worker(kind, indices, cache, destination, budget):
    cv2.setNumThreads(1)
    destination = Path(destination)
    records = []
    with StereoSource(kind, cache, budget=budget) as source:
        for i in indices:
            meta = destination/('%06d.json' % i)
            if meta.exists():
                record = json.loads(meta.read_text())
                if record.get('missing'):
                    records.append(record)
                    continue
                for side in ('port', 'star'):
                    a = cv2.imread(str(destination/(side+'_%06d.png' % i)), cv2.IMREAD_GRAYSCALE)
                    if a is None or hashlib.sha256(a.tobytes()).hexdigest() != record['cameras'][side]['decoded_sha256']:
                        raise IOError('Saved selected image failed its decoded-pixel identity check')
                records.append(record)
                continue
            if not source.exists(i):
                record = dict(index=i, missing=True)
            else:
                pair = source.observation(i)
                record = {k: v for k, v in pair.items() if k not in ('port', 'star')}
                for side in ('port', 'star'):
                    if not cv2.imwrite(str(destination/(side+'_%06d.png' % i)), pair[side]):
                        raise IOError('Could not save selected camera image')
            temporary=meta.with_suffix('.json.partial')
            temporary.write_text(json.dumps(record, indent=2))
            temporary.replace(meta)
            records.append(record)
        stats = source.statistics()
    return records, stats


def acquire_clip(kind, start_ns, end_ns, cache, destination, stride=5, workers=6, budget=2*1024**3, emit=print):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with StereoSource(kind, cache, budget=min(budget, 128*1024**2)) as source:
        first, a = frame_at_time(source, int(start_ns)-1000000000)
        last, b = frame_at_time(source, int(end_ns)+1000000000)
        metadata_cost = source.statistics()
    indices = list(range(first, last+1, int(stride)))
    parts = [indices[i::workers] for i in range(workers)]
    records, stats = [], [metadata_cost]
    available_budget = max(0, budget-metadata_cost['network_bytes_read'])
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = [pool.submit(_acquire_worker, kind, part, str(cache), str(destination), available_budget//workers) for part in parts]
        completed = 0
        for job in as_completed(jobs):
            values, report = job.result()
            records.extend(values)
            stats.append(report)
            completed += len(values)
            emit('%s selected stereo pairs: %d/%d' % (kind, completed, len(indices)), flush=True)
    records.sort(key=lambda r: r['index'])
    actual = [r for r in records if not r.get('missing')]
    times = np.asarray([r['available_ns'] for r in actual], np.int64)
    if np.any(np.diff(times) <= 0):
        raise RuntimeError('Selected stereo receipts are not strictly increasing')
    report = dict(kind=kind,requested_start_ns=int(start_ns),requested_end_ns=int(end_ns),
                  frame_stride=int(stride),selected_pairs=len(records),missing_pairs=len(records)-len(actual),
                  network_bytes_read=sum(r['network_bytes_read'] for r in stats),workers=workers,
                  GNSS_positions_used_for_selection=False, detector_outcomes_used_for_selection=False,
                  frames=records, remote_readers=stats)
    (destination/'FRAME_MANIFEST.json').write_text(json.dumps(report, indent=2))
    return report
