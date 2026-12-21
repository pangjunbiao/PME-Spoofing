"""Redraw accepted B ablation curves in the original horizontal presentation.

Run in the existing project root. This script reads frozen case records and
never imports the detector, fits a model, or changes the accepted run folder.
Python 3.8+; existing NumPy and Matplotlib only.
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import shutil
import tempfile
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

RUN_ID = 'TEX-CUP_COMPONENT_ABLATIONS_R2_20261207T031116931147Z_caebbb'
RUN_SHA = '1b2e2f26d0eb5837ddb8bf11260db628745c9506412e26217c10bf86dd5e1620'
INDEX_SHA = 'c50ed066199182a0fcb8638141a00fa5c15aeb44f4934cfd78600ef7a9008b5e'
ROLES = ('DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK')
METHODS = ('PME_GSD_FULL', 'PME_ORDINARY_SCALE', 'LONG_ONLY', 'SHORT_ONLY')
LABELS = ('Proposed', 'Ordinary residual scale', 'Long only', 'Short only')
PARAMETERS = dict(tau_s=30., kappa=.25, eta=.5, persistence_rows=2)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def replace_retry(source, target):
    for k in range(20):
        try:
            os.replace(str(source), str(target))
            return
        except OSError as e:
            if (e.errno not in (1, 13, 16) and getattr(e, 'winerror', None) not in (5, 32, 33)) or k == 19:
                raise
            time.sleep(min(.025 * 2 ** min(k, 4), .4))


@contextlib.contextmanager
def atomic(path, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.figure-', suffix='.tmp', dir=str(path.parent))
    try:
        options = {} if binary else dict(encoding='utf-8', newline='')
        with os.fdopen(fd, 'wb' if binary else 'w', **options) as f:
            yield f
        replace_retry(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            pass


def write_json(path, value):
    with atomic(path) as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def write_csv(path, rows):
    with atomic(path) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


class AcceptedSource:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.archive = zipfile.ZipFile(str(path)) if self.path.is_file() else None
        self.used = []
        if self.archive:
            require(self.archive.testzip() is None, 'Source REVIEW ZIP failed CRC')
        run = self._read('run_manifest.json')
        index = self._read('audit/REVIEW_CONTENTS.json')
        require(sha(run) == RUN_SHA and sha(index) == INDEX_SHA,
                'The source is not the accepted B/r=2 ablation run: ' + str(self.path))
        metadata = json.loads(run)
        require(metadata['run_id'] == RUN_ID and metadata['exit_code'] == 0
                and metadata['parameters'] == PARAMETERS, 'B identity/status differs')
        rows = json.loads(index)['files']
        self.entries = {r['path']: r for r in rows}
        require(len(self.entries) == len(rows), 'Duplicate indexed source paths')

    def _read(self, relative):
        require('..' not in Path(relative).parts and not Path(relative).is_absolute(), 'Unsafe path')
        if self.archive:
            return self.archive.read(relative)
        p = self.path / relative
        require(p.is_file() and not p.is_symlink(), 'Source file missing: ' + str(p))
        return p.read_bytes()

    def read(self, relative):
        row = self.entries[relative]; data = self._read(relative)
        require(len(data) == row['size_bytes'] and sha(data) == row['sha256'],
                'Accepted source changed: ' + relative)
        self.used.append(dict(path=relative, sha256=row['sha256'], size_bytes=row['size_bytes']))
        return data

    def csv(self, relative):
        return list(csv.DictReader(io.StringIO(self.read(relative).decode('utf-8-sig'))))

    def close(self):
        if self.archive:
            self.archive.close()


def load_curves(source):
    cases = source.csv('results/CASE_METRICS.csv')
    summary = source.csv('results/ROLE_COHORT_METRICS.csv')
    saved = source.csv('figure_data/DISPLACEMENT_CURVES.csv')
    require(len(cases) == len({(r['method'], r['case_id']) for r in cases}) == 3840,
            'The full B case population differs')
    lookup = {(r['role'], r['method']): r for r in summary if r['cohort'] == 'ALL'}
    curves = {}; markers = []; validated = []
    for role in ROLES:
        for method in METHODS:
            cc = [r for r in cases if r['role'] == role and r['method'] == method]
            require(len(cc) == len({r['case_id'] for r in cc}) == 384, 'Incomplete curve population')
            values = np.asarray([float(r['added_displacement_at_alarm_m'])
                if r['first_post_onset_alarm_ns'] else np.inf for r in cc])
            require(not np.isnan(values).any() and np.all(values >= 0), 'Invalid displacement')
            nodes = [r for r in saved if r['role'] == role and r['method'] == method]
            x = np.asarray([float(r['displacement_budget_m']) for r in nodes])
            y = np.asarray([int(r['detected_attacks']) for r in nodes])
            require(len(x) > 2 and x[0] == 0 and x[-1] == 10 and np.all(np.diff(x) > 0),
                    'Invalid empirical curve nodes')
            expected = np.searchsorted(np.sort(values), x, side='left')
            require(np.array_equal(y, expected), 'Saved curve disagrees with strict case counts')
            curves[role, method] = (x, y)
            validated.extend(nodes)
            for budget in (5, 10):
                count = int(np.count_nonzero(values < budget))
                require(count == int(lookup[role, method]['before%dm' % budget]), 'Figure/table mismatch')
                require(int(y[x == budget][0]) == count, 'Saved marker mismatch')
                markers.append(dict(role=role, method=method, budget_m=budget, count=count,
                                    denominator=384, table_agreement=True))
    return curves, markers, validated


def draw(out, curves, markers):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Match the supplied original horizontal figure: blue/orange/teal/grey.
    styles = (('#1D6099', '-', 2.1), ('#CC7319', '--', 1.5),
              ('#288575', '-.', 1.5), ('#808080', ':', 1.6))
    counts = {(r['role'], r['method'], r['budget_m']): r['count'] for r in markers}
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.titlesize': 10, 'axes.labelsize': 9,
                         'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
                         'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
        titles = ('(a) 9 May: validation', '(b) 12 May: inspected cross-day')
        for ax, role, title in zip(axes, ROLES, titles):
            for method, label, (color, line, width) in zip(METHODS, LABELS, styles):
                x, y = curves[role, method]
                ax.plot(x, y, color=color, linestyle=line, linewidth=width, label=label, zorder=3)
                for budget, marker in ((5, 'o'), (10, 's')):
                    count = counts[role, method, budget]
                    ax.plot(budget, count, marker, color=color, markersize=4,
                            markeredgewidth=0., zorder=5)
                    if method == 'PME_GSD_FULL':
                        ax.annotate(str(count), xy=(budget, count),
                                    xytext=(-9, 11) if budget == 5 else (-7, 8),
                                    textcoords='offset points', ha='right', va='bottom',
                                    fontsize=8.5, color=color, zorder=6)
            ax.axvline(5., color='0.65', linestyle=':', linewidth=.9, zorder=1)
            ax.text(5., 369., '5 m', ha='center', va='top', color='0.40', fontsize=8,
                    bbox=dict(facecolor='white', edgecolor='none', pad=.5), zorder=4)
            ax.set_xlim(0., 10.25); ax.set_ylim(0., 384.)
            ax.set_xticks([0, 2, 4, 6, 8, 10]); ax.set_yticks([0, 96, 192, 288, 384])
            ax.set_title(title, pad=10)
            ax.set_xlabel(r'Added spoofing displacement limit $\rho$ (m)', labelpad=4)
            ax.grid(axis='y', color='0.94', linewidth=.7, zorder=0)
        axes[0].set_ylabel('Attacks detected before the limit\n(count out of 384)', labelpad=5)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False,
                   bbox_to_anchor=(.53, .005), fontsize=8.5,
                   handlelength=2.5, columnspacing=2.1, handletextpad=.7)
        fig.subplots_adjust(left=.095, right=.985, top=.86, bottom=.285, wspace=.15)
        stem = out / 'figures/F1_DETECTION_BEFORE_DISPLACEMENT_LIMIT'
        for ext in ('pdf', 'png', 'svg'):
            with atomic(stem.with_suffix('.' + ext), binary=True) as f:
                fig.savefig(f, format=ext, dpi=300, bbox_inches='tight', pad_inches=.04)
        plt.close(fig)


def make_review(out):
    files = sorted(p for p in out.rglob('*') if p.is_file() and 'review' not in p.relative_to(out).parts)
    record = [dict(path=p.relative_to(out).as_posix(), sha256=sha(p.read_bytes()),
                   size_bytes=p.stat().st_size) for p in files]
    index = out / 'audit/REVIEW_CONTENTS.json'; write_json(index, dict(files=record))
    archive = out / 'review' / (out.name + '_REVIEW.zip')
    with atomic(archive, binary=True) as f:
        with zipfile.ZipFile(f, 'w', zipfile.ZIP_DEFLATED) as z:
            for p in files + [index]:
                z.write(str(p), p.relative_to(out).as_posix())
    with zipfile.ZipFile(str(archive)) as z:
        require(z.testzip() is None, 'Output CRC failure')
        for r in record:
            require(sha(z.read(r['path'])) == r['sha256'], 'Output content hash failure')
    return archive


def main(project_root, argv=None):
    root = Path(project_root).resolve()
    parser = argparse.ArgumentParser(description='Horizontal presentation of accepted B ablation curves; no replay')
    parser.add_argument('--source', type=Path, default=root / 'outputs' / RUN_ID,
                        help='Accepted output folder or its REVIEW ZIP')
    args = parser.parse_args(argv)
    source = AcceptedSource(args.source)
    try:
        curves, markers, nodes = load_curves(source)
        identity = dict(source_run=RUN_ID, source_path=str(source.path), used_files=source.used,
                        parameters=PARAMETERS, detector_replay=False, neural_training=False,
                        table_changed=False, numerical_curves_changed=False)
    finally:
        source.close()
    suffix = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ_') + uuid.uuid4().hex[:6]
    out = root / 'outputs' / ('TEX-CUP_ABLATION_FIGURE_HORIZONTAL_R2_' + suffix)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'audit/SOURCE_BINDING.json', identity)
    write_csv(out / 'figure_data/TABLE_MARKER_CHECKS.csv', markers)
    write_csv(out / 'figure_data/DISPLACEMENT_CURVES.csv', nodes)
    draw(out, curves, markers)
    with atomic(out / 'figures/FIGURE_INCLUDE.tex') as f:
        f.write(r'''\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{F1_DETECTION_BEFORE_DISPLACEMENT_LIMIT.pdf}
\caption{Early detection with different scaling and evidence paths.}
\label{fig:ablation_displacement}
\end{figure*}
''')
    shutil.copyfile(str(Path(__file__)), str(out / Path(__file__).name))
    write_json(out / 'audit/FIGURE_CHECKS.json', dict(passed=True, markers_checked=16,
        complete_curves_checked=8, cases_per_curve=384, strict_before=True,
        ordinary_residual_scale_is_without_protected_scaling=True))
    for role in ROLES:
        print(role)
        for method, label in zip(METHODS, LABELS):
            values = [next(r['count'] for r in markers if r['role'] == role
                           and r['method'] == method and r['budget_m'] == b) for b in (5, 10)]
            print('  %s: before5m %d/384; before10m %d/384' % (label, values[0], values[1]))
    write_json(out / 'run_manifest.json', dict(run_id=out.name,
        status='COMPLETED_REQUIRES_REVIEW', source_run=RUN_ID, exit_code=0,
        purpose='PRESENTATION_ONLY', parameters=PARAMETERS))
    archive = make_review(out)
    print('FIGURE: ' + str(out / 'figures/F1_DETECTION_BEFORE_DISPLACEMENT_LIMIT.pdf'))
    print('RESULTS FOLDER: ' + str(out))
    print('REVIEW ZIP VERIFIED: ' + str(archive))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(Path(__file__).resolve().parents[2]))
