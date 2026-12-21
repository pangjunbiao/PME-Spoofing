"""Replot the accepted GSD sensitivity results without rerunning experiments.

From the project root: python main.py --plot-sensitivity
Reads only the saved PLOT_DATA.csv; writes only paper-figure exports and a log.
"""

import argparse
import csv
import hashlib
import math
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_RUN = 'TEX-CUP_PARAMETER_SENSITIVITY_20261204T095055278415Z_291c88'
FIGURE_NAME = 'TEXCUP_GSD_SENSITIVITY_MAIN_291C88'
PROTOCOL = 'NORMAL_FIT_RECALIBRATED'
PARAMETERS = (
    ('tau_s', 30., (10., 20., 30., 45., 60.),
     '(a) Accumulation memory', r'Memory time $\tau$ (s)', '30 s'),
    ('kappa', .25, (0., .125, .25, .375, .5),
     '(b) Evidence margin', r'Input margin $\kappa$', '0.25'),
    ('eta', .5, (.25, .375, .5, .625, .75),
     '(c) Quality attenuation', r'Quality floor $\eta$', '0.5'),
    ('persistence_rows', 3., (1., 2., 3., 4., 5.),
     '(d) Short confirmation', r'Consecutive short outputs $r$', '3'),
)
ROLES = (
    ('DEVELOPMENT_VALIDATION', '#2166ac', '9 May: development validation'),
    ('INSPECTED_CROSS_DAY_CHECK', '#b35806', '12 May: inspected cross-day'),
)


def read_plot_data(path):
    """Require the complete declared grid; never fill in missing results."""
    with Path(path).open('r', encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    required = {'protocol', 'role', 'cohort', 'axis', 'axis_value', 'cases',
                'before5m', 'before10m', 'normal_alarms'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError('PLOT_DATA.csv is empty or lacks required columns.')
    groups = {}
    for parameter, default, grid, _, _, _ in PARAMETERS:
        for role, _, _ in ROLES:
            selected = [row for row in rows
                        if row['protocol'] == PROTOCOL and row['role'] == role
                        and row['cohort'] == 'ALL' and row['axis'] == parameter]
            selected.sort(key=lambda row: float(row['axis_value']))
            values = tuple(float(row['axis_value']) for row in selected)
            if values != grid:
                raise ValueError('Missing, duplicate or changed grid: %s / %s'
                                 % (parameter, role))
            for row in selected:
                counts = []
                for field in ('cases', 'before5m', 'before10m', 'normal_alarms'):
                    value = float(row[field])
                    if not math.isfinite(value) or value < 0 or not value.is_integer():
                        raise ValueError('Invalid integer count: ' + field)
                    counts.append(int(value))
                cases, before5, before10, _ = counts
                if cases != 384 or not 0 <= before5 <= before10 <= cases:
                    raise ValueError('Invalid attack-count accounting.')
            groups[(parameter, role)] = selected
    for role, _, _ in ROLES:
        defaults = []
        for parameter, default, _, _, _, _ in PARAMETERS:
            row = next(row for row in groups[(parameter, role)]
                       if float(row['axis_value']) == default)
            defaults.append(tuple(row[field] for field in
                                  ('before5m', 'before10m', 'normal_alarms')))
        if len(set(defaults)) != 1:
            raise ValueError('Default results disagree across parameter panels.')
    return groups


def alarm_annotation(ax, parameter, role, x, y, count, color):
    """Keep labels clear of the left border, data lines and each other."""
    text = '%d normal alarm%s' % (count, '' if count == 1 else 's')
    textcoords = 'offset points'
    position = (0, 16)
    alignment = 'center'
    if parameter == 'persistence_rows' and x == 1.:
        # The full label begins to the right of the leader and the left border.
        textcoords = 'data'
        position = (1.45, 225. if role == 'INSPECTED_CROSS_DAY_CHECK' else 110.)
        alignment = 'left'
    elif parameter == 'tau_s':
        textcoords = 'data'
        position = (x, 215.)
    elif parameter == 'eta':
        textcoords = 'data'
        if x == .625:
            position, alignment = (.535, 201.), 'left'
        else:
            position, alignment = (.75, 228.), 'right'
    elif parameter == 'kappa' and x == .5:
        position = (-16, -24)
    ax.annotate(text, (x, y), xytext=position, textcoords=textcoords,
                ha=alignment, va='center', fontsize=6.7, color=color,
                arrowprops={'arrowstyle': '-', 'color': color, 'lw': .5,
                            'shrinkA': 3, 'shrinkB': 3},
                bbox={'facecolor': 'white', 'edgecolor': 'none',
                      'alpha': .85, 'pad': .4})


def make_figure(groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    style = {'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 10,
             'legend.fontsize': 8.2, 'pdf.fonttype': 42, 'ps.fonttype': 42}
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.1), sharey=True)
        for ax, item in zip(axes.flat, PARAMETERS):
            parameter, default, grid, title, xlabel, default_text = item
            for role, color, name in ROLES:
                rows = groups[(parameter, role)]
                x = [float(row['axis_value']) for row in rows]
                y = [int(row['before5m']) for row in rows]
                ax.plot(x, y, '-o', color=color, lw=1.5, ms=3.6,
                        label=name + ' (<5 m)')
                ax.plot(x, [int(row['before10m']) for row in rows], '--s',
                        color=color, lw=1.2, ms=3.2, label=name + ' (<10 m)')
                for xx, yy, row in zip(x, y, rows):
                    count = int(row['normal_alarms'])
                    if count:
                        alarm_annotation(ax, parameter, role, xx, yy, count, color)
            ax.set_xticks(grid)
            ax.set_xticklabels(['%g' % value for value in grid])
            ax.axvline(default, color='.45', ls=':', lw=1.1, zorder=0)
            ax.text(default, 365, 'Default: ' + default_text,
                    ha='center', va='top', fontsize=8, color='.3',
                    bbox={'facecolor': 'white', 'edgecolor': 'none',
                          'alpha': .95, 'pad': 1})
            ax.set_title(title, pad=8)
            ax.set_xlabel(xlabel, labelpad=5)
            ax.grid(alpha=.18)
            ax.set_ylim(0, 384)
            ax.set_yticks([0, 96, 192, 288, 384])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        for ax in axes[:, 0]:
            ax.set_ylabel('Attacks detected before limit\n(count out of 384)')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.52, .065),
                   ncol=2, frameon=False, columnspacing=1.5, handlelength=2.3)
        fig.subplots_adjust(left=.105, right=.985, top=.94, bottom=.235,
                            hspace=.40, wspace=.10)
        # The explanatory bottom sentence belongs in the manuscript caption.
    return fig


def main(project_root, argv=None):
    root = Path(project_root).resolve()
    parser = argparse.ArgumentParser(description='Replot saved TEX-CUP sensitivity results only.')
    parser.add_argument('--run', default='outputs/' + DEFAULT_RUN,
                        help='Existing sensitivity run directory, relative to the project root.')
    parser.add_argument('--output-dir', default='outputs/paper_figures/sensitivity',
                        help='Export folder, separate from the frozen experiment run.')
    args = parser.parse_args(argv)
    run = Path(args.run).expanduser()
    run = (run if run.is_absolute() else root / run).resolve()
    out = Path(args.output_dir).expanduser()
    out = (out if out.is_absolute() else root / out).resolve()
    source = run / 'results/PLOT_DATA.csv'
    if out == run or run in out.parents or out in run.parents:
        raise ValueError('Choose an export folder separate from the frozen run.')
    if not source.is_file():
        raise FileNotFoundError('Saved plot data not found: %s. Use --run for another run.' % source)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    groups = read_plot_data(source)
    fig = make_figure(groups)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    try:
        import matplotlib
        with matplotlib.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42}):
            for suffix in ('pdf', 'svg', 'png'):
                path = out / (FIGURE_NAME + '.' + suffix)
                fig.savefig(str(path), dpi=240, bbox_inches='tight')
                paths.append(path)
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError('Source plot data changed during rendering.')
    lines = ['TEX-CUP sensitivity figure: layout update only.',
             'Saved source: ' + str(source), 'Source SHA256: ' + source_hash,
             'Validated: 40 plotted records; saved counts unchanged.',
             'No training, detector replay or recalibration ran.']
    lines.extend('Figure: ' + str(path) for path in paths)
    with (out / 'plot_log.txt').open('a', encoding='utf-8') as stream:
        stream.write(datetime.now(timezone.utc).isoformat() + '\n')
        stream.write('\n'.join(lines) + '\n\n')
    print('\n'.join(lines))
    return 0
