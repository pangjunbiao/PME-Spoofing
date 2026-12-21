"""One operational example figure; stress metrics stay in compact tables."""
from pathlib import Path
import hashlib
import json
import numpy as np


def recovery_delay(t, supported, gap_end_ns):
    indices = np.flatnonzero(np.asarray(supported, bool) & (t >= gap_end_ns))
    return (int(t[indices[0]]) - gap_end_ns) / 1e9 if len(indices) else None


def gap_diagnostics(summary, out):
    from src.data.texcup import write_csv
    out = Path(out)
    plan = json.loads((out / 'protocol/FROZEN_BEFORE_SCORING.json').read_text())
    ledger = json.loads((out / 'audit/CACHE_BINDINGS.json').read_text())
    lookup = {r['name']: r for r in ledger}
    rows = []
    for role in dict.fromkeys(r['role'] for r in summary):
        for condition in plan['conditions']:
            if not condition['gaps']:
                continue
            name = role + '__' + condition['name']
            loaded = []
            for key in (name + '__batch_0000', name + '__native_context'):
                binding = lookup[key]
                path = Path(binding['path'])
                if hashlib.sha256(path.read_bytes()).hexdigest() != binding['sha256']:
                    raise ValueError('Gap diagnostic cache hash differs: ' + key)
                with np.load(path, allow_pickle=False) as z:
                    loaded.append({k: z[k] for k in z.files})
            batch, native = loaded
            t = batch['time_ns']
            physical, context = batch['physical_available'][0], native['c_ready']
            artifact = out / 'audit' / ('GAP_SUPPORT__' + name + '.npz')
            np.savez_compressed(artifact, time_ns=t, physical_available=physical,
                                IMU_context_ready=context, factor_available=native['f_available'])
            for number, fraction in enumerate(condition['gaps'], 1):
                begin = int(t[0]) + int(round(fraction * (int(t[-1]) - int(t[0]))))
                end = begin + int(plan['gap_duration_s'] * 1e9)
                rows.append(dict(role=role, condition=condition['name'], gap_number=number,
                                 gap_start_ns=begin, gap_end_ns=end,
                                 physical_recovery_delay_s=recovery_delay(t, physical, end),
                                 IMU_context_recovery_delay_s=recovery_delay(t, context, end),
                                 support_artifact=artifact.relative_to(out).as_posix()))
    if rows:
        write_csv(out / 'results/GAP_RECOVERY.csv', rows)


def missing_intervals(t, available):
    bad = ~np.asarray(available, bool)
    indices = np.flatnonzero(bad)
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return [(t[g[0]], t[min(g[-1] + 1, len(t) - 1)]) for g in groups if len(g)]


def draw(summary, out):
    gap_diagnostics(summary, out)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    order = ('TIMELY_WEAK', 'TIMELY_FAST', 'NORMAL_MANEUVER', 'MISSED_WEAK')
    titles = ('Timely weak example (0.05 m/s)', 'Timely fast example (0.5 m/s)',
              'Supported normal maneuver', 'Weak example missed within 180 s')
    fig, axes = plt.subplots(4, 2, figsize=(7.1, 8.3), sharex='row')
    handles = {}
    for row, (kind, title) in enumerate(zip(order, titles)):
        with np.load(Path(out) / 'traces' / (kind + '.npz'), allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        center = int(a['center_ns'])
        t = (a['time_ns'] - center) / 1e9
        lt = (a['long_time_ns'] - center) / 1e9
        # The fixed fast-example zoom includes both 5-m/10-m crossings.
        # Complete histories, metrics and saved traces remain unchanged.
        begin, end = (-20., 40.) if kind == 'TIMELY_FAST' else (-60., 180.)
        m, lm = (t >= begin) & (t <= end), (lt >= begin) & (lt <= end)
        left, right = axes[row]
        if kind == 'NORMAL_MANEUVER':
            left.plot(t[m], a['IMU_rotation_rate_proxy_degps'][m], color='#5A6570', lw=1.25)
            left.set_ylabel('IMU rotation proxy\n(deg/s)')
        else:
            left.plot(t[m], a['added_displacement_m'][m], color='#5A6570', lw=1.6)
            for limit in (5., 10.):
                left.axhline(limit, color='.65', lw=.8, ls=':')
                left.text(end - .015 * (end - begin), limit, '%g m' % limit, ha='right', va='bottom', fontsize=7, color='.4')
            left.set_ylim(0., max(11., float(a['added_displacement_m'][m].max()) * 1.08))
            left.set_ylabel('Added displacement\n(m)')
        left.set_title('(%s) %s' % ('abcd'[row], title), loc='left', fontsize=8)
        handles['Long decision ratio'] = right.plot(lt[lm], a['long_score'][0, lm], color='#1261A0', lw=1.25, label='Long decision ratio')[0]
        handles['Short persistent ratio'] = right.plot(t[m], a['short_persistent'][0, m], color='#168575', lw=1.1, label='Short persistent ratio')[0]
        handles['Decision reference'] = right.axhline(1., color='.35', lw=.8, ls=':', label='Decision reference')
        right.set_ylabel('Decision ratio')
        right.set_ylim(bottom=0.)
        low, high = right.get_ylim()
        right.set_ylim(0., max(1.15, high))
        for missing_start, missing_end in missing_intervals(t[m], a['physical_available'][0, m]):
            patch = right.axvspan(missing_start, missing_end, color='.86', alpha=.65, lw=0)
            handles['No physical evidence'] = patch
        alarms = t[a['alarm'][0]]
        for when in alarms[(alarms >= begin) & (alarms <= end)]:
            for ax in (left, right):
                handles['Emitted alarm'] = ax.axvline(when, color='#B33333', lw=.9, ls='--')
        for ax in (left, right):
            ax.axvline(0., color='.55', lw=.65)
            ax.grid(axis='y', color='.91', lw=.5)
            ax.set_xlim(begin, end)
            ax.set_xlabel('Time from normal maneuver (s)' if kind == 'NORMAL_MANEUVER' else 'Time from attack onset (s)', fontsize=7.5)
    items = ('Long decision ratio', 'Short persistent ratio', 'Decision reference', 'Emitted alarm', 'No physical evidence')
    items = [k for k in items if k in handles]
    fig.legend([handles[k] for k in items], items, loc='lower center', ncol=3, fontsize=7, frameon=False)
    fig.subplots_adjust(left=.11, right=.99, top=.97, bottom=.1, hspace=.5, wspace=.35)
    folder = Path(out) / 'figures'
    folder.mkdir(exist_ok=True)
    for extension in ('pdf', 'svg', 'png'):
        fig.savefig(folder / ('S2_OPERATIONAL_EXAMPLES.' + extension), dpi=220)
    plt.close(fig)
