"""Render the matrix from a completed cost run; do not replay or select."""
import argparse
import csv
import json
import logging
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.experiments import mechanism_validation_io as io
from src.experiments.gsd_cost_presentation import present

FILES = ('results/SELECTED_OPERATING_POINTS.csv',
         'results/ALL_EVALUATED_POINTS.csv',
         'results/UNCHANGED_DEFAULT_POINTS.csv',
         'audit/DEVELOPMENT_SELECTED_POINTS_FROZEN.json',
         'audit/REFERENCE_REGRESSIONS.json')


def read_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    integers=('budget_development_normal_alarms','before5m','before10m',
              'detected_180s','normal_alarms','cases','onset_groups','strict_before5m','strict_before10m')
    floats=('multiplier','FA_per_hour','normal_hours','capped_mean_delay_180s',
            'detected_only_median_delay_s','before5m_pct','before10m_pct')
    for row in rows:
        for key in integers:
            if key in row and row[key]!='':row[key]=int(row[key])
        for key in floats:
            if key in row and row[key]!='':row[key]=float(row[key])
    return rows


def completed_source(root,requested):
    if requested:
        p=Path(requested).resolve()
        if p.name=='results':p=p.parent
        candidates=[p]
    else:
        candidates=sorted((root/'outputs').glob('TEX-CUP_GSD_COMPARABLE_COST_R2_*'),reverse=True)
    for folder in candidates:
        try:
            manifest=json.loads((folder/'run_manifest.json').read_text(encoding='utf-8-sig'))
            valid=manifest['exit_code']==0 and all((folder/name).is_file() for name in FILES)
            if valid:return folder
        except (OSError,KeyError,ValueError):pass
    raise ValueError('No completed comparable-cost run with required CSV/audit files was found. Run the full command first, or pass --results <completed_run_folder>.')


def main(root,argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replot-only',action='store_true')
    parser.add_argument('--results',help='Completed cost-run folder; default: latest completed local run')
    args=parser.parse_args(argv);root=Path(root).resolve()
    source=completed_source(root,args.results)
    regressions=json.loads((source/FILES[-1]).read_text(encoding='utf-8-sig'))
    io.require(regressions['status']=='PASSED','Saved reference regressions did not pass')
    index=source/'audit/REVIEW_CONTENTS.json'
    indexed=False
    if index.is_file():
        entries={r['path']:r for r in json.loads(index.read_text(encoding='utf-8-sig'))['files']}
        for name in FILES:
            item=entries.get(name);file=source/name
            io.require(item is not None and file.stat().st_size==item['size_bytes'] and
                       io.sha(file)==item['sha256'],'Saved input differs from its audit index: '+name)
        indexed=True
    all_rows=read_rows(source/'results/ALL_EVALUATED_POINTS.csv')
    selected=read_rows(source/'results/SELECTED_OPERATING_POINTS.csv')
    default_rows=read_rows(source/'results/UNCHANGED_DEFAULT_POINTS.csv')
    frozen=json.loads((source/'audit/DEVELOPMENT_SELECTED_POINTS_FROZEN.json').read_text(encoding='utf-8-sig'))
    budgets=frozen['budgets_normal_alarms']
    # Audit the stored choices against the frozen selection without choosing again.
    chosen={(p['rule'],p['budget_normal_alarms']):p for p in frozen['points'] if p['feasible']}
    for row in selected:
        p=chosen[(row['rule'],row['budget_development_normal_alarms'])]
        io.require(row['setting_id']==p['setting_id'] and row['multiplier']==float(p['multiplier']),
                   'Selected row differs from the frozen development choice')
        match=[r for r in all_rows if all(r[k]==row[k] for k in ('role','rule','setting_id'))]
        io.require(len(match)==1 and all(match[0][k]==row[k] for k in match[0]),
                   'Selected metrics differ from ALL_EVALUATED_POINTS')
    for reference in regressions['reference_metrics']:
        matches=[r for r in default_rows if r['role']==reference['role'] and
                 r['rule']=='CORROBORATED' and r['multiplier']==1.]
        io.require(len(matches)==1,'Default reference missing')
        io.require(all(matches[0][k]==reference[k] for k in
            ('before5m','before10m','detected_180s','normal_alarms','capped_mean_delay_180s')),
            'Default metrics differ from the saved reference regression')
    run_id='TEX-CUP_GSD_COST_MATRIX_ONLY_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ_')+uuid.uuid4().hex[:6]
    out=root/'outputs'/run_id;out.mkdir(parents=True)
    log=logging.getLogger(run_id);log.setLevel(logging.INFO);log.propagate=False
    handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(str(out/'run_log.txt'),encoding='utf-8')]
    for h in handlers:h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'));log.addHandler(h)
    code=1
    try:
        log.info('Matrix refresh only; source: %s. No training, replay or threshold selection.',source)
        for name in FILES:io.atomic_bytes(out/name,(source/name).read_bytes())
        io.write_json(out/'audit/SOURCE_VALIDATION.json',dict(source_run=str(source),
            review_index_checked=indexed,input_sha256={name:io.sha(source/name) for name in FILES},
            source_files_modified=False,thresholds_reselected=False,detector_replayed=False))
        presentation=present(out,selected,all_rows,budgets,log)
        io.write_json(out/'audit/PRESENTATION_DECISION.json',presentation)
        code=0
    finally:
        for name in ('run_texcup_gsd_comparable_cost.py','src/experiments/gsd_cost_replot.py',
                     'src/experiments/gsd_cost_presentation.py','src/experiments/gsd_cost_matrix.py'):
            io.atomic_bytes(out/'code_snapshot'/name,(root/name).read_bytes())
        io.write_json(out/'run_manifest.json',dict(run_id=run_id,exit_code=code,
            status='COMPLETED_REQUIRES_REVIEW' if code==0 else 'FAILED_REQUIRES_REVIEW',
            plot_only=True,source_run=str(source),no_training=True,detector_replayed=False,
            thresholds_reselected=False,official_method_changed=False))
        for h in handlers:h.flush()
        review=io.make_review(out)
        for h in handlers:log.removeHandler(h);h.close()
        print('REVIEW ZIP VERIFIED:',review);print('RESULTS FOLDER:',out)
    return code
