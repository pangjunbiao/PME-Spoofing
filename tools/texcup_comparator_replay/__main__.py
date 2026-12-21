"""Replay requested historical PADS controls and Ma PVT settings on TEX-CUP.

This is retrospective configuration reproduction, not four independent SOTA
systems, author software, a new blind test, or a fresh hyperparameter search.
"""
import os
for _name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(_name,'1')
import argparse,json,logging,uuid,zipfile,shutil,traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from . import legacy_pads,ma_gls
from .common import write_json,write_csv,read_csv,sha256_file
from .reference.io import Reviewed,validate_gnss,positions,npz
from .evaluation import attach_deadlines,evaluate_trace
from .stream import trace

P=Path(__file__).resolve().parent
ROLES=['DEVELOPMENT_FIT','DEVELOPMENT_VALIDATION','INSPECTED_CROSS_DAY_CHECK']


def asset(name):
    entries=json.loads((P/'ASSET_MANIFEST.json').read_text());record=entries[name];p=P/'assets'/name
    if p.stat().st_size!=record['size_bytes'] or sha256_file(p)!=record['sha256']:raise ValueError('Bound historical asset changed: '+name)
    return p


def reference(parent):
    r=parent.json('audit/SAVED_REFERENCE_CHECKS.json','PROPOSED_R2_REFERENCE_ONLY')
    if not r['passed'] or r['proposed_changed']:raise ValueError('Proposed reference failed')
    rows=[x for x in r['records'] if x['source']=='PROPOSED_R2_SAVED_REFERENCE']
    expected={ROLES[1]:(158,266,345,0,58.91949183377604),ROLES[2]:(175,236,321,0,69.31684768595834)}
    for x in rows:
        e=expected[x['role']]
        if tuple(int(x[k]) for k in ['before5m','before10m','detected_180s','normal_alarms'])!=e[:4] or abs(float(x['capped_mean_delay_180s'])-e[4])>1e-9:raise ValueError('Updated r=2 reference mismatch')
    if len(rows)!=2:raise ValueError('Two reference partitions required')
    return rows


def test_math():
    # Source GLRT projected-whitened energy versus independent dense GLS.
    rng=np.random.RandomState(926);A=rng.randn(10,10);C=A@A.T+np.eye(10)
    H=np.kron(np.vander(np.linspace(-1,1,5),2,increasing=True),np.eye(2));x=rng.randn(10)
    L=np.linalg.cholesky(C);Q=np.linalg.qr(np.linalg.solve(L,H))[0]
    projected=float(np.sum((np.linalg.solve(L,x)@Q)**2));ci=np.linalg.solve(C,np.eye(10));b=np.linalg.solve(H.T@ci@H,H.T@ci@x)
    dense=float(b@H.T@ci@H@b)
    if abs(projected-dense)>1e-10:raise ValueError('Ma dense GLS equivalence failed')
    from .legacy_loda import projected_nll
    edge=np.array([0.,1.,2.]);pdf=np.array([.2,.8]);x=np.array([1.-1e-13,1.,1.+1e-13])
    score=projected_nll(x,edge,pdf)
    if np.max(score)-np.min(score)>1e-12:raise ValueError('Numerical histogram boundary check failed')
    return dict(passed=True,Ma_GLS_dense_equivalence_error=abs(projected-dense),LODA_boundary_check=True,historical_source_tests_not_counted_as_new=True)


def historical_expected(method,role):
    if method.startswith('PADS_O_CONTINUOUS_'):return None
    if method.startswith('MA'):
        rows=read_csv(asset('HISTORICAL_R3_ALL_RULES.csv'))
        key='MA2026_COLORED_PVT__BUDGET_'+method.split('__BUDGET_')[-1]
    else:rows=read_csv(asset('HISTORICAL_PADS_ALL_VARIANTS.csv'));key=method
    return next(r for r in rows if r['role']==role and r['method']==key and r['cohort']=='ALL')


def pads_replay(d,physical,model,hist,settings,no_prefix,log):
    g=d['g'];t=g['time_ns'];p=d['positions'];n=len(t);b=len(p)
    starts=[int(np.searchsorted(t,int(c['protocol_onset_ns']),side='right')) for c in d['cases']]
    cache=legacy_pads.Kernels(settings)
    normal,states=legacy_pads.run(g,physical,settings,model,hist,cache=cache,checkpoint_indices=starts)
    result={k:(t if k=='time_ns' else np.empty((b,)+v.shape,v.dtype)) for k,v in normal.items()}
    for k in normal:
        if k!='time_ns':result[k][0]=normal[k]
    regressions=[];tested=set()
    for i,c in enumerate(d['cases'],1):
        gg=dict(g,position_EN_m=p[i]);start=starts[i-1]
        if not np.array_equal(p[i,:start],p[0,:start],equal_nan=True):raise ValueError('Nonidentical cached input prefix')
        if no_prefix:tr,_=legacy_pads.run(gg,physical,settings,model,hist,cache=cache)
        else:tr,_=legacy_pads.run(gg,physical,settings,model,hist,cache=cache,start=start,initial_state=states[start],prefix=normal)
        # Cache is a saved exact normal state, never a reset at attack onset.
        # Verify full replay on one representative of every attack family.
        if c['family'] not in tested:
            full,_=legacy_pads.run(gg,physical,settings,model,hist,cache=cache)
            for field in ['alarm','available','candidate','anchor_expired','last_accepted_index']:
                if not np.array_equal(tr[field],full[field]):raise ValueError('Full/prefix state replay differs: '+field)
            for field in ['score','raw_score']:
                if not np.allclose(tr[field],full[field],atol=1e-10,rtol=1e-10,equal_nan=True):raise ValueError('Full/prefix score differs')
            tested.add(c['family']);regressions.append(dict(case_id=c['case_id'],passed=True,complete_history_same_as_cached_prefix=True))
        for k in normal:
            if k!='time_ns':result[k][i]=tr[k]
        if i%32==0:log('  PADS %s: %d/384 complete histories', 'screened' if settings['screening_feedback'] else 'rolling control',i)
    result['raw_candidate']=result.pop('candidate')
    return result,regressions


def verify_trace(d,tr,rr,summary):
    t=tr['time_ns'];counts=[0,0,0];delay=[];coincidence=[];normalevents=set(t[tr['alarm'][0]].tolist())
    for i,r in enumerate(rr,1):
        on=int(r['protocol_onset_ns']);pre=t<=on
        for field in ['alarm','available','raw_candidate']:
            if not np.array_equal(tr[field][i,pre],tr[field][0,pre]):raise ValueError('Pre-onset '+field+' differs')
        if not np.allclose(tr['score'][i,pre],tr['score'][0,pre],rtol=1e-8,atol=1e-8,equal_nan=True):raise ValueError('Pre-onset scores differ')
        events=t[tr['alarm'][i]];post=events[events>on];first=int(post[0]) if len(post) else None
        age=(first-on)/1e9 if first is not None else None
        flags=[first is not None and first<int(r['deadline5m_ns']),first is not None and first<int(r['deadline10m_ns']),age is not None and age<=180]
        counts=[a+int(b) for a,b in zip(counts,flags)];delay.append(180. if age is None else min(180.,age))
        if len(events)>1 and np.any(np.diff(events)<60*10**9):raise ValueError('Report suppression differs')
        coincidence.append(dict(case_id=r['case_id'],role=d['role'],method=r['method'],before5m=flags[0],before10m=flags[1],
            detected_180s=flags[2],first_alarm_same_as_clean=first in normalevents,
            supported_180s_fraction=r['first180s_supported_fraction']))
    expected=[int(summary[k]) for k in ['before5m','before10m','detected_180s']]
    if counts!=expected or abs(float(np.mean(delay))-float(summary['capped_mean_delay_180s']))>1e-10:raise ValueError('Independent aggregate verification failed')
    if int(tr['alarm'][0].sum())!=int(summary['normal_alarms']):raise ValueError('Unique normal alarm count differs')
    return coincidence


def name(method):
    if method.startswith('MA'):return 'Ma MM-VIDC, PVT adaptation (budget '+method.split('__BUDGET_')[-1]+')'
    if method=='PADS_ROLLING_MONITOR_ADAPTED':return 'PADS-inspired rolling control'
    if method=='PADS_O_CONTINUOUS_SCREENING_ADAPTED':return 'PADS-O, continuous screening adaptation'
    if method=='PADS_O_CONTINUOUS_NORMAL_ENVELOPE':return 'PADS-O, continuous screening (normal envelope)'
    return 'PADS-O, bounded adaptation'


def run(root,out,args,log):
    cfg=json.loads((P/'protocol.json').read_text());recipe=json.loads((P/'attack_recipe.json').read_text())['protocol']
    source_hash={str(p.relative_to(P)):sha256_file(p) for p in P.rglob('*.py')}
    write_json(out/'audit/NUMERICAL_CHECKS.json',test_math());write_json(out/'protocol/FROZEN_REQUESTED_SETTINGS.json',cfg)
    foundation=Reviewed(root,cfg['foundation'],log);refparent=Reviewed(root,cfg['proposed_reference_parent'],log);refs=reference(refparent)
    write_json(out/'audit/UNCHANGED_PROPOSED_R2_REFERENCE.json',refs)
    roles=foundation.csv('foundation/role_support.csv');cc=foundation.csv('foundation/offline_only/case_manifest.csv','ATTACK_RECIPES_ONLY')
    fields=['case_id','role_id','role','onset_group_id','family','nominal_plateau_rate_mps','direction','protocol_onset_ns','onset_motion_proxy']
    cases=[{k:r[k] for k in fields if k in r} for r in cc]
    padsmodel=json.loads(asset('PADS_O.json').read_text());hist=npz(asset('PADS_LODA.npz'))
    macal=json.loads(asset('MA_SENSOR_FIT.json').read_text());macov=json.loads(asset('MA_COVARIANCES.json').read_text())
    # One additional calibration rule, fixed before any cross-day replay:
    # no model/search/tuning on attacks. With no normal rejections this
    # accepting pass is exactly the complete screened pass at its new guard.
    normal_maxima={}
    for role in ROLES[:2]:
        row=next(x for x in roles if x['role']==role)
        gg=validate_gnss(foundation.arrays('foundation/operational/RTK/normal/'+row['role_id']+'.npz'))
        physical=npz(asset('PADS_PHYSICAL_'+role+'.npz'))
        tr,_=legacy_pads.run(gg,physical,padsmodel['variants']['PADS_ROLLING_MONITOR_ADAPTED'],padsmodel,hist)
        normal_maxima[role]=float(np.nanmax(tr['raw_score']))
    maximum=max(normal_maxima.values());envelope_model=dict(padsmodel,raw_guard=maximum+max(1e-8,1e-7*abs(maximum)))
    write_json(out/'protocol/PADS_NORMAL_ENVELOPE_FROZEN.json',dict(normal_maxima=normal_maxima,guard=envelope_model['raw_guard'],
        calibration='9 May normal FIT and development only; no attack outcome used',cross_day_used=False,readouts_or_histograms_refitted=False))
    log('PADS normal-envelope threshold frozen from 9 May only: %.12g',envelope_model['raw_guard'])
    summary=[];records=[];paired=[];regressions=[];support=[];matches=[]
    reuse_entries={}
    if args.reuse_run:
        old=Path(args.reuse_run).resolve();manifest=json.loads((old/'run_manifest.json').read_text())
        if not manifest['passed'] or manifest['exit_code']!=0:raise ValueError('Cannot reuse an incomplete run')
        oldcfg=json.loads((old/'protocol/FROZEN_REQUESTED_SETTINGS.json').read_text())
        for key in ['foundation','proposed_reference_parent','gnss_sha256','Ma_settings','minimum_heading_speed_mps','covariance_floor','covariance_shrinkage']:
            if cfg[key]!=oldcfg[key]:raise ValueError('Reused configuration differs: '+key)
        envelope_file=old/'protocol/PADS_NORMAL_ENVELOPE_FROZEN.json'
        if envelope_file.is_file() and abs(json.loads(envelope_file.read_text())['guard']-envelope_model['raw_guard'])>1e-12:raise ValueError('Reused PADS envelope differs')
        reuse_entries={r['path']:r for r in json.loads((old/'review/package_manifest.json').read_text())['files']}
        for file in ['native.py','legacy_pads.py','legacy_loda.py','ma_gls.py','ASSET_MANIFEST.json']:
            path='code_snapshot/texcup_comparator_replay/'+file
            if path not in reuse_entries or sha256_file(P/file)!=reuse_entries[path]['sha256']:raise ValueError('Reuse detector/asset identity differs: '+file)
        for entry in reuse_entries.values():
            if entry['path'].startswith('decisions/') and sha256_file(old/entry['path'])!=entry['sha256']:raise ValueError('Reused trace changed')
        old_reg=json.loads((old/'audit/FULL_VS_PREFIX_REPLAYS.json').read_text())
        regressions.extend(old_reg['checks'])
    for role in ROLES[1:]:
        row=next(x for x in roles if x['role']==role);rid=row['role_id'];file=foundation.file('foundation/operational/RTK/normal/'+rid+'.npz')
        if sha256_file(file)!=cfg['gnss_sha256'][role]:raise ValueError('Historical/current GNSS byte identity differs')
        g=validate_gnss(npz(file));d=dict(g=g,role=role,role_id=rid,cases=[dict(c) for c in cases if c['role_id']==rid])
        if len(d['cases'])!=384:raise ValueError('384 cases required')
        d['deadlines']=attach_deadlines(d,recipe);d['positions']=positions(g,d['cases'],recipe)
        physical=npz(asset('PADS_PHYSICAL_'+role+'.npz'));raw=npz(asset('MA_NATIVE_'+role+'.npz'))
        if not np.array_equal(physical['time_ns'],g['time_ns']) or not np.array_equal(raw['time_ns'],g['time_ns']):raise ValueError('Cached sensor clocks differ')
        streams={}
        for budget,ch in cfg['Ma_settings'].items():
            method='MA_PVT_ADAPTED__BUDGET_'+budget;relative='decisions/'+role+'/'+method+'.npz'
            if relative in reuse_entries:
                streams[method]={k:v for k,v in npz(Path(args.reuse_run)/relative).items() if k!='stream_ids'}
                log('%s: verified complete %s history reused',role,method)
            else:
                M,o=ch['window'],ch['order'];obs=ma_gls.observation_windows(g,raw,d['positions'],macal,cfg,M)
                scores=ma_gls.statistics(g,obs,macov[str(M)],M,[o])[o];del obs
                streams[method]=trace(g['time_ns'],scores,ch['guard'])
        for method in ['PADS_ROLLING_MONITOR_ADAPTED','PADS_O_BOUNDED_SCREENING_ADAPTED','PADS_O_CONTINUOUS_SCREENING_ADAPTED','PADS_O_CONTINUOUS_NORMAL_ENVELOPE']:
            relative='decisions/'+role+'/'+method+'.npz'
            if relative in reuse_entries:
                streams[method]={k:v for k,v in npz(Path(args.reuse_run)/relative).items() if k!='stream_ids'}
                log('%s: verified complete %s history reused',role,method);continue
            log('%s: replay %s; original frozen fit, no new search',role,method)
            if method.startswith('PADS_O_CONTINUOUS_'):
                settings=dict(padsmodel['variants']['PADS_O_BOUNDED_SCREENING_ADAPTED'],maximum_accepted_anchor_age_s=1e12)
            else:settings=padsmodel['variants'][method]
            model=envelope_model if method=='PADS_O_CONTINUOUS_NORMAL_ENVELOPE' else padsmodel
            streams[method],reg=pads_replay(d,physical,model,hist,settings,args.no_prefix_cache,log)
            regressions.extend(dict(role=role,method=method,**x) for x in reg)
        for method,tr in streams.items():
            rr,ss,_=evaluate_trace(out,method,'RETROSPECTIVE_DISCLOSED_ADAPTATIONS',tr,d,d['deadlines'],recipe)
            m=next(x for x in ss if x['cohort']=='ALL');paired.extend(verify_trace(d,tr,rr,m));records+=rr;summary.append(m)
            expected=historical_expected(method,role)
            if expected is not None:
                for key in ['before5m','before10m','detected_180s','normal_alarms']:
                    if int(m[key])!=int(expected[key]):raise ValueError('Historical replay mismatch; do not substitute numbers: '+method+' '+key)
                if abs(m['capped_mean_delay_180s']-float(expected['capped_mean_delay_180s']))>1e-8:raise ValueError('Historical capped delay differs')
                matches.append(dict(role=role,method=method,historical_metrics_exactly_reproduced=True))
            folder=out/'decisions'/role;folder.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(folder/(method+'.npz'),stream_ids=np.asarray(['NORMAL']+[x['case_id'] for x in d['cases']]),**tr)
            support.append(dict(role=role,method=method,normal_supported_rows=int(tr['available'][0].sum()),normal_rows=len(g['time_ns']),
                attack_mean_first180s_support=float(np.mean([r['first180s_supported_fraction'] for r in rr])),
                attack_mean_expired_anchor_fraction=float(np.mean(tr['anchor_expired'][1:])) if 'anchor_expired' in tr else None))
            log('%s | %s: %d/%d/%d; NA %d; FA/h %.5f; capped delay %.5fs',role,method,m['before5m'],m['before10m'],m['detected_180s'],m['normal_alarms'],m['FA_per_hour'],m['capped_mean_delay_180s'])
    write_csv(out/'results/ROLE_METRICS.csv',summary);write_csv(out/'results/CASE_METRICS.csv',records);write_csv(out/'audit/PAIRED_CLEAN_ALARM_CHECK.csv',paired)
    paired_summary=[]
    for m in summary:
        pp=[r for r in paired if r['role']==m['role'] and r['method']==m['method']]
        paired_summary.append(dict(role=m['role'],method=m['method'],before5m=int(m['before5m']),
            before5m_at_clean_alarm_timestamp=sum(r['before5m'] and r['first_alarm_same_as_clean'] for r in pp),
            cases_without_first180s_support=sum(float(r['supported_180s_fraction'])==0 for r in pp),
            normal_alarms=m['normal_alarms'],FA_per_hour=m['FA_per_hour']))
    write_csv(out/'audit/PAIRED_EARLY_ALARM_SUMMARY.csv',paired_summary)
    categories=[]
    for m in summary:
        control=m['method'] in ['PADS_ROLLING_MONITOR_ADAPTED','PADS_O_BOUNDED_SCREENING_ADAPTED']
        categories.append(dict(method=m['method'],role=m['role'],source_family='Ma 2026' if m['method'].startswith('MA') else 'Liu/Papadimitratos 2025',
            configuration_scope='additional control' if control else 'published-method adaptation',original_author_code=False,independent_source_count=1))
    write_csv(out/'results/CONFIGURATION_SCOPE.csv',categories)
    write_csv(out/'audit/SUPPORT_COVERAGE.csv',support);write_json(out/'audit/FULL_VS_PREFIX_REPLAYS.json',dict(passed=True,checks=regressions))
    write_json(out/'audit/HISTORICAL_RESULT_MATCHES.json',dict(passed=True,checks=matches))
    if source_hash!={str(p.relative_to(P)):sha256_file(p) for p in P.rglob('*.py')}:raise ValueError('Replay code changed during execution')
    write_json(out/'audit/INPUT_BINDINGS.json',dict(foundation=foundation.record,reference=refparent.record))
    text=['# Replayed historical controls and adaptations','',
        'These rows do not represent four independent published SOTA systems. PADS variants share one paper. Rolling and bounded versions are additional controls; continuous screening removes the extra 15 s cutoff. Historical configuration reuse was requested retrospectively. Ma uses the disclosed PVT/GLS adapter and its historical development-selected operating points. Models/histograms are not refitted. The additional PADS normal-envelope threshold is derived from 9 May normal FIT/development data only; it is applied unchanged to 12 May.','',
        'All generated detection metrics are recomputed from replayed alarm streams. Proposed r=2 records are verified saved references, not rerun inference.','']
    tex=[r'\begin{table}[!htbp]',r'\centering\footnotesize',r'\caption{Historical controls and published-method adaptations on TEX-CUP.}',r'\label{tab:adapted_comparators}',r'\begin{tabular}{@{}lrrrrrr@{}}',r'\toprule',r'Configuration & 5 m $\uparrow$ & 10 m $\uparrow$ & 180 s $\uparrow$ & NA $\downarrow$ & FA/h $\downarrow$ & Capped delay (s) $\downarrow$ \\',r'\midrule']
    for role in ROLES[1:]:
        text+=['## '+role,'','| Configuration | Before 5 m ↑ | Before 10 m ↑ | Within 180 s ↑ | NA ↓ | FA/h ↓ | Capped delay (s) ↓ |','|---|---:|---:|---:|---:|---:|---:|']
        tex.append(r'\multicolumn{7}{@{}l}{\textit{'+role.replace('_',' ')+r'}} \\')
        rr=[dict(x,display_name=name(x['method'])) for x in summary if x['role']==role]+[dict(next(x for x in refs if x['role']==role),display_name='Proposed (unchanged r=2 reference)')]
        for x in rr:
            vals=[int(x[k]) for k in ['before5m','before10m','detected_180s','normal_alarms']]+[float(x['FA_per_hour']),float(x['capped_mean_delay_180s'])]
            text.append('| %s | %d | %d | %d | %d | %.2f | %.2f |'%tuple([x['display_name']]+vals))
            tex.append('%s & %d & %d & %d & %d & %.2f & %.2f \\\\'%tuple([x['display_name']]+vals))
        text+=['']
    tex += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    text += ['The original rolling 84 and bounded 12 cross-day before-5-m alarms all coincide with clean-stream alarm timestamps. Read audit/PAIRED_EARLY_ALARM_SUMMARY.csv and support coverage alongside raw detection counts. Exact coincidence is a diagnostic; it does not redefine the registered detection metric.',
        '','Continuous screening still uses the disclosed six-axis/PVT motion and uncertainty adapters; it is not a recovered original-author implementation. Normal-envelope calibration does not guarantee zero alarms on another day.']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8');(out/'tables/ADAPTED_COMPARATORS.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
    return dict(passed=True,status='COMPLETED_REQUIRES_REVIEW',case_records=len(records),full_prefix_regressions=len(regressions),historical_result_sets_reproduced=len(matches),independent_published_families=2,original_author_reproductions=0,new_threshold_search=False,additional_normal_only_envelope_calibration=True,proposed_changed=False,continuous_PADS_screening_without_extra_15s_cutoff=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project-root',type=Path,default=P.parents[1]);p.add_argument('--no-prefix-cache',action='store_true');p.add_argument('--reuse-run',type=Path,help='Optional completed R5 output folder; detector and saved-trace hashes must match');args=p.parse_args()
    root=args.project_root.resolve()
    if not (root/'outputs').is_dir():p.error('Project outputs directory missing')
    rid='TEXCUP_COMPARATOR_REPLAY_R5_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+uuid.uuid4().hex[:6];out=root/'outputs'/rid
    for f in ['audit','protocol','results','tables','review']:(out/f).mkdir(parents=True,exist_ok=True)
    log=logging.getLogger(rid);log.setLevel(logging.INFO);handlers=[logging.StreamHandler(),logging.FileHandler(out/'run_log.txt',encoding='utf-8')]
    for h in handlers:h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'));log.addHandler(h)
    status=dict(passed=False,status='FAILED');code=0
    try:log.info('Historical comparator replay; no synthetic missing inputs, no new search. %s',out);status=run(root,out,args,log.info)
    except (Exception,KeyboardInterrupt):code=1;(out/'audit/ERROR.txt').write_text(traceback.format_exc());log.exception('Stopped: actual outputs retained; no numbers substituted')
    finally:
        write_json(out/'run_manifest.json',dict(run_id=rid,exit_code=code,**status))
        for h in handlers:log.removeHandler(h);h.close()
        shutil.copytree(P,out/'code_snapshot'/P.name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        entries=[dict(path=f.relative_to(out).as_posix(),sha256=sha256_file(f),size_bytes=f.stat().st_size) for f in sorted(out.rglob('*')) if f.is_file() and 'review' not in f.relative_to(out).parts]
        write_json(out/'review/package_manifest.json',dict(files=entries));archive=out/'review'/(rid+'_REVIEW.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file() and f!=archive:z.write(f,f.relative_to(out).as_posix())
        with zipfile.ZipFile(archive) as z:
            if z.testzip():raise ValueError('Archive CRC failure')
        print('RUN STATUS:',status['status']);print('REVIEW ZIP:',archive);print('RESULTS FOLDER:',out)
    return code


if __name__=='__main__':raise SystemExit(main())
