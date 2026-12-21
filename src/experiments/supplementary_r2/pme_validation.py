"""Actual r=2 prefix replay, or clearly labelled saved-design numerical checks."""
from .common import *

def saved(run,source):
    run.add('original_fixed_design',source)
    old=source.csv('results/F5_DECLARED_SPAN_INTERVENTIONS.csv')
    require(len(old)==504,'All 504 declared interventions are required')
    computed=[]
    for role in ROLES:
        rr=[r for r in old if r['role']==role]
        for relative in sorted({r['matrix_file'] for r in rr}):
            d=source.arrays(relative);B,Q=d['B'],d['protected_basis'];nu=int(d['divisor']);floor=float(d['floor'])
            require(nu>0 and floor>0 and np.allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1e-10),'Invalid saved scale geometry')
            require(np.linalg.norm((np.eye(len(Q))-Q@Q.T)@d['drift_bank'].reshape(-1,len(Q),2)[0])<1e-8,'Saved drift response is not in the declared span')
            def scale(value):
                R=value-Q@(Q.T@value);J=max(0.,float(np.linalg.eigvalsh(R.T@R)[0]));raw=np.sqrt(J/nu)
                return R,J,raw,max(floor,raw)
            before=scale(B)
            for r in [x for x in rr if x['matrix_file']==relative]:
                template=int(r['template']);G=d['drift_bank'][template] if template>=0 else d['drift_bank'].mean(0)
                delta=float(r['amplitude'])*G@d['K'];after=scale(B+delta)
                for field,value in [('unfloored_protected_scale_before',before[2]),('unfloored_protected_scale_after',after[2]),('final_scale_after',after[3])]:
                    require(abs(value-float(r[field]))<1e-8,'Saved matrix calculation differs: '+field)
                difference=max(abs(after[2]-before[2]),abs(after[3]-before[3]))
                require(difference<1e-9,'Protected scale changed beyond numerical tolerance')
                computed.append(dict(role=role,matrix=relative,amplitude=float(r['amplitude']),template=template,
                    independently_recomputed_raw_difference=abs(after[2]-before[2]),independently_recomputed_final_difference=abs(after[3]-before[3]),passed=True))
            run.copy(source,relative)
    write_csv(run.out/'results/INDEPENDENT_FIXED_DESIGN_CHECKS.csv',computed)
    run.copy(source,'results/F5_DECLARED_SPAN_INTERVENTIONS.csv')
    # Only r-independent upstream fields from the historical suite are reused.
    upstream={'time_ns','long_time_ns','short_readout','short_features','short_supported','long_evidence','protected_scale','unfloored_scale','long_readout'}
    all_checks=source.csv('results/CAUSAL_PREFIX_CHECKS.csv')
    retained=[r for r in all_checks if (r['test'] in ('Future GNSS change','Append-only prefix') and r['field'] in upstream)
              or 'factors' in r['test'] or 'context' in r['test']]
    require(len(retained)==180 and all(boolean(r['passed']) for r in retained),'Historical upstream causal checks differ')
    write_csv(run.out/'results/UPSTREAM_CAUSAL_CHECKS.csv',retained)
    summary=[]
    for role in ROLES:
        rr=[r for r in old if r['role']==role];cc=[r for r in retained if r['role']==role]
        summary.append(dict(role=role,windows=len({r['geometry_index'] for r in rr}),scale_checks=len(rr),
            max_unfloored_scale_change=max(float(r['unfloored_scale_absolute_change']) for r in rr),
            max_final_scale_change=max(float(r['final_scale_absolute_change']) for r in rr),causal_field_checks=len(cc),
            new_detector_replay=False,causal_scope='Verified saved upstream checks only; no new r=2 alarm causality claim'))
    write_csv(run.out/'results/PME_VALIDATION_SUMMARY.csv',summary)
    table(run.out,'PME_VALIDATION_SUMMARY','Fixed-design scale protection and saved upstream causal checks.',
          ['Partition','Windows','Scale checks','Max protected raw difference','Max protected final difference','Upstream checks'],
          [[r['role'],r['windows'],'252/252','%.3g'%r['max_unfloored_scale_change'],'%.3g'%r['max_final_scale_change'],'90/90'] for r in summary])
    from .plots import draw_fixed_design
    draw_fixed_design(old,run.out)
    run.checks.update(fixed_design_checks_recomputed=len(computed),new_detector_replay=False,source_decision_setting_not_relabelled_as_r2=True,
                      downstream_alarm_causality_retested=False,scope='Scale and upstream evidence checks are independent of confirmation count')
    run.log.info('504 matrix interventions recomputed; saved upstream checks 90/90 per role. No new alarm replay in this mode.')

def actual(run):
    # These are the existing physical, readout and GSD modules; no surrogate detector.
    from . import pme_helpers as h
    from src.experiments import mechanism_validation_io as io
    from src.experiments import computational_cost as audit
    from src.experiments import gsd_comparable_cost as cost
    from src.training.calibrate import load_frozen
    from src.data.operational_loader import load_rtk
    from src.detection import gsd
    root=run.root
    bindings=js(root/'configs/experiments/supplementary_r2_module_binding.json');allowed={r['path']:(r['original_sha256'],r['instrumented_sha256']) for r in bindings}
    identity={}
    for name,expected in audit.CORE_HASHES.items():
        if name.startswith('src/independent/'):continue
        value=sha(root/name)
        require(value==expected or (name in allowed and allowed[name][0]==expected and value==allowed[name][1]),'Unreviewed numerical source change: '+name)
        identity[name]=value
    require(sha(root/'src/evidence/mechanism.py')==h.MECHANISM_SHA,'Fixed-design helper source differs')
    json_out(run.out/'audit/METHOD_SOURCE_IDENTITY.json',identity)
    parents={k:io.Parent(root,pin,run.log) for k,pin in io.PINS.items()};F,L,A,B=(parents[k] for k in ('foundation','learning','backbone','B'))
    calibration=B.json('calibration/FROZEN_BEFORE_EVALUATION.json')
    require(calibration['parameters']==PARAMS and calibration['normal_FIT_only'],'Frozen r=2 calibration differs')
    model=calibration['models']['PROTECTED'];unused,nets=load_frozen(root,audit.PAYLOAD)
    json_out(run.out/'calibration/R2_MODEL_FROZEN.json',model)
    json_out(run.out/'protocol/REGISTERED_CHECKS.json',dict(h.PROTOCOL,parameters=PARAMS,source='Final B normal-FIT guards; original frozen readouts'))
    allrows=[];allwindows=[];checks=[]
    for role in F.csv('foundation/role_support.csv'):
        if role['role'] not in ROLES:continue
        rid=role['role_id'];g=load_rtk(F.file('foundation/operational/RTK/normal/'+rid+'.npz'))
        factor=F.arrays('foundation/factors/'+rid+'__1s.npz');context=F.arrays('foundation/context/'+rid+'.npz')
        baseline,geometry=h.infer(g,factor,context,model,nets)
        prep=cost.prepare(L,A,role['role'],model)
        inputs={k:v if k=='time_ns' else v[:1] for k,v in prep['inputs'].items()}
        canonical=gsd.run(prep['short_time'],inputs['time_ns'],inputs,prep['long_readout'][:1],prep['short_readout'][:1],prep['bins'][:1],model,persistence_count=2)
        cc=audit.check_trace(baseline,canonical)
        packed=B.arrays('decisions/'+role['role']+'/PME_GSD_FULL.npz');shape=tuple(int(v) for v in packed['shape'])
        require(np.array_equal(baseline['time_ns'],packed['time_ns']),'Accepted r=2 normal clock differs')
        for key in ('alarm','available'):
            accepted=np.unpackbits(packed[key+'_bits'],axis=1,count=shape[1],bitorder='little')[:1].astype(bool)
            require(np.array_equal(accepted,baseline[key]),'Accepted r=2 normal stream differs: '+key)
        checks.extend(dict(role=role['role'],test='Accepted r=2 normal replay',cut_time_ns=int(g['time_ns'][-1]),**r) for r in cc)
        rows,windows=h.mechanism_rows(g,geometry,model,role['role'],run.out)
        allrows.extend(rows);allwindows.extend(windows)
        for fraction in h.CUT_FRACTIONS:
            count=int(np.floor((len(g['time_ns'])-1)*fraction))+1;cut=int(g['time_ns'][count-1])
            changed=h.alter_future_gnss(g,count)
            future,_=h.infer(changed,factor,context,model,nets)
            prefix,_=h.infer(h.prefix_rows(g,count),h.prefix_rows(factor,count),h.prefix_rows(context,count),model,nets)
            for label,candidate in [('Future GNSS change',future),('Append-only prefix',prefix)]:
                rr=h.compare_prefix(baseline,candidate,cut);require(all(r['passed'] for r in rr),'r=2 causal prefix differs')
                checks.extend(dict(role=role['role'],test=label,cut_time_ns=cut,**r) for r in rr)
                run.log.info('%s | %s at %.0f%%: %d/%d fields pass',role['role'],label,100*fraction,len(rr),len(rr))
        checks.extend(h.native_causality(root,F,role,g,factor,context,run.out,run.log.info))
        del prep,canonical,baseline
    require(len(allrows)==504 and all(r['passed'] for r in allrows) and all(r['passed'] for r in checks),'Mechanism/causal check failed')
    write_csv(run.out/'results/F5_DECLARED_SPAN_INTERVENTIONS.csv',allrows)
    write_csv(run.out/'results/CAUSAL_PREFIX_CHECKS.csv',checks);write_csv(run.out/'audit/FIXED_WINDOW_MANIFEST.csv',allwindows)
    h.figure(allrows,run.out);summary=h.tables(allrows,checks,run.out)
    table(run.out,'PME_VALIDATION_SUMMARY','Fixed-design protection and full r=2 causal replay checks.',
          ['Partition','Windows','Scale checks','Max protected raw difference','Max protected final difference','Causal field checks'],
          [[r['role'],r['windows'],str(r['interventions'])+'/252','%.3g'%r['max_unfloored_scale_change'],
            '%.3g'%r['max_final_scale_change'],str(r['causal_field_checks'])+'/'+str(r['causal_field_checks'])] for r in summary])
    json_out(run.out/'audit/ACCEPTED_PARENT_BINDINGS.json',{k:p.record() for k,p in parents.items()})
    run.checks.update(full_r2_normal_history_regression_passed=True,fixed_design_interventions=504,
                      full_r2_downstream_causal_checks_retested=True,total_causal_field_comparisons=len(checks),
                      no_fitting_or_parameter_selection=True)

def run(root,args):
    mode='SAVED_R_INDEPENDENT_SCALE_AND_UPSTREAM_ANALYSIS' if args.saved_analysis else 'ACTUAL_R2_PHYSICAL_AND_CAUSAL_REPLAY'
    with Run(root,'pme',mode) as job:
        if args.saved_analysis:saved(job,locate(root,'TEX-CUP_PME_MECHANISM_AND_CAUSAL_VALIDITY_*',args.source,r2=False))
        else:
            require(args.source is None,'--source is for saved analysis; full replay uses accepted frozen parents')
            actual(job)
    return 0
