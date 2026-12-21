"""Every registered control remains visible in every repetition."""
def specifications():
    rows=[dict(name='PME_GSD_MLP',group='PROPOSED',long='PROTECTED_MLP',short='PHYSICAL_MLP',policy='GSD')]
    for p in ('NO_ACCUMULATION','NO_SHORT','NO_LONG','NO_LONG_ASSISTANCE','NO_PERSISTENCE','NO_QUALITY_MODULATION','NO_CORROBORATION','NO_CONTEXT_RELAXATION'):
        rows.append(dict(name='GSD_'+p,group='GSD_ABLATION',long='PROTECTED_MLP',short='PHYSICAL_MLP',policy=p))
    for n,lp,sp in [('ORDINARY_SCALE_ONLY','ORDINARY_MLP','PHYSICAL_MLP'),('CONTEXT_FIXED_SCALE_ONLY','CONTEXT_FIXED_MLP','PHYSICAL_MLP'),('NO_SHORT_PHYSICS','PROTECTED_MLP','MAGNITUDE_MLP')]:rows.append(dict(name='PME_'+n,group='PME_ABLATION',long=lp,short=sp,policy='GSD'))
    for b in ('MLP','CFC'):
        for r,lp,sp in [('PROTECTED_PHYSICAL','PROTECTED','PHYSICAL_MLP'),('ORDINARY_MAGNITUDE','ORDINARY','MAGNITUDE_MLP')]:
            for p in ('STANDARD','GSD'):rows.append(dict(name='FACTORIAL_'+b+'_'+r+'_'+p,group='SAME_BACKBONE',long=lp+'_'+b,short=sp,policy=p,backbone=b,representation=r))
    for b in ('MLP','GRU','CFC'):rows.append(dict(name='STANDALONE_'+b+'_LONG',group='NEURAL_CONTROL',long='PROTECTED_'+b,short='PHYSICAL_MLP',policy='LONG_THRESHOLD'))
    for k in ('CUSUM','EWMA','SR','SINGLE'):
        for source in ('COMMON_PME','MATCHED_MLP'):rows.append(dict(name=source+'_'+k,group=source,long='PROTECTED_MLP',short='PHYSICAL_MLP',policy='STATISTICAL',kind=k,input=source))
    assert len(rows)==len({r['name'] for r in rows});return rows
