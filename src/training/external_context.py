"""Same-architecture IMU context fitting on external normal calibration only."""
import numpy as np
from src.data.urbannav_reference import exact_reference
from src.imu.context import features,predict_forest


def export_forest(estimator):
    trees=estimator.estimators_;width=max(e.tree_.node_count for e in trees)
    model=dict(left=np.full((len(trees),width),-1,np.int32),right=np.full((len(trees),width),-1,np.int32),
        feature=np.zeros((len(trees),width),np.int32),threshold=np.zeros((len(trees),width)),
        probability=np.zeros((len(trees),width)),max_depth=np.array(8,np.int32))
    positive=int(np.flatnonzero(np.asarray(estimator.classes_)==True)[0])
    for i,tree in enumerate(trees):
        v=tree.tree_;n=v.node_count
        model['left'][i,:n]=v.children_left;model['right'][i,:n]=v.children_right
        model['feature'][i,:n]=np.maximum(v.feature,0);model['threshold'][i,:n]=v.threshold
        values=v.value[:,0,:]
        model['probability'][i,:n]=values[:,positive]/values.sum(axis=1)
    return model


def fit_external_context(factors,reference,fit_cutoff_ns,quality_codes,role):
    if role!='CALIBRATION_ONLY':raise ValueError('Context fitting requires the external calibration role')
    from sklearn.ensemble import ExtraTreesClassifier
    import sklearn
    X,support=features(factors);ref,exact=exact_reference(reference,factors['time_ns'])
    speed=np.linalg.norm(ref['velocity_body_mps'][:,:2],axis=1)
    labels=speed<.15;labelled=exact&np.isin(ref['quality'],quality_codes)&((speed<.15)|(speed>1.))
    fit=support&labelled&(factors['time_ns']<int(fit_cutoff_ns))
    check=support&labelled&(factors['time_ns']>=int(fit_cutoff_ns))
    counts=[int(np.sum(fit&(labels==value))) for value in (False,True)]
    if min(counts)<16:
        raise ValueError('Insufficient labelled moving/low-motion calibration examples; architecture and class cuts were not relaxed')
    estimator=ExtraTreesClassifier(n_estimators=200,max_depth=8,min_samples_leaf=8,
        n_jobs=2,random_state=712,class_weight='balanced')
    estimator.fit(X[fit],labels[fit]);model=export_forest(estimator)
    predicted=predict_forest(X,model);expected=estimator.predict_proba(X)[:,int(np.flatnonzero(estimator.classes_==True)[0])]
    difference=float(np.max(np.abs(predicted-expected)))
    if difference>1e-12:raise ValueError('Exported context inference differs from the fitted forest')
    def metrics(mask):
        decision=predicted>.95
        tp=int(np.sum(mask&labels&decision));fp=int(np.sum(mask&~labels&decision))
        fn=int(np.sum(mask&labels&~decision));tn=int(np.sum(mask&~labels&~decision))
        return dict(rows=int(mask.sum()),low_motion_labels=int(np.sum(mask&labels)),
            moving_labels=int(np.sum(mask&~labels)),TP=tp,FP=fp,FN=fn,TN=tn,
            precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None)
    metadata=dict(model='ExtraTrees IMU-only low-motion SCORE',role=role,
        sklearn_version=sklearn.__version__,n_estimators=200,max_depth=8,min_samples_leaf=8,
        class_weight='balanced',random_state=712,feature_dimensions=80,
        fit_cutoff_ns=int(fit_cutoff_ns),fit_first_ns=int(factors['time_ns'][fit][0]),
        fit_last_ns=int(factors['time_ns'][fit][-1]),fit=metrics(fit),check=metrics(check),
        low_motion_cutoff=.95,class_cuts=dict(low_motion_below_mps=.15,moving_above_mps=1.),
        GNSS_positions_as_predictor_inputs=False,reference_position_used=False,
        reference_speed_used_only_as_offline_label=True,held_reference_used=False,
        held_results_used_for_fitting_or_selection=False,export_max_absolute_difference=difference,
        interpretation='Normal-calibrated transfer of the existing context-model architecture, not zero-shot transfer or a new neural component.')
    return model,metadata,dict(time_ns=factors['time_ns'],supported=support,labelled=labelled,
        fit=fit,check=check,reference_low_motion=labels,context_score=predicted)
