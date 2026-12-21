"""Optional training reproduction. This fits normal Medium IMU context only."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from core import context
from transfer import load_npz,adapt_factors,context_fit_mask,save_json,sha

PARAMETERS=dict(n_estimators=200,max_depth=8,min_samples_leaf=8,n_jobs=2,
                random_state=712,class_weight='balanced')

def train(step01,step02,destination):
    from sklearn.ensemble import ExtraTreesClassifier
    import sklearn
    step01,step02,destination=map(Path,(step01,step02,destination));destination.mkdir(parents=True,exist_ok=True)
    ref_path=step01/'prepared/Medium-Urban-1/offline_only/reference_navigation.csv'
    fields=['time_ns','velocity_body_x_mps','velocity_body_y_mps','valid']
    ref=pd.read_csv(ref_path,usecols=fields,dtype={'time_ns':'int64'})
    speed=np.hypot(ref.velocity_body_x_mps.to_numpy(),ref.velocity_body_y_mps.to_numpy())
    f0=load_npz(step02/'prepared/Medium-Urban-1/operational/imu_interval_factors.npz')
    f=adapt_factors(f0,np.eye(3));X,support=context.features(f)
    bounds=json.loads((step02/'calibration/medium_temporal_split.json').read_text())
    mask,y=context_fit_mask(f0,support,ref.time_ns.to_numpy(),speed,ref.valid.to_numpy(bool),bounds)
    if mask.sum()<60 or len(np.unique(y[mask]<.15))!=2:raise ValueError('Insufficient normal context training classes')
    estimator=ExtraTreesClassifier(**PARAMETERS).fit(X[mask],y[mask]<.15)
    trees=estimator.estimators_;width=max(t.tree_.node_count for t in trees)
    arrays=dict(left=np.full((200,width),-1,np.int32),right=np.full((200,width),-1,np.int32),
        feature=np.zeros((200,width),np.int32),threshold=np.zeros((200,width)),
        probability=np.zeros((200,width)),max_depth=np.array(8,np.int32))
    for i,e in enumerate(trees):
        t=e.tree_;n=t.node_count
        arrays['left'][i,:n]=t.children_left;arrays['right'][i,:n]=t.children_right
        arrays['feature'][i,:n]=np.maximum(t.feature,0);arrays['threshold'][i,:n]=t.threshold
        weights=t.value[:,0,:];arrays['probability'][i,:n]=weights[:,1]/weights.sum(1)
    exported=context.predict_forest(X,arrays);original=estimator.predict_proba(X)[:,1]
    error=float(np.max(np.abs(exported-original)))
    if error>1e-12:raise ValueError('Portable inference mismatch')
    np.savez_compressed(destination/'medium_context.npz',**arrays)
    # Exact FIT labels and input features are sufficient to reproduce training;
    # no Deep reference and no Medium check reference are included in this asset.
    np.savez_compressed(destination/'medium_context_training_inputs.npz',time_ns=f0['time_ns'][mask],
        features=X[mask],label_low_motion=(y[mask]<.15),reference_speed_mps=y[mask])
    meta=dict(parameters=PARAMETERS,sklearn_version=sklearn.__version__,fitting_rows=int(mask.sum()),
        low_motion_rows=int(np.sum(y[mask]<.15)),feature_dimensions=X.shape[1],
        first_training_ns=int(f0['time_ns'][mask][0]),last_training_ns=int(f0['time_ns'][mask][-1]),
        fit_bounds=bounds,portable_max_error=error,cutoff=.95,
        input_class_labels={'low_below_mps':.15,'moving_above_mps':1.},
        reference_fields=fields,reference_used_only_for_offline_training=True,
        source_reference_file_sha256=sha(ref_path),deep_reference_read=False,
        attack_labels_or_detection_results_used=False)
    save_json(destination/'medium_context_training.json',meta)
    return meta

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--step01-dir',required=True)
    p.add_argument('--step02-dir',required=True);p.add_argument('--destination',required=True)
    a=p.parse_args();print(json.dumps(train(a.step01_dir,a.step02_dir,a.destination),indent=2))
