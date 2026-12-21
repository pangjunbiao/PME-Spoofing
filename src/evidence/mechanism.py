"""F5 fixed-design declared-span check; this is not a detector performance test."""
import numpy as np
import hashlib,json
from pathlib import Path
from src.evidence.pme import position_matrix,smallest_eigenvector

def scale_measurement(B,w,floor):
    residual=B-w['noise_Q']@(w['noise_Q'].T@B)
    H=residual.T@residual
    value,xi=smallest_eigenvector(H)
    value=float(value);raw=float(np.sqrt(value/w['noise_divisor']))
    normal=B-w['Q0']@(w['Q0'].T@B)
    energy,_=smallest_eigenvector(normal.T@normal)
    ordinary=float(np.sqrt(float(energy)/max(1,w['normal_rows']-3)))
    return residual,dict(protected_residual_norm=float(np.linalg.norm(residual)),J_perp=value,
       unfloored_protected_scale=raw,scale_floor=float(floor),final_scale=max(raw,float(floor)),ordinary_scale=ordinary)

def design_hash(w):
    h=hashlib.sha256()
    for k in ('indices','directions','weights','G','design','noise_Q'):
        a=np.asarray(w[k]);h.update(k.encode());h.update(str((a.dtype.str,a.shape)).encode());h.update(a.tobytes())
    h.update(json.dumps({k:w[k] for k in ('motion_bin','noise_divisor','noise_rank','normal_rows')},sort_keys=True).encode());return h.hexdigest()

def declared_span_check(positions,times,geometry,floors,role,artifact_directory=None):
    if not geometry:raise ValueError('F5 requires supported geometry')
    chosen=np.unique(np.linspace(0,len(geometry)-1,min(9,len(geometry))).astype(int));rows=[]
    K=np.array([[.3,.2],[.2,-.3]])
    for index in chosen:
        w=geometry[index];B=position_matrix(positions,times,w)[0]
        floor=float(floors['by_motion_bin'][w['motion_bin']]);r0,before=scale_measurement(B,w,floor)
        digest=design_hash(w);sv=np.linalg.svd(np.concatenate([w['design'][0,:,:2]]+list(w['G']),axis=1),compute_uv=False)
        active=sv[sv>sv[0]*1e-9];condition=float(active[0]/active[-1]) if len(active) else None
        for j in sorted(set((0,len(w['G'])//2,len(w['G'])-1))):
            change=w['G'][j]@K;r1,after=scale_measurement(B+change,w,floor)
            error=float(np.max(np.abs(r1-r0)));bound=2e-8*max(1.,float(np.max(abs(B))),float(np.max(abs(change))))
            row=dict(role=role,output_time_ns=int(times[w['k']]),template=j,noise_rank=w['noise_rank'],
                residual_divisor=w['noise_divisor'],motion_bin=w['motion_bin'],
                projected_matrix_max_difference=error,numeric_tolerance=bound,
                context_timing_quality_geometry_fixed=True,passed=error<=bound)
            row.update({k+'_before':v for k,v in before.items()});row.update({k+'_after':v for k,v in after.items()})
            row['final_scale_absolute_difference']=abs(after['final_scale']-before['final_scale'])
            row['unfloored_scale_absolute_difference']=abs(after['unfloored_protected_scale']-before['unfloored_protected_scale'])
            row.update(fixed_design_hash_before=digest,fixed_design_hash_after=design_hash(w),fixed_design_hash_match=digest==design_hash(w),
                effective_design_condition=condition,projection_relative_difference=float(np.linalg.norm(r1-r0)/max(1e-12,float(np.linalg.norm(r0)))),
                declared_span_projection_residual=float(np.linalg.norm(change-w['noise_Q']@(w['noise_Q'].T@change))),
                constant_FIT_scale_before=floor,constant_FIT_scale_after=floor,global_constant_FIT_scale_before=float(floors['overall']),global_constant_FIT_scale_after=float(floors['overall']),ordinary_final_scale_before=max(floor,before['ordinary_scale']),ordinary_final_scale_after=max(floor,after['ordinary_scale']))
            row['passed']=bool(row['passed'] and row['fixed_design_hash_match'])
            if artifact_directory is not None:
                folder=Path(artifact_directory);folder.mkdir(parents=True,exist_ok=True);name='window_%04d_template_%02d.npz'%(index,j)
                np.savez_compressed(folder/name,B_before=B,B_after=B+change,projected_before=r0,projected_after=r1,noise_basis=w['noise_Q'],normal_design=w['design'][0,:,:2],drift_bank=w['G'],injection_coefficients=K,singular_values=sv,weights=w['weights'],directions=w['directions'],indices=w['indices'])
                row['matrix_artifact']=name
            rows.append(row)
    return rows
