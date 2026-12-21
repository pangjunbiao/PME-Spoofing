"""Verified, frozen reference calibration; no silent refitting."""
import hashlib
import numpy as np
from src.data.texcup import require

FORCE_MEMBER='models_and_receiver_sources/frozen_module1/FROZEN_FACTOR_MODEL.json'
CONTEXT_MEMBER='models_and_receiver_sources/frozen_motion_prior/FROZEN_MOTION_PRIOR.npz'


def frozen_calibration(evidence, expected):
    require(hashlib.sha256(evidence.zip.read(FORCE_MEMBER)).hexdigest()==expected['force_model_sha256'],
            'Frozen force model identity changed')
    require(hashlib.sha256(evidence.zip.read(CONTEXT_MEMBER)).hexdigest()==expected['context_model_sha256'],
            'Frozen context model identity changed')
    all_force=evidence.json(FORCE_MEMBER); force=all_force['CALIBRATED_FACTOR']
    require(np.asarray(force['bias']).shape==(3,) and np.isfinite(force['bias']).all(), 'Invalid effective force correction')
    require(np.linalg.eigvalsh(np.asarray(force['cov'])).min()>0 and force['quantile']>0, 'Invalid empirical region shape')
    context=evidence.npz(CONTEXT_MEMBER)
    meta=evidence.json('models_and_receiver_sources/frozen_motion_prior/MOTION_PRIOR_TRAINING.json')
    require(meta['feature_dimensions']==80 and not meta['validation_reference_used']
            and not meta['GNSS_positions_or_velocities_as_predictor_inputs'], 'Context training boundary differs')
    return all_force, context, meta
