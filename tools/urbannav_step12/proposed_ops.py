"""Frozen paired-fit inference; no clean pair or attack annotation at runtime."""
from core import pme,readouts,short_physics
from gsd_filter import replay


def proposed_batch(g,f,c,positions,geometry,model,learned):
    raw=pme.score_positions(positions,g['time_ns'],geometry,model['scale_floors'])
    runtime,lt=pme.scheduled(raw,geometry,g['time_ns']);runtime['time_ns']=lt
    inp,lp=readouts.predict_long(learned['long'],runtime,model['normal_transform'])
    x,ok=short_physics.features(g,f,c,positions);sp=readouts.predict_short(learned['short'],x,ok)
    return replay(inp,runtime['motion_bin'],g['time_ns'],lp,sp,model,attenuate=True)
