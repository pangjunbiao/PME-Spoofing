"""Event serialization; no labels are required to emit events."""
import numpy as np

def events(role,ids,result):
    rows=[]
    for i,k in zip(*np.nonzero(result['alarm'])):
        rows.append(dict(role=role,stream_id=str(ids[i]),alarm_time_ns=int(result['time_ns'][k])))
    return rows
