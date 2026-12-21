"""Declared cohort membership for offline reports."""
def member(case,cohort):
    if cohort=='ALL':return True
    return case['family']=='SMOOTH_RAMP' and float(case['nominal_plateau_rate_mps'])==({'weak':.05,'fast':.5}[cohort])
