"""Offline evaluation metadata. Never imported by operational evidence/state modules."""
from src.data.texcup import read_csv

def load_labels(foundation):
    cases=read_csv(foundation/'offline_only/case_manifest.csv')
    deadlines={}
    for r in read_csv(foundation/'offline_only/case_deadlines.csv'):
        deadlines[(r['case_id'],int(float(r['error_budget_m'])))]=int(r['deadline_ns'])
    return cases,deadlines
