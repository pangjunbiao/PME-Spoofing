"""Offline attack recipe math, matching the existing TEX-CUP smoothstep bank.

No positions, reference data or detector state enter these definitions.
This activity registers recipes only; it does not inject them into files.
"""
import numpy as np


def smooth_distance(age_s, transition_s):
    age = np.asarray(age_s, float); r = float(transition_s)
    if not np.isfinite(r) or r <= 0 or not np.isfinite(age).all():
        raise ValueError('Finite ages and positive rise duration required')
    x = np.clip(age / r, 0., 1.)
    value = r * (x**3 - .5*x**4)
    return np.where(age <= 0, 0., np.where(age >= r, age-r/2., value))


def distance(age_s, family, rate_mps, recipe):
    rate = float(rate_mps)
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError('Positive finite plateau rate required')
    if family == 'LINEAR_RAMP_CONTROL':
        value = np.maximum(np.asarray(age_s, float), 0.)
    elif family in ('SMOOTH_RAMP', 'SMOOTH_RATE_CHANGE'):
        value = smooth_distance(age_s, recipe['ramp_up_s'])
        if family == 'SMOOTH_RATE_CHANGE':
            value = value + (recipe['rate_change_multiplier']-1.)*smooth_distance(
                np.asarray(age_s, float)-recipe['rate_change_start_s'], recipe['rate_change_transition_s'])
    else:
        raise ValueError('Unknown attack family: '+str(family))
    return rate * value


def crossing_delay_s(budget_m, family, rate_mps, recipe):
    budget = float(budget_m)
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError('Positive finite error budget required')
    lo = 0.; hi = max(1., 2.*budget/float(rate_mps)+float(recipe['ramp_up_s']))
    if float(distance(hi, family, rate_mps, recipe)) < budget:
        raise ValueError('Attack recipe does not bracket the requested crossing')
    for _ in range(80):
        mid = (lo+hi)/2.
        if float(distance(mid, family, rate_mps, recipe)) < budget: lo = mid
        else: hi = mid
    return hi
