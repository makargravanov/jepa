"""Validate proposals from the research agents in an interactive Codex session."""

import json

from .formula import PENALTIES, canonical


def _object(**fields):
    return dict(type='object', properties=fields, required=list(fields), additionalProperties=False)


TERM = _object(a=dict(type='string', enum=list(PENALTIES)),
               b=dict(type='string', enum=['unit', *PENALTIES]), weight=dict(type='number'))
CANDIDATE = _object(terms=dict(type='array', items=TERM), rationale=dict(type='string'))
SCHEMA = _object(candidates=dict(type='array', items=CANDIDATE))


def parse(raw, batch):
    data = json.loads(raw)
    if not isinstance(data, dict) or data.keys() != {'candidates'}:
        raise ValueError('expected candidates object')
    rows = data['candidates']
    if not isinstance(rows, list) or len(rows) != batch:
        raise ValueError(f'expected {batch} candidates')
    proposals = []
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {'terms', 'rationale'}:
            raise ValueError('expected terms and rationale')
        reason = row['rationale']
        if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 300:
            raise ValueError('invalid rationale')
        proposals.append((canonical(row['terms']), reason.strip()))
    return proposals
