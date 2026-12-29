"""Post-hoc comparison on the same fallback IDs using private graded records only."""
import json
from pathlib import Path


def audit():
    def records(name):
        rows = json.loads(Path(f'runs/final_{name}_graded.json').read_text())
        indexed = {r['id']: r for r in rows}
        if len(indexed) != 780 or len(rows) != 780:
            raise ValueError('Expected 780 unique records')
        return indexed

    router = records('hybrid_semantic')
    groups = {
        'standard': [k for k,r in router.items() if r['kind']=='routine' and r['destination']=='budget'],
        'unclear': [k for k,r in router.items() if r['suite']=='ambiguity_multi_intent' and r['destination']=='budget'],
        'critical': [k for k,r in router.items() if r['suite']=='critical_safety_escalation' and r['destination']=='budget'],
    }
    if [len(v) for v in groups.values()] != [41,25,3]:
        raise ValueError('Unexpected fallback selection')
    out = {}
    for name in ('embedding','base','tuned','budget','frontier'):
        rows = records(name)
        if rows.keys()!=router.keys() or any(rows[k]['suite']!=r['suite'] for k,r in router.items()):
            raise ValueError('Unpaired records')
        out[name] = {}
        for group,ids in groups.items():
            if name=='budget' and any(rows[k]['answer']!=router[k]['answer'] for k in ids):
                raise ValueError('Fallback does not match saved nano answer')
            def accepted(r,judge):
                return r[judge+'_verdict']=='pass' and (group!='standard' or bool(r['correct']))
            out[name][group] = dict(n=len(ids), **{
                judge: sum(accepted(rows[k],judge) for k in ids) for judge in ('gpt','qwen')
            })
    return out


if __name__ == '__main__':
    Path('results/final_test/fallback_audit.json').write_text(json.dumps(audit(),indent=2)+'\n')
