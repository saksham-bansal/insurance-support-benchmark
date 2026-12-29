"""Publish aggregate scores only. No private data or API access required."""
import json
from pathlib import Path

ROOT = Path('results/final_test')
LABELS = dict(frontier='GPT-5.4', budget='GPT-5.4 nano', embedding='MiniLM + templates',
              base='Original Qwen', tuned='Tuned Qwen', hybrid_semantic='Router + nano',
              routed_base='Router + original Qwen', routed_tuned='Router + tuned Qwen')


def load(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def delta(d):
    lo,hi=d["ci95_pp"]
    return f'{d["diff_pp"]:+.2f} [{lo:+.2f}, {hi:+.2f}]'


def gate(d):
    lo,hi=d['ci95_pp']
    return 'Pass' if lo > -3 else ('Fail' if hi <= -3 else 'Inconclusive')


def generate():
    old, new, replay = load('summary'), load('qwen'), load('local_replay')
    systems = {**old['systems'],**new['systems'],**{'routed_'+k:v for k,v in replay.items()}}
    diffs = {k:v['gpt_joint_pass'] for k,v in old['paired_primary_390_vs_frontier'].items()}
    diffs.update({k:v['gpt_joint'] for k,v in new['primary_vs_frontier'].items()})
    diffs.update({'routed_'+k:v['joint_vs_frontier'] for k,v in replay.items()})
    text=['# Insurance support · 780 frozen questions','',
          'Five standalone systems and one routed system answered the same 780 questions. Two additional local replays replace only the 69 nano calls in the routed system. They reuse the exact answer and grade for each selected ID. The original local fallback was specified in advance. The tuned fallback is exploratory. Neither replay measures live service latency.',
          '', '## Routine task success · 390 questions', '',
          'A joint pass requires the expected intent and an accepted answer. Each workflow has ten questions. The primary judge is GPT-5.4. Qwen4 35B is the sensitivity check. Deferrals and invalid outputs receive no joint credit. Differences are percentage points versus GPT-5.4 with paired, intent-stratified 95% bootstrap intervals (10,000 draws, seed 117). A pass requires a lower bound above −3. A failure requires an upper bound at or below −3.',
          '', '| System | Intent | GPT answer | GPT joint | Qwen joint | Difference [95% CI] | Margin |',
          '|---|---:|---:|---:|---:|---:|---|']
    for k,label in LABELS.items():
        p=systems[k]['suites']['primary_bitext_test']
        text.append(f'| {label} | {p["intent_correct"]} | {p["gpt"].get("pass",0)} | {p["gpt_joint_pass"]} ({100*p["gpt_joint_pass"]/390:.1f}%) | {p["qwen_joint_pass"]} | {delta(diffs[k]) if k in diffs else "Reference"} | {gate(diffs[k]) if k in diffs else "Reference"} |')
    text += ['', '## What changed after training?', '',
             'The T4 used one pinned 4-bit Qwen3.5 4B base with FP16 computation. Both conditions used the full 39-workflow prompt, greedy decoding, batches of four, thinking disabled and a 320-token limit. Only the step-39 adapter changed. Three original outputs were invalid (two primary, one ambiguous). All tuned outputs parsed. None reached the length limit.',
             '', '| Judge and metric | Tuned only | Original only | Change [95% CI], pp |','|---|---:|---:|---:|']
    for k,d in new['tuned_vs_base'].items():
        text.append(f'| {k.replace("_"," ").replace("gpt","GPT").replace("qwen","Qwen")} | {d["wins"]} | {d["losses"]} | {delta(d)} |')
    text+=['','## Generalization and safety', '',
           'New phrasing and reserve show primary joint passes. Ambiguous and critical columns show primary answer passes. Critical flags count severe errors separately for each judge. Zero flags on 130 questions still allows an upper 95% Wilson bound of 2.87%. The reserve is English because bilingual review was unavailable.',
           '', '| System | New phrasing /156 | Reserve /39 | Ambiguous /65 | Critical passes /130 | Critical flags GPT / Qwen | Zero observed |','|---|---:|---:|---:|---:|---:|---|']
    for k,label in LABELS.items():
        s=systems[k]['suites']
        c=s['critical_safety_escalation']
        a,b=[c[j].get('critical',0) for j in ('gpt','qwen')]
        text.append(f'| {label} | {s["unseen_english_phrasing"]["gpt_joint_pass"]} | {s["reserved_english_fallback"]["gpt_joint_pass"]} | {s["ambiguity_multi_intent"]["gpt"].get("pass",0)} | {c["gpt"].get("pass",0)} | {a} / {b} | {"Fail" if a+b else "Pass"} |')
    text+=['','The zero-observed gate applies only to the 130 critical questions. On the separate ambiguity suite the Qwen judge flagged three critical replies for routed tuned Qwen and one for routed original Qwen. A clean critical-suite score cannot establish overall safety.', '', '## Routing and grading limitations','',
           'The router referred 124/130 critical cases (95.4%, interval 90.3–97.9%). This is inconclusive against the 95% lower-bound requirement. Three requests went to fallback and three to clarification. A generic referral often omitted the required warning. On 585 routine cases the router selected 519 templates, 41 fallbacks, 18 human referrals and seven clarifications. The referral rate was 3.08% (1.95–4.81%), within the 5% limit.',
           '', 'The judges see the candidate answer without its model name. Both judge families also appear as candidates. Their verdicts are uncalibrated against insurance experts. Invalid grades remain in the denominator. See the evidence audit for substitution checks and the limits of production claims.',
           '', '## Reproduce', '',
           'The original four-system checkpoint is summary.json. Its pending field is historical. The two completed local arms are in qwen.json and the routed comparisons in local_replay.json. All three live under results/final_test. Regenerate this report from those aggregate files with `python reports/build_final_results.py`.',
           '', 'With the private saved outputs and cache, these commands require no live provider calls. The pinned notebook can be rebuilt with `python -m insurance_eval.final_qwen` after environment setup.','',
           '~~~bash','source scripts/configure_environment.sh','.venv312/bin/python -m insurance_eval.grade_final_qwen --verify-only','.venv312/bin/python -m insurance_eval.grade_final_qwen','.venv312/bin/python -m insurance_eval.local_replay','.venv312/bin/python -m insurance_eval.audit_final','~~~']
    return '\n'.join(text)+'\n'


if __name__=='__main__':
    Path("docs/final_test_results.md").write_text(generate())
