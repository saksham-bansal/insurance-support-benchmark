"""Read the memo's accessible tables and verify the plotted values against saved results."""
import json
from pathlib import Path


def read(name):
    return json.loads(Path('results',name+'.json').read_text())


def chart(block):
    rows = [[x.strip() for x in line.strip('|').split('|')]
            for line in block.splitlines() if not line.startswith('|---')]
    heading, measure = rows[0]
    labels, values = zip(*rows[1:])
    nums = [int(x.strip('$').replace(',','')) for x in values]
    final = read('final_test/summary')
    qwen = read('final_test/qwen')
    systems = [qwen['systems'][arm]['suites'] for arm in ('base','tuned')]
    systems.extend(final['systems'][k]['suites'] for k in ('budget','frontier'))
    if measure.endswith('390'):
        expected = [x['primary_bitext_test']['gpt_joint_pass'] for x in systems]
        if len(nums)==5:
            expected.append(final['systems']['embedding']['suites']['primary_bitext_test']['gpt_joint_pass'])
        maximum = 390
    elif measure.endswith('65'):
        expected = [x['ambiguity_multi_intent']['gpt']['pass'] for x in systems]
        maximum = 65
    elif measure.endswith('585'):
        mix = final['semantic_router_780']['routine_destinations']
        expected = [mix[k] for k in ('embedding','budget','human','clarify')]
        maximum = sum(expected)
    else:
        data = read('serving/final_costs')
        costs = next(r['costs'] for r in data['scenarios'] if r['batch']==4 and r['calls']==10**6)
        speed = read('serving/t4_summary')['measurements']['tuned_4']['rps']
        from math import ceil
        flat = ceil(1e6/(speed*730*3600*.7))*365
        expected = [round(costs[0]['usd']),round(costs[1]['usd']),flat,costs[7]['usd'],costs[5]['usd'],round(costs[2]['usd'])]
        maximum = 6000
    if nums != expected:
        raise ValueError(f'Check {heading}: {nums} vs {expected}')
    palette = ['#8991a0','#3d4aa0','#ae5226','#117566','#6b4384'] if maximum in (390,65) else (
        ['#3d4aa0','#117566','#a65c24','#778297'] if maximum==585
        else ['#117566','#ae5226','#8991a0','#8991a0','#3d4aa0','#ae5226'])
    return measure, list(zip(labels,values,[n/maximum for n in nums],palette))


def comparison(block):
    """Validate printed cells against the saved same-ID replay or serving results."""
    rows = [[x.strip() for x in line.strip('|').split('|')]
            for line in block.splitlines() if not line.startswith('|---')]
    if len(rows[0]) == 3:
        data = read('final_test/fallback_audit')
        expected = [[data[name][g]['gpt'] for g in ('standard','unclear')]
                    for name in ('embedding','base','tuned','budget','frontier')]
    else:
        costs = {s['calls']:s['costs'] for s in read('serving/final_costs')['scenarios']
                 if s['batch']==4}
        expected = [[costs[n][idx][key] for n in (10000,100000,1000000,10000000)]
                    for idx,key in [(0,'usd'),(1,'usd'),(3,'usd'),(2,'usd'),(5,'usd'),(5,'gpus'),(7,'usd')]]
    actual = [[float(v.replace('$','').replace(',','')) for v in row[1:]] for row in rows[1:]]
    if actual != [[round(v,2 if i==0 or v<10 else 0) for i,v in enumerate(row)] for row in expected]:
        raise ValueError(f'Check table {actual} vs {expected}')
    return rows


def architecture(block):
    top,build,bridge,bottom,serve,options = block.splitlines()[1:-1]
    return (top,build.split('   >   '),bridge.split('   |   '),bottom,
            serve.split('   >   '),options.split('   |   '))
