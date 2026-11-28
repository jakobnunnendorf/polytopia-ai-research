"""Probe Lean plus the fitted value (value-model.json) at each swept weight: candidates/value-<w>/model.json."""
import copy, json, os, sys

here = os.path.dirname(os.path.abspath(__file__))
base = json.load(open(os.path.join(here, '../../models/greedy-full-probe-perf-r15-lean/model.json')))
vm = json.load(open(os.path.join(here, 'value-model.json')))
weights = [float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else '0.0125,0.025,0.05,0.1,0.2').split(',')]
for w in weights:
    m = copy.deepcopy(base)
    m['id'] = f'rl-38-value-{w:g}'
    m['name'] = f'Probe Lean + value {w:g}'
    m['full']['value'] = w
    m['full']['valueModel'] = {'features': vm['features'], 'weights': vm['weights']}
    m.pop('training', None)
    m['note'] = f'experiment 38 candidate: greedy-full-probe-perf-r15-lean with full.value = {w:g} and the value of value-model.json'
    d = os.path.join(here, 'candidates', f'value-{w:g}')
    os.makedirs(d, exist_ok=True)
    json.dump(m, open(os.path.join(d, 'model.json'), 'w'), indent=1)
    print(d)
