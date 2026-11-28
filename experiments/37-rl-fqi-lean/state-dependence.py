"""Best level of a fit-fqi policy by turn and income third, over the states of a walk data set.

Usage: python3 state-dependence.py <policy-fqi.json> <walk.tsv> [rows]
The best level is the argmax over all levels with a model (not only the reachable ones), on the
first `rows` non-terminal rows (default 1,500,000, about 53k games) at turns 5, 12 and 20.
"""
import collections, json, sys

pol = json.load(open(sys.argv[1])); W = pol['weights']; names = pol['actionNames']
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 1_500_000

def phi(c, i, u, l, t):  # strategic::fqi_phi
    c, i, u, l, t = c / 3, i / 20, u / 12, l / 14, t / 20
    return [1, c, i, u, l, t, i * i, t * t, c * i, i * t, u * i]

rows = collections.defaultdict(list); n = 0
for line in open(sys.argv[2]):
    if line[0] in '#s': continue
    x = line.split('\t')
    if x[8] == '1': continue
    if int(x[1]) in (5, 12, 20): rows[int(x[1])].append(tuple(int(v) for v in x[2:7]))
    n += 1
    if n >= limit: break
for t in (5, 12, 20):
    r = sorted(rows[t], key=lambda s: s[1]); k = len(r)
    for lab, part in (('low', r[:k // 3]), ('mid', r[k // 3:2 * k // 3]), ('high', r[2 * k // 3:])):
        cnt = collections.Counter()
        for s in part:
            f = phi(*s)
            q = [(sum(a * b for a, b in zip(w, f)), j) for j, w in enumerate(W[t]) if w is not None]
            cnt[max(q)[1]] += 1
        inc = sum(s[1] for s in part) / len(part)
        print(f'turn {t:2d} {lab:4s} income {inc:5.1f}: ' + ', '.join(f'{names[j]} {100 * c / len(part):.0f}%' for j, c in sorted(cnt.items())))
