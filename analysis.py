"""Recompute the paper review from the displayed decimal scores. Python 3.9+.
No network, third-party libraries, training or model inference required.
"""
import csv
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
TASKS = 'MMLU ARC-C HellaSwag TruthfulQA GSM8K HumanEval MBPP JA_LB C-Eval'.split()


def read(table):
    with (ROOT/'data'/f'table{table}.csv').open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            for k in TASKS + ['reported_avg']:
                row[k] = D(row[k])
                assert 0 <= row[k] <= 100
            yield row


def macro(row, tasks=TASKS):
    # The Japanese column is already a mean of eight tasks and counts once.
    return mean(row[k] for k in tasks)


def nearest(value):
    return value.quantize(D('.01'), rounding=ROUND_HALF_UP)


def two_task(row, japanese_share):
    """Hypothetical policy for ranking existing models. It changes no parameter."""
    w = D(str(japanese_share))
    assert 0 <= w <= 1
    return w*row['JA_LB'] + (1-w)*row['GSM8K']


def main():
    t1, t2, t6 = [list(read(i)) for i in [1, 2, 6]]
    assert (len(t1), len(t2), len(t6)) == (28, 4, 11)
    assert all(nearest(macro(r)) == r['reported_avg'] for r in t1 + t6)
    print('Table 1 | difference of published averages, in points')
    for combo in ['Ja+Math', 'Ja+Code', 'Ja+Zh+Math']:
        rows = {r['method']:r for r in t1 if r['combination']==combo}
        assert len(rows) == 7
        mix, ratio, opt = [rows[m] for m in ['DataMix','Ratio retrain','OptiMer']]
        assert max(rows, key=lambda m: rows[m]['reported_avg']) == 'OptiMer'
        print(combo, 'vs equal', opt['reported_avg']-mix['reported_avg'],
              'vs retrain', opt['reported_avg']-ratio['reported_avg'])
        changes = {k:opt[k]-mix[k] for k in TASKS}
        print('  changes:', ', '.join(f'{k} {v:+.2f}' for k,v in changes.items()))
        print('  wins:',sum(v>0 for v in changes.values()), 'ties:',sum(v==0 for v in changes.values()))
        print('  without HumanEval:', nearest(mean(v for k,v in changes.items() if k!='HumanEval')))
        if combo=='Ja+Math':
            for pct in [30,50,70]:
                s = D(pct)/100
                print(f'  Japanese weight {pct}%, DataMix, OptiMer, gap:',
                      two_task(mix,s), two_task(opt,s), two_task(opt,s)-two_task(mix,s))
            print('  break-even share:',changes['GSM8K']/(changes['GSM8K']-changes['JA_LB']))
    print('Table 2 | objective, reported Avg., recomputed nine-column mean')
    for r in t2:
        print(r['objective'], r['reported_avg'], nearest(macro(r)))
    print('Table 6 | objective, best sampled IT coefficient, score')
    for metric in ['reported_avg','GSM8K','HumanEval','JA_LB']:
        best = max(t6,key=lambda r:r[metric])
        print(metric,best['alpha_IT'],best[metric])
    assert [D(r['alpha_IT']) for r in t6] == [D(i)/10 for i in range(11)]


if __name__=='__main__':
    main()
