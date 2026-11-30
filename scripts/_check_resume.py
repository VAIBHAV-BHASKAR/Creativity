import json, sys
from pathlib import Path
sys.path.insert(0, '.')

with open('pilot_outputs/20260307_154617/pilot_report.json', 'r', encoding='utf-8') as f:
    report = json.load(f)

t1_raw = report['task1']['raw']
t2_raw = report['task2']['raw']
t3_raw = report['task3']['raw']

print(f'Task 1: {len(t1_raw)}/234 entries')
print(f'Task 2: {len(t2_raw)}/234 entries')
print(f'Task 3: {len(t3_raw)}/234 entries')

from src.loader import load_all
data = load_all()
all_v_ids = [v.vignette_id for v in data.task1_vignettes]
all_p_ids = [p.problem_id for p in data.task2_problems]
conds = ['zero_shot', 'instructed', 'few_shot']

t1_combos = set((r['vignette_id'], r['condition']) for r in t1_raw)
t2_combos = set((r['problem_id'], r['condition']) for r in t2_raw)

missing_t1 = [(v,c) for v in all_v_ids for c in conds if (v,c) not in t1_combos]
missing_t2 = [(p,c) for p in all_p_ids for c in conds if (p,c) not in t2_combos]

if missing_t1:
    print(f'STILL MISSING T1: {len(missing_t1)}')
    for v,c in missing_t1:
        print(f'  {v} / {c}')
else:
    print('Task 1: COMPLETE - all 234 entries present')

if missing_t2:
    print(f'STILL MISSING T2: {len(missing_t2)}')
    for v,c in missing_t2:
        print(f'  {v} / {c}')
else:
    print('Task 2: COMPLETE - all 234 entries present')

print()
s = report['summary']['openai/gpt-4o-mini']
print('Updated scores:')
print(f"  T1 F1:          {s['task1_f1']:.3f}")
print(f"  T2 Mapping:     {s['task2_structural_mapping']:.3f}")
print(f"  T2 Alignment:   {s['task2_gold_alignment']:.3f}")
print(f"  T3 Pass Rate:   {s['task3_pass_rate']:.3f}")
print(f"  T3 Specificity: {s['task3_specificity']:.3f}")
