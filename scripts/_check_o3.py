from pathlib import Path
base = Path('pilot_outputs/20260307_154617/openai/o3-mini')
if not base.exists():
    print('o3-mini folder does NOT exist yet')
else:
    total = len(list(base.rglob('*.json')))
    for task in ['task1', 'task2', 'task3']:
        td = base / task
        if td.exists():
            print(f'{task}: {len(list(td.rglob("*.json")))}')
        else:
            print(f'{task}: 0')
    print(f'Total: {total}/702')
    print('COMPLETE' if total >= 702 else f'INCOMPLETE ({702-total} left)')
