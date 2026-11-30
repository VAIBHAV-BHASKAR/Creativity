from pathlib import Path
for model in ['gpt-4o-mini', 'gpt-4.1-mini', 'o3-mini', 'gpt-4.1']:
    base = Path(f'pilot_outputs/20260307_154617/openai/{model}')
    if base.exists():
        total = len(list(base.rglob('*.json')))
        status = "COMPLETE" if total >= 702 else f"INCOMPLETE ({702-total} left)"
        print(f'{model:15s}: {total}/702  {status}')
    else:
        print(f'{model:15s}: NOT STARTED')
