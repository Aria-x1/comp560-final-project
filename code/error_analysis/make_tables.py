"""Usage: python make_tables.py PATH_TO_HANDOFF/tables (writes beside script)."""
import csv
import sys
from pathlib import Path
from collections import Counter

out = Path(__file__).resolve().parent
breed_rows, pair_rows, summary = [], [], []
for cohort in ('pilot_222', 'followup_740'):
    with (Path(sys.argv[1]) / (cohort + '.csv')).open() as f:
        rows = list(csv.DictReader(f))
    breeds = Counter(x['true_breed'] for x in rows)
    effects, pairs, totals = Counter(), Counter(), Counter()
    for x in rows:
        breed = x['true_breed']
        clip = int(x['clip_correct'])
        final = int(x['primary_correct'])
        present = int(x['gt_in_top5'])
        assert final == int(x['qwen_correct'] if int(x['primary_selected']) else clip)
        totals['coverage'] += present
        if clip != final:
            effect = 'correction' if final else 'harm'
            wrong = x['clip_prediction'] if final else x['qwen_prediction']
            pairs[breed, wrong, effect] += 1
            effects[breed, effect] += 1
            totals[effect] += 1
        elif not final:
            totals['unresolved_present' if present else 'unresolved_absent'] += 1
    for breed, n in sorted(breeds.items()):
        breed_rows.append((cohort, breed, n, effects[breed,'correction'], effects[breed,'harm']))
    for (breed, wrong, effect), count in pairs.most_common():
        pair_rows.append((cohort, breed, wrong, effect, count, breeds[breed],totals[effect]))
    summary.append((cohort,len(rows),*(totals[k] for k in ('coverage','correction','harm','unresolved_present','unresolved_absent'))))
for name, header, rows in [
    ('breeds','cohort true_breed all_true_breed corrections harms',breed_rows),
    ('pairs','cohort true_breed incorrect_breed outcome count all_true_breed all_same_outcome',pair_rows),
    ('summary','cohort images true_in_top5 corrections harms both_wrong_true_present both_wrong_true_absent',summary)
]:
    with (out / (name + '.csv')).open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)
