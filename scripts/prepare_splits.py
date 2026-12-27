"""Create deterministic NEW split manifests; never overwrite the historical evidence."""
import argparse
import ast
import csv
from pathlib import Path
import random


def prepare(labels_csv, output_dir, seed=101, validation_fraction=0.2):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one.")
    with Path(labels_csv).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 10:
        raise ValueError("At least ten labeled images are required.")
    ids = [row['image_name'] for row in rows]
    if len(set(ids)) != len(ids) or any(not name for name in ids):
        raise ValueError("Image identifiers must be nonempty and unique.")
    for row in rows:
        value = row['tags']
        tags = ast.literal_eval(value) if value.lstrip().startswith('[') else value.split()
        if not isinstance(tags, list) or not tags or not all(isinstance(t, str) for t in tags):
            raise ValueError("Invalid label list.")
        row['tags'] = ' '.join(tags)
    rows.sort(key=lambda row: row['image_name'])
    random.Random(seed).shuffle(rows)
    n_val = max(1, round(len(rows) * validation_fraction))
    validation, training = rows[:n_val], rows[n_val:]
    fraction = training[:max(1, len(training) // 3)]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, data in [('train_full.csv', training), ('train_fraction.csv', fraction), ('validation.csv', validation)]:
        with (output_dir / name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['image_name', 'tags'], extrasaction='ignore')
            writer.writeheader(); writer.writerows(data)
    print(f'New split: full train={len(training)}, fraction train={len(fraction)}, shared validation={len(validation)}')
    return training, fraction, validation


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, default=Path('data/train_v2.csv'))
    parser.add_argument('--output', type=Path, default=Path('data/splits'))
    parser.add_argument('--seed', type=int, default=101)
    args = parser.parse_args()
    prepare(args.labels, args.output, args.seed)
