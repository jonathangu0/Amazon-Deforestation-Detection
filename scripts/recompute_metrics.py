"""Reconstruct validation metrics from the presentation using only Python's standard library."""
import csv
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"Baseline": 8127, "Augmentation": 8127, "Pretrained subset": 8127, "Pretrained full": 8109}


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn)


def reconstruct():
    with (ROOT / "data/train_v2.csv").open(newline="") as source:
        images = list(csv.DictReader(source))
    counts = Counter(tag for row in images for tag in row["tags"].split())
    if len(images) != 40479 or len(counts) != 17:
        raise ValueError("Expected the original 40,479 images and 17 labels")

    with (ROOT / "data/confusion_counts.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    expected = {(model, label) for model in RUNS for label in counts}
    if len(rows) != len(expected) or {(r["model"], r["label"]) for r in rows} != expected:
        raise ValueError("Expected exactly one matrix per model and label")

    for row in rows:
        n = RUNS[row["model"]]
        tp, fp, fn, tn = (int(row[k]) for k in ("tp", "fp", "fn", "tn"))
        if min(tp, fp, fn, tn) < 0 or tp + fp + fn + tn != n or tp + fn == 0:
            raise ValueError(f"Invalid confusion matrix: {row}")
        frequency = counts[row["label"]]
        row.update(tp=tp, fp=fp, fn=fn, tn=tn, n=n, dataset_count=frequency,
                   rare=frequency / len(images) < 0.01, support=tp + fn,
                   precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn),
                   f1=f1(tp, fp, fn), f2=5 * tp / (5 * tp + fp + 4 * fn),
                   always_positive_f1=f1(tp + fn, fp + tn, 0))

    summary = []
    for model, n in RUNS.items():
        group = [r for r in rows if r["model"] == model]
        totals = [sum(r[k] for r in group) for k in ("tp", "fp", "fn")]
        macro = mean(r["f1"] for r in group)
        rare = mean(r["f1"] for r in group if r["rare"])
        if model == "Baseline":
            baseline, rare_baseline = macro, rare
        summary.append(dict(model=model, n=n, macro_f1=macro, micro_f1=f1(*totals),
                            rare_macro_f1=rare, macro_gain_pct=100 * (macro / baseline - 1),
                            rare_multiple=rare / rare_baseline))
    return rows, summary


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def chart(path, title, columns, series):
    """Draw horizontal bars on a common 0–1 scale, with exact labels to three decimals."""
    height = 116 + 43 * len(series)
    width = 752 / len(columns)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" role="img">',
           f'<title>{title}</title>', '<rect width="100%" height="100%" fill="white"/>',
           '<g fill="#172f43" font-family="Arial, sans-serif" font-size="18">',
           f'<text x="26" y="36" font-size="24" font-weight="bold">{title}</text>']
    for j, column in enumerate(columns):
        x = 222 + j * width
        svg.append(f'<text x="{x}" y="78" font-weight="bold">{column}</text>')
    for i, (name, values) in enumerate(series):
        y = 111 + 43 * i
        svg.append(f'<text x="26" y="{y+6}">{name}</text>')
        for j, value in enumerate(values):
            x = 222 + j * width
            color = "#00796b" if j == len(columns)-1 and len(columns)==2 else "#527291"
            if len(columns) == 3 and name == "Pretrained full":
                color = "#00796b"
            for fraction, fill in [(1, "#e8eef3"), (value, color)]:
                svg.append(f'<rect x="{x}" y="{y-8}" width="{(width-82)*fraction:.2f}" '
                           f'height="16" rx="3" fill="{fill}"/>')
            svg.append(f'<text x="{x+width-72}" y="{y+6}">{value:.3f}</text>')
    path.write_text("\n".join(svg + ["</g></svg>"]) + "\n", encoding="utf-8")


def generate(output):
    rows, summary = reconstruct()
    output.mkdir(exist_ok=True)
    write_csv(output / "per_class.csv", rows)
    write_csv(output / "summary.csv", summary)
    chart(output / "overall.svg", "Validation F1 by configuration",
          ["Macro F1", "Micro F1", "Rare macro F1"],
          [(r["model"], [r["macro_f1"], r["micro_f1"], r["rare_macro_f1"]]) for r in summary])
    scores = {(r["model"], r["label"]): r["f1"] for r in rows if r["rare"]}
    models = ["Baseline", "Pretrained full"]
    labels = sorted({label for _, label in scores}, key=lambda label: -scores[models[1], label])
    names = {"artisinal_mine": "Artisanal mining", "conventional_mine": "Conventional mining",
             "slash_burn": "Slash and burn", "blow_down": "Blowdown"}
    chart(output / "rare.svg", "F1 for labels present in less than 1% of images", models,
          [(names.get(label, label.replace("_", " ").capitalize()),
            [scores[m, label] for m in models]) for label in labels])
    return summary


if __name__ == "__main__":
    for run in generate(ROOT / "results"):
        print("{model:18} Macro F1 {macro_f1:.4f}  Micro F1 {micro_f1:.4f}  "
              "Rare F1 {rare_macro_f1:.4f}  {macro_gain_pct:+.1f}%  {rare_multiple:.2f}x".format(**run))
