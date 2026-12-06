"""Create the published repeated-country holdout chart from numerical results."""
import argparse
import json
from pathlib import Path


def render(result):
    splits = result["splits"]
    if len(splits) != 5 or any(s["test_countries"] != 11 for s in splits):
        raise ValueError("Published chart expects five 11-country holdouts")
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="860" height="380" viewBox="0 0 860 380" role="img" aria-labelledby="title desc">',
        '<title id="title">Repeated country holdouts</title>',
        '<desc id="desc">Five logistic regression results and baseline accuracy near ten percent. Full zero to one hundred percent scale.</desc>',
        '<rect width="860" height="380" rx="12" fill="#f5f7fa"/>',
        '<g font-family="Arial,sans-serif" fill="#18324a">',
        '<text x="24" y="32" font-size="22" font-weight="700">Repeated country holdouts</text>',
        '<text x="24" y="55" font-size="14">Accuracy · 0–100% scale · 11 countries per test split</text>',
        '<rect x="24" y="70" width="12" height="12" fill="#8399ab"/><text x="42" y="81" font-size="13">Prior baseline</text><rect x="175" y="70" width="12" height="12" fill="#21647e"/><text x="193" y="81" font-size="13">Logistic regression</text>',
    ]
    for i, split in enumerate(splits):
        seed = int(split["seed"])
        a = float(split["models"]["prior"]["accuracy"])
        b = float(split["models"]["logistic"]["accuracy"])
        if not 0 <= a <= 1 or not 0 <= b <= 1:
            raise ValueError("Accuracy must lie between zero and one")
        y = 103 + 44*i
        parts.extend([
            f'<text x="24" y="{y+19}" font-size="14">{seed}</text>',
            f'<rect x="85" y="{y}" width="570" height="12" rx="3" fill="#e0e6ec"/>',
            f'<rect x="85" y="{y}" width="{570*a:.3f}" height="12" rx="3" fill="#8399ab"/>',
            f'<rect x="85" y="{y+16}" width="570" height="12" rx="3" fill="#e0e6ec"/>',
            f'<rect x="85" y="{y+16}" width="{570*b:.3f}" height="12" rx="3" fill="#21647e"/>',
            f'<text x="675" y="{y+11}" font-size="13">{100*a:.2f}%</text>',
            f'<text x="675" y="{y+27}" font-size="13">{100*b:.2f}%</text>',
        ])
    parts.extend([
        '<text x="85" y="334" font-size="12">0%</text><text x="655" y="334" font-size="12" text-anchor="end">100%</text>',
        '<text x="24" y="361" font-size="12">Source: full-data country sensitivity experiment, fixed seeds 13, 42, 73, 101, 211.</text>',
        '</g></svg>',
    ])
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/country_sensitivity.json"))
    parser.add_argument("--output", type=Path, default=Path("results/country-sensitivity.svg"))
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    svg = render(json.loads(args.source.read_text(encoding="utf-8")))
    if args.check and args.check.read_text(encoding="utf-8") != svg:
        raise SystemExit("Published chart differs from the reproduced numerical results")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(svg, encoding="utf-8")
