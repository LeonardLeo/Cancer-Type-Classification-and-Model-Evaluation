"""Generate a standalone SVG comparison from verified classification metrics."""
import json
from pathlib import Path
from html import escape


def render(result):
    splits = list(result["experiments"].items())
    width, height = 840, 390
    pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
              '<title id="title">Cancer-type classification: held-out accuracy</title>',
              '<desc id="desc">Both trained classifiers and the prior baseline achieve accuracy close to ten percent on the two splits.</desc>',
              '<rect width="840" height="390" fill="#f6f8fa" rx="12"/>',
              '<g font-family="Arial,sans-serif" fill="#18324a">',
              '<text x="24" y="34" font-size="22" font-weight="700">Cancer-type classification</text>',
              '<text x="24" y="57" font-size="14">Held-out accuracy · full 0–100% scale · ten-class task</text>']
    for i, (mode, report) in enumerate(splits):
        y = 85 + 150*i
        pieces.append(f'<text x="24" y="{y}" font-size="15" font-weight="700">{escape(mode.capitalize())} split</text>')
        for j, (name, model) in enumerate(report["models"].items()):
            row = y + 12 + 31*j
            value = model["accuracy"]
            pieces += [f'<text x="24" y="{row+16}" font-size="13">{escape(name)}</text>',
                       f'<rect x="190" y="{row+2}" width="540" height="19" fill="#dfe7ef" rx="4"/>',
                       f'<rect x="190" y="{row+2}" width="{540*value:.2f}" height="19" fill="#21647e" rx="4"/>',
                       f'<text x="808" y="{row+17}" text-anchor="end" font-size="14">{value:.2%}</text>']
    pieces += ['<text x="24" y="370" font-size="13">Source: classification.json. Descriptive model evaluation; not clinical evidence.</text>', '</g>', '</svg>']
    return "\n".join(pieces)+"\n"


if __name__ == "__main__":
    result = json.loads(Path("results/classification.json").read_text())
    Path("results/accuracy.svg").write_text(render(result), encoding="utf-8")
