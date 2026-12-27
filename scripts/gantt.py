"""Draw the fixed capacity-one S00 acceptance timeline from its exported JSON."""
from html import escape
import json
from pathlib import Path
import sys


def render(folder):
    rows = json.loads((folder/"schedule.json").read_text())
    if len(rows) != 9 or {r["order"] for r in rows} != set("ABC"):
        raise ValueError("S00 only")
    colors = {"A": "#0C7465", "B": "#344F96", "C": "#A64420"}
    lanes = ["M1", "E1", "M2"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="308" viewBox="0 0 880 308">',
           '<rect width="880" height="308" fill="#fafbf8"/>',
           '<g font-family="Segoe UI, sans-serif" font-size="14" fill="#243747">',
           '<text x="30" y="38" font-size="21" font-weight="600">S00 · Synthetic schedule</text>',
           '<text x="834" y="38" text-anchor="end">FIFO acceptance run</text>']
    for t in range(24):
        x = 90 + t*32
        svg.append(f'<path d="M{x} 67v180" stroke="#dce2e3"/>')
        svg.append(f'<text x="{x}" y="270" text-anchor="middle">{t}</text>')
    for j, name in enumerate(lanes):
        svg.append(f'<text x="33" y="{102+60*j}" font-weight="600">{name}</text>')
    for row in rows:
        y = 75 + 60*lanes.index(row["resource"])
        x = 90 + 32*row["start"]
        w = 32*(row["finish"] - row["start"])
        color = colors[row["order"]]
        svg.append(f'<rect x="{x+1}" y="{y}" width="{w-2}" height="44" rx="4" fill="{color}"/>')
        svg.append(f'<text x="{x+w/2}" y="{y+27}" text-anchor="middle" fill="white">'
                   f'{escape(row["task"])}</text>')
    svg.extend(['<text x="458" y="294" text-anchor="middle">Simulation time</text>', '</g></svg>'])
    (folder/"gantt.svg").write_text("\n".join(svg)+"\n", encoding="utf-8")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
