# Created with claude. This file is here to export all the code as text without individually copying code.
# Usage:  python export_appendix.py      ->  reports/appendix_source_code.txt

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
out = []
files = sorted((ROOT / "src").rglob("*.py")) + [ROOT / "export_appendix.py"]
for f in files:
    out += [f"\n{'=' * 78}\n# FILE: {f.relative_to(ROOT)}\n{'=' * 78}\n", f.read_text(encoding="utf-8")]
for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    out.append(f"\n{'=' * 78}\n# NOTEBOOK (code cells only): {nb_path.relative_to(ROOT)}\n{'=' * 78}\n")
    for i, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
        out.append(f"\n# --- cell {i + 1} ---\n" + "".join(cell["source"]) + "\n")
dest = ROOT / "reports" / "appendix_source_code.txt"
dest.write_text("".join(out), encoding="utf-8")
print(f"Wrote {dest} ({len(''.join(out).splitlines())} lines)")
