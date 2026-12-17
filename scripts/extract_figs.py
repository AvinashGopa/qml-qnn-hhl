"""Copy the figures of the executed notebooks into notes/fig/nb<K>_<i>.png (used by the theory notes and the PDF)."""
import base64, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
for nb in sorted((ROOT / "notebooks").glob("NB*_INSTRUCTOR.ipynb")):
    k, i = nb.name[2], 0
    for c in json.loads(nb.read_text())["cells"]:
        for o in c.get("outputs", []):
            if "image/png" in o.get("data", {}):
                i += 1
                (ROOT / "notes" / "fig" / f"nb{k}_{i}.png").write_bytes(base64.b64decode(o["data"]["image/png"]))
    print(nb.name, i, "figures")
