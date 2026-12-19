"""Embed current feeds/book6/*.json into the desk as offline fallback.
The desk prefers fetching ../../feeds/book6/*.json live; the embedded
copy is what renders file:// or inside an artifact space before feed
wiring. Re-run after every feed regeneration:
  .venv/bin/python desk/book6/build.py
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
feeds = {n: json.loads((ROOT / "feeds" / "book6" / f"{n}.json").read_text())
         for n in ("snapshot", "ledger", "vision", "race")}
p = pathlib.Path(__file__).with_name("index.html")
s = p.read_text()
blob = "const EMBEDDED = " + json.dumps(feeds) + ";"
s, n = re.subn(r"const EMBEDDED = .*?;\nconst \$=",
               lambda m: blob + "\nconst $=", s, count=1, flags=re.S)
assert n == 1, "EMBEDDED marker not found"
p.write_text(s)
print(f"embedded feeds into {p} ({len(s)} bytes)")
