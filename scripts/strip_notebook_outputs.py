"""Git clean filter: strip outputs from .ipynb files on their way into git.

Your working copy keeps its outputs; commits (and `git status`) only see the code.
Set up once per clone:
    git config filter.stripoutputs.clean "python3 scripts/strip_notebook_outputs.py"
    git config filter.stripoutputs.smudge cat
(.gitattributes already maps *.ipynb to this filter.)
"""
import json
import sys

raw = sys.stdin.read()
try:
    nb = json.loads(raw)
except json.JSONDecodeError:  # not valid JSON (e.g. mid-edit): pass through untouched
    sys.stdout.write(raw)
    sys.exit(0)

for cell in nb.get("cells", []):
    cell["metadata"] = {}
    if cell.get("cell_type") == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
meta = nb.setdefault("metadata", {})
meta.pop("widgets", None)
# kernel details (Python version etc.) change from machine to machine: keep them generic
meta["kernelspec"] = {"display_name": "Python 3", "name": "python3"}
meta["language_info"] = {"name": "python"}

sys.stdout.write(json.dumps(nb, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
