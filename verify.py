#!/usr/bin/env python
"""Check this copy of the repository against SNAPSHOT.json, and every quote on the pages against its file.

    python verify.py          # every file's size and sha256, every module zip against its folder, and
                              # every quote and label on the pages against the record files in record/
    python verify.py --run    # also run each module's tests and its quick start
    python verify.py --asset FILE   # also check a downloaded release file (a module zip the pages link
                                    # from the repository's release) against SNAPSHOT.json and its folder

Standard library only. `--run` needs the packages each module's README names.
Exit code 0 when everything matches, 1 otherwise.
"""
import hashlib
import html
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKIP_PARTS = {".git", "__pycache__", ".pytest_cache"}


def lf(data):
    return data.replace(b"\r\n", b"\n")


def check_files(snapshot, given=()):
    """Every listed file present with its bytes, and nothing else in the folder (a release file given with
    --asset may sit here: it is checked on its own)."""
    problems, notes = [], []
    listed = {f["path"]: f for f in snapshot["files"]}
    for path, row in sorted(listed.items()):
        p = ROOT / path
        if not p.is_file():
            problems.append(f"{path}: listed in SNAPSHOT.json and missing")
            continue
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() == row["sha256"]:
            continue
        if hashlib.sha256(lf(data)).hexdigest() == row["sha256"]:
            notes.append(f"{path}: line endings were rewritten by the checkout; the content is intact")
        else:
            problems.append(f"{path}: differs from SNAPSHOT.json")
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT).as_posix()
        if (p.is_file() and not SKIP_PARTS & set(p.relative_to(ROOT).parts) and rel not in listed
                and rel != "SNAPSHOT.json" and p.resolve() not in given):
            problems.append(f"{rel}: in the folder and not in SNAPSHOT.json")
    return problems, notes


def zip_against_folder(data, stem, label):
    """A module zip holds exactly the files of modules/<stem>/, each with the folder's bytes."""
    folder = ROOT / "modules" / stem
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        inside = {name[len(stem) + 1:]: archive.read(name) for name in archive.namelist()}
    on_disk = {p.relative_to(folder).as_posix() for p in folder.rglob("*")
               if p.is_file() and not SKIP_PARTS & set(p.relative_to(folder).parts)}
    if set(inside) != on_disk:
        return [f"{label}: does not list the same files as modules/{stem}/"]
    problems = []
    for name, member in sorted(inside.items()):
        on_disk_bytes = (folder / name).read_bytes()
        if on_disk_bytes != member and lf(on_disk_bytes) != member:
            problems.append(f"{label}: {name} differs from modules/{stem}/{name}")
    return problems


def check_zips():
    """Each zip the pages link from docs/modules/ holds exactly the files of its module folder."""
    problems = []
    for z in sorted((ROOT / "docs" / "modules").glob("*.zip")):
        problems += zip_against_folder(z.read_bytes(), z.stem, f"docs/modules/{z.name}")
    return problems


def check_asset(path, release_files):
    """A downloaded release file: its sha256 is one SNAPSHOT.json lists, and it holds the files of its folder.
    Matched by digest, so a browser's renaming (`binding-backbone (1).zip`) does not matter."""
    p = Path(path)
    if not p.is_file():
        return [f"{path}: no such file"], None
    data = p.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    row = next((r for r in release_files if r["sha256"] == digest), None)
    if row is None:
        return [f"{p.name}: its sha256 {digest[:12]} is not that of a release file SNAPSHOT.json lists"], None
    problems = zip_against_folder(data, row["module"], f"release file {p.name}")
    return problems, (None if problems else
                      f"release file {p.name}: the {row['tag']} release file, and it holds the files of modules/{row['module']}/")


CHIP_RE = re.compile(r'<span class="prov">([^<]+?):(\d+)(?:–(\d+))? · ([0-9a-f]{12})</span>')


def norm(text):
    return " ".join(text.split())


def check_record():
    """The record files the pages quote, published in record/: each has the sha256 docs/quotes.json gives it,
    each quote's text stands at the lines it names (a leading blockquote `>` set aside, whitespace collapsed),
    and each label on the pages names a published file, lines it has, and the start of its sha256."""
    problems = []
    listing = ROOT / "docs" / "quotes.json"
    if not listing.is_file():
        return ["docs/quotes.json: missing, so the quotes cannot be checked"], (0, 0, 0)
    q = json.loads(listing.read_text(encoding="utf-8"))
    lines, shas = {}, {}
    for f in q["files"]:
        path, p = f["path"], ROOT / "record" / f["path"]
        shas[path] = f["sha256"]
        if not p.is_file():
            problems.append(f"record/{path}: quoted on the pages and missing")
            continue
        data = lf(p.read_bytes())
        if hashlib.sha256(data).hexdigest() != f["sha256"]:
            problems.append(f"record/{path}: its sha256 is not the one the pages name")
            continue
        lines[path] = data.decode("utf-8").split("\n")
    for x in q["quotes"]:
        have = lines.get(x["file"])
        if have is None:
            continue                                  # reported above
        a, b = x["lines"]
        here = " ".join(re.sub(r"^>\s?", "", line) for line in have[a - 1:b]) if 1 <= a <= b <= len(have) else ""
        if norm(x["text"]) not in norm(here):
            problems.append(f"{x['page']}: a quote of record/{x['file']} is not at lines {a}-{b}")
    n_chips = 0
    for page in sorted((ROOT / "docs").glob("*.html")):
        for m in CHIP_RE.finditer(page.read_text(encoding="utf-8")):
            n_chips += 1
            path, a, b = html.unescape(m.group(1)), int(m.group(2)), int(m.group(3) or m.group(2))
            if not shas.get(path, "").startswith(m.group(4)):
                problems.append(f"docs/{page.name}: a label names {path} with a digest no published file has")
            elif path in lines and not 1 <= a <= b <= len(lines[path]):
                problems.append(f"docs/{page.name}: a label names lines {a}-{b} of {path}, which it does not have")
    return problems, (len(q["files"]), len(q["quotes"]), n_chips)


def run_modules():
    problems = []
    for ini in sorted((ROOT / "modules").glob("*/pytest.ini")):
        folder = ini.parent
        tests = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=folder,
                               capture_output=True, text=True)
        last = [line for line in tests.stdout.splitlines() if line.strip()][-1:] or ["no output"]
        quick = subprocess.run([sys.executable, "-B", "quickstart.py"], cwd=folder, capture_output=True, text=True)
        print(f"  {folder.name}: tests {last[0].strip('= ')}; quick start exit {quick.returncode}")
        if tests.returncode != 0:
            problems.append(f"modules/{folder.name}: its tests did not pass")
        if quick.returncode != 0:
            problems.append(f"modules/{folder.name}: its quick start did not run")
    return problems


def parse(argv):
    """(run, asset paths), or None for an argument this script does not take."""
    run, given, i = False, [], 0
    while i < len(argv):
        if argv[i] == "--run":
            run, i = True, i + 1
        elif argv[i] == "--asset" and i + 1 < len(argv):
            given.append(argv[i + 1])
            i += 2
        else:
            return None
    return run, given


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parsed = parse(argv)
    if parsed is None:
        print(__doc__)
        return 2
    run, given = parsed
    snapshot = json.loads((ROOT / "SNAPSHOT.json").read_text(encoding="utf-8"))
    release_files = snapshot.get("release_files", [])
    problems, notes = check_files(snapshot, {Path(g).resolve() for g in given})
    problems += check_zips()
    checked = []
    for g in given:
        asset_problems, line = check_asset(g, release_files)
        problems += asset_problems
        checked += [line] if line else []
    record_problems, (n_files, n_quotes, n_chips) = check_record()
    problems += record_problems
    print(f'{len(snapshot["files"])} files listed, made on {snapshot["made_on"]} from record commit {snapshot["record_commit"][:12]}')
    print(f"{n_quotes} quotes and {n_chips} labels on the pages checked against {n_files} record files in record/")
    for r in release_files:
        print(f"release file {r['path']}: {r['bytes']} bytes, sha256 {r['sha256'][:12]}, not in this copy; the pages link "
              f"it at {r['url']}" + ("" if given else "; --asset FILE checks a downloaded copy"))
    for line in checked:
        print(line)
    if run:
        problems += run_modules()
    for line in notes:
        print("note: " + line)
    for line in problems:
        print("PROBLEM: " + line)
    print("verify: " + ("OK" if not problems else f"{len(problems)} problem(s)"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
