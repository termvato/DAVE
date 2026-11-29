"""Port a lane diff written against an un-normalised expert tree onto the readable (ast-normalised) sub-25 package:
three-way merge (git merge-file) of the normalised before and after onto the package file. Stops on a conflict.
Usage: tools/port_lane_diff.py <diff> <ref:prefix of the tree the diff applies to> <package tree>
  e.g. tools/port_lane_diff.py 69.diff origin/submit:rcpolicy/bexpert/ /path/to/sub25"""
import ast, re, subprocess, sys, tempfile
from pathlib import Path
diff, ref, dst = sys.argv[1:4]
norm = lambda s: ast.unparse(ast.parse(s)) + "\n"
files = re.findall(r"^\+\+\+ b/(\S+)", Path(diff).read_text(), re.M)
work = Path(tempfile.mkdtemp())
for f in files:
    (work / f).parent.mkdir(parents=True, exist_ok=True)
    rel = f.split("rcpolicy/bexpert/")[1]
    (work / f).write_text(subprocess.run(["git", "show", f"{ref}{rel}"], capture_output=True, text=True, check=True).stdout)
before = {f: norm((work / f).read_text()) for f in files}
subprocess.run(["patch", "-p1", "-s", "-f", "-i", str(Path(diff).resolve())], cwd=work, check=True)
for f in files:
    after = norm((work / f).read_text())
    cur = Path(dst) / f
    a, o, b = work / "cur.py", work / "old.py", work / "new.py"
    a.write_text(norm(cur.read_text())); o.write_text(before[f]); b.write_text(after)
    r = subprocess.run(["git", "merge-file", "-p", str(a), str(o), str(b)], capture_output=True, text=True)
    print(f, "changed lines in diff:", sum(x != y for x, y in zip(before[f].splitlines(), after.splitlines())), "| merge conflicts:", r.returncode)
    if r.returncode != 0:
        (Path(dst) / (f + ".conflict")).write_text(r.stdout)
        raise SystemExit(f"conflict in {f}, see {f}.conflict")
    ast.parse(r.stdout)
    cur.write_text(r.stdout)
