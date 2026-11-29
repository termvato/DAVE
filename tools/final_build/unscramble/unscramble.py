"""Build the readable package: undo the scrambler's renames on the SUBMITTED (scrambled + ported) tree.

  python unscramble.py PLAIN SCR SUBMITTED OUT

PLAIN     = git archive of the plain source
SCR       = the same archive after the unmodified scrambler (before the real-arm port)
SUBMITTED = the submitted package (scrambler, then port)
OUT       = new folder for the readable package

The name map is derived mechanically: PLAIN and SCR files have the same syntax tree and differ only in names, so
walking both trees in step gives scrambled-name -> plain-name for each file. The scrambler never hands out the same
generated name twice in one file and never one that already exists in the file, so this map is a function per file.
It is then applied to every identifier of the SUBMITTED file, including the code the port inserted (which refers to
scrambled names). Names the port introduced itself are not in the map and stay as they are.
"""
import ast, json, pathlib, shutil, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from alphaeq import compare

PLAIN, SCR, SUB, OUT = map(pathlib.Path, sys.argv[1:5])


def targets(pkg):
    for f in sorted((pkg / "rcpolicy").rglob("*.py")):
        if "vendor_engine" in f.parts or "__pycache__" in f.parts:
            continue
        yield f.relative_to(pkg)


def idents(node):
    """(slot, value) for every renamable identifier slot of a node."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return list(node.names)
    return []


def all_names(tree):
    out = set()
    for n in ast.walk(tree):
        out.update(idents(n))
        if isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
        elif isinstance(n, ast.alias):
            out.add((n.asname or n.name).split(".")[0])
    return out


def where_used(tree):
    """generated-name occurrences: name -> set of enclosing def/class paths ('' = module level)."""
    out = {}

    def walk(node, path):
        for name in idents(node):
            # a def/class name is bound in the enclosing scope
            out.setdefault(name, set()).add(path)
        sub = path + "/" + node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else path
        for c in ast.iter_child_nodes(node):
            walk(c, sub)
    walk(tree, "")
    return out


def apply(tree, inv, known=None, kept=None):
    """Rename by inv. With known (= where_used of the scrambled-only file): a generated LOCAL name that turns up
    in a function where the scrambler never put it was written there by the port as a name of its own that happens
    to look like a generated one; it is left alone (and listed in kept)."""
    def ok(name, path):
        if known is None or name not in inv:
            return True
        if "" in known[name] or path in known[name]:      # module-private name, or the function it lives in
            return True
        kept.add((path, name, inv[name]))
        return False

    def walk(node, path):                                 # path is built from the names as they are in the input
        sub = path + "/" + node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else path
        if isinstance(node, ast.Name):
            if ok(node.id, path):
                node.id = inv.get(node.id, node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if ok(node.name, path):
                node.name = inv.get(node.name, node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            node.names = [inv.get(x, x) if ok(x, path) else x for x in node.names]
        for c in ast.iter_child_nodes(node):
            walk(c, sub)
    walk(tree, "")
    return tree


def split_port_names(sub_tree, scr_tree, inv, all_sub_names):
    """The port wrote some names of its own into a function (they do not occur in that function before the port).
    If such a name is spelled like the PLAIN name of a different variable of the same function (in the submitted
    file that variable has a generated name, so the two are distinct there), restoring the plain name would make
    the two share a name. Give the port's one a new spelling first, so they stay two variables as submitted.
    Returns [(function path, port name, new name)]."""
    scr_use, sub_use = where_used(scr_tree), where_used(sub_tree)
    scr_in = {}
    for name, paths in scr_use.items():
        for p in paths:
            scr_in.setdefault(p, set()).add(name)
    todo = {}
    for name, paths in sub_use.items():
        for p in paths:
            before = scr_in.get(p, set())
            if name not in inv and name not in before and name in {inv[g] for g in before if g in inv}:
                new = name + ("p" if name.endswith("_") else "_p")
                assert new not in all_sub_names and new not in inv and new not in inv.values(), new
                todo[(p, name)] = new

    def walk(node, path):
        sub = path + "/" + node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else path
        if isinstance(node, ast.Name) and (path, node.id) in todo:
            node.id = todo[(path, node.id)]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Global, ast.Nonlocal)):
            for n in idents(node):
                assert (path, n) not in todo, (path, n)      # only plain variables are expected here
        for c in ast.iter_child_nodes(node):
            walk(c, sub)
    walk(sub_tree, "")
    return sorted((p, n, new) for (p, n), new in todo.items())


maps = {}
for rel in targets(SCR):
    tp, ts = ast.parse((PLAIN / rel).read_text()), ast.parse((SCR / rel).read_text())
    inv = {}
    wp, ws = list(ast.walk(tp)), list(ast.walk(ts))
    assert len(wp) == len(ws), rel
    for a, b in zip(wp, ws):
        assert type(a) is type(b), (rel, a, b)
        ia, ib = idents(a), idents(b)
        assert len(ia) == len(ib)
        for pa, sb in zip(ia, ib):
            if pa != sb:
                assert inv.setdefault(sb, pa) == pa, (rel, sb, inv[sb], pa)   # scrambled name -> one plain name
            else:
                assert sb not in inv, (rel, sb)
    plain_names = all_names(tp)
    assert not (set(inv) & plain_names), (rel, set(inv) & plain_names)       # generated names are fresh in the file
    for a, b in zip(wp, ws):                                                 # an unchanged slot is never a map key
        for pa, sb in zip(idents(a), idents(b)):
            assert inv.get(sb, sb) == pa, (rel, sb, pa)
    # the map, applied to the scrambled file, must give back the plain file exactly
    assert ast.unparse(apply(ast.parse((SCR / rel).read_text()), inv)) == ast.unparse(tp), rel
    maps[str(rel)] = inv

assert not OUT.exists(), f"{OUT} exists"
shutil.copytree(SUB, OUT, ignore=shutil.ignore_patterns("__pycache__"))
report = {}
for rel in targets(SUB):
    src = (SUB / rel).read_text()
    inv = maps.get(str(rel), {})
    scr_names = all_names(ast.parse((SCR / rel).read_text())) if (SCR / rel).exists() else set()
    sub_names = all_names(ast.parse(src))
    port_names = sorted(sub_names - scr_names)
    kept = set()
    known = where_used(ast.parse((SCR / rel).read_text())) if (SCR / rel).exists() else {}
    sub_tree = ast.parse(src)
    split = split_port_names(sub_tree, ast.parse((SCR / rel).read_text()), inv, sub_names) if (SCR / rel).exists() else []
    for path, name, new in split:
        print(f"    the port's own name {name} in {path} is written {new} (a different variable of that function is called {name} in plain source)")
    out = ast.unparse(apply(sub_tree, inv, known, kept)) + "\n"
    for path, name, plain in sorted(kept):
        print(f"    kept the port's own name {name} in {path} (the scrambler also used {name} elsewhere in this file, for {plain})")
    compile(out, str(rel), "exec")
    (OUT / rel).write_text(out)
    ok, problems, renames = compare(src, out)
    plain_norm = ast.unparse(ast.parse((PLAIN / rel).read_text())) + "\n" if (PLAIN / rel).exists() else None
    report[str(rel)] = {
        "map_size": len(inv), "restored_bindings": len(renames), "equivalent_to_submitted": ok, "problems": problems,
        "port_introduced_names": port_names, "port_names_that_are_map_keys": sorted(set(port_names) & set(inv)),
        "port_names_equal_to_a_plain_name": sorted(set(port_names) & set(inv.values())),
        "same_as_normalised_plain": out == plain_norm,
        "port_names_kept_that_look_generated": sorted(map(list, kept)),
        "port_names_respelled": [list(x) for x in split],
    }
    print(f"{str(rel):34s} map {len(inv):4d}  restored {len(renames):4d}  equiv_to_submitted={ok}  "
          f"same_as_plain={out == plain_norm}  port_names={len(port_names)}")
    for p in problems:
        print("    PROBLEM", p)
json.dump({"maps": maps, "report": report}, open(OUT.parent / "unscramble_report.json", "w"), indent=1, sort_keys=True)
bad = [k for k, v in report.items() if not v["equivalent_to_submitted"]]
print("ALL EQUIVALENT TO SUBMITTED" if not bad else f"NOT EQUIVALENT: {bad}")
