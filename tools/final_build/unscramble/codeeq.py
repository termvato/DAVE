"""Independent check with the Python compiler: two trees hold the same program up to variable names.

  python codeeq.py TREE_A TREE_B [--list]

For every rcpolicy .py file (not vendor_engine) both versions are compiled and the code objects compared
recursively: the bytecode (co_code), constants, argument counts, flags, line numbers, exception table, cell and free
variable names, and the parameter names must be IDENTICAL (column offsets are not compared: they move with name
length). Only these may differ, position for position:
  - local variable names (co_varnames after the parameters): pure labels, bytecode addresses them by index;
  - global names (co_names entries) that are never used as an attribute / import name in that code object, and
    that are renamed the same way everywhere in the file;
  - the names of functions/classes (co_name, and the class-name string constants), only where the name is such a
    renamed global (this also covers names inside string annotations).
"""
import dis, pathlib, re, sys, types

A, B = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
ATTR_OPS = {"LOAD_ATTR", "STORE_ATTR", "DELETE_ATTR", "LOAD_METHOD", "IMPORT_NAME", "IMPORT_FROM", "LOAD_SUPER_ATTR"}
NAME_OPS = {"LOAD_GLOBAL", "STORE_GLOBAL", "DELETE_GLOBAL", "LOAD_NAME", "STORE_NAME", "DELETE_NAME",
            "LOAD_FROM_DICT_OR_GLOBALS"}


def targets(pkg):
    for f in sorted((pkg / "rcpolicy").rglob("*.py")):
        if "vendor_engine" in f.parts or "__pycache__" in f.parts:
            continue
        yield f.relative_to(pkg)


def cmp_code(a, b, path, st):
    err = st["err"]
    for k in ("co_code", "co_argcount", "co_posonlyargcount", "co_kwonlyargcount", "co_flags", "co_stacksize",
              "co_nlocals", "co_exceptiontable", "co_cellvars", "co_freevars", "co_firstlineno"):
        if getattr(a, k) != getattr(b, k):
            err.append(f"{path}: {k} differs")
    if list(a.co_lines()) != list(b.co_lines()):
        err.append(f"{path}: line numbers differ")
    na = a.co_argcount + a.co_kwonlyargcount + bool(a.co_flags & 4) + bool(a.co_flags & 8)
    if a.co_varnames[:na] != b.co_varnames[:na]:
        err.append(f"{path}: parameter names differ")
    if len(a.co_varnames) != len(b.co_varnames) or len(a.co_names) != len(b.co_names):
        err.append(f"{path}: name table sizes differ")
        return
    pairs = list(zip(a.co_varnames[na:], b.co_varnames[na:]))
    if len(set(pairs)) != len({p[0] for p in pairs}) or len(set(pairs)) != len({p[1] for p in pairs}):
        err.append(f"{path}: local names not one-to-one")
    for x, y in pairs:
        if x != y:
            st["locals"].append((path, x, y))
    uses = {}
    for ins in dis.get_instructions(a):
        if ins.opname in ATTR_OPS | NAME_OPS:
            uses.setdefault(ins.argval, set()).add("attr" if ins.opname in ATTR_OPS else "name")
    for x, y in zip(a.co_names, b.co_names):
        if x != y:
            if "attr" in uses.get(x, {"attr"}):
                err.append(f"{path}: name {x}/{y} differs but is used as an attribute or import name")
            if st["glob"].setdefault(x, y) != y:
                err.append(f"{path}: global {x} maps to both {st['glob'][x]} and {y}")
            if st["globr"].setdefault(y, x) != x:
                err.append(f"{path}: globals {st['globr'][y]} and {x} both map to {y}")
        else:
            st["same_names"].add(x)
    if a.co_name != b.co_name:
        st["defnames"].append((path, a.co_name, b.co_name))
    if len(a.co_consts) != len(b.co_consts):
        err.append(f"{path}: constant count differs")
        return
    for ca, cb in zip(a.co_consts, b.co_consts):
        if isinstance(ca, types.CodeType) and isinstance(cb, types.CodeType):
            cmp_code(ca, cb, path + "/" + ca.co_name, st)
        elif isinstance(ca, str) and isinstance(cb, str) and ca != cb:
            # class-name constants and string annotations (from __future__ import annotations) carry names
            ta, tb = re.split(r"([A-Za-z_][A-Za-z0-9_]*)", ca), re.split(r"([A-Za-z_][A-Za-z0-9_]*)", cb)
            if len(ta) != len(tb) or ta[0::2] != tb[0::2]:
                err.append(f"{path}: constant differs: {ca!r:.60} vs {cb!r:.60}")
            else:
                st["defnames"] += [(path + " (name inside a string constant)", x, y) for x, y in zip(ta[1::2], tb[1::2]) if x != y]
        elif type(ca) is not type(cb) or repr(ca) != repr(cb):
            err.append(f"{path}: constant differs: {ca!r:.60} vs {cb!r:.60}")


total = {"files": 0, "identical_text": 0, "locals": 0, "globals": 0, "errors": 0}
fa, fb = list(targets(A)), list(targets(B))
assert fa == fb, "file lists differ"
for rel in fa:
    sa, sb = (A / rel).read_text(), (B / rel).read_text()
    st = {"err": [], "locals": [], "glob": {}, "globr": {}, "defnames": [], "same_names": set()}
    cmp_code(compile(sa, str(rel), "exec"), compile(sb, str(rel), "exec"), str(rel), st)
    for x, y in st["glob"].items():                 # a renamed global must not also appear unrenamed
        if x in st["same_names"] or y in st["same_names"]:
            st["err"].append(f"{rel}: global {x}/{y} renamed in some places but not in others")
    for path, x, y in st["defnames"]:               # def/class name changes must be those renamed globals
        if st["glob"].get(x) != y:
            st["err"].append(f"{path}: function/class name {x} vs {y} is not a renamed module-level name")
    total["files"] += 1
    total["identical_text"] += sa == sb
    total["locals"] += len(st["locals"]); total["globals"] += len(st["glob"]); total["errors"] += len(st["err"])
    print(f"{str(rel):34s} {'text identical' if sa == sb else 'text differs  '}  bytecode {'SAME' if not st['err'] else 'DIFFERENT'}"
          f"  local names differing {len(st['locals']):4d}  module names differing {len(st['glob']):3d}")
    for e in st["err"][:20]:
        print("    PROBLEM", e)
    if "--list" in sys.argv and (st["locals"] or st["glob"]):
        print("    module:", sorted(st["glob"].items()))
        print("    locals:", sorted({(x, y) for _p, x, y in st["locals"]}))
print("TOTAL", total, "=> SAME PROGRAM UP TO NAMES" if not total["errors"] else "=> DIFFERENT")
