"""Scramble our own Python in a public submission package (rename to meaningless names).

  python3 tools/scramble_public.py <package_repo_dir>

On every .py under <pkg>/rcpolicy except rcpolicy/vendor_engine (organisers' engine), consistently renames
to short meaningless names, conservatively, keeping behaviour identical:
  pass A - function-local variables (names bound by assignment/for/with/walrus inside a function body),
           never parameters, never names declared global/nonlocal, never names that also appear in a nested
           scope, never when the function uses locals()/vars()/eval()/exec()/globals().
  pass B - module-level private names (top-level def/class/assign) that are NOT imported anywhere in the
           package, NOT accessed as an attribute (x.NAME) anywhere, NOT bound by a parameter/except-as/import
           alias in their own module, and NOT referenced from any string literal.
Never touches: names in any string literal (getattr/json keys/flags RCP_*/RC_*/SK_*), dunders, the server
entry points (CodePolicy/Policy/load/act/weights_dir), keyword-argument names at call sites, attributes of
external libraries, or anything under vendor_engine. Run py_compile and the selftest afterwards.
"""
from __future__ import annotations
import ast
import keyword
import re
import string
import sys
from pathlib import Path

PROTECT_SUBSTR = ("RCP_", "RC_", "SK_")
HARD_KEEP = {
    "CodePolicy", "Policy", "ExamplePolicy", "load", "act", "weights_dir",
    "self", "cls",
}
_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef,
                ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _target_files(pkg: Path):
    root = pkg / "rcpolicy"
    for f in sorted(root.rglob("*.py")):
        if "vendor_engine" in f.parts or "__pycache__" in f.parts:
            continue
        yield f


def _all_package_files(pkg: Path):
    for f in sorted(pkg.rglob("*.py")):
        if "__pycache__" in f.parts:
            continue
        yield f


def _collect_global_protects(pkg: Path):
    imported = set()
    attr_names = set()
    string_tokens = set()
    tok_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    for f in _all_package_files(pkg):
        try:
            tree = ast.parse(f.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for a in node.names:
                    imported.add(a.asname or a.name)
                    imported.add(a.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    imported.add((a.asname or a.name).split(".")[0])
                    imported.add(a.name.split(".")[0])
            elif isinstance(node, ast.Attribute):
                attr_names.add(node.attr)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for t in tok_re.findall(node.value):
                    string_tokens.add(t)
    return imported, attr_names, string_tokens


class _NameGen:
    def __init__(self, used):
        self.used = set(used)
        self.n = 0
        self.alpha = string.ascii_lowercase + string.digits

    def fresh(self):
        while True:
            i = self.n
            self.n += 1
            i, r = divmod(i, len(self.alpha))
            s = "_" + self.alpha[r]
            while i:
                i, r = divmod(i, len(self.alpha))
                s += self.alpha[r]
            if s not in self.used and not keyword.iskeyword(s):
                self.used.add(s)
                return s


def _protected(name, string_tokens):
    if name in HARD_KEEP:
        return True
    if name.startswith("__") and name.endswith("__"):
        return True
    if any(s in name for s in PROTECT_SUBSTR):
        return True
    if name in string_tokens:
        return True
    return False


def _all_names(tree):
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            out.update(n.names)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
        elif isinstance(n, ast.alias):
            out.add(n.asname or n.name.split(".")[0])
    return out


def _names_in_nodes(nodes):
    out = set()
    for node in nodes:
        for n in ast.walk(node):
            if isinstance(n, ast.Name):
                out.add(n.id)
            elif isinstance(n, ast.arg):
                out.add(n.arg)
            elif isinstance(n, (ast.Global, ast.Nonlocal)):
                out.update(n.names)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(n.name)
            elif isinstance(n, ast.ExceptHandler) and n.name:
                out.add(n.name)
            elif isinstance(n, ast.alias):
                out.add(n.asname or n.name.split(".")[0])
    return out


def _nonname_bindings(nodes):
    """Names bound by a mechanism other than an ast.Name (params, except-as, import alias), across the
    given statement list and anything nested under it. Such names are unsafe to rename by Name rewriting."""
    out = set()
    for node in nodes:
        for n in ast.walk(node):
            if isinstance(n, ast.arg):
                out.add(n.arg)
            elif isinstance(n, ast.ExceptHandler) and n.name:
                out.add(n.name)
            elif isinstance(n, ast.alias):
                out.add(n.asname or n.name.split(".")[0])
    return out


def _own_scope_bindings(body):
    """Walk the statement list of one function body, collecting names bound by ast.Name Store/Del in this
    scope (not descending into nested scopes), plus global/nonlocal declarations and a dynamic-exec flag."""
    bindings = set()
    declared = set()
    dynamic = False

    def visit(node):
        nonlocal dynamic
        # inspect the node itself, then decide whether to descend
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            declared.update(node.names)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bindings.add(node.name)  # nested def/class name binds here; not renamed (it is in the nested set)
            return  # separate scope, do not descend
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return  # separate scope
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bindings.add(node.id)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in ("locals", "vars", "eval", "exec", "globals"):
            dynamic = True
        for child in ast.iter_child_nodes(node):
            visit(child)

    for stmt in body:
        visit(stmt)
    return bindings, declared, dynamic


def _rename_in_body(body, rename):
    """Rename ast.Name occurrences inside a function body, not descending into nested scopes."""
    def visit(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Name) and child.id in rename:
                child.id = rename[child.id]
            if isinstance(child, _SCOPE_NODES):
                continue
            visit(child)
    for stmt in body:
        visit(stmt)


def _params(fn):
    out = set()
    a = fn.args
    for grp in (a.posonlyargs, a.args, a.kwonlyargs):
        for p in grp:
            out.add(p.arg)
    if a.vararg:
        out.add(a.vararg.arg)
    if a.kwarg:
        out.add(a.kwarg.arg)
    return out


def _scramble_module(src, string_tokens, imported, attr_names):
    tree = ast.parse(src)
    gen = _NameGen(_all_names(tree))
    counts = {"locals": 0, "module_private": 0}

    # ---- pass B: module-private top-level names ----
    module_names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            module_names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    module_names.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            module_names.add(node.target.id)

    nonname = _nonname_bindings(tree.body)  # params/except/alias anywhere in this module
    mod_rename = {}
    for name in sorted(module_names):
        if _protected(name, string_tokens):
            continue
        if name in imported or name in attr_names or name in nonname:
            continue
        mod_rename[name] = gen.fresh()

    if mod_rename:
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in mod_rename:
                node.id = mod_rename[node.id]
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name in mod_rename:
                    node.name = mod_rename[node.name]
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                node.names = [mod_rename.get(x, x) for x in node.names]
        counts["module_private"] = len(mod_rename)

    # ---- pass A: function-local variables ----
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        bindings, declared, dynamic = _own_scope_bindings(fn.body)
        if dynamic:
            continue
        params = _params(fn)
        nonname_here = _nonname_bindings(fn.body)
        # names used by any nested scope in this function body -> skip (closure/global/shadow risk)
        nested = _names_in_nodes([c for stmt in fn.body for c in ast.walk(stmt)
                                  if isinstance(c, _SCOPE_NODES)])
        candidates = set()
        for name in bindings:
            if name in params or name in declared or name in nonname_here or name in nested:
                continue
            if _protected(name, string_tokens):
                continue
            candidates.add(name)
        if not candidates:
            continue
        rename = {c: gen.fresh() for c in sorted(candidates)}
        _rename_in_body(fn.body, rename)
        counts["locals"] += len(rename)

    out = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    compile(out, "<scramble>", "exec")
    return out, counts


def main() -> int:
    pkg = Path(sys.argv[1])
    imported, attr_names, string_tokens = _collect_global_protects(pkg)
    total = {"files": 0, "locals": 0, "module_private": 0}
    for f in _target_files(pkg):
        out, counts = _scramble_module(f.read_text(), string_tokens, imported, attr_names)
        f.write_text(out)
        total["files"] += 1
        total["locals"] += counts["locals"]
        total["module_private"] += counts["module_private"]
    print(f"scrambled {total['files']} files under {pkg}/rcpolicy: "
          f"{total['locals']} local vars, {total['module_private']} module-private names renamed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
