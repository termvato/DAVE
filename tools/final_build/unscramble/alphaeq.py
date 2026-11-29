"""Scope-aware check that two Python modules are the same program up to a consistent renaming of variables.

compare(src_a, src_b) -> (ok, problems, renames)
  1. Both trees must have identical structure: same node types, same constants, attribute names, keyword names,
     parameter names, import aliases, except-as names. Only Name ids, def/class names and global/nonlocal lists may
     differ.
  2. Every identifier occurrence is resolved to the scope that binds it (Python rules: function, lambda,
     comprehension, class, module; global/nonlocal honoured; class scopes skipped for free names). The pairing
     (binding scope, name in A) <-> (binding scope, name in B) must be a bijection. Names that resolve to no binding
     in the module (builtins) must be identical. Names bound by a parameter / import alias / except-as are pinned
     (identical by rule 1), so any Name that refers to them must be identical too.
  renames: list of (scope label, kind, name_a, name_b) for every binding whose name differs.
"""
import ast

FUNC = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
COMP = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
DYN = ("locals", "vars", "eval", "exec", "globals")


class Scope:
    def __init__(self, kind, label, parent, idx):
        self.kind, self.label, self.parent, self.idx = kind, label, parent, idx
        self.bound, self.globals_, self.nonlocals = set(), set(), set()
        self.dynamic = False


class Resolver:
    """Two passes over one tree with the same traversal: pass 1 collects bindings per scope, pass 2 emits
    (name, binding scope idx or -1, node kind) for every identifier occurrence, in traversal order."""

    def __init__(self, tree):
        self.tree = tree
        self.scopes = []
        self.occ = []
        self.mode = "bind"
        self._count = 0
        self._walk_module()
        self.mode = "use"
        self._count = 0
        self._walk_module()

    # ---- scope bookkeeping (scopes are created in pass 1 and revisited in the same order in pass 2)
    def _enter(self, kind, parent, label):
        if self.mode == "bind":
            s = Scope(kind, label, parent, len(self.scopes))
            self.scopes.append(s)
        else:
            s = self.scopes[self._count]
            assert s.kind == kind
        self._count += 1
        return s

    def _walk_module(self):
        s = self._enter("module", None, "<module>")
        for st in self.tree.body:
            self.visit(st, s)

    def _bind_scope(self, s):
        while s.kind == "comp":  # walrus inside a comprehension binds in the enclosing scope
            s = s.parent
        return s

    def _resolve(self, name, s):
        cur = s
        first = True
        while cur is not None:
            if cur.kind == "class" and not first:
                cur = cur.parent
                continue
            if name in cur.globals_:
                return self.scopes[0]
            if name in cur.bound and name not in cur.nonlocals:
                return cur
            first = False
            cur = cur.parent
        return None

    def _name(self, name, s, kind, binding, pinned=False):
        if self.mode == "bind":
            if binding and name not in s.globals_ and name not in s.nonlocals:
                s.bound.add(name)
            elif binding and name in s.globals_:
                self.scopes[0].bound.add(name)
            return
        r = self._resolve(name, s)
        self.occ.append((name, r.idx if r else -1, kind, pinned))

    def visit(self, node, s):
        if node is None:
            return
        if isinstance(node, list):
            for n in node:
                self.visit(n, s)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.visit(node.decorator_list, s)
            self._args_outer(node.args, s)
            self.visit(node.returns, s)
            self._name(node.name, s, "def", True)
            f = self._enter("func", s, f"{s.label}/{node.name}")
            self._args_inner(node.args, f)
            self._predeclare(node.body, f)
            self.visit(node.body, f)
            return
        if isinstance(node, ast.Lambda):
            self._args_outer(node.args, s)
            f = self._enter("func", s, f"{s.label}/<lambda>")
            self._args_inner(node.args, f)
            self.visit(node.body, f)
            return
        if isinstance(node, ast.ClassDef):
            self.visit(node.decorator_list, s)
            self.visit(node.bases, s)
            self.visit(node.keywords, s)
            self._name(node.name, s, "class", True)
            c = self._enter("class", s, f"{s.label}/{node.name}")
            self._predeclare(node.body, c)
            self.visit(node.body, c)
            return
        if isinstance(node, COMP):
            gens = node.generators
            self.visit(gens[0].iter, s)
            c = self._enter("comp", s, f"{s.label}/<comp>")
            self.visit(gens[0].target, c)
            self.visit(gens[0].ifs, c)
            for g in gens[1:]:
                self.visit(g.iter, c)
                self.visit(g.target, c)
                self.visit(g.ifs, c)
            if isinstance(node, ast.DictComp):
                self.visit(node.key, c)
                self.visit(node.value, c)
            else:
                self.visit(node.elt, c)
            return
        if isinstance(node, ast.NamedExpr):
            self.visit(node.value, s)
            tgt = self._bind_scope(s)
            if self.mode == "bind":
                self._name(node.target.id, tgt, "name", True)
            else:
                self._name(node.target.id, s, "name", True)
            return
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            if self.mode == "use":
                for n in node.names:
                    self._name(n, s, "decl", False)
            return
        if isinstance(node, ast.Name):
            self._name(node.id, s, "name", isinstance(node.ctx, (ast.Store, ast.Del)))
            if self.mode == "bind" and node.id in DYN:
                s.dynamic = True
            return
        if isinstance(node, ast.ExceptHandler):
            self.visit(node.type, s)
            if node.name:
                self._name(node.name, s, "except", True, pinned=True)
            self.visit(node.body, s)
            return
        if isinstance(node, ast.alias):
            self._name((node.asname or node.name).split(".")[0], s, "alias", True, pinned=True)
            return
        if isinstance(node, (ast.MatchAs, ast.MatchStar)):
            if node.name:
                self._name(node.name, s, "match", True, pinned=True)
        if isinstance(node, ast.MatchMapping) and node.rest:
            self._name(node.rest, s, "match", True, pinned=True)
        for child in ast.iter_child_nodes(node):
            self.visit(child, s)

    def _predeclare(self, body, s):
        """global / nonlocal declarations apply to the whole scope, wherever they appear in it."""
        if self.mode != "bind":
            return

        def walk(n):
            if isinstance(n, ast.Global):
                s.globals_.update(n.names)
            elif isinstance(n, ast.Nonlocal):
                s.nonlocals.update(n.names)
            if isinstance(n, FUNC + COMP + (ast.ClassDef,)):
                return
            for c in ast.iter_child_nodes(n):
                walk(c)
        for st in body:
            walk(st)

    def _args_outer(self, a, s):
        self.visit(a.defaults, s)
        self.visit(a.kw_defaults, s)
        for p in a.posonlyargs + a.args + a.kwonlyargs + [x for x in (a.vararg, a.kwarg) if x]:
            self.visit(p.annotation, s)

    def _args_inner(self, a, f):
        for p in a.posonlyargs + a.args + a.kwonlyargs + [x for x in (a.vararg, a.kwarg) if x]:
            self._name(p.arg, f, "param", True, pinned=True)


class _Blank(ast.NodeTransformer):
    def visit_Name(self, n):
        n.id = "N"
        return n

    def _d(self, n):
        n.name = "N"
        self.generic_visit(n)
        return n
    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _d

    def _g(self, n):
        n.names = ["N"] * len(n.names)
        return n
    visit_Global = visit_Nonlocal = _g


def skeleton(src):
    return ast.dump(_Blank().visit(ast.parse(src)), include_attributes=False)


def compare(src_a, src_b):
    problems, renames = [], []
    if skeleton(src_a) != skeleton(src_b):
        return False, ["structure differs (something other than variable names)"], []
    ra, rb = Resolver(ast.parse(src_a)), Resolver(ast.parse(src_b))
    if len(ra.occ) != len(rb.occ) or len(ra.scopes) != len(rb.scopes):
        return False, ["occurrence or scope count differs"], []
    fwd, bwd = {}, {}
    for (na, sa, ka, pa), (nb, sb, kb, pb) in zip(ra.occ, rb.occ):
        if ka != kb:
            problems.append(f"kind mismatch {ka}/{kb} for {na}/{nb}")
            continue
        if sa != sb:
            problems.append(f"{na}/{nb}: bound in different scopes ({ra.scopes[sa].label if sa >= 0 else 'builtin'} vs "
                            f"{rb.scopes[sb].label if sb >= 0 else 'builtin'})")
            continue
        if sa == -1:
            if na != nb:
                problems.append(f"unbound (builtin or star-import) name differs: {na} vs {nb}")
            continue
        if pa and na != nb:
            problems.append(f"pinned binding differs: {na} vs {nb}")
        if fwd.setdefault((sa, na), nb) != nb:
            problems.append(f"{ra.scopes[sa].label}: {na} maps to both {fwd[(sa, na)]} and {nb}")
        if bwd.setdefault((sa, nb), na) != na:
            problems.append(f"{ra.scopes[sa].label}: {bwd[(sa, nb)]} and {na} both map to {nb}")
    pinned = {(s, n) for (n, s, k, p) in ra.occ if p}
    for (s, na), nb in sorted(fwd.items()):
        if na == nb:
            continue
        sc = ra.scopes[s]
        if (s, na) in pinned:
            problems.append(f"{sc.label}: name bound by parameter/alias/except renamed {na} -> {nb}")
        if sc.kind == "class":
            problems.append(f"{sc.label}: class attribute renamed {na} -> {nb}")
        if sc.dynamic and sc.kind != "module":
            problems.append(f"{sc.label}: renamed {na} -> {nb} in a scope that uses locals()/eval()")
        renames.append((sc.label, sc.kind, na, nb))
    return not problems, problems, renames


if __name__ == "__main__":
    import sys
    ok, problems, renames = compare(open(sys.argv[1]).read(), open(sys.argv[2]).read())
    print("EQUIVALENT" if ok else "NOT EQUIVALENT", len(renames), "renamed bindings")
    for p in problems[:50]:
        print("  PROBLEM", p)
