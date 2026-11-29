"""Strip comments and docstrings from our own Python in a public submission package (the bible, rule 3).

  python3 tools/strip_public.py <package_repo_dir>

Rewrites every .py under <dir>/rcpolicy except rcpolicy/vendor_engine (organisers' engine) with ast.unparse:
behaviour is unchanged (same AST minus docstrings). Run the selftest afterwards.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path


class _Doc(ast.NodeTransformer):
    def _strip(self, node):
        self.generic_visit(node)
        b = getattr(node, "body", None)
        if b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant) \
                and isinstance(b[0].value.value, str):
            node.body = b[1:] or [ast.Pass()]
        return node

    visit_Module = visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _strip


def main() -> int:
    root = Path(sys.argv[1]) / "rcpolicy"
    n = 0
    for f in sorted(root.rglob("*.py")):
        if "vendor_engine" in f.parts or "__pycache__" in f.parts:
            continue
        src = f.read_text()
        tree = _Doc().visit(ast.parse(src))
        out = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
        compile(out, str(f), "exec")
        f.write_text(out)
        n += 1
    print(f"stripped {n} files under {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
