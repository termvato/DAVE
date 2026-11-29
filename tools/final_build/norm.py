import ast, sys, pathlib
root = pathlib.Path(sys.argv[1]) / 'rcpolicy'; n = 0
for p in sorted(root.rglob('*.py')):
    if 'vendor_engine' in p.parts: continue
    s = p.read_text(); p.write_text(ast.unparse(ast.parse(s)) + '\n'); n += 1
print('normalised', n, 'files (names kept)')
