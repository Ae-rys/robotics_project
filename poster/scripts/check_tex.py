"""Static checks for poster.tex (python poster/scripts/check_tex.py poster/poster.tex): brace balance, begin/end balance, included figures exist, TBD count."""
import re
import sys
from pathlib import Path

tex = Path(sys.argv[1])
src = tex.read_text(encoding="utf-8")
# strip comments (unescaped %)
lines = []
for ln in src.splitlines():
    out = re.sub(r"(?<!\\)%.*$", "", ln)
    lines.append(out)
body = "\n".join(lines)

depth = 0
for i, ln in enumerate(lines, 1):
    s = re.sub(r"\\[{}]", "", ln)
    for ch in s:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                print(f"line {i}: closing brace without opening")
                depth = 0
print("final brace depth:", depth)

sq = 0
stack = []
for i, ln in enumerate(lines, 1):
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", ln):
        kind, env = m.groups()
        if kind == "begin":
            stack.append((env, i))
        else:
            if not stack:
                print(f"line {i}: \\end{{{env}}} without begin")
            else:
                e, j = stack.pop()
                if e != env:
                    print(f"line {i}: \\end{{{env}}} closes \\begin{{{e}}} from line {j}")
print("unclosed envs:", stack)

gp = tex.parent / "figures"
for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body):
    f = m.group(1)
    ok = (gp / f).exists() or (tex.parent / f).exists()
    print(("OK   " if ok else "MISSING ") + f)

print("TBD occurrences:", len(re.findall(r"\\TBD\b", body)) - 1)  # minus the definition
# math dollars balance per line (rough)
for i, ln in enumerate(lines, 1):
    s = ln.replace(r"\$", "")
    if s.count("$") % 2:
        print(f"line {i}: odd number of $")
# non-ascii characters
for i, ln in enumerate(src.splitlines(), 1):
    bad = [c for c in ln if ord(c) > 127]
    if bad:
        print(f"line {i}: non-ASCII {bad}")
