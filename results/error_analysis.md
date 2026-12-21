import re
from collections import Counter
rows = [r for r in open("results/error_analysis.md").read().splitlines() if re.match(r"\|\s*\d+\s*\|", r)]
cells = [[c.strip() for c in r.split("|")[1:-1]] for r in rows]
print("labeled:", len(cells))
print("truncated:", sum(c[1] == "yes" for c in cells))
print("self-inconsistent:", sum(c[3] == "yes" for c in cells))
for cat, n in Counter(c[2] for c in cells).most_common():
    print(f"  {cat}: {n}")
