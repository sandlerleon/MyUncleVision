# -*- coding: utf-8 -*-
"""Flatten main.tex (expand every \\input) into one file for submission.  python flatten.py OUT.tex"""
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAT = re.compile(r"\\input\{([^}]+)\}")


def expand(t):
    def rep(m):
        n = m.group(1)
        f = os.path.join(HERE, n if os.path.exists(os.path.join(HERE, n)) else n + ".tex")
        return expand(io.open(f, encoding="utf-8").read().rstrip("\n"))
    return PAT.sub(rep, t)


flat = expand(io.open(os.path.join(HERE, "main.tex"), encoding="utf-8").read())
assert "\\input{" not in flat
io.open(sys.argv[1], "w", encoding="utf-8").write(flat)
print("flattened", len(flat), "characters ->", sys.argv[1])
