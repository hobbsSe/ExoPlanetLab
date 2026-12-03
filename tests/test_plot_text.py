"""Plot text works whatever the user's matplotlib settings (issue #2)."""

import ast
import os

import matplotlib
matplotlib.use('Agg')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_usetex_is_switched_off_for_our_figures():
    import importlib
    import matplotlib.pyplot as plt
    import plot_orbit
    plt.rcParams['text.usetex'] = True          # as in a user's matplotlibrc
    importlib.reload(plot_orbit)
    assert plt.rcParams['text.usetex'] is False


def test_plot_strings_are_ascii():
    """Non-ASCII characters in figure text fail under LaTeX on some systems;
    plot_orbit.py writes symbols as mathtext instead. Docstrings are exempt."""
    src = open(os.path.join(ROOT, 'plot_orbit.py'), encoding='utf-8').read()
    tree = ast.parse(src)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)):
            d = ast.get_docstring(node, clean=False)
            if d is not None:
                docstrings.add(d)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value not in docstrings and any(ord(c) > 127 for c in node.value):
                bad.append((node.lineno, node.value[:60]))
    # text written to summary.txt (not a figure) may keep its symbols
    bad = [b for b in bad if not b[1].lstrip().startswith(('NOT CONVERGED', 'Log evidence'))
           and ' ± ' not in b[1]]
    assert not bad, bad
