"""Streamlit "magic" renders the value of any bare expression statement that
is not a plain call (calls, docstrings, await/yield are skipped). A statement
like `_show(rows) if n else st.caption(...)` renders the DeltaGenerator that
st.caption returns, dumping Streamlit API docstrings into the page."""
import ast
from pathlib import Path

APP = Path(__file__).resolve().parent.parent / "app_1.py"
SKIPPED = (ast.Call, ast.Constant, ast.Await, ast.Yield, ast.YieldFrom)


def test_app_has_no_magic_rendered_expressions():
    src = APP.read_text()
    bad = [f"{n.lineno}: {ast.get_source_segment(src, n)}"
           for n in ast.walk(ast.parse(src))
           if isinstance(n, ast.Expr) and not isinstance(n.value, SKIPPED)]
    assert not bad, "bare expressions Streamlit magic would render:\n" + "\n".join(bad)
