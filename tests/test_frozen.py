"""The package computes what the frozen files of the paper compute: same statements, other layout and comments."""
import ast
import hashlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "benchmarks" / "frozen"
pytestmark = pytest.mark.skipif(not FROZEN.exists(), reason="the frozen files come with the repository, not with the wheel")


def test_hashes():
    sha = lambda f: hashlib.sha256((FROZEN / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert sha("evida.py") == "030201de1fd7a380d841c9d70567c641a90013fdfc5ef4cdd223937eeab70b30"
    assert sha("evida.c") == "e8ebc5634938442bc208e6e31b125bc3be9b725cb81bbd8c6ef9f39f627f6de4"


def statements(path):
    """Syntax tree of the functions and the class, without docstrings; ct.c_double and _d are the same name."""
    out = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef)) or node.name == "_p":
            continue
        for sub in ast.walk(node):
            body = getattr(sub, "body", None)
            if isinstance(sub, (ast.FunctionDef, ast.ClassDef)) and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                del body[0]
        out.append(ast.dump(node).replace("Attribute(value=Name(id='ct', ctx=Load()), attr='c_double', ctx=Load())", "Name(id='_d', ctx=Load())"))
    return out


def test_python_statements():
    a, b = statements(FROZEN / "evida.py"), statements(ROOT / "evida" / "_model.py")
    assert len(a) == 3 and a == b


def test_c_tokens():
    def tokens(path):
        s = re.sub(r"/\*.*?\*/", " ", path.read_text(encoding="utf-8"), flags=re.S)
        return re.findall(r"\w+|[^\w\s]", s)

    a, b = tokens(FROZEN / "evida.c"), tokens(ROOT / "evida" / "_core.c")
    start = [i for i in range(len(b)) if b[i : i + 3] == ["#", "include", "<"] and b[i + 3] == "math"][0]
    assert a == b[start : start + len(a)]
    assert "PyInit__core" in b[start + len(a) :]
