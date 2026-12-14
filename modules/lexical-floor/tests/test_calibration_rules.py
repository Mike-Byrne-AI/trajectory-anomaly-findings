"""Hold the 0.4.1 patch to the previously released 0.4.0 calculation and frozen calibration evidence.

This is source continuity, not a new calibration or cross-platform numerical equality. Expected digests were
computed from the prior committed source, not from the repaired tree. Numerical changes must not update these
digests merely to make a test pass: they need an explicit calibration decision and separate evidence.
"""
import ast
import hashlib
import json
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "lexical_floor"
BASELINE_REVISION = "6146ae91fd004d60871f5948e5383dcffd58d69d"
CALIBRATION_SHA256 = "c0e7de6118eb92c69570f8e3b4780af40cb2261c05345798e8792985b3d859f4"
CORE_SHA256 = {
    "__init__.py": "222130ea155e45f80b89261190ec8208c96bce776f8df10941e65f92bd9b69f7",
    "__main__.py": "149ed5886da64f6ea905e9d25eafc5211c6d0483c063b3f6ed5cb34c110238b0",
    "floor.py": "c618c1620817520eb62679861b348148e431343b4cc99057158a138764d8d714",
    "comparison.py": "06e6179b6f7b98081175d604f8cc1de5fb9fbd9ec998e847131fa7d51c4829a2",
    "grouped_folds.py": "7d7a4431687cc36259e8874ac541b16d9aaa6a2047d8b84300a92d124ace2dc2",
    "logistic.py": "b3865d2da69dc4f8710bd5a4e2515f13dbe277b8a512167424b95789bf1841c5",
    "metrics.py": "38730c71e35ff89cda99a5e7a341bc811b8c00405cfde607129d3512a5956ee7",
    "ngrams.py": "e47d493388f2428f86113f1e83a3c846ce9e079925f9cef8a9ccf8ab9e26dda4",
    "selfcheck.py": "d84739e2a3fbf935704b27d40d6c5c9a6693c8eabbc6060eb481d4097e016565",
    "tfidf.py": "61e51db229fd7382f58e76740c4da31af6e3b22bb1a84f6cf63565d97843104e",
}

CONTROL_WORDING = (
    "A control far above the grouped score means the bag can memorise groups. The grouped score is the floor.",
    "A control far above the grouped score shows higher scores when rows from the same groups can enter "
    "both training and evaluation. The gap alone does not establish memorisation. The grouped score is the floor.",
)


def _literal_assignment(node, name, allowed=None):
    return (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == name and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str) and (allowed is None or node.value.value in allowed))


class _ApprovedReportWording(ast.NodeTransformer):
    def visit_Constant(self, node):
        if isinstance(node.value, str) and node.value in CONTROL_WORDING:
            return ast.copy_location(ast.Constant(value="APPROVED_CONTROL_INTERPRETATION"), node)
        return node


def _stable_ast(value):
    """Canonical fields, omitting source locations and default-only fields added by newer parsers."""
    if isinstance(value, ast.AST):
        return {"node": type(value).__name__, "fields": {
            key: _stable_ast(item) for key, item in ast.iter_fields(value)
            if not (key == "type_params" and item == [])
            and not (isinstance(value, (ast.Import, ast.ImportFrom)) and key == "is_lazy"
                     and type(item) is int and item == 0)}}
    if isinstance(value, list):
        return [_stable_ast(item) for item in value]
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    return value


def core_digest(source, filename):
    tree = ast.parse(source)
    if filename == "floor.py":
        # Only the module docstring and a literal HELP string are presentation exclusions. Executable
        # expressions assigned to HELP are not excluded. Every function, including report_lines, stays.
        if (tree.body and isinstance(tree.body[0], ast.Expr)
                and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str)):
            tree.body.pop(0)
        tree.body = [node for node in tree.body if not _literal_assignment(node, "HELP")]
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "report_lines":
                _ApprovedReportWording().visit(node)
    elif filename == "__init__.py":
        tree.body = [node for node in tree.body
                     if not _literal_assignment(node, "__version__", {"0.4.0", "0.4.1"})]
    elif filename == "selfcheck.py":
        tree.body = [node for node in tree.body
                     if not _literal_assignment(node, "CALIBRATION_RULES_VERSION", {"0.4.0"})]
    encoded = json.dumps(_stable_ast(tree), sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                         allow_nan=False).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


@pytest.mark.parametrize("filename,expected", CORE_SHA256.items())
def test_calibrated_core_retains_the_preceding_releases_rules(filename, expected):
    assert core_digest((PACKAGE / filename).read_text(encoding="utf-8"), filename) == expected, filename


def test_core_readset_covers_the_command_exports_and_calibration_dependencies():
    assert set(CORE_SHA256) == {"__init__.py", "__main__.py", "floor.py", "comparison.py", "grouped_folds.py",
                               "logistic.py", "metrics.py", "ngrams.py", "selfcheck.py", "tfidf.py"}


@pytest.mark.parametrize("source", ["import os", "from pathlib import Path"])
def test_import_shape_omits_only_the_default_eager_marker(source):
    legacy = ast.parse(source).body[0]
    legacy._fields = tuple(key for key in legacy._fields if key != "is_lazy")
    current = ast.parse(source).body[0]
    if "is_lazy" not in current._fields:
        current._fields += ("is_lazy",)
    current.is_lazy = 0
    assert _stable_ast(current) == _stable_ast(legacy)
    for marker in (1, 2, False, None):
        current.is_lazy = marker
        assert _stable_ast(current)["fields"]["is_lazy"] is marker


def test_explicit_lazy_import_changes_the_digest():
    lazy_imports = "lazy import os\nlazy from pathlib import Path"
    try:
        ast.parse(lazy_imports)
    except SyntaxError:
        pytest.skip("this Python does not support explicit lazy imports")
    assert core_digest(lazy_imports, "sample.py") != core_digest(
        "import os\nfrom pathlib import Path", "sample.py")


def test_frozen_calibration_bytes_and_measured_version_are_unchanged():
    body = (PACKAGE / "calibration.json").read_text(encoding="utf-8")  # LF-normalized, like the package builder
    assert hashlib.sha256(body.encode("utf-8")).hexdigest() == CALIBRATION_SHA256
    assert json.loads(body)["measured_on"]["command"]["lexical-floor"] == "0.4.0"


@pytest.mark.parametrize("filename,before,after", [
    ("floor.py", "PENALTY_GRID = (0.1,", "PENALTY_GRID = (0.2,"),
    ("floor.py", '"cap_bytes": 512', '"cap_bytes": 513'),
    ("metrics.py", "1.0 / k + 1.0 / (k - 1)", "1.0 / k + 2.0 / (k - 1)"),
    ("comparison.py", "not p < alpha", "not p <= alpha"),
    ("selfcheck.py", "TOL = 1e-6", "TOL = 1e-5"),
    ("floor.py", 'lines += r["warnings"]', 'lines += []'),
    ("__init__.py", "from lexical_floor.metrics import auroc_rank,", "from lexical_floor.metrics import auroc,"),
])
def test_rule_gate_rejects_numerical_report_and_import_changes(filename, before, after):
    source = (PACKAGE / filename).read_text(encoding="utf-8")
    assert source.count(before) == 1
    assert core_digest(source.replace(before, after), filename) != CORE_SHA256[filename]


def test_only_the_approved_report_literal_is_normalized():
    source = (PACKAGE / "floor.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    report = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "report_lines")
    statement = next(node for node in ast.walk(report)
                     if isinstance(node, ast.Constant) and node.value == CONTROL_WORDING[1])
    statement.value = "A control far above the grouped score proves memorisation."
    assert core_digest(ast.unparse(tree), "floor.py") != CORE_SHA256["floor.py"]


def test_a_dynamic_help_assignment_is_not_treated_as_presentation():
    source = (PACKAGE / "floor.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    help_node = next(node for node in tree.body if _literal_assignment(node, "HELP"))
    help_node.value = ast.Call(func=ast.Name(id="change_defaults", ctx=ast.Load()), args=[], keywords=[])
    assert core_digest(ast.unparse(tree), "floor.py") != CORE_SHA256["floor.py"]
