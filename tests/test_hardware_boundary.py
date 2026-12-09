"""Hard rule 1, checked by reading source text: nothing under src/ or tests/ imports hardware/, and the files in
hardware/ are at least valid Python. Nothing here imports or runs hardware code."""

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def imported_modules(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_nothing_outside_hardware_imports_it():
    offenders = [str(p.relative_to(REPO)) for folder in ("src", "tests") for p in sorted((REPO / folder).rglob("*.py"))
                 if "hardware" in imported_modules(p)]
    assert offenders == []


def test_hardware_files_parse_and_keep_serial_out():
    files = sorted((REPO / "hardware").glob("*.py"))
    assert files
    for p in files:
        modules = imported_modules(p)  # raises SyntaxError if the file does not parse
        assert "serial" not in modules, f"{p.name} imports pyserial; only the controller process opens the port"
        if p.name != "arm.py":
            assert "parol6" not in modules, f"{p.name} calls the PAROL6 API directly; go through hardware/arm.py"
