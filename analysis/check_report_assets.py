"""Read-only preflight for the tables and figures used in the project report.

Run from the repository root: python -m analysis.check_report_assets
"""

import csv
import hashlib
import json
from pathlib import Path

FIGURES = tuple(f"F{i}" for i in range(1, 6))
TABLES = tuple(f"T{i}" for i in range(1, 7))


def check_csv(path: Path, root: Path) -> list[str]:
    label = str(path.relative_to(root))
    if not path.is_file():
        return [f"{label}: missing CSV"]
    try:
        with path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.reader(source)
            header = next(reader, [])
            if not header or any(not cell.strip() for cell in header):
                return [f"{label}: incomplete CSV header"]
            if not any(row and any(cell.strip() for cell in row) for row in reader):
                return [f"{label}: no data rows"]
    except (OSError, UnicodeError, csv.Error) as error:
        return [f"{label}: cannot read CSV ({error})"]
    return []


def check_manifest(folder: Path, filename: str, root: Path) -> list[str]:
    path = folder / filename
    label = str(path.relative_to(root))
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        return [f"{label}: cannot read manifest ({error})"]
    outputs = manifest.get("outputs_sha256")
    if not isinstance(outputs, dict) or not outputs:
        return [f"{label}: no output hashes"]
    issues = []
    for name, expected in outputs.items():
        target = folder / name
        if not target.is_file():
            issues.append(f"{target.relative_to(root)}: missing manifest output")
        elif hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            issues.append(f"{target.relative_to(root)}: SHA-256 mismatch")
    return issues


def check_validation(folder: Path, filename: str, root: Path) -> list[str]:
    path = folder / filename
    label = str(path.relative_to(root))
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        return [f"{label}: cannot read validation ({error})"]
    if results.get("ALL_PASS") is not True:
        return [f"{label}: recorded validation did not pass"]
    return [f"{label}: failed check: {name}" for name, value in results.items()
            if isinstance(value, dict) and value.get("PASS") is False]


def check_assets(root: Path) -> list[str]:
    issues = []
    figures = root / "analysis" / "figures"
    tables = root / "analysis" / "tables"
    for name in FIGURES:
        png, pdf = figures / f"{name}.png", figures / f"{name}.pdf"
        if not png.is_file() or not png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
            issues.append(f"{png.relative_to(root)}: missing or invalid PNG")
        if not pdf.is_file() or not pdf.read_bytes().startswith(b"%PDF-"):
            issues.append(f"{pdf.relative_to(root)}: missing or invalid PDF")
        issues.extend(check_csv(figures / f"{name}_data.csv", root))
    for name in TABLES:
        issues.extend(check_csv(tables / f"{name}.csv", root))
        markdown = tables / f"{name}.md"
        if not markdown.is_file() or not any(line.strip().startswith("|")
                for line in markdown.read_text(encoding="utf-8").splitlines()):
            issues.append(f"{markdown.relative_to(root)}: missing or empty Markdown table")
    issues.extend(check_manifest(figures, "figures_manifest.json", root))
    issues.extend(check_manifest(tables, "tables_manifest.json", root))
    issues.extend(check_validation(figures, "figures_validation.json", root))
    issues.extend(check_validation(tables, "tables_validation.json", root))
    return issues


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    problems = check_assets(root)
    for problem in problems:
        print(f"FAIL  {problem}")
    if problems:
        print(f"{len(problems)} issue(s) found")
        return 1
    print("PASS  Report figures, tables, manifests and recorded validations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
