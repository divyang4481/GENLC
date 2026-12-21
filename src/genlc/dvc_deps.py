"""T-ENG04: derive precise DVC code dependencies from the genlc import graph.

Historical stages depend on the whole ``src/genlc`` directory, so editing any module invalidates
every stage (AUDIT06 A06-07). For the new stages the dependency list is the transitive closure of
``genlc.*`` imports of the stage module, computed statically with ``ast`` (no import side effects).
``tests/test_audit06_package.py`` checks that ``dvc.yaml`` declares at least this closure.
"""
from __future__ import annotations

import ast
from pathlib import Path

SRC = Path("src/genlc")


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("genlc"):
            mods.add(node.module)
            for a in node.names:  # "from genlc import x" -> genlc.x if it is a module
                cand = f"{node.module}.{a.name}"
                if _module_path(cand) is not None:
                    mods.add(cand)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("genlc"):
                    mods.add(a.name)
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "import_module":
            if node.args and isinstance(node.args[0], ast.Constant) and str(node.args[0].value).startswith("genlc."):
                mods.add(str(node.args[0].value))
    return mods


def _module_path(mod: str, src: Path = SRC) -> Path | None:
    parts = mod.split(".")[1:]
    if not parts:
        return src / "__init__.py"
    p = src.joinpath(*parts)
    if p.with_suffix(".py").exists():
        return p.with_suffix(".py")
    if (p / "__init__.py").exists():
        return p / "__init__.py"
    return None


def module_closure(module: str, src: Path = SRC) -> list[str]:
    """Sorted POSIX paths of every genlc source file the module (transitively) imports, itself included."""
    seen: set[Path] = set()
    stack = [module]
    while stack:
        m = stack.pop()
        p = _module_path(m, src)
        if p is None or p in seen:
            continue
        seen.add(p)
        stack.extend(_imports(p))
    return sorted(p.as_posix() for p in seen if p.name != "__init__.py" or p.parent != src)
