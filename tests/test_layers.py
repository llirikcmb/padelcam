"""The packages are layered as the stages are (docs/pipeline.md): each
imports only those below it, and the shared modules import no layer
above the ones they need."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "padelcam"
# bottom first; a module may import its own layer and the ones before it
LAYERS = ["media", "geometry", "people", "ball", "play", "output", "cli"]
# shared modules, and the layers each may import
SHARED = {"config": {"geometry"}, "files": {"geometry", "people"}, "trees": set()}


def layer_of(module: str) -> str:
    parts = module.split(".")
    return parts[1] if len(parts) > 1 else ""


def imports(path: Path) -> set[str]:
    out = set()
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            if n.module == "padelcam":
                out.update(f"padelcam.{a.name}" for a in n.names)
            elif n.module.startswith("padelcam."):
                out.add(n.module)
        elif isinstance(n, ast.Import):
            out.update(a.name for a in n.names if a.name.startswith("padelcam."))
    return out


def modules():
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC.parent).with_suffix("")
        yield ".".join(rel.parts).removesuffix(".__init__"), path


@pytest.mark.parametrize("name,path", list(modules()), ids=lambda x: str(x))
def test_imports_go_down(name, path):
    own = layer_of(name)
    for dep in imports(path):
        to = layer_of(dep)
        if to in SHARED or to == own:
            continue
        if own in SHARED:
            assert to in SHARED[own], f"{name} imports {dep}"
        elif own in LAYERS:
            assert to in LAYERS[: LAYERS.index(own)], f"{name} imports {dep}"


def test_every_module_has_a_layer():
    for name, _ in modules():
        own = layer_of(name)
        assert own in LAYERS or own in SHARED or name == "padelcam", name
