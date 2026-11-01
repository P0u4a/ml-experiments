"""Assemble self-contained cloud sources without importing cloud SDKs."""
from persona_sdf.paths import ROOT


def source_bundle(resources=()):
    names = {str(p.relative_to(ROOT)) for p in (ROOT / "persona_sdf").rglob("*.py")}
    names.update({"persona_sdf/reference/LICENSE", "persona_sdf/reference/PROVENANCE.md"})
    names.update(resources)
    return {name: (ROOT / name).read_text() for name in sorted(names)}
