"""Standard AIA-style architectural CAD layer definitions for DXF export."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from ezdxf.document import Drawing


@dataclass(frozen=True)
class LayerSpec:
    """DXF layer metadata (ACI color, linetype, and lineweight in 1/100 mm)."""

    name: str
    color: int
    linetype: str = "CONTINUOUS"
    lineweight: int = 25  # 0.25 mm
    description: str = ""


LAYER_SPECS: Dict[str, LayerSpec] = {
    "A-WALL-EXT": LayerSpec(
        name="A-WALL-EXT",
        color=7,
        linetype="CONTINUOUS",
        lineweight=50,
        description="Exterior structural walls (double-line, cut at openings)",
    ),
    "A-WALL-INT": LayerSpec(
        name="A-WALL-INT",
        color=7,
        linetype="CONTINUOUS",
        lineweight=35,
        description="Interior partition walls (double-line, cut at openings)",
    ),
    "A-WALL-PATT": LayerSpec(
        name="A-WALL-PATT",
        color=8,
        linetype="CONTINUOUS",
        lineweight=13,
        description="Wall poche / architectural section hatch",
    ),
    "A-DOOR": LayerSpec(
        name="A-DOOR",
        color=3,
        linetype="CONTINUOUS",
        lineweight=25,
        description="Door jambs and door leaf panels",
    ),
    "A-DOOR-SWING": LayerSpec(
        name="A-DOOR-SWING",
        color=8,
        linetype="CONTINUOUS",
        lineweight=13,
        description="90-degree architectural door swing arcs",
    ),
    "A-GLAZ": LayerSpec(
        name="A-GLAZ",
        color=4,
        linetype="CONTINUOUS",
        lineweight=25,
        description="Window frames, sills, and glazing mullions",
    ),
    "A-BALC": LayerSpec(
        name="A-BALC",
        color=9,
        linetype="CONTINUOUS",
        lineweight=25,
        description="Balcony slab outlines and parapet railings",
    ),
    "A-STAIR": LayerSpec(
        name="A-STAIR",
        color=6,
        linetype="CONTINUOUS",
        lineweight=20,
        description="Stair treads, risers, and direction arrow",
    ),
    "A-AREA-BDRY": LayerSpec(
        name="A-AREA-BDRY",
        color=252,
        linetype="CONTINUOUS",
        lineweight=9,
        description="Closed room space boundaries for BIM / area takeoff",
    ),
    "A-AREA-OPEN": LayerSpec(
        name="A-AREA-OPEN",
        color=8,
        linetype="DASHED",
        lineweight=13,
        description="Open-plan zone transitions (adjacency edges without wall)",
    ),
    "A-AREA-IDEN": LayerSpec(
        name="A-AREA-IDEN",
        color=7,
        linetype="CONTINUOUS",
        lineweight=18,
        description="Room identification labels and net floor areas",
    ),
    "A-DIMS": LayerSpec(
        name="A-DIMS",
        color=1,
        linetype="CONTINUOUS",
        lineweight=18,
        description="Exterior architectural linear dimensions",
    ),
    "A-ANNO-TITL": LayerSpec(
        name="A-ANNO-TITL",
        color=7,
        linetype="CONTINUOUS",
        lineweight=25,
        description="Plan title block, area summary, and scale notes",
    ),
}


def setup_layers(doc: Drawing) -> None:
    """Create all standard architectural layers on an `ezdxf` Drawing."""
    for spec in LAYER_SPECS.values():
        linetype = spec.linetype if spec.linetype in doc.linetypes else "CONTINUOUS"
        if spec.name in doc.layers:
            layer = doc.layers.get(spec.name)
            layer.color = spec.color
            layer.dxf.linetype = linetype
            layer.dxf.lineweight = spec.lineweight
        else:
            doc.layers.add(
                name=spec.name,
                color=spec.color,
                linetype=linetype,
                lineweight=spec.lineweight,
            )
