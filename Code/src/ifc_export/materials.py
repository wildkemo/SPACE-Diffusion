"""Native IFC4 materials, multi-layer assemblies, constituent sets, and rendering styles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import ifcopenshell
import ifcopenshell.api.material as api_material
import ifcopenshell.api.style as api_style


@dataclass(frozen=True)
class MaterialSpec:
    """Base material name, BIM category, RGB surface color (0..1), and transparency (0..1)."""

    name: str
    category: str
    rgb: Tuple[float, float, float]
    transparency: float = 0.0


MATERIAL_SPECS: Dict[str, MaterialSpec] = {
    # Wall & slab layer materials
    "ext_plaster": MaterialSpec("Exterior Stucco Plaster", "Finish", (0.87, 0.86, 0.83), 0.0),
    "masonry_core": MaterialSpec("Structural Masonry Block", "Masonry", (0.72, 0.70, 0.68), 0.0),
    "insulation": MaterialSpec("Mineral Wool Insulation", "Insulation", (0.88, 0.82, 0.52), 0.0),
    "gypsum_board": MaterialSpec("Gypsum Wallboard", "Gypsum", (0.95, 0.94, 0.92), 0.0),
    "acoustic_core": MaterialSpec("Acoustic Metal Stud Core", "Insulation", (0.80, 0.78, 0.74), 0.0),
    "concrete": MaterialSpec("Reinforced Concrete", "Concrete", (0.74, 0.74, 0.72), 0.0),
    "screed": MaterialSpec("Cement Floor Screed", "Concrete", (0.80, 0.79, 0.76), 0.0),
    "balcony_stone": MaterialSpec("Exterior Stone Pavers", "Stone", (0.68, 0.67, 0.64), 0.0),
    "ceiling_plaster": MaterialSpec("Ceiling Acoustic Plaster", "Finish", (0.93, 0.93, 0.91), 0.0),
    # Room floor finishes (IfcCovering)
    "floor_wood": MaterialSpec("Warm Oak Hardwood Parquet", "Wood", (0.74, 0.58, 0.40), 0.0),
    "floor_tile": MaterialSpec("Porcelain Ceramic Tile", "Ceramic", (0.84, 0.86, 0.87), 0.0),
    "floor_stone": MaterialSpec("Exterior Slip-Resistant Stone", "Stone", (0.66, 0.66, 0.63), 0.0),
    # Door, window, railing & stair materials
    "door_front": MaterialSpec("Solid Hardwood Entry Door", "Wood", (0.40, 0.21, 0.11), 0.0),
    "door_int": MaterialSpec("Oak Veneer Interior Door", "Wood", (0.66, 0.48, 0.30), 0.0),
    "door_casing": MaterialSpec("Painted Timber Architrave", "Wood", (0.92, 0.91, 0.89), 0.0),
    "hardware_steel": MaterialSpec("Brushed Stainless Steel", "Metal", (0.76, 0.78, 0.80), 0.0),
    "window_frame": MaterialSpec("Anodized Aluminum Frame", "Metal", (0.22, 0.24, 0.27), 0.0),
    "window_sill": MaterialSpec("Precast Stone Window Sill", "Stone", (0.82, 0.81, 0.79), 0.0),
    "window_glass": MaterialSpec("Clear Double Glazing", "Glass", (0.48, 0.78, 0.90), 0.65),
    "railing": MaterialSpec("Powder-Coated Steel Railing", "Metal", (0.20, 0.22, 0.25), 0.0),
    "stair": MaterialSpec("Architectural Precast Concrete", "Concrete", (0.72, 0.70, 0.68), 0.0),
    # Translucent space volumes
    "space_living": MaterialSpec("Living Space Volume", "Space", (0.88, 0.88, 0.88), 0.88),
    "space_bedroom": MaterialSpec("Bedroom Space Volume", "Space", (0.40, 0.76, 0.65), 0.88),
    "space_bathroom": MaterialSpec("Bathroom Space Volume", "Space", (0.98, 0.55, 0.38), 0.88),
    "space_kitchen": MaterialSpec("Kitchen Space Volume", "Space", (0.55, 0.63, 0.80), 0.88),
    "space_storage": MaterialSpec("Storage Space Volume", "Space", (0.90, 0.63, 0.48), 0.88),
    "space_stair": MaterialSpec("Stair Space Volume", "Space", (0.62, 0.60, 0.78), 0.88),
    "space_corridor": MaterialSpec("Corridor Space Volume", "Space", (0.85, 0.82, 0.91), 0.88),
    "space_foyer": MaterialSpec("Foyer Space Volume", "Space", (0.98, 0.90, 0.80), 0.88),
    "space_balcony": MaterialSpec("Balcony Space Volume", "Space", (0.70, 0.70, 0.70), 0.88),
}


class MaterialLibrary:
    """Manages reusable `IfcMaterial`, `IfcMaterialLayerSet`, `IfcMaterialConstituentSet`, and `IfcSurfaceStyleRendering`."""

    def __init__(
        self,
        model: ifcopenshell.file,
        body_context: ifcopenshell.entity_instance,
        ext_wall_u: float,
        int_wall_u: float,
        slab_thick_u: float,
        balc_thick_u: float,
    ) -> None:
        self.model = model
        self.body_context = body_context
        self.materials: Dict[str, ifcopenshell.entity_instance] = {}
        self.styles: Dict[str, ifcopenshell.entity_instance] = {}
        self.layer_sets: Dict[str, ifcopenshell.entity_instance] = {}
        self.constituent_sets: Dict[str, ifcopenshell.entity_instance] = {}

        # 1. Base materials + IfcSurfaceStyleRendering (for universal Revit/Bonsai/Navisworks shading & glass alpha)
        for key, spec in MATERIAL_SPECS.items():
            mat = api_material.add_material(model, name=spec.name, category=spec.category)
            style = api_style.add_style(model, name=f"{spec.name} Style")
            r, g, b = spec.rgb
            api_style.add_surface_style(
                model,
                style=style,
                ifc_class="IfcSurfaceStyleRendering",
                attributes={
                    "SurfaceColour": {"Name": spec.name, "Red": r, "Green": g, "Blue": b},
                    "DiffuseColour": {"Name": spec.name, "Red": r, "Green": g, "Blue": b},
                    "Transparency": float(spec.transparency),
                    "ReflectanceMethod": "NOTDEFINED",
                },
            )
            api_style.assign_material_style(
                model, material=mat, style=style, context=body_context
            )
            self.materials[key] = mat
            self.styles[key] = style

        # 2. Multi-layer wall & slab assemblies (IfcMaterialLayerSet)
        self.layer_sets["wall_ext"] = self._create_layer_set(
            name="Exterior Wall Assembly",
            layers=[
                ("Exterior Finish", "ext_plaster", 0.10 * ext_wall_u),
                ("Structural Core", "masonry_core", 0.70 * ext_wall_u),
                ("Thermal Insulation", "insulation", 0.10 * ext_wall_u),
                ("Interior Finish", "gypsum_board", 0.10 * ext_wall_u),
            ],
        )
        self.layer_sets["wall_int"] = self._create_layer_set(
            name="Interior Partition Assembly",
            layers=[
                ("Gypsum Finish A", "gypsum_board", 0.15 * int_wall_u),
                ("Acoustic Core", "acoustic_core", 0.70 * int_wall_u),
                ("Gypsum Finish B", "gypsum_board", 0.15 * int_wall_u),
            ],
        )
        self.layer_sets["slab_floor"] = self._create_layer_set(
            name="Structural Floor Slab Assembly",
            layers=[
                ("Structural Slab", "concrete", 0.80 * slab_thick_u),
                ("Floor Screed", "screed", 0.20 * slab_thick_u),
            ],
        )
        self.layer_sets["slab_balcony"] = self._create_layer_set(
            name="Balcony Slab Assembly",
            layers=[
                ("Structural Slab", "concrete", 0.80 * balc_thick_u),
                ("Weathering Stone", "balcony_stone", 0.20 * balc_thick_u),
            ],
        )
        self.layer_sets["slab_roof"] = self._create_layer_set(
            name="Roof / Ceiling Slab Assembly",
            layers=[
                ("Ceiling Finish", "ceiling_plaster", 0.15 * slab_thick_u),
                ("Structural Slab", "concrete", 0.85 * slab_thick_u),
            ],
        )

        # 3. Multi-constituent assemblies for Doors & Windows (IfcMaterialConstituentSet)
        self.constituent_sets["door_front"] = self._create_constituent_set(
            name="Entry Door Constituents",
            constituents=[
                ("Frame", "door_casing"),
                ("Panel", "door_front"),
                ("Hardware", "hardware_steel"),
            ],
        )
        self.constituent_sets["door_int"] = self._create_constituent_set(
            name="Interior Door Constituents",
            constituents=[
                ("Frame", "door_casing"),
                ("Panel", "door_int"),
                ("Hardware", "hardware_steel"),
            ],
        )
        self.constituent_sets["window"] = self._create_constituent_set(
            name="Double-Glazed Window Constituents",
            constituents=[
                ("Frame", "window_frame"),
                ("Glazing", "window_glass"),
                ("Sill", "window_sill"),
            ],
        )

    def _create_layer_set(
        self,
        name: str,
        layers: Sequence[Tuple[str, str, float]],
    ) -> ifcopenshell.entity_instance:
        lset = api_material.add_material_set(
            self.model, name=name, set_type="IfcMaterialLayerSet"
        )
        for layer_name, mat_key, thickness in layers:
            layer = api_material.add_layer(
                self.model,
                layer_set=lset,
                material=self.materials[mat_key],
                name=layer_name,
            )
            layer.LayerThickness = float(max(thickness, 1e-4))
            layer.Category = MATERIAL_SPECS[mat_key].category
        return lset

    def _create_constituent_set(
        self,
        name: str,
        constituents: Sequence[Tuple[str, str]],
    ) -> ifcopenshell.entity_instance:
        cset = api_material.add_material_set(
            self.model, name=name, set_type="IfcMaterialConstituentSet"
        )
        for const_name, mat_key in constituents:
            c = api_material.add_constituent(
                self.model,
                constituent_set=cset,
                material=self.materials[mat_key],
                name=const_name,
            )
            c.Category = const_name
        return cset

    def assign_material_to_type(
        self,
        type_obj: ifcopenshell.entity_instance,
        material_obj: ifcopenshell.entity_instance,
    ) -> None:
        api_material.assign_material(
            self.model, products=[type_obj], material=material_obj
        )

    def assign_layer_set_usage(
        self,
        occurrence: ifcopenshell.entity_instance,
        layer_set_key: str,
        direction: str,
        offset_from_ref_line: float,
    ) -> ifcopenshell.entity_instance:
        usage = api_material.assign_material(
            self.model,
            products=[occurrence],
            type="IfcMaterialLayerSetUsage",
            material=self.layer_sets[layer_set_key],
        )
        # assign_material may return the RelAssociatesMaterial; grab the RelatingMaterial (IfcMaterialLayerSetUsage)
        usage_entity = (
            usage.RelatingMaterial
            if hasattr(usage, "RelatingMaterial")
            else usage
        )
        api_material.edit_layer_usage(
            self.model,
            usage=usage_entity,
            attributes={
                "LayerSetDirection": direction,
                "DirectionSense": "POSITIVE",
                "OffsetFromReferenceLine": float(offset_from_ref_line),
            },
        )
        return usage_entity

    def assign_product_material(self, product: ifcopenshell.entity_instance, key: str) -> None:
        mat = self.materials.get(key)
        if mat is not None:
            api_material.assign_material(self.model, products=[product], material=mat)

    def style_representation(self, representation: ifcopenshell.entity_instance, key: str) -> None:
        style = self.styles.get(key)
        if style is not None:
            api_style.assign_representation_styles(
                self.model, shape_representation=representation, styles=[style]
            )

    def style_item(self, item: ifcopenshell.entity_instance, key: str) -> None:
        style = self.styles.get(key)
        if style is not None:
            api_style.assign_item_style(self.model, item=item, style=style)
