"""LLM tool/function-calling schemas and dispatcher for systematic furniture retrieval.

Provides framework-agnostic `TOOL_SPECS`, ready-to-pass `OPENAI_TOOLS` and `ANTHROPIC_TOOLS`
definitions, and `FurnitureToolDispatcher` to execute tool calls against `FurnitureCatalogDB`.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence, Union

from furniture_db.query import FurnitureCatalogDB, SearchFilter

TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "name": "search_furniture",
        "description": (
            "Search the PostgreSQL furniture, lighting, and decor catalogue using hybrid semantic "
            "style matching plus strict room, category, placement-layer, and metric dimension filters. "
            "Always constrain max_width_m, max_depth_m, and max_height_m against the room's usable wall "
            "runs and window sill heights so every returned item physically fits."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Free-text aesthetic, style, material, or item description "
                        "(e.g., 'mid-century modern emerald velvet sofa', 'minimalist oak dining table')."
                    ),
                },
                "room_type": {
                    "type": "string",
                    "enum": [
                        "living",
                        "bedroom",
                        "bathroom",
                        "kitchen",
                        "balcony",
                        "storage",
                        "corridor",
                        "foyer",
                    ],
                    "description": "Target room type to filter suitable items.",
                },
                "categories": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional canonical categories (e.g., ['sofa', 'sectional'], ['coffee_table'], "
                        "['bed'], ['nightstand'], ['rug'], ['floor_lamp', 'table_lamp'], ['ceiling_light'], "
                        "['toilet', 'bathtub', 'shower', 'bathroom_sink', 'vanity'], "
                        "['kitchen_counter', 'kitchen_upper_cabinet', 'kitchen_sink', 'stove', 'fridge', "
                        "'dishwasher', 'microwave', 'range_hood', 'washing_machine', 'dryer'], ['tv'], "
                        "['radiator', 'fireplace', 'towel_rack'])."
                    ),
                },
                "layers": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["rug", "floor", "on_surface", "wall_mounted", "ceiling"],
                    },
                    "description": "Optional placement layer filter.",
                },
                "styles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional canonical style tags (e.g., ['modern', 'mid_century_modern', 'industrial', 'rustic']).",
                },
                "materials": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional material tags (e.g., ['wood', 'velvet', 'leather', 'metal']).",
                },
                "colors": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional color tags (e.g., ['grey', 'navy', 'beige', 'black']).",
                },
                "min_width_m": {"type": "number", "minimum": 0.0},
                "max_width_m": {"type": "number", "exclusiveMinimum": 0.0},
                "min_depth_m": {"type": "number", "minimum": 0.0},
                "max_depth_m": {"type": "number", "exclusiveMinimum": 0.0},
                "min_height_m": {"type": "number", "minimum": 0.0},
                "max_height_m": {"type": "number", "exclusiveMinimum": 0.0},
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 30,
                    "default": 10,
                    "description": "Maximum number of candidate items to return (default 10).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_furniture_items",
        "description": (
            "Fetch complete specifications (dimensions, clearances, allowed layers/rooms, style, "
            "materials, and 3D asset reference) for one or more exact catalogue_id values."
        ),
        "parameters": {
            "type": "object",
            "required": ["catalogue_ids"],
            "properties": {
                "catalogue_ids": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 50,
                    "items": {"type": "string"},
                    "description": "Exact catalogue_id values returned by search_furniture.",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "list_catalogue_facets",
        "description": (
            "Inspect available furniture categories, interior design styles, materials, and colors "
            "in the database, optionally scoped to a specific room_type."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "room_type": {
                    "type": "string",
                    "description": "Optional room type (e.g., 'living', 'bedroom', 'kitchen', 'foyer').",
                },
                "top_n": {
                    "type": "integer",
                    "minimum": 5,
                    "maximum": 100,
                    "default": 25,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "search_surface_materials",
        "description": (
            "Search the PostgreSQL ambientCG PBR surface materials catalogue (wallpapers, plasters, "
            "tiles, bricks, marble, terrazzo, travertine, concrete, wood floors, wood paneling, carpets, fabrics) "
            "for use in `<room_id>.finishes.json`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language style/finish query (e.g. 'warm beige travertine tile', 'herringbone oak wood floor', 'sage painted plaster')."},
                "surface_type": {"type": "string", "enum": ["wall", "floor", "ceiling"]},
                "room_type": {"type": "string"},
                "categories": {"type": "array", "items": {"type": "string"}},
                "styles": {"type": "array", "items": {"type": "string"}},
                "colors": {"type": "array", "items": {"type": "string"}},
                "limit": {"type": "integer", "minimum": 1, "maximum": 30, "default": 10},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_surface_materials",
        "description": "Fetch full specifications and PBR texture map paths for exact `material_id` values (e.g. 'acg:Tiles074').",
        "parameters": {
            "type": "object",
            "required": ["material_ids"],
            "properties": {
                "material_ids": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 50,
                    "items": {"type": "string"},
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "list_material_facets",
        "description": "Inspect available ambientCG PBR surface material categories, surface types, styles, and colors.",
        "parameters": {
            "type": "object",
            "properties": {
                "surface_type": {"type": "string", "enum": ["wall", "floor", "ceiling"]},
                "room_type": {"type": "string"},
                "top_n": {"type": "integer", "minimum": 5, "maximum": 100, "default": 30},
            },
            "additionalProperties": False,
        },
    },
]

# OpenAI / Gemini-compatible function-calling format
OPENAI_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": spec["name"],
            "description": spec["description"],
            "parameters": spec["parameters"],
        },
    }
    for spec in TOOL_SPECS
]

# Anthropic tool-use format
ANTHROPIC_TOOLS: List[Dict[str, Any]] = [
    {
        "name": spec["name"],
        "description": spec["description"],
        "input_schema": spec["parameters"],
    }
    for spec in TOOL_SPECS
]


def _as_str_tuple(val: Any) -> tuple[str, ...]:
    if not val:
        return ()
    if isinstance(val, str):
        return (val.strip(),) if val.strip() else ()
    return tuple(str(x).strip() for x in val if str(x).strip())


def _as_opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


class FurnitureToolDispatcher:
    """Dispatches LLM tool calls to a `FurnitureCatalogDB` instance."""

    def __init__(self, db: FurnitureCatalogDB, use_semantic: bool = True) -> None:
        self.db = db
        self.use_semantic = use_semantic

    def dispatch(
        self,
        tool_name: str,
        arguments: Union[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Execute a single LLM tool call and return a JSON-serializable response dict."""
        if isinstance(arguments, str):
            args = json.loads(arguments) if arguments.strip() else {}
        elif isinstance(arguments, dict):
            args = arguments
        else:
            raise TypeError(f"Tool arguments must be dict or JSON string, got {type(arguments).__name__}")

        if tool_name == "search_furniture":
            flt = SearchFilter(
                query=str(args["query"]).strip() if args.get("query") else None,
                room_type=str(args["room_type"]).strip().lower() if args.get("room_type") else None,
                categories=_as_str_tuple(args.get("categories")),
                layers=_as_str_tuple(args.get("layers")),
                styles=_as_str_tuple(args.get("styles")),
                materials=_as_str_tuple(args.get("materials")),
                colors=_as_str_tuple(args.get("colors")),
                min_width_m=_as_opt_float(args.get("min_width_m")),
                max_width_m=_as_opt_float(args.get("max_width_m")),
                min_depth_m=_as_opt_float(args.get("min_depth_m")),
                max_depth_m=_as_opt_float(args.get("max_depth_m")),
                min_height_m=_as_opt_float(args.get("min_height_m")),
                max_height_m=_as_opt_float(args.get("max_height_m")),
                limit=min(30, max(1, int(args.get("limit", 10)))),
                use_semantic=self.use_semantic,
            )
            if hasattr(self.db, "search_with_meta"):
                items, meta = self.db.search_with_meta(flt)
                out: Dict[str, Any] = {"count": len(items), "items": items}
                if meta.get("style_filter_relaxed"):
                    out["style_filter_relaxed"] = True
                return out
            items = self.db.search(flt)
            return {"count": len(items), "items": items}

        if tool_name == "get_furniture_items":
            cids = list(_as_str_tuple(args.get("catalogue_ids")))
            items = self.db.get_items(cids)
            return {"count": len(items), "items": items}

        if tool_name == "list_catalogue_facets":
            rt = str(args["room_type"]).strip().lower() if args.get("room_type") else None
            top_n = int(args.get("top_n", 25))
            return self.db.list_facets(room_type=rt, top_n=top_n)

        if tool_name == "search_surface_materials":
            items = self.db.search_materials(
                query=str(args["query"]).strip() if args.get("query") else None,
                surface_type=str(args["surface_type"]).strip().lower() if args.get("surface_type") else None,
                room_type=str(args["room_type"]).strip().lower() if args.get("room_type") else None,
                categories=_as_str_tuple(args.get("categories")),
                styles=_as_str_tuple(args.get("styles")),
                colors=_as_str_tuple(args.get("colors")),
                limit=min(30, max(1, int(args.get("limit", 10)))),
                use_semantic=self.use_semantic,
            )
            return {"count": len(items), "materials": items}

        if tool_name == "get_surface_materials":
            mids = list(_as_str_tuple(args.get("material_ids")))
            mats = self.db.get_materials(mids)
            return {"count": len(mats), "materials": mats}

        if tool_name == "list_material_facets":
            st = str(args["surface_type"]).strip().lower() if args.get("surface_type") else None
            rt = str(args["room_type"]).strip().lower() if args.get("room_type") else None
            top_n = int(args.get("top_n", 30))
            return self.db.list_material_facets(surface_type=st, room_type=rt, top_n=top_n)

        raise ValueError(f"Unknown furniture tool: {tool_name!r}")
