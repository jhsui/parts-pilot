"""The tools Claude can call, and the code that runs them.

Each tool has three parts:
  1. a JSON schema (TOOL_DEFINITIONS) that tells the model what inputs it takes,
  2. a Pydantic model that validates the inputs the model actually sent,
  3. a Python method on ToolBox that runs the query and returns plain JSON.

The model never touches the database directly. It can only ask for one of
these three operations, and bad inputs come back as an error result the model
can read and correct.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError
from typing_extensions import Literal

from app.db import connect, normalize_key
from app.retrieval import BM25Index, load_chunks

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "find_parts",
        "description": (
            "Look up brake pads and rotors that fit a vehicle, from the store's fitment "
            "catalog. Returns matching parts with SKU, name, position, material and price "
            "in CAD. Returns an empty list and a note if the vehicle is not in the catalog. "
            "Only recommend SKUs that this tool returned."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "year": {"type": "integer", "description": "Model year, e.g. 2019"},
                "make": {"type": "string", "description": "Vehicle make, e.g. Honda"},
                "model": {"type": "string", "description": "Vehicle model, e.g. Civic"},
                "part_type": {"type": "string", "enum": ["pads", "rotors"],
                              "description": "Optional filter"},
                "position": {"type": "string", "enum": ["front", "rear"],
                             "description": "Optional filter"},
            },
            "required": ["year", "make", "model"],
            "additionalProperties": False,
        },
    },
    {
        "name": "check_stock",
        "description": (
            "Check how many units of a SKU are in stock at each warehouse "
            "(Toronto ON, Calgary AB, Montreal QC, Columbus OH)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sku": {"type": "string", "description": "Part SKU, e.g. NB-P1007"},
            },
            "required": ["sku"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_policies",
        "description": (
            "Search the store's policy and help documents: warranty, returns, shipping, "
            "bedding-in new brakes, noise and vibration troubleshooting, and fitment help. "
            "Returns the most relevant sections with an id like 'warranty#coverage'. "
            "Cite those ids in your answer."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for, in plain words"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]


class FindPartsInput(BaseModel):
    year: int = Field(ge=1980, le=2030)
    make: str = Field(min_length=1)
    model: str = Field(min_length=1)
    part_type: Optional[Literal["pads", "rotors"]] = None
    position: Optional[Literal["front", "rear"]] = None


class CheckStockInput(BaseModel):
    sku: str = Field(min_length=1)


class SearchPoliciesInput(BaseModel):
    query: str = Field(min_length=2)


class ToolBox:
    """Runs tool calls against the SQLite catalog and the document index."""

    def __init__(self, db_path: Path, docs_dir: Path):
        self.db_path = db_path
        self.index = BM25Index(load_chunks(docs_dir))

    def _conn(self) -> sqlite3.Connection:
        return connect(self.db_path)

    # ---- tools -----------------------------------------------------------

    def find_parts(self, args: FindPartsInput) -> Dict[str, Any]:
        sql = """
            SELECT p.sku, p.name, p.part_type, p.position, p.material, p.price_cad,
                   f.make, f.model, f.year_start, f.year_end
            FROM fitments f JOIN parts p ON p.sku = f.sku
            WHERE f.make_key = ? AND f.model_key = ? AND ? BETWEEN f.year_start AND f.year_end
        """
        params: List[Any] = [normalize_key(args.make), normalize_key(args.model), args.year]
        if args.part_type:
            sql += " AND p.part_type = ?"
            params.append(args.part_type)
        if args.position:
            sql += " AND p.position = ?"
            params.append(args.position)
        sql += " ORDER BY p.part_type, p.position, p.price_cad"

        with self._conn() as conn:
            rows = [dict(r) for r in conn.execute(sql, params)]
            if rows:
                return {"vehicle": f"{args.year} {rows[0]['make']} {rows[0]['model']}",
                        "parts": rows}
            # Explain *why* nothing matched, so the model can tell the customer.
            known = conn.execute(
                "SELECT DISTINCT make, model, year_start, year_end FROM fitments "
                "WHERE make_key = ? AND model_key = ?",
                (normalize_key(args.make), normalize_key(args.model)),
            ).fetchall()
        if known:
            ranges = ", ".join(f"{r['year_start']}-{r['year_end']}" for r in known)
            note = (f"{known[0]['make']} {known[0]['model']} is in the catalog only for "
                    f"model years {ranges}, not {args.year}.")
        else:
            note = (f"No {args.make} {args.model} in the catalog. Do not guess a part; "
                    "suggest contacting support with the VIN.")
        return {"vehicle": f"{args.year} {args.make} {args.model}", "parts": [], "note": note}

    def check_stock(self, args: CheckStockInput) -> Dict[str, Any]:
        sku = args.sku.strip().upper()
        with self._conn() as conn:
            part = conn.execute("SELECT name FROM parts WHERE sku = ?", (sku,)).fetchone()
            if part is None:
                return {"sku": sku, "error": "Unknown SKU"}
            rows = conn.execute(
                "SELECT warehouse, qty FROM inventory WHERE sku = ? ORDER BY warehouse", (sku,)
            ).fetchall()
        stock = {r["warehouse"]: r["qty"] for r in rows}
        return {"sku": sku, "name": part["name"], "stock": stock,
                "total": sum(stock.values()), "in_stock": any(q > 0 for q in stock.values())}

    def search_policies(self, args: SearchPoliciesInput) -> Dict[str, Any]:
        results = self.index.search(args.query, top_k=3)
        return {
            "results": [
                {"id": r.chunk.id, "title": r.chunk.title, "text": r.chunk.text,
                 "score": r.score}
                for r in results
            ]
        }

    # ---- dispatcher ------------------------------------------------------

    _HANDLERS = {
        "find_parts": (FindPartsInput, "find_parts"),
        "check_stock": (CheckStockInput, "check_stock"),
        "search_policies": (SearchPoliciesInput, "search_policies"),
    }

    def run(self, name: str, raw_input: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        """Validate and run one tool call. Returns (result, is_error)."""
        handler = self._HANDLERS.get(name)
        if handler is None:
            return {"error": f"Unknown tool {name!r}"}, True
        model_cls, method = handler
        try:
            args = model_cls.model_validate(raw_input)
        except ValidationError as exc:
            # Sent back to the model as an error result so it can fix the call.
            return {"error": "Invalid input", "details": exc.errors(include_url=False)}, True
        return getattr(self, method)(args), False
