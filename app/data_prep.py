"""Clean the raw catalog and inventory CSVs and load them into SQLite.

Run it with:  python -m app.data_prep

The raw files are deliberately messy (they imitate a supplier export). Every
fix and every rejected row goes into a data-quality report, so nothing is
dropped silently.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from app.config import get_settings
from app.db import connect, create_schema, normalize_key

PART_TYPE_ALIASES = {
    "pads": "pads", "pad": "pads", "brakepad": "pads", "brakepads": "pads",
    "rotors": "rotors", "rotor": "rotors", "brakerotor": "rotors", "brakerotors": "rotors",
}
POSITION_ALIASES = {"front": "front", "f": "front", "rear": "rear", "r": "rear", "back": "rear"}
MIN_YEAR, MAX_YEAR = 1980, 2030


@dataclass
class Rejected:
    file: str
    line: int
    sku: str
    reason: str


@dataclass
class QualityReport:
    catalog_rows_read: int = 0
    inventory_rows_read: int = 0
    parts_loaded: int = 0
    fitments_loaded: int = 0
    inventory_rows_loaded: int = 0
    duplicates_removed: int = 0
    fixes: Counter = field(default_factory=Counter)
    rejected: List[Rejected] = field(default_factory=list)
    conflicts: List[str] = field(default_factory=list)

    def reject(self, file: str, line: int, sku: str, reason: str) -> None:
        self.rejected.append(Rejected(file, line, sku, reason))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fixes"] = dict(sorted(self.fixes.items()))
        return d


@dataclass(frozen=True)
class Part:
    sku: str
    name: str
    part_type: str
    position: str
    material: str
    price_cad: float


@dataclass(frozen=True)
class Fitment:
    sku: str
    make: str
    model: str
    year_start: int
    year_end: int


def _canonical_spellings(values: Iterable[str]) -> Dict[str, str]:
    """Map each normalized key to its most common cleaned spelling.

    E.g. ["Honda", "Honda", "HONDA", " honda "] -> {"honda": "Honda"}.
    """
    by_key: Dict[str, Counter] = defaultdict(Counter)
    for v in values:
        cleaned = " ".join(v.split())
        if cleaned:
            by_key[normalize_key(cleaned)][cleaned] += 1
    return {k: c.most_common(1)[0][0] for k, c in by_key.items()}


def parse_price(raw: str) -> Optional[float]:
    text = raw.strip().upper().replace("CAD", "").replace("$", "").replace(",", "").strip()
    try:
        value = float(text)
    except ValueError:
        return None
    return round(value, 2) if value > 0 else None


def clean_catalog(
    rows: List[dict], report: QualityReport
) -> Tuple[Dict[str, Part], List[Fitment]]:
    report.catalog_rows_read = len(rows)
    makes = _canonical_spellings(r.get("make", "") for r in rows)
    models = _canonical_spellings(r.get("model", "") for r in rows)

    parts: Dict[str, Part] = {}
    fitments: List[Fitment] = []
    seen_fitments = set()

    for line, r in enumerate(rows, start=2):  # line 1 is the header
        sku = r.get("sku", "").strip().upper()
        def reject(reason: str, _line: int = line, _sku: str = sku) -> None:
            report.reject("catalog_raw.csv", _line, _sku, reason)

        if not sku:
            reject("missing SKU")
            continue

        raw_type = r.get("part_type", "")
        part_type = PART_TYPE_ALIASES.get(normalize_key(raw_type))
        if part_type is None:
            reject(f"unknown part_type {raw_type!r}")
            continue
        if raw_type.strip() != part_type:
            report.fixes["part_type_alias"] += 1

        raw_pos = r.get("position", "")
        position = POSITION_ALIASES.get(normalize_key(raw_pos))
        if position is None:
            reject(f"unknown position {raw_pos!r}")
            continue
        if raw_pos.strip() != position:
            report.fixes["position_alias"] += 1

        price = parse_price(r.get("price", ""))
        if price is None:
            reject(f"invalid price {r.get('price')!r}")
            continue
        if r.get("price", "").strip() != f"{price:.2f}":
            report.fixes["price_format"] += 1

        try:
            y0, y1 = int(r["year_start"]), int(r["year_end"])
        except (KeyError, ValueError):
            reject("year_start/year_end not integers")
            continue
        if y0 > y1:
            y0, y1 = y1, y0
            report.fixes["year_range_swapped"] += 1
        if y0 < MIN_YEAR or y1 > MAX_YEAR:
            reject(f"year range {y0}-{y1} outside {MIN_YEAR}-{MAX_YEAR}")
            continue

        raw_make, raw_model = r.get("make", ""), r.get("model", "")
        make = makes.get(normalize_key(raw_make), "")
        model = models.get(normalize_key(raw_model), "")
        if not make or not model:
            reject("missing make or model")
            continue
        if raw_make != make or raw_model != model:
            report.fixes["make_model_spelling"] += 1

        part = Part(sku, " ".join(r.get("name", "").split()), part_type, position,
                    r.get("material", "").strip().lower(), price)
        existing = parts.get(sku)
        if existing is None:
            parts[sku] = part
        elif existing != part:
            report.conflicts.append(
                f"line {line}: {sku} conflicts with an earlier row "
                f"(price {existing.price_cad} vs {part.price_cad}); kept the earlier row"
            )
            continue

        fit = Fitment(sku, make, model, y0, y1)
        key = (sku, normalize_key(make), normalize_key(model), y0, y1)
        if key in seen_fitments:
            report.duplicates_removed += 1
            continue
        seen_fitments.add(key)
        fitments.append(fit)

    return parts, fitments


def clean_inventory(
    rows: List[dict], known_skus: Iterable[str], report: QualityReport
) -> Dict[Tuple[str, str], int]:
    report.inventory_rows_read = len(rows)
    known = set(known_skus)
    warehouses = _canonical_spellings(r.get("warehouse", "") for r in rows)
    stock: Dict[Tuple[str, str], int] = {}

    for line, r in enumerate(rows, start=2):
        sku = r.get("sku", "").strip().upper()
        def reject(reason: str, _line: int = line, _sku: str = sku) -> None:
            report.reject("inventory_raw.csv", _line, _sku, reason)

        if sku not in known:
            reject("SKU not in catalog")
            continue
        raw_wh = r.get("warehouse", "")
        wh = warehouses.get(normalize_key(raw_wh))
        if not wh:
            reject("missing warehouse")
            continue
        if raw_wh != wh:
            report.fixes["warehouse_spelling"] += 1

        raw_qty = r.get("qty", "").strip()
        if not re.fullmatch(r"-?\d+", raw_qty):
            reject(f"quantity {r.get('qty')!r} is not a whole number")
            continue
        if raw_qty != r.get("qty", ""):
            report.fixes["qty_whitespace"] += 1
        qty = int(raw_qty)
        if qty < 0:
            # A negative count is a stock-keeping error, not real stock. Treat as 0
            # so we never promise parts we don't have.
            qty = 0
            report.fixes["negative_qty_set_to_zero"] += 1

        if (sku, wh) in stock:
            report.conflicts.append(
                f"inventory line {line}: second row for {sku} at {wh}; kept the first"
            )
            continue
        stock[(sku, wh)] = qty

    return stock


def read_csv(path: Path) -> List[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_database(raw_dir: Path, db_path: Path) -> QualityReport:
    report = QualityReport()
    parts, fitments = clean_catalog(read_csv(raw_dir / "catalog_raw.csv"), report)
    stock = clean_inventory(read_csv(raw_dir / "inventory_raw.csv"), parts.keys(), report)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    with connect(db_path) as conn:
        create_schema(conn)
        conn.executemany(
            "INSERT INTO parts VALUES (?, ?, ?, ?, ?, ?)",
            [(p.sku, p.name, p.part_type, p.position, p.material, p.price_cad)
             for p in parts.values()],
        )
        conn.executemany(
            "INSERT INTO fitments VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(f.sku, f.make, f.model, normalize_key(f.make), normalize_key(f.model),
              f.year_start, f.year_end) for f in fitments],
        )
        conn.executemany(
            "INSERT INTO inventory VALUES (?, ?, ?)",
            [(sku, wh, qty) for (sku, wh), qty in stock.items()],
        )
    report.parts_loaded = len(parts)
    report.fitments_loaded = len(fitments)
    report.inventory_rows_loaded = len(stock)
    return report


def main() -> int:
    settings = get_settings()
    report = build_database(settings.raw_dir, settings.db_path)
    out = settings.raw_dir.parent / "data_quality_report.json"
    out.write_text(json.dumps(report.to_dict(), indent=2) + "\n")
    print(f"Loaded {report.parts_loaded} parts, {report.fitments_loaded} fitments, "
          f"{report.inventory_rows_loaded} inventory rows into {settings.db_path}")
    print(f"Fixed: {dict(report.fixes)}")
    print(f"Duplicates removed: {report.duplicates_removed}")
    print(f"Rejected rows: {len(report.rejected)}, conflicts: {len(report.conflicts)}")
    print(f"Full report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
