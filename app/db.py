"""SQLite schema and connection helper."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS parts (
    sku        TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    part_type  TEXT NOT NULL CHECK (part_type IN ('pads', 'rotors')),
    position   TEXT NOT NULL CHECK (position IN ('front', 'rear')),
    material   TEXT NOT NULL,
    price_cad  REAL NOT NULL CHECK (price_cad > 0)
);

CREATE TABLE IF NOT EXISTS fitments (
    sku        TEXT NOT NULL REFERENCES parts(sku),
    make       TEXT NOT NULL,
    model      TEXT NOT NULL,
    make_key   TEXT NOT NULL,
    model_key  TEXT NOT NULL,
    year_start INTEGER NOT NULL,
    year_end   INTEGER NOT NULL,
    CHECK (year_start <= year_end),
    UNIQUE (sku, make_key, model_key, year_start, year_end)
);

CREATE TABLE IF NOT EXISTS inventory (
    sku       TEXT NOT NULL REFERENCES parts(sku),
    warehouse TEXT NOT NULL,
    qty       INTEGER NOT NULL CHECK (qty >= 0),
    PRIMARY KEY (sku, warehouse)
);

CREATE INDEX IF NOT EXISTS idx_fitments_vehicle ON fitments (make_key, model_key);
"""


def normalize_key(value: str) -> str:
    """Lower-case and drop everything except letters and digits.

    "F-150", "f150" and " F 150 " all become "f150", so lookups don't depend
    on how a customer types the model name.
    """
    return re.sub(r"[^a-z0-9]", "", value.lower())


def connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
