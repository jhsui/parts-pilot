from app.data_prep import QualityReport, clean_catalog, clean_inventory, parse_price

BASE = dict(sku="NB-P1", name="Ceramic Front Pads", part_type="pads", position="front",
            material="ceramic", price="50.00", make="Honda", model="Civic",
            year_start="2016", year_end="2021")


def row(**changes):
    return {**BASE, **changes}


def test_parse_price_handles_symbols_and_rejects_garbage():
    assert parse_price("$54.99") == 54.99
    assert parse_price("54.99 CAD") == 54.99
    assert parse_price(" 1,299.00 ") == 1299.0
    assert parse_price("call for price") is None
    assert parse_price("0") is None
    assert parse_price("-5") is None


def test_messy_values_are_normalized_and_counted():
    report = QualityReport()
    rows = [
        row(),
        row(sku="NB-P2", part_type="Brake Pad", position="F", price="$40.00", make="  honda "),
        row(sku="NB-P3", year_start="2021", year_end="2016"),
    ]
    parts, fitments = clean_catalog(rows, report)

    assert parts["NB-P2"].part_type == "pads"
    assert parts["NB-P2"].position == "front"
    assert parts["NB-P2"].price_cad == 40.0
    assert {f.make for f in fitments} == {"Honda"}
    swapped = next(f for f in fitments if f.sku == "NB-P3")
    assert (swapped.year_start, swapped.year_end) == (2016, 2021)
    assert report.fixes["part_type_alias"] == 1
    assert report.fixes["position_alias"] == 1
    assert report.fixes["year_range_swapped"] == 1


def test_bad_rows_are_rejected_with_a_reason():
    report = QualityReport()
    rows = [row(sku=""), row(sku="NB-P2", price="n/a"), row(sku="NB-P3", part_type="caliper"),
            row(sku="NB-P4", year_start="1900", year_end="1901")]
    parts, _ = clean_catalog(rows, report)

    assert parts == {}
    reasons = [r.reason for r in report.rejected]
    assert reasons[0] == "missing SKU"
    assert "invalid price" in reasons[1]
    assert "unknown part_type" in reasons[2]
    assert "outside" in reasons[3]


def test_duplicates_removed_and_conflicts_reported():
    report = QualityReport()
    rows = [row(), row(), row(price="99.00"), row(year_start="2022", year_end="2023")]
    parts, fitments = clean_catalog(rows, report)

    assert parts["NB-P1"].price_cad == 50.0          # first row wins
    assert report.duplicates_removed == 1
    assert len(report.conflicts) == 1
    assert len(fitments) == 2                        # original + extra model years


def test_inventory_cleaning():
    report = QualityReport()
    rows = [
        {"sku": "NB-P1", "warehouse": "Toronto, ON", "qty": " 12 "},
        {"sku": "NB-P1", "warehouse": "Toronto, ON", "qty": "3"},     # second row, same place
        {"sku": "NB-P2", "warehouse": "Toronto, ON", "qty": "-4"},
        {"sku": "NB-P2", "warehouse": "Calgary, AB", "qty": "lots"},
        {"sku": "NB-X9", "warehouse": "Toronto, ON", "qty": "5"},
    ]
    stock = clean_inventory(rows, {"NB-P1", "NB-P2"}, report)

    assert stock[("NB-P1", "Toronto, ON")] == 12
    assert stock[("NB-P2", "Toronto, ON")] == 0
    assert report.fixes["negative_qty_set_to_zero"] == 1
    assert len(report.rejected) == 2
    assert len(report.conflicts) == 1


def test_real_sample_data_loads(db_path, toolbox):
    # The shipped sample files should load cleanly with the expected counts.
    with toolbox._conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM parts").fetchone()[0] == 50
        assert conn.execute("SELECT COUNT(*) FROM inventory WHERE qty < 0").fetchone()[0] == 0
