import pytest


def test_find_parts_matches_regardless_of_spelling(toolbox):
    for make, model in [("Ford", "F-150"), ("ford", "f150"), ("FORD", "F 150")]:
        result, is_error = toolbox.run("find_parts", {"year": 2018, "make": make, "model": model})
        assert not is_error
        assert len(result["parts"]) == 5
        assert result["vehicle"] == "2018 Ford F-150"


def test_find_parts_filters(toolbox):
    result, _ = toolbox.run("find_parts", {"year": 2019, "make": "Honda", "model": "Civic",
                                           "part_type": "pads", "position": "front"})
    assert {p["sku"] for p in result["parts"]} == {"NB-P1007", "NB-P1014"}


def test_find_parts_explains_wrong_year(toolbox):
    result, _ = toolbox.run("find_parts", {"year": 2010, "make": "Honda", "model": "Civic"})
    assert result["parts"] == []
    assert "2016-2021" in result["note"]


def test_find_parts_unknown_vehicle_says_not_to_guess(toolbox):
    result, _ = toolbox.run("find_parts", {"year": 2018, "make": "Subaru", "model": "Outback"})
    assert result["parts"] == []
    assert "Do not guess" in result["note"]


def test_extra_fitment_row_extends_model_years(toolbox):
    # The raw data lists NB-P1007 a second time for 2022-2023 Civics.
    result, _ = toolbox.run("find_parts", {"year": 2023, "make": "Honda", "model": "Civic"})
    assert [p["sku"] for p in result["parts"]] == ["NB-P1007"]


def test_check_stock(toolbox):
    result, is_error = toolbox.run("check_stock", {"sku": "nb-p1007"})
    assert not is_error
    assert result["stock"]["Toronto, ON"] == 14
    assert result["in_stock"] is True

    out, _ = toolbox.run("check_stock", {"sku": "NB-P1021"})
    assert out["in_stock"] is False and out["total"] == 0

    unknown, _ = toolbox.run("check_stock", {"sku": "NB-P0000"})
    assert unknown["error"] == "Unknown SKU"


@pytest.mark.parametrize("name,args", [
    ("find_parts", {"year": "soon", "make": "Honda", "model": "Civic"}),
    ("find_parts", {"year": 2019, "make": "Honda"}),
    ("find_parts", {"year": 2019, "make": "Honda", "model": "Civic", "part_type": "calipers"}),
    ("check_stock", {}),
    ("delete_everything", {}),
])
def test_bad_tool_calls_return_errors_not_exceptions(toolbox, name, args):
    result, is_error = toolbox.run(name, args)
    assert is_error
    assert "error" in result


def test_queries_use_parameters_not_string_formatting(toolbox):
    # A SQL injection attempt is just an unknown model name.
    result, is_error = toolbox.run("find_parts", {"year": 2019, "make": "Honda",
                                                  "model": "Civic' OR '1'='1"})
    assert not is_error
    assert result["parts"] == []
