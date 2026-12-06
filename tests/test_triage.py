import pytest

from app.schemas import TriageResult
from app.triage import TRIAGE_SCHEMA, TicketTriager, TriageError, apply_rules
from tests.conftest import FakeClient, json_response, make_response, text_block

GOOD = dict(intent="order_status", urgency="normal", order_number="ORD-501776",
            vehicle_year=None, vehicle_make=None, vehicle_model=None,
            safety_concern=False, needs_human_review=False,
            summary="Customer asks when order ORD-501776 will arrive.")
EMAIL = "Where is my order ORD-501776? Tracking hasn't moved."


def test_schema_matches_pydantic_model():
    assert set(TRIAGE_SCHEMA["required"]) == set(TriageResult.model_fields)
    assert TRIAGE_SCHEMA["additionalProperties"] is False


def test_triage_parses_structured_output():
    client = FakeClient([json_response(GOOD)])
    outcome = TicketTriager(client, "test-model").triage(EMAIL)

    assert outcome.result.intent == "order_status"
    assert outcome.result.order_number == "ORD-501776"
    assert outcome.rule_overrides == []
    fmt = client.requests[0]["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"] is TRIAGE_SCHEMA
    assert "<email>" in client.requests[0]["messages"][0]["content"]


def test_invented_order_number_is_removed():
    result = TriageResult(**{**GOOD, "order_number": "ORD-999999"})
    notes = apply_rules(result, EMAIL)
    assert result.order_number is None
    assert "not found" in notes[0]


@pytest.mark.parametrize("intent", ["return_request", "warranty_claim"])
def test_returns_and_warranty_always_go_to_a_human(intent):
    result = TriageResult(**{**GOOD, "intent": intent})
    apply_rules(result, EMAIL)
    assert result.needs_human_review is True


def test_safety_concern_forces_high_urgency_and_review():
    result = TriageResult(**{**GOOD, "intent": "fitment_question", "safety_concern": True,
                             "urgency": "normal"})
    notes = apply_rules(result, EMAIL)
    assert result.urgency == "high"
    assert result.needs_human_review is True
    assert len(notes) == 2


def test_malformed_output_raises_clear_error():
    client = FakeClient([make_response([text_block('{"intent": "order_status"}')], "end_turn")])
    with pytest.raises(TriageError, match="schema"):
        TicketTriager(client, "test-model").triage(EMAIL)


def test_truncated_output_raises():
    client = FakeClient([make_response([text_block('{"intent": "ord')], "max_tokens")])
    with pytest.raises(TriageError, match="cut off"):
        TicketTriager(client, "test-model").triage(EMAIL)
