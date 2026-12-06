import json

from app.assistant import FALLBACK_ANSWER, SupportAssistant, check_grounding
from app.schemas import ChatTurn, ToolCall
from tests.conftest import FakeClient, make_response, text_block, tool_use_block


def make_assistant(client, toolbox, rounds=6):
    return SupportAssistant(client, toolbox, model="test-model", max_tool_rounds=rounds)


def test_tool_loop_runs_tools_and_returns_grounded_answer(toolbox):
    client = FakeClient([
        make_response([tool_use_block("find_parts", {"year": 2019, "make": "Honda",
                                                     "model": "Civic", "position": "front",
                                                     "part_type": "pads"}, id="t1")],
                      "tool_use"),
        make_response([tool_use_block("check_stock", {"sku": "NB-P1007"}, id="t2")],
                      "tool_use"),
        make_response([text_block("NB-P1007 ceramic pads fit and Toronto has 14 in stock.")],
                      "end_turn"),
    ])
    reply = make_assistant(client, toolbox).answer("Front pads for a 2019 Civic?")

    assert [t.name for t in reply.tool_calls] == ["find_parts", "check_stock"]
    assert reply.skus_mentioned == ["NB-P1007"]
    assert reply.warnings == []
    assert reply.needs_human_review is False
    assert reply.usage.api_calls == 3

    # The second request must carry the tool result for the first tool call.
    second = client.requests[1]["messages"]
    tool_result = second[-1]["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "t1"
    assert "NB-P1007" in tool_result["content"]


def test_request_shape(toolbox):
    client = FakeClient([make_response([text_block("Hi!")], "end_turn")])
    make_assistant(client, toolbox).answer("hello", history=[
        ChatTurn(role="user", content="earlier question"),
        ChatTurn(role="assistant", content="earlier answer"),
    ])
    req = client.requests[0]
    assert req["model"] == "test-model"
    assert {t["name"] for t in req["tools"]} == {"find_parts", "check_stock", "search_policies"}
    assert req["output_config"] == {"effort": "medium"}
    assert [m["role"] for m in req["messages"]] == ["user", "assistant", "user"]


def test_invented_sku_is_flagged(toolbox):
    client = FakeClient([make_response([text_block("Try NB-P4242, it fits great.")],
                                       "end_turn")])
    reply = make_assistant(client, toolbox).answer("pads for my car?")
    assert reply.needs_human_review
    assert "NB-P4242" in reply.warnings[0]


def test_citation_must_match_retrieved_section(toolbox):
    client = FakeClient([
        make_response([tool_use_block("search_policies", {"query": "rotor warping"})],
                      "tool_use"),
        make_response([text_block("Warping from skipped bedding-in isn't covered "
                                  "[warranty#what-is-not-covered]. See [returns#made-up].")],
                      "end_turn"),
    ])
    reply = make_assistant(client, toolbox).answer("Are warped rotors covered?")
    assert "warranty#what-is-not-covered" in reply.citations
    assert any("returns#made-up" in w for w in reply.warnings)


def test_bad_tool_input_is_sent_back_as_error(toolbox):
    client = FakeClient([
        make_response([tool_use_block("find_parts", {"year": "last year", "make": "Honda",
                                                     "model": "Civic"})], "tool_use"),
        make_response([text_block("Which model year is your Civic?")], "end_turn"),
    ])
    reply = make_assistant(client, toolbox).answer("pads for my civic")
    assert reply.tool_calls[0].is_error
    result_block = client.requests[1]["messages"][-1]["content"][0]
    assert result_block["is_error"] is True
    assert reply.warnings == []


def test_tool_round_limit(toolbox):
    loop = make_response([tool_use_block("check_stock", {"sku": "NB-P1007"})], "tool_use")
    client = FakeClient([loop] * 3)
    reply = make_assistant(client, toolbox, rounds=2).answer("stock?")
    assert reply.answer == FALLBACK_ANSWER
    assert reply.needs_human_review
    assert len(client.requests) == 3


def test_refusal_returns_fallback(toolbox):
    client = FakeClient([make_response([], "refusal")])
    reply = make_assistant(client, toolbox).answer("...")
    assert reply.answer == FALLBACK_ANSWER
    assert reply.needs_human_review


def test_check_grounding_ignores_failed_tool_calls():
    trace = [ToolCall(name="check_stock", input={"sku": "NB-P0000"},
                      output={"sku": "NB-P0000", "error": "Unknown SKU"})]
    _, _, warnings = check_grounding("NB-P0000 is available.", trace)
    assert warnings  # an unknown SKU echoed back by a tool is still not grounded


def test_tool_results_are_valid_json(toolbox):
    client = FakeClient([
        make_response([tool_use_block("search_policies", {"query": "free shipping"})],
                      "tool_use"),
        make_response([text_block("Free over CAD 99 [shipping#shipping-cost].")], "end_turn"),
    ])
    make_assistant(client, toolbox).answer("Is shipping free?")
    payload = client.requests[1]["messages"][-1]["content"][0]["content"]
    assert json.loads(payload)["results"][0]["id"] == "shipping#shipping-cost"
