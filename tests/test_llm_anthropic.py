from __future__ import annotations

import json
from io import BytesIO
from urllib.error import HTTPError

import pytest

from biomedical_analysis_agent.llm import AnthropicTransportConfig, LLMPlanningError, StructuredLLMPlanner, StructuredLLMScientificStrategyGenerator, anthropic_transport
from biomedical_analysis_agent.llm import _anthropic_payload
from biomedical_analysis_agent.challenges import assess_challenges
from biomedical_analysis_agent.objective import interpret_objective
from biomedical_analysis_agent.profiling import profile_dataset

from test_foundation import multiome_fixture


def test_anthropic_transport_requires_environment_key(monkeypatch):
    monkeypatch.delenv("TEST_ANTHROPIC_KEY", raising=False)
    with pytest.raises(LLMPlanningError, match="credentials unavailable"):
        anthropic_transport({}, AnthropicTransportConfig(api_key_env="TEST_ANTHROPIC_KEY"))


def test_anthropic_transport_parses_text_and_does_not_log_key(monkeypatch):
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"content": [{"type": "text", "text": '{"plan": {"ordered_steps": []}}'}]}).encode()

    def fake_urlopen(request, timeout):
        captured["headers"] = dict(request.headers)
        captured["body"] = request.data
        return Response()

    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "secret-value")
    monkeypatch.setattr("biomedical_analysis_agent.llm.urlopen", fake_urlopen)
    result = anthropic_transport({"context": {"objective": "test"}, "capabilities": []}, AnthropicTransportConfig(api_key_env="TEST_ANTHROPIC_KEY"))
    assert result["plan"]["ordered_steps"] == []
    assert captured["headers"]["X-api-key"] == "secret-value"
    assert "secret-value" not in captured["body"].decode()


def test_scientific_feedback_payload_uses_messages_api_fields_only():
    payload=_anthropic_payload({"request_type":"scientific_feedback","context":{"observed":{}},"capabilities":{}},AnthropicTransportConfig(model="claude-haiku-5-5"))
    assert set(payload) == {"model","max_tokens","system","messages"}
    assert payload["model"] == "claude-haiku-5-5"
    assert payload["messages"][0]["role"] == "user"
    assert "ScientificFeedbackProposal" in payload["system"]
    assert '"additionalProperties": false' in payload["messages"][0]["content"]


def test_anthropic_http_error_retains_sanitized_provider_detail(monkeypatch):
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "secret-value")
    body=json.dumps({"type":"error","error":{"type":"invalid_request_error","message":"Extra inputs are not permitted: feedback_schema"}}).encode()
    def fail(request, timeout):
        raise HTTPError("https://api.anthropic.com/v1/messages", 400, "bad request", {}, BytesIO(body))
    monkeypatch.setattr("biomedical_analysis_agent.llm.urlopen", fail)
    with pytest.raises(LLMPlanningError, match="Extra inputs are not permitted: feedback_schema") as exc_info:
        anthropic_transport({"request_type":"scientific_feedback"}, AnthropicTransportConfig(api_key_env="TEST_ANTHROPIC_KEY"))
    assert exc_info.value.metadata["provider_error_type"] == "invalid_request_error"
    assert "secret-value" not in str(exc_info.value)


def _mock_response(content, *, stop_reason="end_turn", usage=None, model="claude-haiku-5-5"):
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self):
            return json.dumps({"model": model, "stop_reason": stop_reason, "usage": usage or {"input_tokens": 10, "output_tokens": 20}, "content": content}).encode()
    return Response()


def test_anthropic_transport_ignores_thinking_and_joins_text_blocks(monkeypatch):
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "secret-value")
    monkeypatch.setattr("biomedical_analysis_agent.llm.urlopen", lambda request, timeout: _mock_response([{"type": "thinking", "thinking": '{"bad": true}'}, {"type": "text", "text": '{"candidates":'}, {"type": "text", "text": '[]}'}]))
    result = anthropic_transport({}, AnthropicTransportConfig(api_key_env="TEST_ANTHROPIC_KEY"))
    assert result["candidates"] == []
    assert result["_transport_metadata"]["content_block_types"] == ["thinking", "text", "text"]
    assert result["_transport_metadata"]["output_tokens"] == 20


@pytest.mark.parametrize("content,code", [
    ([{"type": "thinking", "thinking": "internal"}], "empty_usable_response"),
    ([], "missing_content_blocks"),
])
def test_anthropic_transport_rejects_thinking_only_or_empty(monkeypatch, content, code):
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "secret-value")
    monkeypatch.setattr("biomedical_analysis_agent.llm.urlopen", lambda request, timeout: _mock_response(content))
    with pytest.raises(LLMPlanningError) as exc_info:
        anthropic_transport({}, AnthropicTransportConfig(api_key_env="TEST_ANTHROPIC_KEY"))
    assert exc_info.value.code == code
    assert exc_info.value.metadata["model"] == "claude-haiku-5-5"


def test_anthropic_transport_classifies_token_exhaustion_and_truncated_json(monkeypatch):
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "secret-value")
    monkeypatch.setattr("biomedical_analysis_agent.llm.urlopen", lambda request, timeout: _mock_response([{"type": "text", "text": '{"candidates": ['}], stop_reason="max_tokens"))
    with pytest.raises(LLMPlanningError) as exc_info:
        anthropic_transport({}, AnthropicTransportConfig(api_key_env="TEST_ANTHROPIC_KEY", max_tokens=128))
    assert exc_info.value.code == "output_token_exhausted"
    assert exc_info.value.metadata["max_output_tokens"] == 128

    monkeypatch.setattr("biomedical_analysis_agent.llm.urlopen", lambda request, timeout: _mock_response([{"type": "text", "text": '{"candidates": ['}], stop_reason="end_turn"))
    with pytest.raises(LLMPlanningError) as exc_info:
        anthropic_transport({}, AnthropicTransportConfig(api_key_env="TEST_ANTHROPIC_KEY"))
    assert exc_info.value.code == "malformed_json"


def test_llm_planner_sends_capabilities_and_accepts_valid_mock_plan():
    profile = profile_dataset(multiome_fixture(), dataset_type="multiome")
    objective = interpret_objective("Identify cell populations", profile)
    assessment = assess_challenges(profile, objective)
    seen = {}

    def transport(request):
        seen.update(request)
        return {"plan": {"plan_id": "llm-test", "ordered_steps": [{"step_id": "s1", "tool_id": "profile_dataset", "outputs": ["dataset_profile"]}]}}

    plan, trace, validation = StructuredLLMPlanner(transport, max_revisions=0).plan(profile, objective, assessment)
    assert plan.plan_id == "llm-test"
    assert validation.planning_valid is True
    assert trace.fallback_used is False
    assert any(item["tool_id"] == "profile_dataset" for item in seen["capabilities"])
    assert "secret" not in json.dumps(seen)


def test_scientific_strategy_generator_requires_and_validates_multiple_candidates():
    profile = profile_dataset(multiome_fixture(), dataset_type="multiome")
    objective = interpret_objective("Create an embedding", profile)
    assessment = assess_challenges(profile, objective)
    seen = {}

    def transport(request):
        seen.update(request)
        return {"candidates": [
            {"candidate_id": "rna", "description": "RNA registered plan", "required_modalities": ["scrna"], "plan": {"plan_id": "rna-plan", "strategy": "RNA", "ordered_steps": [{"step_id": "s1", "tool_id": "profile_dataset", "outputs": ["dataset_profile"]}]}},
            {"candidate_id": "joint", "description": "Joint registered plan", "required_modalities": ["scrna", "scatac"], "plan": {"plan_id": "joint-plan", "strategy": "Joint", "ordered_steps": [{"step_id": "s1", "tool_id": "profile_dataset", "outputs": ["dataset_profile"]}]}}
        ]}

    candidates, trace = StructuredLLMScientificStrategyGenerator(transport, max_candidates=4, max_revisions=0).generate(profile, objective, assessment, protocol={"reference": "fixed"})
    assert [item["candidate_id"] for item in candidates] == ["rna", "joint"]
    assert trace.status == "success"
    assert seen["request_type"] == "scientific_strategy_candidates"
    assert seen["evaluation_protocol"]["reference"] == "fixed"
    assert "computational_budget" in seen


def test_scientific_strategy_generator_reports_invalid_live_candidates():
    profile = profile_dataset(multiome_fixture(), dataset_type="multiome")
    objective = interpret_objective("Create an embedding", profile)
    assessment = assess_challenges(profile, objective)
    def transport(request):
        return {"candidates": [{"candidate_id": "bad", "plan": {"ordered_steps": [{"step_id": "s1", "tool_id": "unsupported_tool"}]}}]}
    with pytest.raises(LLMPlanningError, match="no_valid_scientific_candidates"):
        StructuredLLMScientificStrategyGenerator(transport, max_revisions=0).generate(profile, objective, assessment, protocol={})


def test_scientific_strategy_generator_targeted_retry_after_malformed_response():
    profile = profile_dataset(multiome_fixture(), dataset_type="multiome")
    objective = interpret_objective("Create an embedding", profile)
    assessment = assess_challenges(profile, objective)
    calls = []
    valid = {"candidates": [
        {"candidate_id": "a", "plan": {"ordered_steps": [{"step_id": "s1", "tool_id": "profile_dataset", "outputs": ["dataset_profile"]}]}},
        {"candidate_id": "b", "plan": {"ordered_steps": [{"step_id": "s1", "tool_id": "profile_dataset", "outputs": ["dataset_profile"]}]}}
    ]}
    def transport(request):
        calls.append(request)
        if len(calls) == 1:
            raise LLMPlanningError("truncated", code="malformed_json", metadata={"stop_reason": "end_turn"})
        return valid
    candidates, trace = StructuredLLMScientificStrategyGenerator(transport, max_revisions=1).generate(profile, objective, assessment, protocol={})
    assert len(candidates) == 2
    assert len(calls) == 2
    assert "complete compact JSON" in calls[1]["validation_feedback"][0]
    assert trace.attempts[0]["error_category"] == "malformed_json"
