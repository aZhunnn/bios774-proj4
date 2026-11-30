"""Provider-independent structured planning boundary with offline transports."""

from __future__ import annotations

import json
import os
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping

from .contracts import (AnalysisPlan, AnalysisStep, ChallengeAssessment, DatasetProfile,
                        EvaluationCriterion, ExpectedVisualization, PlanningTrace,
                        ResourceConstraints, ScientificObjective)
from .planning import plan_analysis
from .registry import available_tools, get_tool
from .validation import validate_plan


class LLMPlanningError(ValueError):
    """Raised when a structured proposal cannot be parsed or validated."""

    def __init__(self, message: str, *, code: str = "planning_error", metadata: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.metadata = dict(metadata or {})


Transport = Callable[[Mapping[str, Any]], Mapping[str, Any]]


@dataclass(frozen=True)
class AnthropicTransportConfig:
    model: str = "claude-haiku-5-5"
    api_key_env: str = "ANTHROPIC_API_KEY"
    base_url: str = "https://api.anthropic.com/v1/messages"
    timeout_seconds: float = 60.0
    max_tokens: int = 8192
    structured_output_mode: str = "prompt_json"


def _redact(text: Any) -> str:
    value = " ".join(str(text or "").split())
    return re.sub(r"(?i)(x-api-key|authorization|api[_ -]?key)\s*[:=]\s*(?:bearer\s+)?\S+", r"\1=[REDACTED]", value)[:400]


def _anthropic_payload(request: Mapping[str, Any], config: AnthropicTransportConfig) -> dict[str, Any]:
    context = json.dumps(request.get("context", {}), sort_keys=True, separators=(",", ":"), default=str)
    capabilities = json.dumps(request.get("capabilities", {}), sort_keys=True, separators=(",", ":"), default=str)
    feedback = json.dumps(request.get("validation_feedback", []), sort_keys=True, separators=(",", ":"), default=str)
    protocol = json.dumps(request.get("evaluation_protocol", {}), sort_keys=True, separators=(",", ":"), default=str)
    budget = json.dumps(request.get("computational_budget", {}), sort_keys=True, separators=(",", ":"), default=str)
    if request.get("request_type") == "scientific_feedback":
        feedback_schema = {
            "type": "object", "additionalProperties": False,
            "required": ["proposal_id", "proposal_type", "scientific_rationale", "supporting_evidence_ids", "required_modalities"],
            "properties": {
                "proposal_id": {"type": "string"},
                "proposal_type": {"type": "string", "enum": ["new_strategy", "modify_strategy", "new_diagnostic", "investigate_uncertainty", "none"]},
                "target_action_id": {"type": ["string", "null"], "description": "Exact registered scientific action identifier, or null when the proposal is qualitative/non-executable."},
                "scientific_rationale": {"type": "string"},
                "supporting_evidence_ids": {"type": "array", "items": {"type": "string"}},
                "required_modalities": {"type": "array", "items": {"type": "string"}},
                "proposed_configuration": {"type": "object", "additionalProperties": False},
                "required_registered_tools": {"type": "array", "items": {"type": "string"}},
                "scientific_assumptions": {"type": "array", "items": {"type": "string"}},
                "expected_diagnostic_implications": {"type": "object", "additionalProperties": {"type": "string"}},
                "potential_limitations": {"type": "array", "items": {"type": "string"}},
                "relevant_existing_configurations": {"type": "array", "items": {"type": "string"}},
            },
        }
        system = ("You are a constrained biomedical scientific-evidence reviewer. Return exactly one JSON object matching the supplied ScientificFeedbackProposal schema. "
                  "Do not return an AnalysisPlan, plan_id, ordered_steps, executable code, posterior probabilities, EVSI values, or invented measurements. "
                  "Use only the supplied evidence identifiers and registered tool IDs. The canonical modality vocabulary is scrna for single-cell RNA and scatac for single-cell ATAC; use these canonical identifiers in required_modalities. "
                  "Use target_action_id only when it exactly matches a registered action; otherwise return null. A no-proposal response must use proposal_type='none' and still provide the required fields.")
        user = f"SCIENTIFIC_EVIDENCE_STATE={context}\nREGISTERED_CAPABILITIES={capabilities}\nFEEDBACK_SCHEMA={json.dumps(feedback_schema, sort_keys=True)}\nVALIDATION_FEEDBACK={feedback}"
        # The Messages API does not accept an arbitrary top-level
        # `feedback_schema` parameter. The dedicated schema remains in the
        # prompt and is enforced by the local ScientificFeedbackProposal
        # parser after the response is decoded.
        return {"model": config.model, "max_tokens": config.max_tokens, "system": system, "messages": [{"role": "user", "content": user}]}
    if request.get("request_type") == "scientific_action_selection":
        action_schema = {
            "type": "object", "additionalProperties": False,
            "required": ["target_action_id", "scientific_rationale", "supporting_evidence_ids"],
            "properties": {
                "target_action_id": {"type": "string"},
                "scientific_rationale": {"type": "string"},
                "supporting_evidence_ids": {"type": "array", "items": {"type": "string"}},
            },
        }
        system = ("You are a constrained scientific experimental-selection agent. Return exactly one JSON object matching the ScientificActionSelection schema. "
                  "Choose exactly one target_action_id from the available registered actions. Use only observed evidence identifiers. Do not return posterior values, EVSI values, final-assessment results, or an AnalysisPlan.")
        user = f"SCIENTIFIC_ACTION_SELECTION_SCHEMA={json.dumps(action_schema, sort_keys=True)}\nOBJECTIVE={context}\nAVAILABLE_ACTIONS={capabilities}\nREMAINING_BUDGET={budget}\nOBSERVED_EVIDENCE={feedback}"
        return {"model": config.model, "max_tokens": config.max_tokens, "system": system, "messages": [{"role": "user", "content": user}]}
    system = (
        "You are a constrained biomedical analysis planner. "
        + ("Return exactly one JSON object with a candidates array. Each candidate must contain candidate_id, description, and a plan object containing plan_id, strategy, rationale, ordered_steps, and assumptions. Propose genuinely distinct executable alternatives; do not merely rename duplicates. " if request.get("request_type") == "scientific_strategy_candidates" else "Return exactly one JSON object with a plan object containing plan_id, strategy, rationale, ordered_steps, and assumptions. ")
        + ""
        "Use only the supplied registered tool IDs. Never emit code, markdown, or unsupported tools. "
        "Each ordered step must contain step_id, tool_id, purpose, inputs, outputs, parameters, "
        "depends_on, evaluation_criteria, and rationale. Keep the plan concise and use at most "
        "12 steps. Local validation is authoritative."
    )
    user = f"CONTEXT={context}\nCAPABILITIES={capabilities}\nEVALUATION_PROTOCOL={protocol}\nCOMPUTATIONAL_BUDGET={budget}\nVALIDATION_FEEDBACK={feedback}"
    return {"model": config.model, "max_tokens": config.max_tokens, "system": system, "messages": [{"role": "user", "content": user}]}


def _response_metadata(body: Mapping[str, Any], config: AnthropicTransportConfig, *, text_length: int = 0) -> dict[str, Any]:
    usage = body.get("usage", {}) if isinstance(body.get("usage", {}), Mapping) else {}
    content = body.get("content", []) if isinstance(body.get("content", []), list) else []
    return {
        "model": body.get("model", config.model),
        "stop_reason": body.get("stop_reason"),
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "content_block_types": [block.get("type") for block in content if isinstance(block, Mapping)],
        "text_response_length": text_length,
        "max_output_tokens": config.max_tokens,
        "structured_output_mode": config.structured_output_mode,
    }


def _usable_text(body: Mapping[str, Any], config: AnthropicTransportConfig) -> tuple[str, dict[str, Any]]:
    content = body.get("content") if isinstance(body, Mapping) else None
    blocks = content if isinstance(content, list) else []
    # Thinking, redacted_thinking, tool_use, and other blocks are deliberately
    # excluded. Only provider text blocks can contain the requested JSON.
    texts = [str(block.get("text", "")) for block in blocks if isinstance(block, Mapping) and block.get("type") == "text" and str(block.get("text", "")).strip()]
    text = "\n".join(texts).strip()
    metadata = _response_metadata(body, config, text_length=len(text))
    if not text:
        reason = "output_token_exhausted" if metadata.get("stop_reason") == "max_tokens" else ("empty_usable_response" if blocks else "missing_content_blocks")
        raise LLMPlanningError(f"Anthropic response did not contain a usable text block ({reason}).", code=reason, metadata=metadata)
    if metadata.get("stop_reason") == "max_tokens":
        raise LLMPlanningError("Anthropic response exhausted max output tokens before a complete response was returned.", code="output_token_exhausted", metadata=metadata)
    return text, metadata


def anthropic_transport(request: Mapping[str, Any], config: AnthropicTransportConfig | None = None) -> Mapping[str, Any]:
    """Call Anthropic and return parsed structured JSON without exposing credentials."""
    settings = config or AnthropicTransportConfig()
    api_key = os.environ.get(settings.api_key_env)
    if not api_key:
        raise LLMPlanningError(f"Anthropic credentials unavailable: environment variable {settings.api_key_env!r} is not set.")
    payload = _anthropic_payload(request, settings)
    headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    req = Request(settings.base_url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urlopen(req, timeout=settings.timeout_seconds) as response:  # nosec B310: configured API endpoint
            body = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            detail = {}
        error = detail.get("error", {}) if isinstance(detail, Mapping) else {}
        category = _redact(error.get("type", "api_error")) if isinstance(error, Mapping) else "api_error"
        detail_message = _redact(error.get("message", "")) if isinstance(error, Mapping) else ""
        detail = f": {detail_message}" if detail_message else ""
        raise LLMPlanningError(
            f"Anthropic request failed with HTTP status {exc.code} ({category}){detail}.",
            code=category,
            metadata={"http_status": exc.code, "provider_error_type": category, "provider_error_message": detail_message},
        ) from exc
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise LLMPlanningError(f"Anthropic request failed ({type(exc).__name__}).") from exc
    text, metadata = _usable_text(body, settings)
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0].strip()
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
        if isinstance(parsed, Mapping):
            parsed = dict(parsed)
            parsed["_transport_metadata"] = metadata
        return parsed
    except json.JSONDecodeError as exc:
        code = "output_token_exhausted" if metadata.get("stop_reason") == "max_tokens" else "malformed_json"
        raise LLMPlanningError(f"Anthropic response was not valid JSON: {exc.msg}.", code=code, metadata=metadata) from exc


def _compact_context(profile: DatasetProfile, objective: ScientificObjective, assessment: ChallengeAssessment) -> dict[str, Any]:
    profile_dict = {
        "dataset_type": profile.dataset_type,
        "source": profile.source,
        "modalities": [
            {
                "name": item.name,
                "modality_type": item.modality_type,
                "data_format": item.data_format,
                "sample_count": item.sample_count,
                "feature_count": item.feature_count,
                "missing_fraction": item.missing_fraction,
                "sparse": item.sparse,
                "labels_available": item.labels_available,
                "batch_metadata_available": item.batch_metadata_available,
            }
            for item in profile.modalities
        ],
        "pairing": {
            "status": profile.pairing.status,
            "shared_sample_count": profile.pairing.shared_sample_count,
            "coverage": profile.pairing.coverage,
            "unmatched_counts": dict(profile.pairing.unmatched_counts),
        },
        "labels_available": profile.labels_available,
        "batch_metadata_available": profile.batch_metadata_available,
        "inspection_limits": {
            "samples": profile.inspected_sample_limit,
            "features": profile.inspected_feature_limit,
        },
    }
    return {
        "profile": profile_dict,
        "objective": objective.to_dict(),
        "challenges": [
            {
                "code": item.code,
                "status": item.status.value,
                "severity": item.severity,
                "evidence": [e.observation for e in item.evidence[:3]],
                "limitations": list(item.limitations[:2]),
            }
            for item in assessment.challenges
        ],
    }


def _compact_capabilities(profile: DatasetProfile) -> list[dict[str, Any]]:
    modality_types = [item.modality_type for item in profile.modalities]
    result = []
    for tool in available_tools(modalities=modality_types, include_planned=False):
        result.append({
            "tool_id": tool.tool_id,
            "purpose": tool.purpose,
            "supported_modalities": tool.supported_modalities,
            "inputs": tool.required_inputs,
            "outputs": tool.produced_artifacts,
            "parameters": [
                {"name": item.name, "type": item.value_type, "default": item.default, "min": item.minimum, "max": item.maximum, "choices": item.choices}
                for item in tool.parameters
            ],
            "resource_estimate": tool.resource_estimate,
        })
    return result


def _tuple_field(value: Any, field: str, *, strings_allowed: bool = True) -> tuple[Any, ...]:
    """Normalize JSON sequence fields without expanding a scalar string."""
    if value is None:
        return ()
    if isinstance(value, str):
        if not strings_allowed:
            raise LLMPlanningError(f"{field} must be an array, not a string.")
        return (value,)
    if isinstance(value, (list, tuple)):
        return tuple(value)
    raise LLMPlanningError(f"{field} must be an array or a string.")


def _dedupe_strings(value: Any, field: str) -> tuple[str, ...]:
    result = []
    for item in _tuple_field(value, field):
        if not isinstance(item, str):
            raise LLMPlanningError(f"{field} must contain strings.")
        if item not in result:
            result.append(item)
    return tuple(result)


def _parse_proposal(payload: Mapping[str, Any], objective: ScientificObjective, assessment: ChallengeAssessment, resources: ResourceConstraints) -> AnalysisPlan:
    raw = payload.get("plan", payload)
    if not isinstance(raw, Mapping):
        raise LLMPlanningError("Structured proposal must be an object or contain a plan object.")
    raw_steps = raw.get("ordered_steps", raw.get("steps"))
    if not isinstance(raw_steps, list) or not raw_steps:
        raise LLMPlanningError("Structured proposal must contain a non-empty ordered_steps array.")
    steps = []
    for item in raw_steps:
        if not isinstance(item, Mapping) or not item.get("step_id") or not item.get("tool_id"):
            raise LLMPlanningError("Every proposed step requires step_id and tool_id.")
        parameters = item.get("parameters", {})
        if not isinstance(parameters, Mapping):
            raise LLMPlanningError(f"Step {item['step_id']} parameters must be an object.")
        steps.append(AnalysisStep(
            str(item["step_id"]), str(item["tool_id"]), str(item.get("purpose", "LLM-proposed step")),
            _dedupe_strings(item.get("inputs", ()), f"{item['step_id']}.inputs"),
            _dedupe_strings(item.get("outputs", ()), f"{item['step_id']}.outputs"),
            dict(parameters), _dedupe_strings(item.get("depends_on", ()), f"{item['step_id']}.depends_on"),
            _dedupe_strings(item.get("evaluation_criteria", ()), f"{item['step_id']}.evaluation_criteria"),
            str(item.get("rationale", ""))))
    selected = _dedupe_strings(raw.get("selected_tools", [step.tool_id for step in steps]), "selected_tools")
    raw_criteria = _tuple_field(raw.get("evaluation_criteria", ()), "evaluation_criteria", strings_allowed=False)
    if any(not isinstance(item, Mapping) for item in raw_criteria):
        raise LLMPlanningError("evaluation_criteria must contain objects.")
    criteria = tuple(EvaluationCriterion(str(item.get("metric")), str(item.get("purpose", "")), item.get("minimum"), str(item.get("direction", "higher_is_better")), bool(item.get("requires_labels", False))) for item in raw_criteria)
    raw_visuals = _tuple_field(raw.get("expected_visualizations", ()), "expected_visualizations", strings_allowed=False)
    if any(not isinstance(item, Mapping) for item in raw_visuals):
        raise LLMPlanningError("expected_visualizations must contain objects.")
    visuals = tuple(ExpectedVisualization(str(item.get("figure_id")), str(item.get("purpose", "")), _dedupe_strings(item.get("input_artifacts", ()), "expected_visualizations.input_artifacts"), bool(item.get("optional", True))) for item in raw_visuals)
    challenge_codes = _dedupe_strings(raw.get("detected_challenge_codes", [item.code for item in assessment.challenges]), "detected_challenge_codes")
    challenge_refs = _dedupe_strings(raw.get("challenge_evidence_refs", [f"challenge:{item.code}" for item in assessment.challenges]), "challenge_evidence_refs")
    plan = AnalysisPlan(
        str(raw.get("plan_id", "llm:proposal")), objective, str(raw.get("strategy", "llm_proposed")),
        _dedupe_strings(raw.get("rationale", ("Structured proposal from injected planner transport.",)), "rationale"),
        challenge_codes, challenge_refs, tuple(steps), selected, criteria, visuals, resources,
        _dedupe_strings(raw.get("expected_outputs", [output for step in steps for output in step.outputs]), "expected_outputs"),
        _dedupe_strings(raw.get("limitations", ()), "limitations"), _dedupe_strings(raw.get("assumptions", ()), "assumptions"), True, ())
    # The registry declares dataset_profile as the planning input for PCA, but
    # the registered executor consumes a representation artifact.  Preserve an
    # explicit RNA intent by inserting the same normalization step used by the
    # original successful Project 4 executor.  Ambiguous plans remain invalid.
    pca_steps = [step for step in plan.ordered_steps if step.tool_id == "pca_reduce" and step.inputs == ("dataset_profile",)]
    if pca_steps:
        assumptions = " ".join(plan.assumptions).lower()
        if "rna" not in assumptions or "atac" in assumptions and "rna" not in assumptions:
            raise LLMPlanningError("pca_reduce requires an explicit modality when its input is dataset_profile.")
        existing_ids = {step.step_id for step in plan.ordered_steps}
        normalize_id = "llm_rna_normalize"
        while normalize_id in existing_ids:
            normalize_id += "_1"
        repaired = []
        for step in plan.ordered_steps:
            if step in pca_steps:
                normalize = AnalysisStep(normalize_id, "rna_normalize", "Technical repair: materialize the explicitly requested RNA representation.", ("dataset_profile",), ("rna_embedding",), {"max_features": min(2000, resources.max_features_inspected)})
                repaired.append(normalize)
                repaired.append(replace(step, inputs=("rna_embedding",), depends_on=tuple(dict.fromkeys((*step.depends_on, normalize_id)))))
            else:
                repaired.append(step)
        plan = replace(plan, ordered_steps=tuple(repaired), selected_tools=_dedupe_strings([step.tool_id for step in repaired], "selected_tools"), rationale=plan.rationale + ("Technical repair: materialized the explicitly stated RNA representation before PCA.",))
    return plan


def analysis_plan_from_mapping(value: Mapping[str, Any], objective: ScientificObjective, *, resources: ResourceConstraints | None = None, assessment: ChallengeAssessment | None = None) -> AnalysisPlan:
    """Rehydrate a saved/generated plan using the same scalar-safe parser."""
    if not isinstance(value, Mapping):
        raise LLMPlanningError("Serialized scientific plan must be an object.")
    budget = resources or (assessment.resource_constraints if assessment else ResourceConstraints())
    context = assessment or ChallengeAssessment(objective, (), budget)
    return _parse_proposal({"plan": value}, objective, context, budget)


class StructuredLLMPlanner:
    """LLM-compatible planner. It never executes generated code."""

    def __init__(self, transport: Transport | None = None, *, max_revisions: int = 1, deterministic_fallback: bool = False):
        self.transport = transport
        self.max_revisions = max_revisions
        self.deterministic_fallback = deterministic_fallback

    def plan(self, profile: DatasetProfile, objective: ScientificObjective, assessment: ChallengeAssessment, *, resources: ResourceConstraints | None = None) -> tuple[AnalysisPlan, PlanningTrace, Any]:
        budget = resources or assessment.resource_constraints
        if self.transport is None:
            if not self.deterministic_fallback:
                raise LLMPlanningError("No planner transport configured; enable deterministic_fallback explicitly.")
            plan, validation = plan_analysis(profile, objective, assessment, resources=budget)
            return plan, PlanningTrace("deterministic", "planning", ({"status": "fallback_explicitly_enabled"},), 0, True, "fallback"), validation
        attempts: list[dict[str, Any]] = []
        feedback: list[str] = []
        for revision in range(self.max_revisions + 1):
            request = {
                "context": _compact_context(profile, objective, assessment),
                "capabilities": _compact_capabilities(profile),
                "revision": revision,
                "validation_feedback": feedback,
            }
            try:
                response = self.transport(request)
                plan = _parse_proposal(response, objective, assessment, budget)
                validation = validate_plan(plan, profile, assessment, mode="planning")
                attempts.append({"revision": revision, "status": "accepted" if validation.planning_valid else "validation_failed", "issues": [issue.code for issue in validation.issues]})
                if validation.planning_valid:
                    return plan, PlanningTrace("injected_transport", "planning", tuple(attempts), revision, False, "success"), validation
                feedback = [f"{issue.code}: {issue.repair}" for issue in validation.issues]
            except (LLMPlanningError, TypeError, KeyError, ValueError) as exc:
                attempts.append({"revision": revision, "status": "malformed_or_error", "error": str(exc)})
                feedback = [str(exc)]
                if "credentials unavailable" in str(exc).lower():
                    break
        raise LLMPlanningError(json.dumps({"status": "no_valid_plan", "attempts": attempts}))

    def revise(self, plan: AnalysisPlan, profile: DatasetProfile, objective: ScientificObjective, assessment: ChallengeAssessment, diagnostics: Any, *, resources: ResourceConstraints | None = None) -> tuple[AnalysisPlan, Any]:
        """Request one evidence-conditioned proposal; local validation remains mandatory."""
        if self.transport is None:
            raise LLMPlanningError("No planner transport configured for revision.")
        budget = resources or assessment.resource_constraints
        request = {
            "context": _compact_context(profile, objective, assessment),
            "current_plan": plan.to_dict(),
            "diagnostics": [item.to_dict() if hasattr(item, "to_dict") else item for item in diagnostics],
            "capabilities": _compact_capabilities(profile),
            "validation_feedback": ["Revise only if the diagnostic evidence justifies a meaningful registered change."],
        }
        proposal = self.transport(request)
        revised = _parse_proposal(proposal, objective, assessment, budget)
        validation = validate_plan(revised, profile, assessment, mode="planning")
        if not validation.planning_valid:
            raise LLMPlanningError(json.dumps({"status": "invalid_revision", "issues": [issue.code for issue in validation.issues]}))
        if revised.to_dict() == plan.to_dict():
            raise LLMPlanningError("LLM revision did not change the plan.")
        return revised, validation


class StructuredLLMScientificStrategyGenerator:
    """Generate multiple validated strategy plans for the Bayesian extension.

    This boundary never enables arbitrary execution. Every returned candidate is
    parsed into an ``AnalysisPlan`` and checked against the local registry.
    """

    def __init__(self, transport: Transport, *, max_candidates: int = 4, max_revisions: int = 2):
        self.transport = transport
        self.max_candidates = max_candidates
        self.max_revisions = max_revisions

    def generate(self, profile: DatasetProfile, objective: ScientificObjective, assessment: ChallengeAssessment, *, protocol: Mapping[str, Any], resources: ResourceConstraints | None = None) -> tuple[tuple[Mapping[str, Any], ...], PlanningTrace]:
        budget = resources or assessment.resource_constraints
        attempts: list[dict[str, Any]] = []
        feedback: list[str] = []
        for revision in range(self.max_revisions + 1):
            request = {
                "request_type": "scientific_strategy_candidates",
                "context": _compact_context(profile, objective, assessment),
                "capabilities": _compact_capabilities(profile),
                "evaluation_protocol": dict(protocol),
                "computational_budget": budget.__dict__,
                "candidate_constraints": {"max_candidates": self.max_candidates, "must_be_executable": True, "must_preserve_pairing": True},
                "validation_feedback": feedback,
            }
            try:
                response = self.transport(request)
                response_metadata = response.get("_transport_metadata", {}) if isinstance(response, Mapping) else {}
                raw_candidates = response.get("candidates") if isinstance(response, Mapping) else None
                if not isinstance(raw_candidates, list) or not raw_candidates:
                    raise LLMPlanningError("Scientific strategy response must contain a non-empty candidates array.", code="invalid_candidate_schema", metadata=response_metadata)
                if len(raw_candidates) > self.max_candidates:
                    raise LLMPlanningError(f"Scientific strategy response exceeded max_candidates={self.max_candidates}.", code="invalid_candidate_schema", metadata=response_metadata)
                accepted: list[Mapping[str, Any]] = []
                candidate_errors: list[str] = []
                for raw_candidate in raw_candidates:
                    if not isinstance(raw_candidate, Mapping) or not raw_candidate.get("candidate_id"):
                        candidate_errors.append("candidate_id_missing")
                        continue
                    raw_plan = raw_candidate.get("plan", raw_candidate)
                    try:
                        plan = _parse_proposal({"plan": raw_plan}, objective, assessment, budget)
                        validation = validate_plan(plan, profile, assessment, mode="execution")
                        if not validation.planning_valid or not validation.executable_now:
                            candidate_errors.append(f"{raw_candidate.get('candidate_id')}:" + ",".join(issue.code for issue in validation.issues))
                            continue
                        accepted.append({"candidate_id": str(raw_candidate["candidate_id"]), "description": str(raw_candidate.get("description", plan.strategy)), "plan": plan, "required_modalities": tuple(str(item) for item in raw_candidate.get("required_modalities", ())), "configured_cost": float(raw_candidate.get("configured_cost", 1.0))})
                    except (LLMPlanningError, TypeError, KeyError, ValueError) as exc:
                        candidate_errors.append(f"{raw_candidate.get('candidate_id')}: {exc}")
                if len(accepted) < 2:
                    raise LLMPlanningError("Fewer than two executable scientific candidates remained after validation: " + "; ".join(candidate_errors), code="invalid_candidate_schema", metadata=response_metadata)
                attempts.append({"revision": revision, "status": "accepted", "candidate_ids": [item["candidate_id"] for item in accepted], "rejected": candidate_errors, "response_metadata": response_metadata})
                return tuple(accepted), PlanningTrace("injected_transport", "scientific_strategy_candidates", tuple(attempts), revision, False, "success")
            except (LLMPlanningError, TypeError, KeyError, ValueError) as exc:
                code = getattr(exc, "code", "invalid_candidate_schema")
                metadata = getattr(exc, "metadata", {})
                attempts.append({"revision": revision, "status": "validation_failed", "error": str(exc), "error_category": code, "response_metadata": metadata})
                if code == "output_token_exhausted":
                    feedback = ["The prior response reached the output limit. Return compact JSON only: omit prose rationale and include at most four candidates with registered tool IDs."]
                elif code in {"malformed_json", "empty_usable_response", "missing_content_blocks"}:
                    feedback = ["Return one complete compact JSON object in a text block. Do not emit thinking, markdown, or partial JSON."]
                else:
                    feedback = [str(exc), "Return only distinct plans using implemented registry tools and valid registered parameters."]
        raise LLMPlanningError(json.dumps({"status": "no_valid_scientific_candidates", "attempts": attempts}))
