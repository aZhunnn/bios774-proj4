"""F5 offline-safe evidence-driven Bayesian/LLM feedback integration.

The live transport is intentionally opt-in.  The default and test paths use
structured replay data and never contact Anthropic.
"""
from __future__ import annotations

import json, time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .basda_f3f4 import (DIAGNOSTICS, GaussianPosterior, ModelAveragedPosterior,
                         ObservationOperator, ScientificExperimentAction, build_posterior, estimate_evsi,
                         expected_quality, latent_covariance)
from .contracts import jsonable
from .registry import get_tool


PROPOSAL_TYPES = {"new_strategy", "modify_strategy", "new_diagnostic", "investigate_uncertainty", "none"}
MODALITY_ALIASES = {"atac": "scatac", "rna": "scrna"}
PROPOSAL_FIELDS = {"proposal_id", "proposal_type", "target_action_id", "scientific_rationale", "supporting_evidence_ids", "required_modalities", "proposed_configuration", "required_registered_tools", "scientific_assumptions", "expected_diagnostic_implications", "potential_limitations", "relevant_existing_configurations"}
CONFIGURATION_FIELDS = {"configuration_id", "representation", "components", "clusters", "required_modalities", "strategy_family", "max_features"}


class FeedbackSchemaError(ValueError):
    """A provider response did not match the dedicated feedback contract."""

    def __init__(self, message: str, *, fields: Sequence[str] = (), raw_response: Any = None):
        super().__init__(message); self.fields=tuple(fields); self.raw_response=raw_response


@dataclass(frozen=True)
class ScientificEvidenceState:
    scientific_objective: str
    dataset_characteristics: Mapping[str, Any]
    available_modalities: tuple[str, ...]
    strategy_families: tuple[str, ...]
    evaluated_configurations: tuple[str, ...]
    unevaluated_configurations: tuple[str, ...]
    observed_diagnostics: Mapping[str, Mapping[str, float]]
    posterior_expected_diagnostics: Mapping[str, Mapping[str, float]]
    posterior_uncertainty: Mapping[str, Mapping[str, float]]
    posterior_expected_quality: Mapping[str, float]
    recommended_strategy: str | None
    covariance_model_probabilities: Mapping[str, float] = field(default_factory=dict)
    failures: tuple[Mapping[str, Any], ...] = ()
    artifact_availability: Mapping[str, Any] = field(default_factory=dict)
    remaining_computational_budget: float = 0.0
    remaining_llm_decision_budget: int = 0
    registered_tools: tuple[str, ...] = ()
    assumptions_limitations: tuple[str, ...] = ()

    def validate(self) -> None:
        if not self.scientific_objective or self.remaining_computational_budget < 0 or self.remaining_llm_decision_budget < 0:
            raise ValueError("Evidence state requires an objective and nonnegative budgets.")
        if set(self.observed_diagnostics) & set(self.unevaluated_configurations):
            raise ValueError("A configuration cannot be both observed and unevaluated.")
        for group in (self.posterior_expected_diagnostics, self.posterior_uncertainty, self.posterior_expected_quality):
            for values in group.values():
                items = values.values() if isinstance(values, Mapping) else (values,)
                if any(not np.isfinite(float(value)) for value in items):
                    raise ValueError("Evidence state contains a non-finite posterior value.")

    def compact(self) -> dict[str, Any]:
        self.validate()
        return jsonable(self)


@dataclass(frozen=True)
class ScientificFeedbackProposal:
    proposal_id: str
    proposal_type: str
    scientific_rationale: str
    supporting_evidence_ids: tuple[str, ...]
    required_modalities: tuple[str, ...]
    proposed_configuration: Mapping[str, Any] = field(default_factory=dict)
    required_registered_tools: tuple[str, ...] = ()
    scientific_assumptions: tuple[str, ...] = ()
    expected_diagnostic_implications: Mapping[str, str] = field(default_factory=dict)
    potential_limitations: tuple[str, ...] = ()
    relevant_existing_configurations: tuple[str, ...] = ()
    target_action_id: str | None = None

    def validate_shape(self) -> None:
        if not self.proposal_id or self.proposal_type not in PROPOSAL_TYPES or not self.scientific_rationale:
            raise ValueError("Malformed scientific feedback proposal.")
        if self.proposal_type == "new_strategy" and not self.proposed_configuration:
            raise ValueError("A new strategy proposal requires a configuration.")


def parse_feedback_proposal(raw: Mapping[str, Any]) -> ScientificFeedbackProposal:
    """Parse only the dedicated proposal schema; never coerce an AnalysisPlan."""
    if not isinstance(raw, Mapping): raise FeedbackSchemaError("Feedback response must be a JSON object.", raw_response=raw)
    payload=raw.get("proposal", raw)
    if not isinstance(payload, Mapping): raise FeedbackSchemaError("Feedback proposal must be an object.", raw_response=raw)
    fields=sorted(map(str,payload.keys()))
    unexpected=sorted(set(fields)-PROPOSAL_FIELDS)
    if unexpected:
        raise FeedbackSchemaError(f"Unexpected feedback fields: {', '.join(unexpected)}", fields=unexpected, raw_response=raw)
    required=("proposal_id","proposal_type","scientific_rationale","supporting_evidence_ids","required_modalities")
    missing=[name for name in required if name not in payload]
    if missing: raise FeedbackSchemaError(f"Missing required feedback fields: {', '.join(missing)}", fields=missing, raw_response=raw)
    config=payload.get("proposed_configuration", {})
    if not isinstance(config, Mapping): raise FeedbackSchemaError("proposed_configuration must be an object.", raw_response=raw)
    nested=sorted(set(map(str,config.keys()))-CONFIGURATION_FIELDS)
    if nested: raise FeedbackSchemaError(f"Unexpected configuration fields: {', '.join(nested)}", fields=nested, raw_response=raw)
    def strings(name: str) -> tuple[str,...]:
        value=payload.get(name,())
        if not isinstance(value,(list,tuple)) or any(not isinstance(item,str) for item in value): raise FeedbackSchemaError(f"{name} must be an array of strings.", raw_response=raw)
        return tuple(value)
    implications=payload.get("expected_diagnostic_implications",{})
    if not isinstance(implications,Mapping) or any(not isinstance(k,str) or not isinstance(v,str) for k,v in implications.items()): raise FeedbackSchemaError("expected_diagnostic_implications must map strings to strings.", raw_response=raw)
    target_action_id=payload.get("target_action_id")
    if target_action_id is not None and not isinstance(target_action_id, str):
        raise FeedbackSchemaError("target_action_id must be a string or null.", raw_response=raw)
    proposal=ScientificFeedbackProposal(str(payload["proposal_id"]),str(payload["proposal_type"]),str(payload["scientific_rationale"]),strings("supporting_evidence_ids"),strings("required_modalities"),dict(config),strings("required_registered_tools"),strings("scientific_assumptions"),dict(implications),strings("potential_limitations"),strings("relevant_existing_configurations"),target_action_id)
    try: proposal.validate_shape()
    except (TypeError,ValueError) as exc: raise FeedbackSchemaError(str(exc),raw_response=raw) from exc
    return proposal


def separate_feedback_transport_metadata(response: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Remove only the transport-owned metadata envelope before schema validation."""
    if not isinstance(response, Mapping):
        raise FeedbackSchemaError("Feedback response must be a JSON object.", raw_response=response)
    payload=dict(response)
    metadata=payload.pop("_transport_metadata", {})
    if not isinstance(metadata, Mapping):
        raise FeedbackSchemaError("_transport_metadata must be an object.", fields=("_transport_metadata",), raw_response=response)
    return payload, dict(metadata)


def normalize_feedback_modalities(proposal: ScientificFeedbackProposal, *, available_modalities: Sequence[str]) -> tuple[ScientificFeedbackProposal, dict[str, Any]]:
    """Normalize only verified scientific modality aliases to registered names."""
    available=set(str(item) for item in available_modalities)
    original=list(proposal.required_modalities)
    normalized=[]; mappings=[]
    for modality in original:
        canonical=MODALITY_ALIASES.get(modality, modality)
        if canonical != modality and canonical in available:
            normalized.append(canonical); mappings.append({"original":modality,"normalized":canonical,"reason":"registered single-cell modality alias verified by dataset profiling"})
        else:
            normalized.append(modality)
    normalized_proposal=replace(proposal, required_modalities=tuple(normalized))
    return normalized_proposal, {"original_required_modalities":original,"normalized_required_modalities":normalized,"mappings":mappings,"changed":original != normalized}


@dataclass(frozen=True)
class ProposalValidation:
    proposal_id: str
    accepted: bool
    reasons: tuple[str, ...] = ()
    duplicate_of: str | None = None
    executable_configuration: Mapping[str, Any] = field(default_factory=dict)


def validate_feedback_proposal(proposal: ScientificFeedbackProposal, *, evidence: ScientificEvidenceState, existing_configurations: Sequence[Mapping[str, Any]]) -> ProposalValidation:
    proposal.validate_shape(); reasons=[]; duplicate=None
    if not set(proposal.required_modalities).issubset(set(evidence.available_modalities)): reasons.append("modality_incompatible")
    for tool_id in proposal.required_registered_tools:
        tool=get_tool(tool_id)
        if tool is None or str(tool.status.value) != "implemented": reasons.append(f"tool_unavailable:{tool_id}")
    config=dict(proposal.proposed_configuration)
    if proposal.proposal_type == "new_strategy":
        if config.get("representation") not in {"pca", "lsi", "joint_pca"}: reasons.append("unsupported_representation")
        if int(config.get("components", 0)) < 2 or int(config.get("clusters", 0)) < 2: reasons.append("rank_or_cluster_bound")
        if int(config.get("components", 0)) < 2 * int(config.get("clusters", 0)): reasons.append("rank_constraint_failed")
        signature=tuple(sorted(config.items()))
        for old in existing_configurations:
            if tuple(sorted(dict(old).items())) == signature:
                duplicate=str(old.get("configuration_id", "existing_configuration")); reasons.append("duplicate_configuration"); break
    return ProposalValidation(proposal.proposal_id, not reasons, tuple(reasons), duplicate, config if not reasons else {})


def _expand_gaussian(posterior: GaussianPosterior, *, n_old: int, model_kind: str, gamma: float = 1.0) -> GaussianPosterior:
    """Append one configuration using conditional Gaussian updating.

    The old block is copied exactly.  The new block is conditioned on the
    current old posterior, so adding an unevaluated option cannot alter old
    marginals.
    """
    old_cov=posterior.covariance; prior_old=latent_covariance(model_kind,n_old,gamma)
    prior_new=latent_covariance(model_kind,n_old+1,gamma)
    cross=prior_new[3*n_old:, :3*n_old]; oo=prior_new[:3*n_old,:3*n_old]
    inv=np.linalg.pinv(prior_old); beta=cross@inv
    mean_old=np.full(3*n_old,.5); mean_new=np.full(3,.5)+beta@(posterior.mean-mean_old)
    cond=prior_new[3*n_old:,3*n_old:]-beta@cross.T+beta@old_cov@beta.T
    cov=np.block([[old_cov, old_cov@beta.T],[beta@old_cov,cond]])
    return GaussianPosterior(np.r_[posterior.mean,mean_new],(cov+cov.T)/2)


def expand_posterior(posterior: GaussianPosterior | ModelAveragedPosterior, *, n_old: int, model_kind: str = "smooth") -> GaussianPosterior | ModelAveragedPosterior:
    if isinstance(posterior, ModelAveragedPosterior):
        return ModelAveragedPosterior([_expand_gaussian(component,n_old=n_old,model_kind=model_kind,gamma=float(gamma)) for component,gamma in zip(posterior.components,posterior.gamma_values)], posterior.weights.copy(), posterior.gamma_values)
    return _expand_gaussian(posterior,n_old=n_old,model_kind=model_kind,gamma=1.0)


class FeedbackTransport:
    def __init__(self, mode: str = "replay", *, replay: Sequence[ScientificFeedbackProposal] = (), mock: Callable[[ScientificEvidenceState], ScientificFeedbackProposal] | None = None, live_transport: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None, live_transport_with_attempt: Callable[[Mapping[str, Any], int], Mapping[str, Any]] | None = None, allow_live: bool = False, max_api_requests: int = 2, correction_retries: int = 1, artifact_dir: str | Path | None = None, artifact_prefix: str = "feedback"):
        if mode not in {"replay", "mock", "live"}: raise ValueError("Unknown feedback transport mode.")
        if mode == "live" and not allow_live: raise ValueError("Live feedback requires explicit allow_live=True.")
        if max_api_requests < 1 or correction_retries < 0 or correction_retries + 1 > max_api_requests: raise ValueError("Feedback request limit must cover the initial request and correction retries.")
        self.mode,self.replay,self.mock,self.live,self.live_with_attempt=mode,list(replay),mock,live_transport,live_transport_with_attempt; self.calls=0; self.requests_attempted=0; self.responses_received=0; self.valid_responses=0; self.failures=[]; self.request_records=[]; self.max_api_requests=max_api_requests; self.correction_retries=correction_retries; self.artifact_dir=Path(artifact_dir) if artifact_dir else None; self.artifact_prefix=artifact_prefix
        if self.artifact_dir: self.artifact_dir.mkdir(parents=True,exist_ok=True)

    def request(self, state: ScientificEvidenceState) -> tuple[ScientificFeedbackProposal, dict[str, Any]]:
        started=time.monotonic(); request_id=self.calls+1
        if self.mode == "replay":
            if not self.replay: raise RuntimeError("Replay feedback exhausted.")
            proposal=self.replay.pop(0); metadata={"provider":"offline_replay","status":"replayed"}
        elif self.mode == "mock":
            if self.mock is None: raise RuntimeError("Mock feedback callback is not configured.")
            proposal=self.mock(state); metadata={"provider":"mock_test_only","status":"mocked"}
        else:
            if self.live is None: raise RuntimeError("Live transport is not configured.")
            response=None; errors=[]
            for attempt in range(self.correction_retries+1):
                if self.calls >= self.max_api_requests: raise RuntimeError("Feedback API request limit exhausted.")
                self.calls += 1
                self.requests_attempted += 1
                request={"request_type":"scientific_feedback","context":state.compact(),"capabilities":{"registered_tools":list(state.registered_tools)},"feedback_trigger":"bounded_feedback_schedule","validation_feedback":errors}
                try:
                    stem=f"{self.artifact_prefix}_opportunity_{request_id:02d}_attempt_{attempt:02d}"
                    if self.artifact_dir: (self.artifact_dir/f"{stem}_request.json").write_text(json.dumps({"request_type":request["request_type"],"context":request["context"],"feedback_trigger":request["feedback_trigger"],"attempt":attempt},indent=2)+"\n")
                    response=self.live_with_attempt(request, attempt) if self.live_with_attempt is not None else self.live(request)
                    self.responses_received += 1
                    self.request_records.append({"attempt":attempt,"status":"response_received"})
                    if self.artifact_dir:
                        raw_text=json.dumps(response,indent=2,default=str)+"\n"; (self.artifact_dir/f"{stem}_raw.json").write_text(raw_text)
                        if self.artifact_prefix == "feedback": (self.artifact_dir/f"feedback_{request_id:02d}_raw_{attempt:02d}.json").write_text(raw_text)
                    scientific_payload, transport_metadata=separate_feedback_transport_metadata(response)
                    proposal=parse_feedback_proposal(scientific_payload)
                    self.valid_responses += 1
                    metadata={"provider":"anthropic","status":"live","transport_metadata":transport_metadata,"request_status":"received","returned_fields":sorted(map(str,scientific_payload.keys())),"attempts":attempt+1,"schema_errors":errors}
                    metadata.update({"runtime_seconds":time.monotonic()-started,"call_index":self.calls,"proposal_id":proposal.proposal_id})
                    if self.artifact_dir:
                        validation_text=json.dumps({"status":"schema_valid","attempts":attempt+1,"errors":errors},indent=2)+"\n"; (self.artifact_dir/f"{stem}_validation.json").write_text(validation_text)
                    return proposal,metadata
                except FeedbackSchemaError as exc:
                    self.failures.append({"attempt":attempt,"category":"schema","error":str(exc)})
                    self.request_records.append({"attempt":attempt,"status":"schema_error","error":str(exc)})
                    errors.append({"attempt":attempt,"error":str(exc),"fields":list(exc.fields),"returned_fields":sorted(map(str,response.keys())) if isinstance(response,Mapping) else []})
                    if self.artifact_dir:
                        error_text=json.dumps(errors[-1],indent=2)+"\n"; (self.artifact_dir/f"{stem}_schema_error.json").write_text(error_text)
                        if self.artifact_prefix == "feedback": (self.artifact_dir/f"feedback_{request_id:02d}_schema_error_{attempt:02d}.json").write_text(error_text)
                    if attempt >= self.correction_retries:
                        raise FeedbackSchemaError("Feedback schema correction retries exhausted.",fields=exc.fields,raw_response=response) from exc
                except Exception as exc:
                    code = getattr(exc, "code", None); metadata = dict(getattr(exc, "metadata", {}) or {})
                    failure={"attempt":attempt,"category":"transport","error":str(exc),"error_type":type(exc).__name__,"error_code":code,"provider_metadata":metadata,"retry_decision":"retry" if attempt < self.correction_retries and code in {"output_token_exhausted","empty_usable_response","malformed_json"} else "stop"}
                    self.failures.append(failure); self.request_records.append({"attempt":attempt,"status":"request_error",**failure})
                    if self.artifact_dir: (self.artifact_dir/f"{stem}_request_error.json").write_text(json.dumps(failure,indent=2)+"\n")
                    if attempt < self.correction_retries and code in {"output_token_exhausted","empty_usable_response","malformed_json"}: continue
                    raise
            raise FeedbackSchemaError("Feedback schema handling failed.")
        if self.mode in {"replay", "mock"}:
            self.calls += 1; self.requests_attempted += 1; self.responses_received += 1; self.valid_responses += 1
            self.request_records.append({"status": "valid", "provider": metadata["provider"]})
            if self.artifact_dir:
                (self.artifact_dir / f"{self.artifact_prefix}_opportunity_{request_id:02d}_attempt_00_validation.json").write_text(json.dumps({"status": "schema_valid", "provider": metadata["provider"]}, indent=2) + "\n")
            return proposal, {**metadata, "attempts": 1, "proposal_id": proposal.proposal_id}

    def accounting(self) -> dict[str, Any]:
        return {"mode":self.mode,"api_requests_attempted":self.requests_attempted,"api_responses_received":self.responses_received,"valid_scientific_responses":self.valid_responses,"api_failures":len(self.failures),"failure_records":list(self.failures),"request_records":list(self.request_records),"max_api_requests":self.max_api_requests}


class DynamicScientificController:
    def __init__(self, posterior: GaussianPosterior | ModelAveragedPosterior, configurations: list[Mapping[str, Any]], actions: list[ScientificExperimentAction], *, max_feedback_calls: int = 2, feedback_after_actions: tuple[int, ...] = (3, 6), seed: int = 2026):
        self.posterior,self.configurations,self.actions=posterior,list(configurations),list(actions); self.max_feedback_calls=max_feedback_calls; self.feedback_after_actions=feedback_after_actions; self.seed=seed
        self.history=[]; self.proposals=[]

    def evidence_state(self, *, objective: str, remaining_budget: float, remaining_llm_budget: int, observed: Mapping[str, Mapping[str,float]], failures: Sequence[Mapping[str,Any]]=(), artifacts: Mapping[str,Any]=None) -> ScientificEvidenceState:
        qualities=expected_quality(self.posterior,len(self.configurations)); moments=self.posterior.moments() if isinstance(self.posterior,ModelAveragedPosterior) else self.posterior
        expected={}; uncertainty={}
        for i,c in enumerate(self.configurations):
            expected[str(c["configuration_id"])]={d:float(self.posterior.mean[i*3+j] if isinstance(self.posterior,GaussianPosterior) else moments.mean[i*3+j]) for j,d in enumerate(DIAGNOSTICS)}
            uncertainty[str(c["configuration_id"])]={d:float(np.sqrt(max(moments.covariance[i*3+j,i*3+j],0))) for j,d in enumerate(DIAGNOSTICS)}
        evaluated=tuple(observed); all_ids=tuple(str(c["configuration_id"]) for c in self.configurations)
        state=ScientificEvidenceState(objective,{"summary_only":True},tuple(sorted({m for c in self.configurations for m in c.get("required_modalities",())})),tuple(sorted({str(c.get("strategy_family",c.get("representation","unknown"))) for c in self.configurations})),evaluated,tuple(x for x in all_ids if x not in evaluated),dict(observed),expected,uncertainty,{cid:float(qualities[i]) for i,cid in enumerate(all_ids)},all_ids[int(np.argmax(qualities))] if all_ids else None,{},tuple(failures),artifacts or {},remaining_budget,remaining_llm_budget,tuple(sorted({a.compatibility_requirements[0] for a in self.actions if a.compatibility_requirements})),("Posterior qualities are predictions unless listed in observed_diagnostics.",))
        state.validate(); return state

    def select_action(self, *, draws: int = 512, cost_penalty: float = 0.0, step: int = 0) -> tuple[ScientificExperimentAction, Any]:
        acquisitions=[estimate_evsi(self.posterior,a,len(self.configurations),n_samples=draws,seed=self.seed+step*1009+i,cost_penalty=cost_penalty) for i,a in enumerate(self.actions)]
        index=int(np.argmax([x.net_value for x in acquisitions])); return self.actions[index],acquisitions[index]

    def expand_from_feedback(self, proposal: ScientificFeedbackProposal, validation: ProposalValidation, *, model_kind: str = "smooth") -> dict[str,Any]:
        record={"proposal_id":proposal.proposal_id,"validation":jsonable(validation),"affected_action_space":False}
        if not validation.accepted or proposal.proposal_type != "new_strategy": self.proposals.append(record); return record
        self.posterior=expand_posterior(self.posterior,n_old=len(self.configurations),model_kind=model_kind)
        config=dict(validation.executable_configuration); self.configurations.append(config)
        index=len(self.configurations)-1
        self.actions.append(ScientificExperimentAction(f"full_{config['configuration_id']}",f"strategy_{index}","full",DIAGNOSTICS,ObservationOperator((index*3,index*3+1,index*3+2),((.02,0,0),(0,.02,0),(0,0,.02))),1.0,{"cpu_seconds":1.0},("registered_analysis_plan",),{"seeded":True},"offline_or_live_callback"))
        record["affected_action_space"]=True; record["new_action_id"]=self.actions[-1].action_id; record["posterior_expected_quality"]=float(expected_quality(self.posterior,len(self.configurations))[-1]); self.proposals.append(record); return record


def audit_f42(output_dir: str | Path = "outputs/basda_f5", source_dir: str | Path = "outputs/basda_real_pilot") -> dict[str,Any]:
    output=Path(output_dir); output.mkdir(parents=True,exist_ok=True); source=Path(source_dir)
    manifest=json.loads((source/"pilot_manifest.json").read_text()); results=json.loads((source/"pilot_results.json").read_text())
    full={x["candidate_id"]:x for x in results if x.get("action_kind")=="full" and x.get("success")}; rows=[]
    for policy,trace in manifest.get("policies",{}).items():
        rec=trace.get("recommendation"); observed=full.get(rec,{}); rows.append({"policy":policy,"recommended_configuration":rec,"final_assessment_performance":manifest.get("final_assessment",{}).get("performance") if rec==manifest.get("final_assessment",{}).get("candidate_id") else None,"final_assessment_robustness":None,"final_assessment_stability":None,"weighted_final_quality":None,"adaptive_observed_diagnostics":observed.get("evidence"),"configured_budget":trace.get("forced_budget_actions"),"actual_budget_consumed":trace.get("actual_experimental_cost"),"experimental_actions":len(trace.get("decisions",[])),"distinct_configurations_evaluated":len({d.get("strategy_id") for d in trace.get("decisions",[]) }),"total_execution_runtime_seconds":sum(float(x.get("runtime_seconds",0)) for x in results if x.get("candidate_id")==rec),"bayesian_acquisition_runtime_seconds":trace.get("evsi_acquisition_overhead_seconds"),"cache_hits":sum(x.get("cache",{}).get("cache_status")=="hit" for x in results if x.get("candidate_id")==rec),"cache_misses":sum(x.get("cache",{}).get("cache_status")=="cold" for x in results if x.get("candidate_id")==rec),"execution_failures":sum(not x.get("success",False) for x in results if x.get("candidate_id")==rec),"missing_quantities":["policy-specific final robustness/stability","policy-specific final weighted quality"]})
    audit={"source":"F4.2 pilot artifacts","rows":rows,"best_adaptive_candidate":manifest.get("selected_candidate"),"best_observed_diagnostic_score":"atac_8_3 has the highest adaptive performance; atac_8_4 has the highest full adaptive Q","best_posterior_expected_quality":"available only in policy trace posterior_quality, not comparable to final assessment","calibration_exposure":"A calibration subset was prespecified but no calibration executions were recorded. The 12 initial full evaluations used the adaptive subset and were available before the policy traces; this is a controller-isolation limitation.","all_initial_configurations_evaluated_during_calibration":False,"adaptive_subset_exposed_to_initial_full_evaluations":True,"production_evsi_controller_remaining_unimplemented":True}
    (output/"f42_policy_audit.json").write_text(json.dumps(audit,indent=2)+"\n"); return audit


def run_offline_f5_fixture(output_dir: str | Path = "outputs/basda_f5") -> dict[str,Any]:
    output=Path(output_dir); output.mkdir(parents=True,exist_ok=True); audit=audit_f42(output)
    configs=[{"configuration_id":f"cfg_{i}","representation":"pca","components":8,"clusters":3,"required_modalities":("scrna","scatac"),"strategy_family":"rna"} for i in range(3)]
    actions=[]
    for i in range(3):
        actions.append(ScientificExperimentAction(f"full_cfg_{i}",f"strategy_{i}","full",DIAGNOSTICS,__import__("biomedical_analysis_agent.basda_f3f4",fromlist=["ObservationOperator"]).ObservationOperator((i*3,i*3+1,i*3+2),((.02,0,0),(0,.02,0),(0,0,.02))),1.0,{"cpu_seconds":1.0},("offline_fixture",),{"seeded":True},"offline_replay"))
    controller=DynamicScientificController(build_posterior("structured",3),configs,actions,max_feedback_calls=2)
    observed={"cfg_0":{"performance":.6,"robustness":.7,"stability":.8},"cfg_1":{"performance":.5,"robustness":.6,"stability":.7}}
    state=controller.evidence_state(objective="exploratory clustering",remaining_budget=3,remaining_llm_budget=2,observed=observed)
    proposal=ScientificFeedbackProposal("replay_new_atac","new_strategy","ATAC may capture complementary accessibility structure after RNA evidence is mixed.",("obs:cfg_0","obs:cfg_1"),("scatac",),{"configuration_id":"cfg_new","representation":"lsi","components":8,"clusters":3,"required_modalities":("scatac",),"strategy_family":"atac"},("atac_tfidf_lsi","clustering"),("paired cells retained",),{"performance":"may differ from RNA-only performance"},("No biological labels are available.",),("cfg_0","cfg_1"))
    validation=validate_feedback_proposal(proposal,evidence=state,existing_configurations=configs); expansion=controller.expand_from_feedback(proposal,validation)
    action,acquisition=controller.select_action(draws=512,step=0)
    trace={"mode":"offline_replay","live_api_calls":0,"evidence_state":state.compact(),"proposal":jsonable(proposal),"validation":jsonable(validation),"expansion":expansion,"selected_action":action.action_id,"acquisition":jsonable(acquisition),"post_expansion_configuration_count":len(controller.configurations),"limitations":["Replay proposal and acquisition are integration verification, not live LLM scientific evidence."]}
    (output/"f5_offline_trace.json").write_text(json.dumps(trace,indent=2,default=lambda x:x.tolist() if hasattr(x,"tolist") else str(x))+"\n")
    (output/"initial_strategy_space.json").write_text(json.dumps(configs,indent=2)+"\n")
    (output/"scientific_objective.json").write_text(json.dumps({"objective":"exploratory clustering","source":"offline fixture"},indent=2)+"\n")
    (output/"evidence_state_history.json").write_text(json.dumps([state.compact()],indent=2)+"\n")
    (output/"llm_feedback_trigger_history.json").write_text(json.dumps([{"trigger":"initial_exploration_complete","feedback_opportunity":1,"status":"replay"}],indent=2)+"\n")
    (output/"proposal_history.json").write_text(json.dumps([trace["proposal"]],indent=2)+"\n")
    (output/"accepted_rejected_proposals.json").write_text(json.dumps([trace["validation"]],indent=2)+"\n")
    (output/"strategy_space_expansion_history.json").write_text(json.dumps([trace["expansion"]],indent=2)+"\n")
    (output/"acquisition_values.json").write_text(json.dumps(jsonable(trace["acquisition"]),indent=2)+"\n")
    (output/"budget_history.json").write_text(json.dumps([{"remaining_computational_budget":3,"remaining_llm_decision_budget":2}],indent=2)+"\n")
    (output/"final_recommendation.json").write_text(json.dumps({"selected_action":action.action_id,"offline_only":True},indent=2)+"\n")
    try:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(6,4)); ax.bar(["initial","after replay"],[3,4]); ax.set_ylabel("strategy configurations"); ax.set_title("Offline dynamic strategy-space expansion"); fig.tight_layout(); fig.savefig(output/"strategy_space_expansion.png",dpi=160); plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,4)); ax.bar(["existing","new proposal"],[float(np.max(expected_quality(build_posterior("structured",3),3))),trace["expansion"]["posterior_expected_quality"]]); ax.set_ylabel("posterior expected quality"); ax.set_title("Offline posterior quality prediction"); fig.tight_layout(); fig.savefig(output/"posterior_quality_predictions.png",dpi=160); plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,4)); ax.bar(["before feedback","after feedback"],[0,1]); ax.set_ylabel("feedback-expanded action-space flag"); ax.set_title("Offline feedback decision boundary"); fig.tight_layout(); fig.savefig(output/"feedback_decisions.png",dpi=160); plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,4)); ax.bar(["Bayesian acquisition"],[0]); ax.set_ylabel("LLM calls"); ax.set_title("Offline LLM/scientific execution separation"); fig.tight_layout(); fig.savefig(output/"overhead_separation.png",dpi=160); plt.close(fig)
    except Exception: pass
    return {"audit":audit,"trace":trace}
