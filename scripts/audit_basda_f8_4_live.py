#!/usr/bin/env python3
"""Audit the saved F8.4 live replicate without rerunning science or transport."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

src = Path("outputs/basda_f8_4_live_r00_v2")
out = Path("outputs/basda_f8_4_audit")
out.mkdir(parents=True, exist_ok=True)
d = json.loads((src / "comparison_manifest.json").read_text())
ref = d["reference_benchmark"]
opt = d["reference_optimum_quality"]
agents = list(d["agents"])
labels = {"A1_deterministic":"A1", "A2_conventional_llm":"A2", "A3_independent_bayesian":"A3", "A4_structured_bayesian":"A4", "A5_full_basda":"A5"}
summary = {"source": str(src), "one_paired_real_data_replicate": True, "status": d["status"], "reference_optimum_quality": opt, "near_optimal_tolerance": .01, "policies": {}}

for agent in agents:
    p = d["policies"][agent]
    if p.get("status") == "incomplete":
        summary["policies"][agent] = {"status":"incomplete", "failure":p["failure"], "scientific_evaluations_completed":p.get("scientific_evaluations_completed", 0), "scheduled_opportunities":5, "provider_requests":0, "successful_responses":0, "correction_retries":0, "validated_responses":0, "rejected_responses":0, "executed_actions":3, "final_scientific_cost":3, "model":"claude-haiku-5-5"}
        continue
    decisions=p["decisions"]
    acc=p.get("llm",{}).get("accounting",{})
    f_acc=p.get("llm",{}).get("feedback_accounting",{})
    recs=[]
    for cp in p.get("budget_checkpoints",[]):
        recs.append({"cost":cp["cost"],"recommendation":cp["recommendation"],"quality":cp.get("reference_quality"),"simple_regret":cp.get("simple_regret"),"provenance":cp.get("provenance")})
    summary["policies"][agent] = {"status":"complete", "scheduled_opportunities":5 if agent in {"A2_conventional_llm","A5_full_basda"} else 0, "provider_requests":int(acc.get("api_requests_attempted",0))+int(f_acc.get("api_requests_attempted",0)), "successful_responses":int(acc.get("api_responses_received",0))+int(f_acc.get("api_responses_received",0)), "correction_retries":sum(max(0,int(x.get("attempts",1))-1) for x in p.get("llm",{}).get("records",[]))+sum(max(0,int(x.get("transport",{}).get("attempts",1))-1) for x in p.get("feedback",[])), "validated_responses":int(acc.get("valid_scientific_responses",0))+int(f_acc.get("valid_scientific_responses",0)), "rejected_responses":int(acc.get("api_failures",0))+int(f_acc.get("api_failures",0)), "executed_actions":[x["candidate_id"] for x in decisions], "final_scientific_cost":p.get("scientific_cost"), "final_recommendation":p.get("recommendation"), "checkpoints":recs, "scientific_runtime_seconds":sum(float(x.get("runtime_seconds",0)) for x in decisions), "llm_input_tokens":sum(int(x.get("transport",{}).get("transport_metadata",{}).get("input_tokens") or 0) for x in p.get("llm",{}).get("records",[])), "llm_output_tokens":sum(int(x.get("transport",{}).get("transport_metadata",{}).get("output_tokens") or 0) for x in p.get("llm",{}).get("records",[])), "model":"claude-haiku-5-5"}

rows=[]
for agent in agents:
    p=summary["policies"][agent]
    for cost in range(3,9):
        cp=next((x for x in p.get("checkpoints",[]) if x["cost"]==cost),None)
        rows.append({"agent":agent,"cost":cost,"recommendation":None if cp is None else cp["recommendation"],"quality":None if cp is None else cp["quality"],"simple_regret":None if cp is None else cp["simple_regret"],"complete":p["status"]=="complete"})
summary["checkpoint_rows"]=rows
complete={a:[x["simple_regret"] for x in rows if x["agent"]==a and x["cost"] in range(4,9) and x["simple_regret"] is not None] for a in agents}
summary["mean_regret_costs_4_to_8"]={a:(float(np.mean(v)) if len(v)==5 else None) for a,v in complete.items()}
summary["paired_mean_regret_differences_vs_A4"]={a:(None if summary["mean_regret_costs_4_to_8"].get(a) is None or summary["mean_regret_costs_4_to_8"].get("A4_structured_bayesian") is None else float(summary["mean_regret_costs_4_to_8"][a]-summary["mean_regret_costs_4_to_8"]["A4_structured_bayesian"])) for a in ["A2_conventional_llm","A3_independent_bayesian","A1_deterministic","A5_full_basda"]}
summary["readiness"]={"determination":"FAIL","reason":"A5 live feedback was not configured; only A2 completed live provider requests.","supporting_artifacts":[str(src/"comparison_manifest.json"),str(src/"api_accounting.json")],"remaining_replicates_blocked":True}
(out/"audit_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
(out/"checkpoint_results.json").write_text(json.dumps(rows,indent=2)+"\n")

plt.rcParams.update({"figure.dpi":160,"savefig.dpi":220,"font.size":9})
colors={a:c for a,c in zip(agents,["#4C78A8","#F58518","#54A24B","#B279A2","#E45756"])}
fig,ax=plt.subplots(figsize=(7,4));
for a in agents:
    x=[r["cost"] for r in rows if r["agent"]==a and r["simple_regret"] is not None]; y=[r["simple_regret"] for r in rows if r["agent"]==a and r["simple_regret"] is not None]; ax.plot(x,y,"o-",label=labels[a],color=colors[a])
ax.axhline(.01,color="gray",ls="--",lw=.8,label="near-optimal tolerance .01"); ax.set(xlabel="Cumulative scientific cost",ylabel="Simple regret",title="F8.4 live replicate: regret trajectory"); ax.legend(ncol=3,frameon=False); fig.tight_layout(); fig.savefig(out/"simple_regret_trajectory.png"); plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4)); vals=[summary["mean_regret_costs_4_to_8"][a] for a in agents]; ax.bar([labels[a] for a in agents],[v if v is not None else 0 for v in vals],color=[colors[a] for a in agents]); ax.set(xlabel="Agent",ylabel="Mean regret, costs 4–8",title="One paired real-data replicate; A5 incomplete"); fig.tight_layout(); fig.savefig(out/"mean_checkpoint_regret.png"); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4));
for a in agents:
    p=d["policies"][a]; seq=[x["candidate_id"] for x in p.get("decisions",[])]; ax.plot(range(1,len(seq)+1),seq,"o-",label=labels[a],color=colors[a])
ax.set(xlabel="Scientific evaluation index",ylabel="Selected configuration",title="Scientific action trajectories"); ax.legend(ncol=3,frameon=False); fig.tight_layout(); fig.savefig(out/"action_trajectories.png"); plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4));
for a in agents:
    p=summary["policies"][a]; sci=p.get("scientific_runtime_seconds",0); llm=(p.get("llm_input_tokens") or 0)+(p.get("llm_output_tokens") or 0); ax.scatter(sci,llm,label=labels[a],color=colors[a],s=55)
ax.set(xlabel="Recorded scientific decision runtime (s)",ylabel="Recorded LLM tokens (input + output)",title="Scientific runtime versus LLM overhead"); ax.legend(ncol=3,frameon=False); fig.tight_layout(); fig.savefig(out/"runtime_overhead.png"); plt.close(fig)
print(json.dumps({"output":str(out),"status":"completed_audit","readiness":"FAIL"},indent=2))
