"""CLI entry point for the bounded F5.1 real-data experiment."""
from __future__ import annotations
import argparse, json
import os
from .basda_f5_1 import DATASET, run_f51_offline


def main() -> None:
    parser=argparse.ArgumentParser(description="BASDA F5.1 real Multiome feedback experiment")
    parser.add_argument("--dataset-path",default=DATASET); parser.add_argument("--adaptive-cells",type=int,default=320); parser.add_argument("--calibration-cells",type=int,default=64); parser.add_argument("--final-cells",type=int,default=128); parser.add_argument("--max-features",type=int,default=500); parser.add_argument("--seed",type=int,default=20261129); parser.add_argument("--scientific-budget",type=float,default=5); parser.add_argument("--acquisition-draws",type=int,default=512); parser.add_argument("--max-feedback-calls",type=int,default=2); parser.add_argument("--max-api-requests",type=int,default=2); parser.add_argument("--feedback-mode",choices=("replay","deterministic","none","live"),default="replay"); parser.add_argument("--provider",default="anthropic"); parser.add_argument("--model",default="claude-haiku-5-5"); parser.add_argument("--api-key-env",default="ANTHROPIC_API_KEY"); parser.add_argument("--allow-live",action="store_true"); parser.add_argument("--output-dir",default="outputs/basda_f5_1")
    args=parser.parse_args()
    if args.max_feedback_calls < 1 or args.max_feedback_calls > 2: parser.error("This bounded experiment permits at most two feedback opportunities.")
    if args.max_api_requests < args.max_feedback_calls: parser.error("max-api-requests must cover the configured feedback/correction request bound.")
    if args.feedback_mode=="live" and (not args.allow_live or not os.environ.get(args.api_key_env)): parser.error("Live mode requires --allow-live and the configured API-key environment variable; no fallback is available.")
    result=run_f51_offline(args.output_dir,dataset_path=args.dataset_path,seed=args.seed,adaptive_cells=args.adaptive_cells,calibration_cells=args.calibration_cells,final_cells=args.final_cells,max_features=args.max_features,acquisition_draws=args.acquisition_draws,budget_actions=args.scientific_budget,feedback_mode_override="live" if args.feedback_mode=="live" else None,max_feedback_calls=args.max_feedback_calls,max_api_requests=args.max_api_requests,model=args.model,api_key_env=args.api_key_env)
    print(json.dumps({"status":result["status"],"output_dir":args.output_dir,"live_api_calls":result["live_api_calls"],"policies":list(result["policies"])},sort_keys=True))


if __name__ == "__main__": main()
