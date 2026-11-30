#!/usr/bin/env python3
"""Run the bounded F8.2 real-Multiome comparison."""
from __future__ import annotations

import argparse
import json
import os

from biomedical_analysis_agent.basda_f8_2 import live_five_command, live_one_command, run_a5_completion, run_real_f8_2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/basda_f8_2_real_offline")
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--allow-live", action="store_true")
    parser.add_argument("--mock-provider", action="store_true", help="test-only provider injection; never use for a scientific live result")
    parser.add_argument("--a5-only", action="store_true", help="technical A5 recovery using the frozen original reference benchmark")
    parser.add_argument("--source-live-dir", default="outputs/basda_f8_4_live_r00_v2")
    args = parser.parse_args()
    if args.live:
        if not args.allow_live:
            raise SystemExit("Live execution requires --allow-live.")
        if not args.mock_provider and not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("Live execution requires ANTHROPIC_API_KEY in the environment; the key is never printed or persisted.")
        if args.a5_only:
            manifest = run_a5_completion(args.output_dir, source_live_dir=args.source_live_dir, live=not args.mock_provider, allow_live=True)
        else:
            manifest = run_real_f8_2(args.output_dir, seed=args.seed, live=not args.mock_provider, allow_live=True, provider_mode="mock" if args.mock_provider else "live")
        print(json.dumps({"status": manifest["status"], "output_dir": args.output_dir, "live_calls": manifest["live_calls"], "agents": manifest["agents"]}, indent=2))
        return 0
    if args.replicates != 1:
        raise SystemExit("F8.2 real-data offline integration is intentionally one paired replicate; use the documented five-replicate live command only after approval.")
    manifest = run_real_f8_2(args.output_dir, seed=args.seed)
    print(json.dumps({"status": manifest["status"], "output_dir": args.output_dir, "live_calls": 0, "agents": manifest["agents"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
