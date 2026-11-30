#!/usr/bin/env python3
"""Run the F8.1 comparison harness.

Offline is the only default.  --live is an authorization gate and currently
prints the bounded pilot command requirements rather than silently substituting
mock evidence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from biomedical_analysis_agent.basda_f8_1 import live_pilot_command, run_offline_comparison


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/basda_f8_1_offline")
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--live", action="store_true", help="authorization gate; live pilot is not executed by this offline implementation")
    parser.add_argument("--allow-live", action="store_true", help="explicit future live-call authorization flag")
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--budget", type=float, default=8.0)
    args = parser.parse_args()
    if args.live:
        raise SystemExit(
            "Live execution is intentionally blocked in F8.1 implementation mode. "
            "Approval is required before running a real Multiome pilot. "
            f"Bounded pilot template: {live_pilot_command()}"
        )
    manifest = run_offline_comparison(args.output_dir, replicates=args.replicates, seed=args.seed)
    print(json.dumps({"status": manifest["status"], "output_dir": str(Path(args.output_dir)), "provider_calls": 0, "replicates": args.replicates}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
