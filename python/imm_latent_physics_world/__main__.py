"""CLI entrypoint for imm_latent_physics_world."""

from __future__ import annotations

import argparse
import json

from imm_latent_physics_world.verify import run_verify


def main() -> None:
    parser = argparse.ArgumentParser(prog="imm_latent_physics_world")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--lock-sha", action="store_true")
    args = parser.parse_args()
    if args.cmd == "verify":
        print(json.dumps(run_verify(lock_sha=bool(args.lock_sha)), indent=2))


if __name__ == "__main__":
    main()
