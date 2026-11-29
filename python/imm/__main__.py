"""Algebra check for the motion-degree definitions. Does not score a seed."""

from imm.motion_degree import algebra_checks
from imm.motion_gates import GATES, gate_hash


def main() -> None:
    algebra_checks(GATES)
    print(f"motion-degree algebra PASS {gate_hash()[:12]}")


if __name__ == "__main__":
    main()
