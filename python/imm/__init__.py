"""Modular IMM method stack.

One concern per module: lattice encode, law bank, hard rebuild emit,
closed-form ICL, Delta/Hebbian writes, normalized RLS, optional energy
score, sequence state, and a smoke harness. No new update rule is
introduced here. See ``README.md`` for how to run the smoke test and for
which published claims are verified or falsified.
"""

from imm.ces import emit_mode, energy_score_beta1
from imm.delta_hebbian import delta_rule_bind, hebbian_step, seq_delta_step
from imm.icl_chooser import predict_closedform
from imm.lattice import FactorLattice
from imm.law_bank import LAWS, apply_law, law_bank_predict, vote_discrete_law
from imm.nrls import nrls_predict, nrls_step
from imm.rebuild_emit import rebuild_emit
from imm.sequence_state import SequenceMemory

__all__ = [
    "FactorLattice",
    "LAWS",
    "SequenceMemory",
    "apply_law",
    "delta_rule_bind",
    "emit_mode",
    "energy_score_beta1",
    "hebbian_step",
    "law_bank_predict",
    "nrls_predict",
    "nrls_step",
    "predict_closedform",
    "rebuild_emit",
    "seq_delta_step",
    "vote_discrete_law",
]
