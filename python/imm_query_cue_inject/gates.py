"""Locked gate blob for the planted query-cue arm.

The compact string is the pre-registered object. Formatting is part of the hash.
"""

from __future__ import annotations

import hashlib
import json

GATE_BLOB = '{"alpha":0.5,"argmax_ties":"lowest_index","campaign":"query-cue-inject","chance":0.2,"d":24,"d_mu":16,"d_slot":8,"debug_seed_excluded":100,"eligible":["query_cue_linear"],"forbidden_at_eligible_eval":["after_frame","mode_bits","icl_demos","law_scorer_rebuild_fit"],"k_sampling":"uniform_independent_of_address","law_names":["plus1","plus3","mirror","stay","cabinet"],"mu_norm":1.0,"mu_sigma":"frozen_shared_sigma","n_held_cab":8,"n_laws":5,"n_slots":16,"n_train_cab":24,"observation":"query_embedding_only","opt":{"batch":"full","beta1":0.9,"beta2":0.999,"dtype":"float64","eps":1e-08,"init":"zeros","lr":0.2,"name":"adam","steps":800,"weight_decay":0.0001,"weight_decay_mode":"coupled_in_gradient"},"query":"mu_c_plus_sigma_s_plus_alpha_v_k","rng_offset":{"directions":29,"mi_test":1505,"mi_train":1404,"mu_sigma":11,"shuffle":1303,"test_k":1202,"train_k":1101},"seeds":[0,1,2,3,7],"slot_scale":0.35,"split":"cabinets_0_to_23_train_24_to_31_held","standardize":false,"step_baseline":{"counts_as_win":false,"eligible":false,"feature":"embed_after_law_minus_embed","name":"step_delta_linear"},"survive":{"per_seed_accuracy_min":0.5,"pooled_accuracy_min":0.6,"pooled_mean_margin_min":0.1,"pooled_wilson_low_min":0.5,"wilson_z":1.959963984540054},"test_reps":4,"train_reps":4,"v_k":"orthonormal_rows_in_the_same_24_coordinates","void_if":{"alpha0_pooled_max":0.3,"alpha0_seed_max":0.35,"class_fraction_max":0.28,"class_fraction_min":0.12,"constant_prior_seed_max":0.3,"cue_removed_pooled_max":0.35,"cue_removed_seed_max":0.4,"mi_gap_max_bits":0.05,"mi_shuffles":20,"shuffle_pooled_max":0.3,"shuffle_seed_max":0.35}}'

EXPECTED_GATE_HASH = "adcb67d5ebf673bb4c7b20efae3183d1011d5e16c30cbb6c90cfaf8aaccbca02"


def gate_hash() -> str:
    return hashlib.sha256(GATE_BLOB.encode()).hexdigest()


def load_gates() -> dict:
    digest = gate_hash()
    if digest != EXPECTED_GATE_HASH:
        raise RuntimeError("gate blob does not match the locked hash")
    gates = json.loads(GATE_BLOB)
    if gates["debug_seed_excluded"] in gates["seeds"]:
        raise RuntimeError("debug seed is in the seed list")
    if gates["d"] != gates["d_mu"] + gates["d_slot"]:
        raise RuntimeError("embedding width does not match the blocks")
    if list(gates["eligible"]) != ["query_cue_linear"]:
        raise RuntimeError("eligible arm list changed")
    if gates["step_baseline"]["counts_as_win"] is not False:
        raise RuntimeError("step baseline was marked as a win")
    return gates
