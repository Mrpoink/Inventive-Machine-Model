#!/usr/bin/env python3
"""One-shot writer for fallback_ledger.json. Not used at render time."""

from __future__ import annotations

import json
from pathlib import Path

IMM = "branch cursor/modular-imm-directory-b0e1 (PR 43); not on the handbook branch"


def code(path: str, lines: str = "", symbol: str = "", note: str = "") -> dict:
    row = {"path": path, "lines": lines, "symbol": symbol}
    if note:
        row["note"] = note
    return row


def doc(label: str, href: str) -> dict:
    return {"label": label, "href": href}


def entry(
    name: str,
    verdict: str,
    works: str,
    does_not: str,
    numbers: str,
    code_rows: list,
    docs: list,
    later: str = "",
) -> dict:
    row = {
        "name": name,
        "verdict": verdict,
        "works": works,
        "does_not": does_not,
        "numbers": numbers,
        "code": code_rows,
        "docs": docs,
    }
    if later:
        row["later"] = later
    return row


LEDGER = {
    "schema": "imm-handbook-v1",
    "title": "IMM experiment ledger (handbook fallback)",
    "source": (
        "Built from Project-store verdict write-ups while experiment-ledger.json "
        "was not yet on disk. Re-render with --ledger once that file exists; "
        "the store ledger replaces this fallback."
    ),
    "modules": [
        {
            "id": "what-holds",
            "title": "What holds, in one page",
            "blurb": (
                "Read this before the module tables. A row here is a conclusion "
                "across campaigns, not a new experiment. The later notes are "
                "the ones that survived the hostile re-reads."
            ),
            "entries": [
                entry(
                    "Lattice plus hard rebuild, known law",
                    "SURVIVE",
                    "Address x = μ_c + σ_s, then rebuild after a named law, is exact on the constrained spine (t1–t4 address and registered word at 1.0).",
                    "It is not free motion. Drop the rebuild and the address falls apart. Selling the exact rollout as an open generator is a stick.",
                    "hard law+rebuild t1/t4 = 1.0; free/soft/Procrustes t1 ≈ 0.07 / 0.01 / 0.07",
                    [code("python/imm/rebuild_emit.py", "27-38", "rebuild_emit", IMM)],
                    [doc("Rails sticks audit", "rails-sticks-audit-verdict.md")],
                ),
                entry(
                    "Law index from trajectory demos",
                    "SURVIVE",
                    "In-context demos that show the lattice step recover k near 0.85 and keep the path. Text trajectories work. Fine-tuning on the same demos also works.",
                    "Query-only k stays at chance (~0.20). A word glossary is not a demo of the law. Mode bits are an oracle channel, not an open claim.",
                    "icl_demos k ≈ 0.85; query-only k ≈ 0.20; word-only k ≈ 0.19–0.21",
                    [code("python/imm/icl_chooser.py", "47-95", "fit_linear_map", IMM)],
                    [doc("Context-conditioned k", "context-conditioned-k-verdict.md")],
                ),
                entry(
                    "Naming by invent-time bind",
                    "SURVIVE",
                    "If the string is observed when the cabinet is born and written into clothing (β-bind or a thin register), held soft/register hits 1.0 and shuffle dies.",
                    "μ and σ alone do not carry spelling. A pre-filled lexicon scores 0 on held-out names. This is not unsupervised open naming.",
                    "birth_beta_bind held = 1.0; beta_from_mu_sigma held = 0; lexicon held = 0",
                    [code("python/imm/delta_hebbian.py", "65-91", "delta_rule_bind", IMM)],
                    [doc("Invent+bind suite", "naming-invent-bind-suite-verdict.md")],
                ),
                entry(
                    "One shared frozen σ ring",
                    "SURVIVE",
                    "Duck→gorilla under +1 holds when every cabinet shares one frozen slot ring.",
                    "A per-cabinet σ, or a thawed σ, kills transfer. Pooled μ-birth does not rescue a thawed ring.",
                    "shared gorilla = 1.0; per-cab ≈ 0.05; thaw ≈ 0.06",
                    [code("python/geometry_tokenizer/tokenizer.py", "83-94", "compose")],
                    [doc("Slot-drift ring", "slot-drift-ring-verdict.md")],
                ),
                entry(
                    "Birth of a new cabinet",
                    "SURVIVE",
                    "A far query births once, the new cabinet is actually used, legal points almost never birth, and a pooled gate rejects a one-token spike.",
                    "Birth is not open naming, not emit, and not a public-benchmark win. Hypernym motion is not invent.",
                    "far birth = 1.0; legal birth ≤ 0.023; churn = 0; spike under pool = 0",
                    [code("python/experiment_pooled_mu_birth.py", "624", "main", "branch cursor/pooled-mu-birth-91a2")],
                    [doc("Pooled μ-birth", "pooled-birth-verdict.md")],
                ),
                entry(
                    "Textbook least squares on half-ICL",
                    "SURVIVE",
                    "Normalized RLS and ridge match on held walks (about 0.73 published, about 0.88 on the repair’s acc@0.8). One RLS rule also serves the coding proxy when P is real.",
                    "That win is least squares. Both arms that actually use the lattice score 0 on the repaired half-ICL protocol. A fair linear-attention peer scores about 0.57, not zero.",
                    "ridge/NRLS ≈ 0.727 published; repair NRLS 0.884 vs lattice 0.000; TF peer 0.572",
                    [code("python/imm/nrls.py", "42-70", "nrls_step", IMM)],
                    [doc("Mechanism-claim fixes", "mechanism-claim-fixes-verdict.md")],
                    later=(
                        "The IMM-49 headline PUBLIC_BEAT is VOID as an IMM result. "
                        "The winner was textbook regression, picked on episodes that could share the query address."
                    ),
                ),
                entry(
                    "Free emit replacing rebuild",
                    "FALSIFIED",
                    "Nothing in the free-emit family has taken the hard rebuild’s job on address. Energy score, Hopfield descent, and unconditioned contractive emit miss.",
                    "A PASS that still feeds the law id into a point network, then snaps, is not free emit. The mechanism review scores that recipe 0.20 behind a plain law-id point MLP, and 0 on unseen cabinets.",
                    "ES t1 ≈ 0.025; Hopfield t1 ≈ 0.13; law-id point beats the CES recipe by ~0.20",
                    [code("python/imm/ces.py", "41-59", "energy_score_beta1", IMM)],
                    [doc("Hopfield emit descent", "hopfield-emit-descent-verdict.md")],
                ),
                entry(
                    "General English model / public beat",
                    "FAIL",
                    "Fair-budget continuity with a matched ComposeTF holds. Geometry is quality-competitive and often cheaper on the profiled runs. Traps (shuffle, zero, wrong map) die.",
                    "No clean public beat. The old walks +0.017 is a leak. Open naming without bind and query-only k are still open holes. Coding and CoT rows are lattice proxies, not HumanEval or GSM8K.",
                    "public_beat_claim = false on the continuity runs; hole gauge 2/4 closed",
                    [code("python/experiment_clean_public_benchmark.py", "120", "main")],
                    [doc("Clean public benchmark", "clean-public-benchmark-verdict.md")],
                ),
            ],
        },
        {
            "id": "lattice-laws",
            "title": "Lattice, laws, and birth",
            "blurb": (
                "The spine: a factorized address, a small named law bank, rebuild, "
                "and a birth rule that refuses spikes. These rows are about that geometry, "
                "not about choosing k from a bare query."
            ),
            "entries": [
                entry(
                    "Fixed law bank (+1, +3, mirror, stay, hypernym)",
                    "VERIFIED",
                    "With μ and σ frozen, the named laws transfer across cabinets, including duck→gorilla. Shuffle, random, and the wrong map die.",
                    "The bank is not a free vector field. English harness continuity with the published number is a separate claim and has failed.",
                    "theory status: bank VERIFIED; continuity_with_published false on the early English harness",
                    [
                        code("python/imm/law_bank.py", "39-85", "apply_law", IMM),
                        code("python/imm/harness.py", "70-107", "check_laws", IMM),
                    ],
                    [doc("Theory status", "theory-status.md")],
                ),
                entry(
                    "Pooled-context μ-birth",
                    "VERIFIED",
                    "Single-step birth still fires on a true gap. Pooling K = 3 or 5 drops spike births to 0 without losing far-point birth, plus1 on the spawned cabinet, or duck→gorilla.",
                    "Does not buy emit, horizon, naming, or a public beat. Hypernym stays off the invent counter.",
                    "legal birth 0.023 / 0 / 0; far birth 1; churn 0; gorilla after birth 1",
                    [code("python/experiment_pooled_mu_birth.py", "624", "main", "branch cursor/pooled-mu-birth-91a2")],
                    [doc("Pooled μ-birth", "pooled-birth-verdict.md")],
                ),
                entry(
                    "Frozen shared σ vs slot drift",
                    "VERIFIED",
                    "One shared frozen σ ring is the slot-stability lever. Spawned plus1 and gorilla plus1 hold, and σ stays at its initial cosine.",
                    "Per-cabinet σ and thawed σ plus pooling both kill transfer. Pooling does not rescue thaw.",
                    "A gorilla 1.0; B 0.049; C 0.063; pool-rescue gap 0.938",
                    [code("python/experiment_slot_drift_ring.py", "550", "main", "branch cursor/slot-drift-ring-32ff")],
                    [doc("Slot-drift ring", "slot-drift-ring-verdict.md")],
                ),
                entry(
                    "Public law-bank + n+1",
                    "PARTIAL",
                    "Birth on the public tokenizer budget is verified, and continuity with the published budget holds as a protocol.",
                    "Not a public beat. The walks bump that looked like an improvement was later classified as a leak.",
                    "public beat claim false",
                    [code("python/geometry_tokenizer/tokenizer.py", "121-124", "invent")],
                    [
                        doc("Public law-bank results", "public-law-bank-nplus1-results.md"),
                        doc("Walks leak", "adversarial-walks-leak-verdict.md"),
                    ],
                ),
                entry(
                    "Adversarial walks leak",
                    "LEAK",
                    "Birth invent itself recomputes as verified. The leak call is only about the walks headline.",
                    "Published walks all_held bit-matches fair-budget geometry cosine. The 12k/25-epoch rerun sits stably about +0.017 above that, which is a harness mismatch, not a better model.",
                    "+0.0172 under the documented walks budget; fair budget recovers the published number",
                    [code("python/adversarial_verify_walks_all_held_leak.py", "", "main")],
                    [doc("Adversarial walks leak", "adversarial-walks-leak-verdict.md")],
                ),
            ],
        },
        {
            "id": "emit",
            "title": "Emit",
            "blurb": (
                "How a next address becomes a surface. The lock that survives is "
                "encode, apply the law, rebuild, then catalog-emit. Free heads "
                "that skip rebuild do not."
            ),
            "entries": [
                entry(
                    "Constrained multi-step emit",
                    "VERIFIED",
                    "Law, then rebuild, then catalog emit, under frozen σ, hits address and word 1.0 at t1 through t4. Zero, shuffle, and wrong-rebuild die.",
                    "Raw, nearest-neighbor snap, and free rollout sit near 0.05. This does not buy fluent open emit, a public beat, or naming.",
                    "law t1–t4 addr/word = 1.0; free raw/snap/rollout-t3 ≈ 0.055 / 0.049 / 0.062",
                    [code("python/experiment_constrained_emit_multistep.py", "378", "main", "branch cursor/constrained-emit-multistep-32ff")],
                    [doc("Constrained multi-step emit", "constrained-emit-multistep-verdict.md")],
                ),
                entry(
                    "Emit from rebuilt x′ vs law id alone",
                    "PARTIAL",
                    "After the law-bank rebuild, catalog emit from x′ alone recovers address and registered word at t1–t4 (both arms 1.00). A law id with a zeroed x′ cannot.",
                    "Mix-at-ŷ address fails the gate (0.019 and 0.154, bar 0.45). No public beat.",
                    "t1–t4 addr = 1.00; mix@ŷ = 0.019 / 0.154",
                    [code("python/experiment_emit_xprime_vs_lawid.py", "629", "main", "branch cursor/emit-xprime-vs-lawid-a6ae")],
                    [doc("Emit x′ vs law-id", "emit-xprime-vs-lawid-verdict.md")],
                ),
                entry(
                    "Energy-score emit (foundational arm A)",
                    "FAIL",
                    "The hard law+rebuild baseline on the same card is exact (t1 and t4 address 1.0).",
                    "Distributional energy score does not kill the need for law plus rebuild. Address stays near 0.02. It does not replace the rail.",
                    "energy_score t1/t4 addr ≈ 0.025 / 0.021; hard rebuild 1.0 / 1.0",
                    [code("python/imm/ces.py", "33-59", "emit_mode", IMM)],
                    [doc("Foundational-form bakeoff", "foundational-form-bakeoff-verdict.md")],
                ),
                entry(
                    "Contractive energy-score free emit",
                    "PASS",
                    "On its own falsification card, a law-conditioned free path with a nearest-neighbor snap reached t4 address 0.871, with ρ about 0.37. Hard rebuild stayed at 1.0. Soft snap failed.",
                    "The campaign’s replaces_hard_law_rebuild flag is not the claim to keep. Free t4 still trails hard t4. Cold query-only k stayed near 0.23.",
                    "free t1/t4 = 1.000 / 0.871; hard 1 / 1; soft t1 ≈ 0.62; ρ ≈ 0.37",
                    [code("python/experiment_contractive_es_emit.py", "", "main")],
                    [doc("Contractive ES emit", "contractive-es-emit-verdict.md")],
                    later=(
                        "Mechanism review falsifies the attribution. A plain MSE point MLP "
                        "given the law id beats this recipe by about 0.20, and the CES "
                        "recipe scores 0 on held cabinets once that crutch is removed. "
                        "CES-REPLACES-HARD-LAW is FALSIFIED."
                    ),
                ),
                entry(
                    "Hopfield emit descent",
                    "FAIL",
                    "Hard rebuild on the same card is still exact. The adversarial recompute matched the failure.",
                    "Iterative Hopfield descent stays near chance (t1 ≈ 0.13, t4 ≈ 0.09) even though the map is contractive (ρ ≈ 0.10). Contraction does not buy an address lock. One-step energy score fails the same way.",
                    "hopfield t1/t4 ≈ 0.127 / 0.092; ρ ≈ 0.096; hard t1 = 1",
                    [code("python/experiment_hopfield_emit_descent.py", "", "main")],
                    [doc("Hopfield emit descent", "hopfield-emit-descent-verdict.md")],
                ),
                entry(
                    "Character bit codec",
                    "PARTIAL_SURFACE",
                    "Closed-form bit codecs (dim sign, slot phase) round-trip the held surface at 1.0, and shuffle dies.",
                    "Law plus rebuild destroys the bit channel (survive 0). This clothes x.bits as a string. It does not solve word → (c, s).",
                    "held round-trip 1.0; law_rebuild_bits_survive 0; shuffle ≈ 0.001",
                    [code("python/experiment_character_bit_codec.py", "546", "main", "branch cursor/character-bit-codec-b836")],
                    [doc("Character bit codec", "character-bit-codec-verdict.md")],
                ),
                entry(
                    "Codec β with mode-bit laws",
                    "PASS",
                    "Carry, or rebuild-aware packing, lifts bit survival through law+rebuild from 0 to 1.0. Shuffle dies. Fresh seed 7 matches.",
                    "prior_zero spine rebuild is not bit-preserving. Mode bits remain an oracle for k, not an open-k method. This is clothing that survives compose, not open naming.",
                    "survive 0 → 1.0; k_acc 1.0; shuffle ≈ 0.002; zero_k ≈ 0.21",
                    [code("python/experiment_codec_mode_bits.py", "402", "main", "branch cursor/codec-mode-bits-43cc")],
                    [doc("Codec mode bits", "codec-mode-bits-verdict.md")],
                ),
            ],
        },
        {
            "id": "choosing-k",
            "title": "Choosing the law (k)",
            "blurb": (
                "k is which law fires. The split is sharp: demos of the motion work; "
                "a single frame, an unlabeled window, or the query alone does not."
            ),
            "entries": [
                entry(
                    "Chooser cue ablations",
                    "PASS",
                    "ICL demos and a mix chooser with an honest zero cue both recover k near 0.85. Mismatch tracks the demo law, and cross-law targets die.",
                    "Mode bits also score 1.0, including when the geometry is noise. That arm is an oracle channel. Do not report it as open k.",
                    "mode_bits k = 1.0 (oracle); icl_demos k = 0.856; mix k = 0.846; cue 0 ≈ chance",
                    [code("python/experiment_chooser_cue_ablations.py", "", "main")],
                    [doc("Chooser cue ablations", "chooser-cue-ablations.md")],
                ),
                entry(
                    "Context-conditioned k",
                    "PASS",
                    "Clean ICL demos alone, with no mode bits and no unlabeled context, reach k 0.849 and path cosine about 0.89 / 0.90. The hole is closed for demo-conditioned k.",
                    "Unlabeled context fails (~0.34). Query-only stays at chance. Mode bits remain a side channel.",
                    "icl_demos k/t1/t4 = 0.849 / 0.889 / 0.902; unlabeled 0.344; query-only ~0.20",
                    [code("python/experiment_context_conditioned_k.py", "", "main")],
                    [doc("Context-conditioned k", "context-conditioned-k-verdict.md")],
                ),
                entry(
                    "ICL semantic motion",
                    "PASS",
                    "Trajectory demos recover k 0.849 and lift path and address. The chooser is reading the lattice step under L_k.",
                    "Word-only glossaries fall to chance k (~0.21). Mode bits stay banned as an open test.",
                    "traj_demos k = 0.849; word_only k = 0.206",
                    [code("python/experiment_icl_semantic_motion.py", "", "main")],
                    [doc("ICL semantic motion", "icl-semantic-motion-verdict.md")],
                ),
                entry(
                    "FT vs ICL on text trajectories",
                    "PASS",
                    "Both a neural ICL reader and an offline fine-tune plus demo-vote clear the gates on text of the form surface(c, s) → surface(rebuild under L_k). Word-only and query-only stay near 0.19.",
                    "Not a glossary result and not a mode-bit result. Fresh seed 7 still passes. The malicious tear’s ABSENT note is stale: this write-up now exists.",
                    "icl k/t4 = 0.893 / 0.933; ft k/t4 = 0.992 / 0.996; word-only k = 0.188",
                    [code("python/experiment_ft_vs_icl_text.py", "", "main")],
                    [doc("FT vs ICL text", "ft-vs-icl-text-verdict.md")],
                ),
                entry(
                    "K-collapse gauge",
                    "PASS",
                    "A mean-pool chooser has no architectural maximum K: width does not grow with the demo window. The first healthy window on the main budget is K = 8 (k 0.850). K = 128 is still healthy.",
                    "K = 0 is chance (~0.22). This does not create query-only k. Mode bits were off.",
                    "healthy from K = 8; no drop through K = 128; K = 0 → k ≈ 0.22",
                    [code("python/experiment_k_collapse_gauge.py", "", "main")],
                    [doc("K-collapse gauge", "k-collapse-gauge-verdict.md")],
                ),
                entry(
                    "Query-k method bake-off",
                    "PASS",
                    "With demos, task_mode_prefix (honest cue 0) and text-trajectory ICL both pass, a near tie around k 0.86. Fresh seed 7 flips the raw winner back to text ICL, so neither displaces the other.",
                    "No-demo arms fail: unlabeled window k 0.356, soft mix-then-snap at chance. Mode bits are not open k.",
                    "task_mode_prefix k = 0.859; text_traj_icl k = 0.857; unlabeled_window k = 0.356",
                    [code("python/experiment_query_k_method_bakeoff.py", "", "main")],
                    [doc("Query-k bake-off", "query-k-method-bakeoff-verdict.md")],
                ),
                entry(
                    "Law-theory bake-off",
                    "PASS",
                    "A typed discrete bank plus text-trajectory ICL holds. Cutting to stay / ±1 / mirror / hypernym still passes and can win raw k, because the choice is 4-way.",
                    "Soft mix-then-snap and ring-delta-then-snap fail. Lift over chance, and fresh seed 7, favor the full bank. Not a method replacement.",
                    "fewer_typed k = 0.892; full bank k = 0.886; soft arms ~ chance",
                    [code("python/imm/law_bank.py", "104-136", "vote_discrete_law", IMM)],
                    [doc("Law-theory bake-off", "law-theory-bakeoff-verdict.md")],
                ),
                entry(
                    "Query-only k levers",
                    "FAIL",
                    "The honesty checks behaved: the gauge recompute is verified, and the controls sit where a chance chooser should.",
                    "Unlabeled context, mix residual, and the other open levers do not infer k without demos. The hole stays open.",
                    "unlabeled k = 0.356; mix_residual k = 0.186; no winner",
                    [code("python/experiment_query_only_k_levers.py", "", "main")],
                    [doc("Query-only levers", "query-only-k-levers-verdict.md")],
                ),
                entry(
                    "Query-only k repair",
                    "FAIL",
                    "Verify matched. The scorer is allowed to rank laws when it can see a step. That part is real and is scored under attention and the geometry cue, not here.",
                    "Open k, isometry separation (bar 0.60), and the residual-class claim (bar 0.70) all fail. A step that rebuild-fits s is not query-only k.",
                    "no winner; hole closed = false",
                    [code("python/experiment_query_only_k_repair.py", "", "main")],
                    [doc("Query-only k repair", "query-only-k-repair-verdict.md")],
                ),
                entry(
                    "Attention over motion",
                    "PARTIAL",
                    "Attention over an unlabeled step ranks the five laws in the same order as rebuild-fit s. Argmax matches on seeds 0, 1, 2, 3, and 7, including the mirror/stay tie on slots 0 and 8.",
                    "No new win over rebuild-fit s. Softmax attention is falsified (pooled k 0.337). Query-only open k fails. Not a general model.",
                    "step argmax k = 0.977 but margin 0.471 under the 0.50 floor; softmax k = 0.337; one frame k = 0.211; law_scorer margin 0.955",
                    [
                        code("python/imm/attention_motion.py", "70-102", "attended_step_scores", "branch cursor/attention-motion-k-dccf"),
                        code("python/experiment_attention_motion_k.py", "152-180", "_score_attention", "branch cursor/attention-motion-k-dccf"),
                    ],
                    [doc("Attention over motion", "attention-motion-k-verdict.md")],
                ),
                entry(
                    "CE step sidecar",
                    "PARTIAL",
                    "The MLP on concat(before, after) clears its own gates at k 0.594 and margin 0.596. Rebuild-fit s on the same world stays at k 0.977 and margin 0.955. The recompute matched.",
                    "No new win over rebuild-fit s. Linear CE on the step is 0.237. Known-step memory attention stays near chance (argmax 0.224, margin 0.006). One frame is about 0.20. Query-only open-k fails.",
                    "ce_mlp k/margin = 0.594 / 0.596; law_scorer 0.977 / 0.955; beats_rebuild_fit false",
                    [
                        code("python/imm/ce_sidecar.py", "158-218", "fit_sidecar", "branch cursor/ce-step-sidecar-4814"),
                        code("python/imm/ce_sidecar.py", "242-272", "memory_class_scores", "branch cursor/ce-step-sidecar-4814"),
                        code("python/experiment_ce_step_sidecar.py", "172-223", "_score_sidecar", "branch cursor/ce-step-sidecar-4814"),
                        code("python/verify_ce_step_sidecar.py", "123-268", "main", "branch cursor/ce-step-sidecar-4814"),
                    ],
                    [
                        doc("CE step sidecar", "ce-step-sidecar-verdict.md"),
                        doc("Pull request 51", "https://github.com/Mrpoink/Inventive-Machine-Model/pull/51"),
                    ],
                ),
                entry(
                    "Harder step losses",
                    "PARTIAL",
                    "Distillation and plain CE survive on an unlabeled step. Distillation margin is 0.642 at k 0.551. Plain CE is the prior MLP at k 0.594. The recompute matched.",
                    "None of them beat rebuild-fit s at k 0.977 and margin 0.955. Focal reaches k 0.650 and misses the probability floor at margin 0.454. The residual matches s and misses the squared-distance floor at margin 0.471. Hinge misses its floor. InfoNCE and one frame stay near chance. No new win, and none beat plain CE.",
                    "hinge 0.592/0.389; focal 0.650/0.454; infonce 0.225; residual 0.977/0.471; distill 0.551/0.642; plain CE 0.594/0.596; beats_rebuild_fit false",
                    [
                        code("python/imm/step_losses.py", "30-48", "residual_scores", "branch cursor/harder-step-losses-43b6"),
                        code("python/imm/step_losses.py", "290-315", "fit_mlp", "branch cursor/harder-step-losses-43b6"),
                        code("python/experiment_harder_step_losses.py", "271-314", "_score_mlp_loss", "branch cursor/harder-step-losses-43b6"),
                        code("python/verify_harder_step_losses.py", "141-297", "main", "branch cursor/harder-step-losses-43b6"),
                    ],
                    [
                        doc("Harder step losses", "harder-step-losses-verdict.md"),
                        doc("Pull request 52", "https://github.com/Mrpoink/Inventive-Machine-Model/pull/52"),
                    ],
                ),
                entry(
                    "Focal CE on the large EmbMiddle",
                    "PARTIAL",
                    "Plain CE on the same large trunk survives at 2250/4096 pooled (k 0.549) and 624/1024 fresh. Rebuild-fit s stays at 4003/4096 and 994/1024. The recompute matched.",
                    "Focal CE is 2018/4096 pooled (k 0.493) and 673/1024 fresh. It misses the pooled accuracy gate and within-isometry 0.581. The fresh count does not rescue the pool. It does not beat plain CE or rebuild-fit s. One frame stays at chance. Mode bits stay banned.",
                    "focal 2018/4096 k=0.493 margin=0.503; plain 2250/4096 k=0.549; s 4003/4096; beats_rebuild_fit false; beats_plain_ce false",
                    [
                        code("python/imm/focal_large.py", "64-81", "focal_grad", "branch cursor/focal-large-model-2534"),
                        code("python/imm/focal_large.py", "221-262", "fit_classifier", "branch cursor/focal-large-model-2534"),
                        code("python/experiment_focal_large_model.py", "292-334", "_score_readout", "branch cursor/focal-large-model-2534"),
                        code("python/verify_focal_large_model.py", "177-258", "main", "branch cursor/focal-large-model-2534"),
                    ],
                    [
                        doc("Focal large model", "focal-large-model-verdict.md"),
                        doc("Pull request 54", "https://github.com/Mrpoink/Inventive-Machine-Model/pull/54"),
                    ],
                ),
                entry(
                    "Focal plus distill and train noise",
                    "PARTIAL",
                    "Focal plus distill on the width-64 sidecar survives at 2281/4096 (k 0.557, margin 0.621) and 756/1024 fresh. Plain CE, focal, and distillation reproduce the published sidecar counts. Rebuild-fit s stays at 4003/4096 and margin 0.955. The recompute matched.",
                    "No new win over rebuild-fit s. The sum does not beat plain CE (2432/4096; blind 1118/2048 against 1131/2048), focal (2661/4096, which misses the probability floor), or distillation (the pool is 24 rows ahead and the blind split ties at 1118/2048). Train noise is 2038/4096 and misses the margin floor. Noise plus the sum is 1839/4096 and misses the floor. One frame is 802/4096. Query-only open-k fails.",
                    "focal+distill 2281/4096 k=0.557 margin=0.621; noise 2038/4096; noise+sum 1839/4096; s 4003/4096; beats_rebuild_fit false; beats_plain_ce false; beats_focal false; beats_distill false",
                    [
                        code("python/imm/focal_distill.py", "56-65", "focal_distill_grad", "branch cursor/focal-distill-noise-e09d"),
                        code("python/imm/focal_distill.py", "95-147", "fit_hardened", "branch cursor/focal-distill-noise-e09d"),
                        code("python/experiment_focal_distill_noise.py", "308-354", "_score_hardened", "branch cursor/focal-distill-noise-e09d"),
                        code("python/verify_focal_distill_noise.py", "141-314", "main", "branch cursor/focal-distill-noise-e09d"),
                    ],
                    [
                        doc("Focal plus distill", "focal-distill-noise-verdict.md"),
                        doc("Pull request 55", "https://github.com/Mrpoink/Inventive-Machine-Model/pull/55"),
                    ],
                ),
                entry(
                    "Hardness without dirtying the step",
                    "PARTIAL",
                    "Label smoothing plus soft-s is 2739/4096 (k 0.669, margin 0.593) and the gamma/temperature curriculum is 2575/4096 (k 0.629, margin 0.553). Both survive and beat plain CE at 2432/4096. Hard mining survives at 2512/4096 with margin 0.680. Rebuild-fit s stays at 4003/4096 and margin 0.955. The recompute matched.",
                    "Neither beats focal at 2661/4096 on every split or rebuild-fit s. The gain is plus1; hypernym falls to 2/861 and 7/861. Hard mining misses the blind split, 1127/2048 against plain CE 1131/2048. The tie penalty is 2718/4096 with margin 0.241. One frame is 802/4096. No new win over s. Mode bits and train input noise stay banned.",
                    "smooth+soft-s 2739/4096 k=0.669 margin=0.593; curriculum 2575/4096; hard mine 2512/4096 blind 1127/2048; tie penalty 2718/4096 margin=0.241; beats_rebuild_fit false; beats_plain_ce true; beats_focal false",
                    [
                        code("python/imm/hard_clean.py", "107-112", "smooth_soft_grad", "branch cursor/hard-clean-data-a459"),
                        code("python/imm/hard_clean.py", "73-85", "curriculum_grad", "branch cursor/hard-clean-data-a459"),
                        code("python/imm/hard_clean.py", "224-286", "fit_clean", "branch cursor/hard-clean-data-a459"),
                        code("python/experiment_hard_clean.py", "300-340", "_score_clean", "branch cursor/hard-clean-data-a459"),
                        code("python/verify_hard_clean.py", "144-316", "main", "branch cursor/hard-clean-data-a459"),
                    ],
                    [
                        doc("Hard clean data", "hard-clean-verdict.md"),
                        doc("Pull request 56", "https://github.com/Mrpoink/Inventive-Machine-Model/pull/56"),
                    ],
                ),
                entry(
                    "Residual and energy bakeoff",
                    "PARTIAL",
                    "A five-scalar unrolled residual head matches rebuild-fit s at 4003/4096 and margin 0.954. The anchored energy head is 4002/4096. Soft-s distillation into the same unroll is 4004/4096. All three survive and beat plain CE at 2432/4096. Fresh is 994/1024 for each attempt, the same count as s. Nontie accuracy is 1.000. The recompute matched.",
                    "The one-row gaps sit in the mirror/stay tie. No new win over s. One frame is 802/4096. Query-only open-k stays FAIL.",
                    "residual 4003/4096 margin=0.954; energy 4002/4096; distill 4004/4096; s 4003/4096; beats_rebuild_fit false; beats_plain_ce true; gap_closed true",
                    [
                        code("python/imm/unrolled_residual.py", "136-159", "unrolled_energies", "branch cursor/residual-energy-bakeoff-228c"),
                        code("python/imm/unrolled_residual.py", "305-339", "fit_unrolled", "branch cursor/residual-energy-bakeoff-228c"),
                        code("python/imm/energy_head.py", "67-123", "energy_energies", "branch cursor/residual-energy-bakeoff-228c"),
                        code("python/imm/energy_head.py", "185-210", "fit_energy", "branch cursor/residual-energy-bakeoff-228c"),
                        code("python/experiment_residual_energy.py", "279-519", "run_seed", "branch cursor/residual-energy-bakeoff-228c"),
                        code("python/verify_residual_energy.py", "49-113", "main", "branch cursor/residual-energy-bakeoff-228c"),
                    ],
                    [
                        doc("Residual energy bakeoff", "residual-energy-bakeoff-verdict.md"),
                        doc("Pull request 57", "https://github.com/Mrpoink/Inventive-Machine-Model/pull/57"),
                    ],
                    later="The architecture claim is CLOSED. Same picks and the mirror/stay tie-row do not outrank rebuild-fit s.",
                ),
                entry(
                    "Learned query cue",
                    "FAIL",
                    "The demo encoder names the training law at about 0.995. The coupled slot-residue world, which does contain a cue, scores 2560/2560.",
                    "A writer trained on step-pair labels and two demo steps scores 507/2560 (k 0.198) on held-out cabinets. The Wilson lower bound is 0.183. Chance is 0.20. No-writer and alpha 0 are 513/2560. Shuffled labels are 496/2560. No planted true-k direction. Not a general model.",
                    "learned writer 507/2560 k=0.198; no-writer 513/2560; shuffle 496/2560; chance 0.20; winner NONE",
                    [
                        code("python/imm_learned_query_cue/model.py", "55-57", "writer_mark", "branch cursor/learned-query-cue-e4d0"),
                        code("python/imm_learned_query_cue/model.py", "180-212", "adam_fit", "branch cursor/learned-query-cue-e4d0"),
                        code("python/imm_learned_query_cue/protocol.py", "359-456", "judge_campaign", "branch cursor/learned-query-cue-e4d0"),
                    ],
                    [
                        doc("Learned query cue", "learned-query-cue-verdict.md"),
                        doc("Pull request 62", "https://github.com/Mrpoink/Inventive-Machine-Model/pull/62"),
                    ],
                    later="The writer was not given true k at eval. Held-out query-only k stays at chance. The coupled slot-residue control scores 1.0 and is not a canonical win.",
                ),
                entry(
                    "Query cue injected into geometry",
                    "SURVIVE",
                    "A planted direction inside the query is readable on held-out cabinets: 2415/2560, k 0.943, Wilson lower bound 0.934.",
                    "Untagged queries stay at 0.202. Removing the tag at test drops k to 0.209. A linear step displacement, which is not eligible, scores 0.284. This is not unmarked open-k and not a general model.",
                    "planted cue 2415/2560 k=0.943; untagged 0.202; tag removed 0.209; step displacement 0.284",
                    [
                        code("python/imm_query_cue_inject/chooser.py", "8-54", "fit_linear", "branch cursor/query-cue-inject-2ccb"),
                        code("python/imm_query_cue_inject/world.py", "86-98", "queries", "branch cursor/query-cue-inject-2ccb"),
                        code("python/imm_query_cue_inject/protocol.py", "86-187", "judge", "branch cursor/query-cue-inject-2ccb"),
                    ],
                    [
                        doc("Query cue inject", "query-cue-inject-verdict.md"),
                        doc("Pull request 60", "https://github.com/Mrpoink/Inventive-Machine-Model/pull/60"),
                    ],
                    later="Scoped to the planted tag. No hostile re-score yet. Unmarked queries remain at 0.202.",
                ),
                entry(
                    "Continuous motion degree",
                    "FAIL",
                    "The discrete rebuild control on the same seeds still scores k 0.977 with margin 0.955. Plus1, plus3, stay, and hypernym each land on one degree.",
                    "Scalar and signed degree, argmax and softmax, all miss the margin floor of 0.50. Mirror's chord crosses plus1 and plus3, and the signed mean of mirror cancels to stay. One frame is 0.188. Query-only open-k fails. Not a general model.",
                    "scalar argmax k/margin = 0.927 / 0.210; signed argmax 0.824 / 0.237; softmax ≈ 0.28; query-only 0.188",
                    [
                        code("python/imm/motion_degree.py", "68-107", "degrees_from_frames", "branch cursor/motion-degree-k-c83e"),
                        code("python/imm/motion_degree.py", "126-139", "neg_sq_scores", "branch cursor/motion-degree-k-c83e"),
                        code("python/experiment_motion_degree_k.py", "167-338", "run_seed", "branch cursor/motion-degree-k-c83e"),
                    ],
                    [doc("Motion degree", "motion-degree-k-verdict.md")],
                ),
                entry(
                    "Alternate orthogonal law geometries",
                    "PARTIAL",
                    "An unlabeled step separates the new banks where the maps differ. Arithmetic rebuild (plus1–plus7, mirror, stay, hypernym) survives at k 0.950, and the extra translations are not confused with plus1 or plus3. Vector compare of rotations, two radii, and an axis swap survives at k 0.938.",
                    "Address compare is falsified: radius_half recall is 0 because both scales share a next address. Axis-swap still ties rotations on a few slots. One frame and a query ridge stay at chance (0.166 and 0.104). Query-only open-k fails.",
                    "arith k = 0.950; vector k = 0.938; address k = 0.749 with min recall 0; single frame 0.166 / 0.104",
                    [
                        code("python/imm/geometry_cue.py", "47-76", "explained_step_scores", "branch cursor/geometry-cue-law-scorer-c136; new-bank script was not on origin, so this is the existing rebuild-fit scorer"),
                        code("python/imm/geometry_world.py", "81-104", "apply_law", "branch cursor/geometry-cue-law-scorer-c136"),
                    ],
                    [doc("Alternate geometries", "alt-geometry-laws-verdict.md")],
                ),
                entry(
                    "Geometry cue + law scorer",
                    "PARTIAL",
                    "On a multi-frame orbit the scorer (fraction of steps a law rebuilds) separates laws: pooled k 0.977, t1 and t4 at 1.0, margin 0.955. Shuffle, zero, and noise fall to about 0.20.",
                    "One frame has no step, so every law scores 0 and argmax is the constant prior. Mirror and stay still tie on slots 0 and 8 (186 items on seeds 0–3). Query-only k fails. Mutual information gap is 0.",
                    "orbit k = 0.977; one frame does not carry k; chance = 0.20",
                    [code("python/experiment_geometry_cue_law_scorer.py", "", "main")],
                    [doc("Geometry cue law scorer", "geometry-cue-law-scorer-verdict.md")],
                ),
            ],
        },
        {
            "id": "naming",
            "title": "Naming and invent-bind",
            "blurb": (
                "Naming means a held-out string lands on a new (c, s) without a "
                "pre-filled lexicon. The only arms that pass watched the string "
                "at invent time and wrote it down."
            ),
            "entries": [
                entry(
                    "Invent+bind naming suite",
                    "PASS",
                    "birth_beta_bind and birth_thin_register hit held soft and register at 1.0. Known-cabinet controls stay at 1.0. Shuffle dies. Scrambling β dies under the adversarial check.",
                    "beta_from_mu_sigma scores 0 on held names. lexicon_register scores 0 on held and only works for names already stored. Gates were held ≥ 0.40, known ≥ 0.70, shuffle ≤ 0.15.",
                    "bind held = 1.0; thin register held = 1.0 (shuffle 0.094); μ+σ held = 0; lexicon held = 0",
                    [code("python/experiment_naming_invent_bind_suite.py", "", "main")],
                    [doc("Invent+bind suite", "naming-invent-bind-suite-verdict.md")],
                ),
                entry(
                    "Open-naming levers",
                    "PASS",
                    "Same winners as the suite: birth plus β, or a thin register, when the string is observed at invent. The adversarial verify is clean.",
                    "The PASS is conditional. It is not a win for unsupervised word → (c, s). μ+σ cannot carry spelling. A pre-filled lexicon still scores held = 0.",
                    "same card as the naming suite",
                    [code("python/experiment_open_naming_levers.py", "", "main")],
                    [doc("Open-naming levers", "open-naming-levers-verdict.md")],
                ),
                entry(
                    "Hole campaign",
                    "FAIL",
                    "The public-continuity protocol has a winner: fair_budget_walks. Stack verify recomputed.",
                    "Open naming: no mechanism of the five passed. Query-only k: none passed, k at chance. Overall stack fails. Not a general model.",
                    "naming NONE; query-only k NONE; public protocol PASS; public_beat_claim false",
                    [code("python/experiment_hole_campaign.py", "", "main")],
                    [doc("Hole campaign final", "hole-campaign-final.md")],
                ),
                entry(
                    "General-model hole gauge",
                    "FAIL",
                    "Two of four holes closed. Open k from ICL demos passes (k 0.822, open t1/t4 address 0.868 / 0.873). Free rollout to T = 6 stays above 0.87 and does not collapse by the 0.50 bar until t = 7.",
                    "Query-only k fails (0.195). Open naming fails (held soft/register 0). Public continuity is real but the walks +0.017 is an IMPROVED_LEAK, so that hole stays open. Not a general model.",
                    "2/4 closed; query-only k = 0.195; held naming = 0",
                    [code("python/experiment_general_model_hole_gauge.py", "", "main")],
                    [doc("Hole gauge", "general-model-hole-gauge.md")],
                ),
            ],
        },
        {
            "id": "rails",
            "title": "Rails, stacks, and audits",
            "blurb": (
                "A rail is test-time structure a matched peer does not get: a hard "
                "snap, a frozen ring, a bind table, a demo of the answer’s law. "
                "Load-bearing is an engineering fact. Calling it open learning is the mistake. "
                "The compendium write-up is the long index; it is not a separate score."
            ),
            "entries": [
                entry(
                    "Best methods with the two-step history chooser",
                    "SURVIVE",
                    "Persistent-law history, rebuild-fit, known-law emit, and demo vote hold together on the two-step lattice. The composed chooser is 3120/3200 (k 0.975). Non-tie is 3040/3040. Known-law emit is 3200/3200. Four demos score 3200/3200 and break the mirror/stay tie.",
                    "Single-frame k is 640/3200. Bind without the register is 0/160. Free ridge address is 237/3200. Query-only open-k stays open. Not a public beat and not a general model.",
                    "composed 3120/3200 k=0.975; single frame 640/3200; free ridge 237/3200; bind without 0/160; query_only_open_k_fixed false; public_beat_claim false",
                    [
                        code("python/imm_best_methods_suite/encoder.py", "54-65", "encode_history", "branch cursor/best-methods-two-step-suite-32fa"),
                        code("python/imm_best_methods_suite/chooser.py", "28-51", "fit_linear", "branch cursor/best-methods-two-step-suite-32fa"),
                        code("python/imm_best_methods_suite/score.py", "14-22", "law_energies", "branch cursor/best-methods-two-step-suite-32fa"),
                        code("python/imm_best_methods_suite/protocol.py", "419-565", "judge_campaign", "branch cursor/best-methods-two-step-suite-32fa"),
                    ],
                    [
                        doc("Two-step suite", "best-methods-two-step-suite-verdict.md"),
                        doc("Pull request 63", "https://github.com/Mrpoink/Inventive-Machine-Model/pull/63"),
                    ],
                    later="The rails held and the pre-registered holes stayed inside their open bands. Hole arms fail on purpose. Query-only open-k is 640/3200. Not a general model.",
                ),
                entry(
                    "Crutch options campaign",
                    "VERIFIED",
                    "Five mechanisms, five crutches, adversarial verify clean. Winners: hard_law_rebuild for emit, shared_frozen for σ, birth_beta_bind for naming, ft_text_demo_vote for k (text ICL and task_mode_prefix also pass).",
                    "No crutch has a drop-in replacement. Free, soft, and Procrustes emit fail. Per-cab, thaw, μ-only, and VQ fail the slot ring. char_cs without invent/bind fails naming. Unlabeled and soft k fail.",
                    "drop replacement = NONE on all five",
                    [code("python/experiment_crutch_options_campaign.py", "", "main")],
                    [
                        doc("Crutch campaign final", "crutch-options-campaign-final.md"),
                        doc("Compendium", "scaffold-rails-compendium.md"),
                    ],
                ),
                entry(
                    "Rails sticks audit",
                    "VERIFIED",
                    "The taxonomy is usable: load-bearing design, honest crutch, stick, failed/harmful rail. Law+rebuild, frozen shared σ, and invent+bind are load-bearing for the claims that use them.",
                    "Rebuild snap on a continuous W·x is a failed rail (rebuild address 0 against free ≈ 0.94). Selling law+rebuild as free motion, frozen σ as discovered geometry, or invent+bind as open naming, is a stick.",
                    "fair all_sup 0.941 with rebuild snap 0; gorilla 1.0 vs per-cab ~0.05; held register 1.0 vs char_cs 0",
                    [code("python/verify_rails_sticks_audit.py", "", "main")],
                    [doc("Rails sticks audit", "rails-sticks-audit-verdict.md")],
                ),
                entry(
                    "Rails-off vs matched ComposeTF",
                    "VERIFIED",
                    "Free EmbMiddle, rails off, matches published geometry on fair compose (all_sup 0.941 vs TF 0.895) and competes on 4 of 5 shared open-task meters.",
                    "The crutches are real: Procrustes ICL and the mode oracle. Rails-on rebuild snap scores 0 on that continuous compose. Free EmbMiddle loses the coding-bracket proxy to TF. No public beat.",
                    "rails_off all_sup 0.941; rails_on rebuild 0; half_icl Procrustes 0.648 vs TF meta 0",
                    [code("python/experiment_rails_off_open_tasks.py", "", "main")],
                    [doc("Rails-off open tasks", "rails-off-open-tasks-verdict.md")],
                ),
                entry(
                    "Anneal scaffold campaign",
                    "PARTIAL",
                    "Scaffolds stabilize. Anneal clears 2 of 5 targets. An L2 ring prior keeps gorilla and σ cosine while a naked thaw fails. Adversarial verify passed.",
                    "That prior is stickiness, not a free thawed σ. Structure mix stabilizes nested motion. Curriculum into a free snap does not buy open address (the ≥ 0.50 gate fails).",
                    "anneal clears 2/5; public_beat_claim false",
                    [code("python/experiment_anneal_scaffold_campaign.py", "", "main")],
                    [doc("Anneal scaffold final", "anneal-scaffold-campaign-final.md")],
                ),
                entry(
                    "Lattice stability fixes",
                    "VERIFIED",
                    "Keeping the load-bearing rails and adding a stronger middle, longer demos (M = 12), structure-in-train, residual damping, and an emit mix beats the baseline rails on t4 address, residual fraction, nested middle cosine, and emit-at-ŷ.",
                    "This is not a drop-rails result and not a public beat. Coding nest depth got slightly worse (0.966 → 0.904).",
                    "k 0.858 → 0.963; t4 0.912 → 0.983; residual 2.37 → 0.28; nested cos 0.29 → 0.76",
                    [code("python/experiment_lattice_stability_fixes.py", "", "main")],
                    [doc("Lattice stability fixes", "lattice-stability-fixes-verdict.md")],
                ),
                entry(
                    "Structure in general training",
                    "VERIFIED",
                    "Mixing nested slot/cabinet walks into general training teaches nested middle cosine (0.235 → 0.796) and helps the coding nest-depth proxy a little (+0.063). Zero and shuffle nest probes die.",
                    "Trajectory t4 stays flat at ~0. Bracket validity does not move. Not a public beat, and not an FT-vs-ICL result. The budget is not the fair 20k continuity run.",
                    "nested cos +0.561; nest_depth +0.063; t4 addr stays ~0",
                    [code("python/experiment_structure_general_train.py", "", "main")],
                    [doc("Structure in general train", "structure-general-train-verdict.md")],
                ),
                entry(
                    "Best-stack suite",
                    "VERIFIED",
                    "The stacked winners hold together: frozen shared σ, pooled birth, invent+bind, text-trajectory ICL with mode bits off, cheap structure-in-train, constrained emit. Naming, demo-conditioned k, free-rollout meter, t4, and fair-budget continuity all pass their own gates.",
                    "Open naming without invent-time clothing is still open. Query-only k stays ~0.20. ICL closing context-k is not query-only k.",
                    "naming held 1.0; ICL k 0.849 vs query-only 0.197; text ICL t4 0.933; emit t4 1.0",
                    [code("python/experiment_best_stack_suite.py", "", "main")],
                    [doc("Best-stack suite", "best-stack-suite-verdict.md")],
                ),
                entry(
                    "Best-stack bake-off (anneal folded in)",
                    "PASS",
                    "The composed stack keeps the rails (text ICL k 0.960, t4 0.971) and folds the anneal wins without new crutches or mode bits: unlabeled k +0.154, residual down to 2.33, nested +0.513. Invent+bind honesty holds. Fresh seed 7 matches.",
                    "Not a public beat. Under this budget both geometry and ComposeTF fail half-supervised held walks at cosine 0.8 (embedding cosine ~0.06).",
                    "6/6 meters vs prior rails; geom all_sup 0.466 vs TF 0.286 at this budget",
                    [code("python/experiment_best_stack_bakeoff.py", "", "main")],
                    [doc("Best-stack bakeoff", "best-stack-bakeoff-verdict.md")],
                ),
                entry(
                    "Composed stack pipe",
                    "PASS",
                    "End-to-end law index plus CES plus block-orthogonal σ plus Delta clears its card against prior rails and against the best stack. Hard rebuild baseline stays 1.0 / 1.0. Fresh seed 7 matches (e2e k 0.734, free t4 0.930).",
                    "Soft snap fails (~0.70 at t1). Free t4 stays below best-stack hard t4. The emit win is on the CES gate, not an address race against rebuild. No public beat.",
                    "composed_pass_vs_prior and vs best-stack true; soft_snap t1 ≈ 0.70",
                    [code("python/experiment_composed_stack_pipe.py", "", "main")],
                    [doc("Composed stack pipe", "composed-stack-pipe-verdict.md")],
                    later=(
                        "Read this next to the contractive-ES row. The mechanism review "
                        "does not let a law-conditioned snap count as free emit replacing rebuild."
                    ),
                ),
                entry(
                    "Malicious method tear",
                    "HOLDS",
                    "Scale speedups recompute (~2–2.8×). General probes are honest and claim no beat. Invent+bind, trajectory ICL, and public continuity recompute. The walks +0.017 is refused as a leak.",
                    "Soft wounds only. FT vs ICL was ABSENT at tear time because that worker had not finished. It has since passed; do not inherit this ABSENT.",
                    "no hard BROKEN on the attacked claims",
                    [code("python/verify_malicious_method_tear.py", "", "main")],
                    [doc("Malicious method tear", "malicious-method-tear-verdict.md")],
                ),
                entry(
                    "Hostile overall method audit",
                    "HOLDS_SCOPED",
                    "Disclosed, scoped, re-verified arithmetic has no hard break. Shared RLS, spectral, public-best, and rails-stick verifiers rerun.",
                    "IMM-49’s public beat is real only inside its own protocol and is a bad community headline. Continuous CES as a walk bridge failed (half_icl 0). General-LM and open-English claims stay false. invalidate_general_open_claims is true on the rails audit.",
                    "stance was fraud-until-proven; broken hard claims: none in scope",
                    [code("python/verify_hostile_overall_method_audit.py", "", "main")],
                    [doc("Hostile overall audit", "hostile-overall-method-audit.md")],
                ),
                entry(
                    "Large-model hostile review",
                    "PARTIAL",
                    "The arithmetic that was re-run holds as arithmetic. Ridge beating Procrustes on held-walk half-ICL (0.727 vs 0.555) survives near-duplicate exclusion and an orthogonal ground truth. McNemar 22 vs 0.",
                    "Mechanism attributions are invalidated. The fused layer is an if-beta branch, not one write. The spectral lemma does not explain the stable rollout. The contractive-ES artifact is not reproducible as the claimed free emit. A Transformer-family computation does not fail on the same episodes.",
                    "overall: arithmetic holds, mechanism attributions invalidated",
                    [code("python/large_model_hostile_review/", "", "", "branch cursor/large-model-hostile-review-2d9d")],
                    [doc("Large-model hostile review", "large-model-hostile-review.md")],
                ),
                entry(
                    "Mechanism-claim fixes",
                    "PARTIAL",
                    "Four claims survive, and they are textbook: NRLS peers ridge, coding nest/state/polarity hit 1.0 with P doing real work, and a unit-key Householder at β = 1 is stable on a linear law whose transitions are in the demos. Nine of nine re-injected defects were caught.",
                    "Six claims are falsified: a fair Transformer does not score zero (0.572), the spectral bound is neither sufficient nor necessary, and CES loses to a law-id point MLP by 0.20 and scores 0 on held cabinets. Three claims are VOID, including the half-ICL IMM beat and both gorilla claims. Gorilla transfer falls to 0.23 with per-cabinet σ.",
                    "4 SURVIVE, 6 FALSIFIED, 3 VOID; NRLS − ridge ≤ 0.03; TF peer 0.572 / 0.555",
                    [
                        code("python/mechanism_claim_fixes/", "", "", "branch cursor/mechanism-claim-fixes-7dd3, PR 42"),
                        code("python/imm/nrls.py", "35-93", "nrls_step", IMM),
                    ],
                    [
                        doc("Mechanism-claim fixes", "mechanism-claim-fixes-verdict.md"),
                        doc("Pull request 42", "https://github.com/Mrpoink/Inventive-Machine-Model/pull/42"),
                    ],
                ),
                entry(
                    "Verified repair campaign",
                    "PARTIAL",
                    "Three narrow claims survive. Noise and wrong-walk demos stay ≤ 0.05 for ridge, NRLS, and the selected arm. One labeled orientation bit makes the frame arm exact, and a μ-swap of those predictions goes to 0. An anneal that sits on the task graph moves σ and fixes ducks.",
                    "A lattice arm does not beat NRLS (held acc@0.8 is 0 against NRLS ≈ 0.88). Unconditioned and structured energy-score emit fail their bars. Zero-shot gorilla on a per-cabinet frame is ~0.25. Duck anneal does not transfer to gorillas (~0.25 / 0.19).",
                    "3 SURVIVE, 6 FALSIFIED, 0 VOID; NRLS 0.884 / 0.885; lattice selected arm 0",
                    [code("python/verified_repair/", "", "", "branch cursor/verified-repair-campaign-92bb")],
                    [doc("Verified repair", "verified-repair-campaign-verdict.md")],
                ),
            ],
        },
        {
            "id": "fast-weights",
            "title": "Fast weights: Delta, RLS, sequence",
            "blurb": (
                "Online updates that bind a key to a value, or fit a map from demos. "
                "Where these pass, read the audit module before calling the pass an IMM result."
            ),
            "entries": [
                entry(
                    "Block-orthogonal cyclic law + Hebbian bind (foundational arm B)",
                    "PASS",
                    "A block-orthogonal cyclic action on σ replaces the frozen-ring freeze with an algebraic group operation and still scores 1.0 / 1.0. Hebbian or KV invent+bind replaces an external table and still needs the string observed at bind time. Shared frozen and the cabinet prior also pass.",
                    "This does not remove the observe-bind requirement. Arm A (energy score) on the same card failed. Adversarial verify passed.",
                    "block_orth_cyclic 1.0 / 1.0; hebbian held with bind 1, without bind 0",
                    [
                        code("python/imm/law_bank.py", "73-85", "apply_law", IMM),
                        code("python/imm/delta_hebbian.py", "42-50", "hebbian_bind", IMM),
                    ],
                    [doc("Foundational-form bakeoff", "foundational-form-bakeoff-verdict.md")],
                ),
                entry(
                    "Normalized delta-rule binding",
                    "PASS",
                    "Normalized delta matches live Hebbian and softmax KV on the naming card: held with bind 1, without bind 0, coords-only ~0.03, shuffle ~0.03. Extra passes stay near a no-op (growth ≈ 1.05) while Hebbian growth hits 8.",
                    "Still an observe-bind method. It does not name a cabinet from μ and σ. No public beat. Gorilla under the shared ring stays 1; thaw stays 0.",
                    "delta with/without = 1/0; growth ≈ 1.05 vs Hebb 8 on seed 7",
                    [code("python/imm/delta_hebbian.py", "65-95", "delta_rule_bind", IMM)],
                    [doc("Delta-rule binding", "delta-rule-binding-verdict.md")],
                ),
                entry(
                    "Sequence Delta dynamics",
                    "PASS",
                    "Per-token S_t beats online Hebbian on nested parent-state (0.919 vs 0.645) without a 16-pass invent loop. Allowing β in [0, 2] lifts static flip polarity from 0.167 to 0.927. Dynamic stack-depth keys beat static character keys (state 0.919 vs 0.396).",
                    "Honesty without bind is 0. This is a sequence proxy (nest, bracket, polarity), not HumanEval. Fresh seed 7 matches.",
                    "state 0.919; nest 0.970; bracket 0.944; polarity Δ +0.760",
                    [
                        code("python/imm/delta_hebbian.py", "57-64", "seq_delta_step", IMM),
                        code("python/imm/sequence_state.py", "99-188", "SequenceMemory", IMM),
                    ],
                    [doc("Sequence Delta dynamics", "sequence-delta-dynamics-verdict.md")],
                ),
                entry(
                    "RLS / CES walk bridge",
                    "FAIL",
                    "Lever 1 passes. Sherman–Morrison RLS in one sequential pass bit-matches ridge on half-ICL (0.727). Whitening alone does not. Delta-LMS needs 4 passes to reach only 0.633.",
                    "Lever 2 fails. Conditioning CES on continuous context, instead of a gold law id, does not put CES on the public half-ICL fold (those arms score 0). Supervised CES can peer EmbMiddle on all_sup walks with a state seed. That is not the claimed bridge.",
                    "SM-RLS = ridge = 0.727; half_icl CES = 0; all_sup CES 0.943 ≈ EmbMiddle 0.941",
                    [code("python/imm/nrls.py", "42-93", "nrls_step", IMM)],
                    [doc("RLS / CES walk bridge", "rls-ces-walk-bridge-verdict.md")],
                ),
                entry(
                    "Shared RLS–Delta layer",
                    "PASS",
                    "On the campaign card the fused path peers ridge and SM-RLS on half-ICL (0.734 vs 0.727) and peers separate sequence-Delta on nest (0.961) and state (0.905). Cold k without bind is 0. Fresh seed 7 matches.",
                    "The PASS does not establish a single write. See the later note. No public beat is claimed on this card.",
                    "fused half_icl 0.734; ridge 0.727; nest 0.961; cold-k 0",
                    [code("python/experiment_shared_rls_delta_layer.py", "", "main")],
                    [doc("Shared RLS-Delta layer", "shared-rls-delta-layer-verdict.md")],
                    later=(
                        "Large-model review: the implementation branches on beta is None "
                        "(RLS versus DeltaNet). A NaN-poisoned P leaves the coding path "
                        "bit-identical. Do not describe this as one fused layer."
                    ),
                ),
                entry(
                    "Spectral stability and CES-optional readout",
                    "PASS",
                    "The matrix lemma holds as a matrix fact: unit keys and β in [0, 2] keep the Householder factor’s norm ≤ 1, and violations exceed it (β > 2 → 1.5, non-unit → about 7.2). Known discrete laws with a law id still read out at t1 = 1.",
                    "CES without a law id does not rescue an unseen law (address 0). That matches the walk-bridge failure. The campaign PASS is not a mechanism for unseen rollout.",
                    "unit β≤2 norm 1.000; stable t4 addr 0.958; unseen CES without law id 0",
                    [code("python/imm/delta_hebbian.py", "92-95", "householder_matrix", IMM)],
                    [doc("Spectral stability", "spectral-stability-ces-optional-verdict.md")],
                    later=(
                        "Mechanism review: SPECTRAL-BOUND-SUFFICIENT is FALSIFIED "
                        "(in-bound β = 2, t4 ≈ 0.02). A nonlinear law and a withheld chain "
                        "also fail. Unit-key β = 1 on a demo-covered linear law still survives. "
                        "The hostile review adds that the stable arm never forms I − βkkᵀ."
                    ),
                ),
            ],
        },
        {
            "id": "public-scale",
            "title": "Public benchmarks, time, and scale",
            "blurb": (
                "Matched ComposeTF, same budget, same words. A beat has to survive "
                "the leak trap. Continuity is not a beat."
            ),
            "entries": [
                entry(
                    "Clean public benchmark",
                    "CLEAN_CONTINUITY",
                    "Pre-registered gates pass. Shuffle, zero, and wrong-map die. Adversarial verify matches. Fair-budget quality is continuous with the published geometry-versus-TF comparison.",
                    "The 12k/25-epoch walks bump of +0.017 is refused as IMPROVED_LEAK. public_beat_claim is false.",
                    "no soft or hard fails; walks leak refused",
                    [
                        code("python/experiment_clean_public_benchmark.py", "120", "main"),
                        code("python/verify_clean_public_benchmark.py", "93", "main"),
                    ],
                    [doc("Clean public benchmark", "clean-public-benchmark-verdict.md")],
                ),
                entry(
                    "Time/space bake-off",
                    "CLEAN_CONTINUITY",
                    "At the fair budget, geometry is quality-competitive with the matched Transformer and about 2.4× faster on the profiled CPU run. Peak RSS is process-dominated, so prefer parameter count and wall time.",
                    "Same leak trap as the clean benchmark. Not a public beat. time_space_recorded passed.",
                    "public_beat_claim false; CPU train about 2.4×",
                    [code("python/benchmark_time_space.py", "119", "main")],
                    [doc("Time/space benchmark", "time-space-benchmark-verdict.md")],
                ),
                entry(
                    "Scale bake-off",
                    "VERIFIED",
                    "Dual-GPU ladder recomputes. Both models solve a shared-recipe 2-hop once the direct fit works. Within-GPU geometry-versus-TF ratios are the ones to cite, not a cross-GPU ratio.",
                    "The walks +0.017 leak is not a beat. Multi-recipe and free (a, b) pairings stay hard for both at cosine ≥ 0.8. Probes are not HumanEval or GSM8K. TF can win the coding-bracket proxy.",
                    "leak refused; both fail multi-recipe at cos ≥ 0.8",
                    [
                        code("python/experiment_scale_bakeoff.py", "370", "main"),
                        code("python/experiment_scale_general_tasks.py", "577", "main"),
                        code("python/verify_scale_bakeoff.py", "29", "main"),
                    ],
                    [doc("Scale bake-off", "scale-bakeoff-verdict.md")],
                ),
                entry(
                    "Arm time/space and train-budget tie",
                    "VERIFIED",
                    "Arms are profiled. The smallest meaningful same-budget tie is 2500 examples × 20 epochs. Reaching the fair TF baseline still takes 10000 × 20. Proxies stay honest: TF can win the coding bracket.",
                    "Early ties at very small budgets are a floor, not competitive quality. TF is briefly ahead at a few mid cells (5k×10, 10k×5). That is not “geometry is always cheaper.” No public beat.",
                    "meaningful tie 2500×20; fair baseline still 10000×20",
                    [
                        code("python/experiment_arm_budget_tie.py", "1131", "main"),
                        code("python/verify_arm_budget_tie.py", "46", "main"),
                    ],
                    [doc("Arm budget tie", "arm-budget-tie-verdict.md")],
                ),
                entry(
                    "Public best-method benchmark",
                    "PUBLIC_BEAT",
                    "Inside its protocol, ridge half-ICL at 0.727 beats the prior Procrustes line at 0.555, and a meta-trained TF ICL scored 0. The fair-budget walks leak is still refused. The adversarial verify matched the saved file.",
                    "The scope is half-ICL only. It is not a general-model win, and the comparison is easy to over-read as “we beat Transformers.”",
                    "half_icl ridge 0.727 vs Procrustes 0.555; walks +0.017 still a leak",
                    [code("python/experiment_public_best_method_benchmark.py", "", "main")],
                    [doc("Public best-method benchmark", "public-best-method-benchmark-verdict.md")],
                    later=(
                        "Mechanism-claim fixes mark HALF-ICL-IMM-BEAT VOID. The 0.727 "
                        "winner is textbook least squares. Both arms that use the lattice "
                        "score 0 on the repaired protocol. A fair linear-attention peer "
                        "scores 0.572, not 0. Procrustes itself moves by up to 0.047 "
                        "across equivalent SVDs."
                    ),
                ),
            ],
        },
        {
            "id": "code-map",
            "title": "Where the code lives",
            "blurb": (
                "Two trees. The handbook branch has the geometry tokenizer, the slot lattice, "
                "and the public-benchmark drivers. The modular package python/imm/ is the "
                "factored spine (pull request 43). It is not merged into this branch. "
                "Smoke there is an algebraic readback, eight checks, not a re-score of a published suite."
            ),
            "entries": [
                entry(
                    "Factorized lattice",
                    "SURVIVE",
                    "Address, compose, and nearest-μ-then-nearest-σ encode are on this branch. The modular class is the same split, packaged.",
                    "The modular file is not in the handbook checkout. Open the named branch for those line numbers.",
                    "C = 256, S = 16, d = 64",
                    [
                        code("python/geometry_tokenizer/tokenizer.py", "77-119", "addr / compose / encode_vec"),
                        code("python/ideas/codebook.py", "175-210", "encode / encode_cabinet_then_slot"),
                        code("python/slotform/lattice.py", "108-145", "compose / encode_features"),
                        code("python/imm/lattice.py", "23-103", "FactorLattice", IMM),
                    ],
                    [doc("Modular directory", "modular-imm-directory.md")],
                ),
                entry(
                    "Law bank, rebuild, ICL chooser",
                    "SURVIVE",
                    "Named laws, rebuild-then-emit, and the ridge / closed-form chooser live in the modular package. Harness smoke covers them.",
                    "Campaign drivers that are not on this branch are cited from their verdict with a main() line only when a local worktree still has the file.",
                    "smoke is algebraic, not a published suite",
                    [
                        code("python/imm/law_bank.py", "31-168", "apply_law / vote_discrete_law", IMM),
                        code("python/imm/rebuild_emit.py", "27-38", "rebuild_emit", IMM),
                        code("python/imm/icl_chooser.py", "34-95", "fit_linear_map", IMM),
                        code("python/imm/harness.py", "236-263", "run_smoke", IMM),
                    ],
                    [doc("Pull request 43", "https://github.com/Mrpoink/Inventive-Machine-Model/pull/43")],
                ),
                entry(
                    "Delta, RLS, CES, sequence state",
                    "SURVIVE",
                    "The update rules the fast-weight module talks about are these functions. CES defaults off.",
                    "A PASS of a campaign script is not the same as these functions being the cause. The audit module is the check.",
                    "CES off unless asked",
                    [
                        code("python/imm/delta_hebbian.py", "42-95", "hebbian_bind / seq_delta_step / delta_rule_bind", IMM),
                        code("python/imm/nrls.py", "35-93", "nrls_step", IMM),
                        code("python/imm/ces.py", "33-59", "energy_score_beta1", IMM),
                        code("python/imm/sequence_state.py", "45-188", "SequenceMemory", IMM),
                    ],
                    [doc("Modular directory", "modular-imm-directory.md")],
                ),
            ],
        },
    ],
}


def main() -> None:
    dest = Path(__file__).resolve().parent / "fallback_ledger.json"
    dest.write_text(json.dumps(LEDGER, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    modules = LEDGER["modules"]
    rows = sum(len(m["entries"]) for m in modules)
    print(f"wrote {dest} modules={len(modules)} rows={rows}")


if __name__ == "__main__":
    main()
