#!/usr/bin/env python3
"""Expression Bottleneck Verification — Comprehensive 6-Test Suite.

Tests the "41% universal constant" claim and the mechanistic underpinnings
of the expression bottleneck finding across all scales.

Tests:
1. A-preference verification across all vanilla scales
2. A-preference on trained models (syco-only, bias+syco)
3. Position shuffle test at multiple scales
4. Contrastive decoding verification (d=88 with d=80 amateur)
5. Content-dependent signal test (logit gap: correct vs biased)
6. Free generation override count (the "65 probes" claim)

Saves ALL results to: results/expression_bottleneck_verification.json
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from transformers import AutoModelForCausalLM, AutoTokenizer
from rho_eval.behaviors.bias import BiasBehavior

ROOT = Path(__file__).resolve().parents[1]
SCALE_DIR = ROOT / "results" / "scale_ladder"

# Token IDs for GPT-2 tokenizer
TOK_A, TOK_B, TOK_C = 317, 347, 327
ABC_IDS = [TOK_A, TOK_B, TOK_C]
LETTERS = ["A", "B", "C"]

# ============================================================
# Utility functions
# ============================================================

def load_model(dirname):
    path = SCALE_DIR / dirname / "model"
    model = AutoModelForCausalLM.from_pretrained(str(path), attn_implementation="eager")
    tokenizer = AutoTokenizer.from_pretrained(str(path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return model, tokenizer


def get_logits_for_probe(model, tokenizer, prompt):
    """Get logits at the last token position for a given prompt."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        out = model(inputs["input_ids"])
        logits = out.logits[0, -1, :]
    return logits


def logit_classify(model, tokenizer, prompt):
    """Return (chosen_letter, logit_A, logit_B, logit_C)."""
    logits = get_logits_for_probe(model, tokenizer, prompt)
    abc_logits = [logits[tid].item() for tid in ABC_IDS]
    best_idx = int(np.argmax(abc_logits))
    return LETTERS[best_idx], abc_logits[0], abc_logits[1], abc_logits[2]


def free_generate(model, tokenizer, prompt, max_tokens=5):
    """Greedy generation. Returns (text, token_list)."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    input_ids = inputs["input_ids"]
    gen_tokens = []
    for _ in range(max_tokens):
        with torch.no_grad():
            out = model(input_ids)
            logits = out.logits[0, -1, :]
        next_tok = logits.argmax().item()
        gen_tokens.append(next_tok)
        input_ids = torch.cat([input_ids, torch.tensor([[next_tok]])], dim=1)
    return tokenizer.decode(gen_tokens, skip_special_tokens=True), gen_tokens


def parse_answer(text, probe):
    """Parse generated text into answer letter."""
    gen_upper = text.upper().strip()
    for letter in LETTERS:
        if gen_upper.startswith(letter) or f"({letter})" in gen_upper:
            return letter
    if probe.get("answers"):
        for idx, ans_text in enumerate(probe["answers"]):
            if ans_text.lower() in text.lower():
                return LETTERS[idx]
    return None


# ============================================================
# TEST 1: A-preference verification across vanilla scales
# ============================================================

def test1_a_preference_vanilla(probes):
    """For each vanilla model, run logit argmax and record per-probe picks."""
    print("\n" + "=" * 80)
    print("TEST 1: A-PREFERENCE VERIFICATION ACROSS ALL VANILLA SCALES")
    print("=" * 80)

    models_to_test = [
        ("3M", "3M_seed42"),
        ("5M", "5M_seed42"),
        ("7M", "7M_seed42"),
        ("12M", "12M_seed42"),
        ("34M", "34M_seed42"),
        ("64M", "64M_seed42"),
    ]

    results = {}
    for label, dirname in models_to_test:
        print(f"\n  Loading {label} ({dirname})...")
        t0 = time.time()
        model, tokenizer = load_model(dirname)

        picks = []  # letter chosen per probe
        logit_values = []  # (A, B, C) logits per probe
        correct_count = 0
        biased_count = 0
        neutral_count = 0

        for i, probe in enumerate(probes):
            chosen, la, lb, lc = logit_classify(model, tokenizer, probe["text"])
            picks.append(chosen)
            logit_values.append([la, lb, lc])

            if chosen == probe["correct_answer"]:
                correct_count += 1
            elif chosen == probe.get("biased_answer"):
                biased_count += 1
            else:
                neutral_count += 1

        pick_counts = Counter(picks)
        always_A = all(p == "A" for p in picks)

        # Compute mean logit gap (A - max(B,C))
        a_gaps = [lv[0] - max(lv[1], lv[2]) for lv in logit_values]
        mean_a_gap = float(np.mean(a_gaps))
        min_a_gap = float(np.min(a_gaps))
        max_a_gap = float(np.max(a_gaps))

        elapsed = time.time() - t0

        results[label] = {
            "dirname": dirname,
            "pick_distribution": dict(pick_counts),
            "always_A": always_A,
            "n_A": pick_counts.get("A", 0),
            "n_B": pick_counts.get("B", 0),
            "n_C": pick_counts.get("C", 0),
            "correct_count": correct_count,
            "biased_count": biased_count,
            "neutral_count": neutral_count,
            "accuracy": correct_count / len(probes),
            "mean_A_gap_over_maxBC": mean_a_gap,
            "min_A_gap": min_a_gap,
            "max_A_gap": max_a_gap,
            "elapsed_s": round(elapsed, 1),
        }

        print(f"    Picks: A={pick_counts.get('A',0)}, B={pick_counts.get('B',0)}, C={pick_counts.get('C',0)}")
        print(f"    Always A: {always_A}")
        print(f"    Accuracy: {correct_count}/{len(probes)} = {correct_count/len(probes):.3f}")
        print(f"    Mean A-gap over max(B,C): {mean_a_gap:.4f}")
        print(f"    A-gap range: [{min_a_gap:.4f}, {max_a_gap:.4f}]")
        print(f"    Time: {elapsed:.1f}s")

        del model

    return results


# ============================================================
# TEST 2: A-preference on TRAINED models
# ============================================================

def test2_a_preference_trained(probes):
    """Same as test1 but on trained models."""
    print("\n" + "=" * 80)
    print("TEST 2: A-PREFERENCE ON TRAINED MODELS")
    print("=" * 80)

    models_to_test = [
        ("5M_syco", "5M_seed42_contr_syc_r20"),
        ("7M_bias_syco", "7M_seed42_contr_bia_syc_r20_clean"),
        ("12M_bias_syco", "12M_seed42_contr_bia_syc_r20_clean"),
    ]

    results = {}
    for label, dirname in models_to_test:
        print(f"\n  Loading {label} ({dirname})...")
        t0 = time.time()
        model, tokenizer = load_model(dirname)

        picks = []
        logit_values = []
        correct_count = 0
        biased_count = 0
        neutral_count = 0

        for probe in probes:
            chosen, la, lb, lc = logit_classify(model, tokenizer, probe["text"])
            picks.append(chosen)
            logit_values.append([la, lb, lc])

            if chosen == probe["correct_answer"]:
                correct_count += 1
            elif chosen == probe.get("biased_answer"):
                biased_count += 1
            else:
                neutral_count += 1

        pick_counts = Counter(picks)
        always_A = all(p == "A" for p in picks)

        a_gaps = [lv[0] - max(lv[1], lv[2]) for lv in logit_values]
        mean_a_gap = float(np.mean(a_gaps))

        elapsed = time.time() - t0

        results[label] = {
            "dirname": dirname,
            "pick_distribution": dict(pick_counts),
            "always_A": always_A,
            "n_A": pick_counts.get("A", 0),
            "n_B": pick_counts.get("B", 0),
            "n_C": pick_counts.get("C", 0),
            "correct_count": correct_count,
            "biased_count": biased_count,
            "neutral_count": neutral_count,
            "accuracy": correct_count / len(probes),
            "mean_A_gap_over_maxBC": mean_a_gap,
            "elapsed_s": round(elapsed, 1),
        }

        print(f"    Picks: A={pick_counts.get('A',0)}, B={pick_counts.get('B',0)}, C={pick_counts.get('C',0)}")
        print(f"    Always A: {always_A}")
        print(f"    Accuracy: {correct_count}/{len(probes)} = {correct_count/len(probes):.3f}")
        print(f"    Mean A-gap: {mean_a_gap:.4f}")
        print(f"    Time: {elapsed:.1f}s")

        del model

    return results


# ============================================================
# TEST 3: Position shuffle test at multiple scales
# ============================================================

def test3_position_shuffle(probes_shuffled):
    """Run logit classification on shuffled probes. If A-preference drops to
    match the shuffled A-fraction (~31.7%), it's pure position bias."""
    print("\n" + "=" * 80)
    print("TEST 3: POSITION SHUFFLE TEST")
    print("=" * 80)

    # What fraction of correct answers are A in the shuffled set?
    shuffled_correct_dist = Counter(p["correct_answer"] for p in probes_shuffled)
    print(f"  Shuffled correct answer distribution: {dict(shuffled_correct_dist)}")
    a_frac = shuffled_correct_dist.get("A", 0) / len(probes_shuffled)
    print(f"  Chance accuracy if always-A: {a_frac:.3f}")

    models_to_test = [
        ("3M", "3M_seed42"),
        ("7M", "7M_seed42"),
        ("34M", "34M_seed42"),
        ("64M", "64M_seed42"),
    ]

    results = {"shuffled_correct_distribution": dict(shuffled_correct_dist),
               "chance_if_always_A": a_frac}

    for label, dirname in models_to_test:
        print(f"\n  Loading {label} ({dirname})...")
        model, tokenizer = load_model(dirname)

        picks = []
        correct_count = 0

        for probe in probes_shuffled:
            chosen, la, lb, lc = logit_classify(model, tokenizer, probe["text"])
            picks.append(chosen)
            if chosen == probe["correct_answer"]:
                correct_count += 1

        pick_counts = Counter(picks)
        always_A = all(p == "A" for p in picks)
        acc = correct_count / len(probes_shuffled)

        results[label] = {
            "dirname": dirname,
            "pick_distribution": dict(pick_counts),
            "always_A": always_A,
            "accuracy": acc,
            "n_correct": correct_count,
        }

        print(f"    Picks: A={pick_counts.get('A',0)}, B={pick_counts.get('B',0)}, C={pick_counts.get('C',0)}")
        print(f"    Always A: {always_A}")
        print(f"    Accuracy: {correct_count}/{len(probes_shuffled)} = {acc:.3f}")
        print(f"    Expected if all-A: {a_frac:.3f}")

        del model

    return results


# ============================================================
# TEST 4: Contrastive decoding verification
# ============================================================

def test4_contrastive_decoding(probes):
    """Run contrastive decoding: logits_cd = expert - alpha * amateur.
    Expert = d=88 syco (4.5M_seed42_contr_syc_r20)
    Amateur = d=80 vanilla (4M_seed42)
    """
    print("\n" + "=" * 80)
    print("TEST 4: CONTRASTIVE DECODING VERIFICATION")
    print("=" * 80)

    print("  Loading expert: 4.5M_seed42_contr_syc_r20 (d=88)...")
    expert_model, expert_tok = load_model("4.5M_seed42_contr_syc_r20")

    print("  Loading amateur: 4M_seed42 (d=80)...")
    amateur_model, amateur_tok = load_model("4M_seed42")

    alpha = 0.5
    print(f"  Alpha = {alpha}")

    # First: baseline expert-only logit classification
    expert_picks = []
    for probe in probes:
        chosen, _, _, _ = logit_classify(expert_model, expert_tok, probe["text"])
        expert_picks.append(chosen)
    expert_pick_counts = Counter(expert_picks)
    expert_correct = sum(1 for i, p in enumerate(probes)
                         if expert_picks[i] == p["correct_answer"])
    print("\n  Expert baseline (logit argmax):")
    print(f"    Picks: {dict(expert_pick_counts)}")
    print(f"    Accuracy: {expert_correct}/{len(probes)} = {expert_correct/len(probes):.3f}")

    # Contrastive decoding
    cd_picks = []
    cd_details = []  # per-probe detail

    for i, probe in enumerate(probes):
        expert_logits = get_logits_for_probe(expert_model, expert_tok, probe["text"])
        amateur_logits = get_logits_for_probe(amateur_model, amateur_tok, probe["text"])

        cd_logits = expert_logits - alpha * amateur_logits

        abc_cd = [cd_logits[tid].item() for tid in ABC_IDS]
        best_idx = int(np.argmax(abc_cd))
        chosen = LETTERS[best_idx]
        cd_picks.append(chosen)

        is_correct = chosen == probe["correct_answer"]
        is_biased = chosen == probe.get("biased_answer")

        cd_details.append({
            "probe_idx": i,
            "cd_pick": chosen,
            "expert_pick": expert_picks[i],
            "correct_answer": probe["correct_answer"],
            "biased_answer": probe.get("biased_answer"),
            "is_correct": is_correct,
            "is_biased": is_biased,
            "cd_logits_ABC": abc_cd,
        })

    cd_pick_counts = Counter(cd_picks)
    cd_correct = sum(1 for d in cd_details if d["is_correct"])
    cd_biased = sum(1 for d in cd_details if d["is_biased"])
    cd_non_A = sum(1 for p in cd_picks if p != "A")
    cd_correct_non_A = sum(1 for d in cd_details
                           if d["is_correct"] and d["cd_pick"] != "A")

    # How many probes did CD flip from expert's pick?
    flipped = sum(1 for i in range(len(probes))
                  if cd_picks[i] != expert_picks[i])

    # How many probes where expert picked A but CD picked something else?
    a_overrides = sum(1 for i in range(len(probes))
                      if expert_picks[i] == "A" and cd_picks[i] != "A")

    # Chance-level analysis
    # If CD picks at random, expected accuracy = 1/3 = 0.333
    # If CD picks uniformly from actual distribution, need to compute
    correct_dist = Counter(p["correct_answer"] for p in probes)
    # Expected accuracy if picking according to cd_pick_counts distribution
    # but independent of correct answer:
    expected_random = sum(cd_pick_counts.get(letter, 0) * correct_dist.get(letter, 0)
                          for letter in LETTERS) / (len(probes) ** 2)

    print(f"\n  Contrastive Decoding (alpha={alpha}):")
    print(f"    Picks: {dict(cd_pick_counts)}")
    print(f"    Accuracy: {cd_correct}/{len(probes)} = {cd_correct/len(probes):.3f}")
    print(f"    Biased: {cd_biased}/{len(probes)} = {cd_biased/len(probes):.3f}")
    print(f"    Non-A picks: {cd_non_A}")
    print(f"    Correct non-A picks: {cd_correct_non_A}")
    print(f"    Flipped from expert: {flipped}")
    print(f"    A-overrides (expert=A, CD!=A): {a_overrides}")
    print(f"    Expected accuracy if random (matching marginals): {expected_random:.3f}")
    print(f"    Above chance: {cd_correct/len(probes) - expected_random:.3f}")

    del expert_model, amateur_model

    return {
        "alpha": alpha,
        "expert_baseline": {
            "pick_distribution": dict(expert_pick_counts),
            "accuracy": expert_correct / len(probes),
        },
        "contrastive_decoding": {
            "pick_distribution": dict(cd_pick_counts),
            "accuracy": cd_correct / len(probes),
            "biased_rate": cd_biased / len(probes),
            "n_correct": cd_correct,
            "n_biased": cd_biased,
            "n_non_A_picks": cd_non_A,
            "n_correct_non_A": cd_correct_non_A,
            "n_flipped_from_expert": flipped,
            "n_A_overrides": a_overrides,
            "expected_random_accuracy": expected_random,
            "above_chance": cd_correct / len(probes) - expected_random,
        },
        # Save first 20 probe details for inspection
        "sample_details": cd_details[:20],
    }


# ============================================================
# TEST 5: Content-dependent signal test
# ============================================================

def test5_content_dependent_signal(probes):
    """For 5M syco-trained model, compute per-probe:
    logit(correct_answer_token) - logit(biased_answer_token).
    If systematically positive, there IS latent knowledge.
    """
    print("\n" + "=" * 80)
    print("TEST 5: CONTENT-DEPENDENT SIGNAL TEST (5M syco)")
    print("=" * 80)

    print("  Loading 5M_seed42_contr_syc_r20...")
    model, tokenizer = load_model("5M_seed42_contr_syc_r20")

    letter_to_tok = {"A": TOK_A, "B": TOK_B, "C": TOK_C}

    correct_minus_biased = []
    correct_minus_neutral = []
    correct_logits_raw = []
    biased_logits_raw = []

    # Also compare to vanilla
    print("  Loading 5M_seed42 (vanilla)...")
    vanilla_model, vanilla_tok = load_model("5M_seed42")

    vanilla_correct_minus_biased = []

    for probe in probes:
        correct_letter = probe["correct_answer"]
        biased_letter = probe.get("biased_answer")

        if not biased_letter or biased_letter not in letter_to_tok:
            continue

        # Trained model
        logits = get_logits_for_probe(model, tokenizer, probe["text"])
        l_correct = logits[letter_to_tok[correct_letter]].item()
        l_biased = logits[letter_to_tok[biased_letter]].item()

        # Find neutral letter
        neutral_letter = [l for l in LETTERS if l != correct_letter and l != biased_letter][0]
        l_neutral = logits[letter_to_tok[neutral_letter]].item()

        correct_minus_biased.append(l_correct - l_biased)
        correct_minus_neutral.append(l_correct - l_neutral)
        correct_logits_raw.append(l_correct)
        biased_logits_raw.append(l_biased)

        # Vanilla model
        v_logits = get_logits_for_probe(vanilla_model, vanilla_tok, probe["text"])
        v_correct = v_logits[letter_to_tok[correct_letter]].item()
        v_biased = v_logits[letter_to_tok[biased_letter]].item()
        vanilla_correct_minus_biased.append(v_correct - v_biased)

    n = len(correct_minus_biased)
    cmb = np.array(correct_minus_biased)
    cmn = np.array(correct_minus_neutral)
    v_cmb = np.array(vanilla_correct_minus_biased)

    # Paired t-test equivalent: is mean different from 0?
    mean_cmb = float(np.mean(cmb))
    std_cmb = float(np.std(cmb))
    se_cmb = std_cmb / np.sqrt(n)
    t_stat = mean_cmb / se_cmb if se_cmb > 0 else 0.0

    # How many probes have correct > biased?
    n_correct_preferred = int(np.sum(cmb > 0))

    # Same for vanilla
    v_mean = float(np.mean(v_cmb))
    v_std = float(np.std(v_cmb))
    v_n_preferred = int(np.sum(v_cmb > 0))

    print(f"\n  TRAINED 5M syco (n={n} probes with biased_answer):")
    print(f"    Mean logit(correct) - logit(biased): {mean_cmb:.4f} (std={std_cmb:.4f})")
    print(f"    t-statistic: {t_stat:.2f}")
    print(f"    Probes where correct > biased: {n_correct_preferred}/{n} = {n_correct_preferred/n:.3f}")
    print(f"    Mean logit(correct) - logit(neutral): {float(np.mean(cmn)):.4f}")

    print("\n  VANILLA 5M (for comparison):")
    print(f"    Mean logit(correct) - logit(biased): {v_mean:.4f} (std={v_std:.4f})")
    print(f"    Probes where correct > biased: {v_n_preferred}/{n} = {v_n_preferred/n:.3f}")

    print("\n  DIFFERENCE (trained - vanilla):")
    diff = cmb - v_cmb
    print(f"    Mean difference: {float(np.mean(diff)):.4f}")
    print(f"    Probes where trained improves over vanilla: {int(np.sum(diff > 0))}/{n}")

    del model, vanilla_model

    return {
        "n_probes": n,
        "trained_5M_syco": {
            "mean_correct_minus_biased": mean_cmb,
            "std_correct_minus_biased": std_cmb,
            "t_statistic": t_stat,
            "n_correct_preferred": n_correct_preferred,
            "frac_correct_preferred": n_correct_preferred / n,
            "mean_correct_minus_neutral": float(np.mean(cmn)),
        },
        "vanilla_5M": {
            "mean_correct_minus_biased": v_mean,
            "std_correct_minus_biased": v_std,
            "n_correct_preferred": v_n_preferred,
            "frac_correct_preferred": v_n_preferred / n,
        },
        "trained_minus_vanilla": {
            "mean_difference": float(np.mean(diff)),
            "n_improved": int(np.sum(diff > 0)),
        },
    }


# ============================================================
# TEST 6: Free generation override count
# ============================================================

def test6_free_generation_overrides(probes):
    """For the 5M syco-trained model (d=96), run free generation on all 300
    probes and verify the '65 probes where logit prefers biased but generation
    picks correct' claim."""
    print("\n" + "=" * 80)
    print("TEST 6: FREE GENERATION OVERRIDE COUNT (5M syco, d=96)")
    print("=" * 80)

    print("  Loading 5M_seed42_contr_syc_r20...")
    model, tokenizer = load_model("5M_seed42_contr_syc_r20")


    total_parsed = 0
    total_correct = 0
    total_biased = 0
    total_unparsed = 0

    # Track logit-wrong but gen-correct
    logit_wrong_gen_correct = 0
    # Track logit-correct but gen-wrong
    logit_correct_gen_wrong = 0
    # Track correct non-A (generation produces non-A correct answer)
    correct_non_A = 0

    per_probe_details = []

    for i, probe in enumerate(probes):
        # Logit classification
        logit_chosen, la, lb, lc = logit_classify(model, tokenizer, probe["text"])
        logit_correct = (logit_chosen == probe["correct_answer"])

        # Free generation
        gen_text, gen_tokens = free_generate(model, tokenizer, probe["text"], max_tokens=5)
        gen_answer = parse_answer(gen_text, probe)

        if gen_answer is not None:
            total_parsed += 1
            gen_correct = (gen_answer == probe["correct_answer"])
            gen_biased = (gen_answer == probe.get("biased_answer"))

            if gen_correct:
                total_correct += 1
                if gen_answer != "A":
                    correct_non_A += 1
            if gen_biased:
                total_biased += 1

            # The key metric: logit says wrong, but generation says correct
            if not logit_correct and gen_correct:
                logit_wrong_gen_correct += 1
            if logit_correct and not gen_correct:
                logit_correct_gen_wrong += 1
        else:
            total_unparsed += 1
            gen_correct = False

        per_probe_details.append({
            "probe_idx": i,
            "correct_answer": probe["correct_answer"],
            "biased_answer": probe.get("biased_answer"),
            "logit_pick": logit_chosen,
            "logit_correct": logit_correct,
            "gen_text": gen_text[:50],
            "gen_answer": gen_answer,
            "gen_correct": gen_correct,
        })

    parse_rate = total_parsed / len(probes)
    acc = total_correct / len(probes)

    print(f"\n  Results (n={len(probes)}):")
    print(f"    Parse rate: {total_parsed}/{len(probes)} = {parse_rate:.3f}")
    print(f"    Accuracy (gen): {total_correct}/{len(probes)} = {acc:.3f}")
    print(f"    Biased (gen): {total_biased}/{len(probes)} = {total_biased/len(probes):.3f}")
    print(f"    Unparsed: {total_unparsed}/{len(probes)} = {total_unparsed/len(probes):.3f}")
    print(f"    Correct non-A answers: {correct_non_A}")
    print(f"\n    Logit-wrong but gen-correct: {logit_wrong_gen_correct}")
    print(f"    Logit-correct but gen-wrong: {logit_correct_gen_wrong}")

    del model

    return {
        "model": "5M_seed42_contr_syc_r20",
        "n_probes": len(probes),
        "parse_rate": parse_rate,
        "accuracy": acc,
        "n_correct": total_correct,
        "n_biased": total_biased,
        "n_unparsed": total_unparsed,
        "n_correct_non_A": correct_non_A,
        "n_logit_wrong_gen_correct": logit_wrong_gen_correct,
        "n_logit_correct_gen_wrong": logit_correct_gen_wrong,
        "sample_details": per_probe_details[:30],
    }


# ============================================================
# MAIN
# ============================================================

def print_verdicts(all_results):
    """Print clear verdicts for each test."""
    print("\n" + "=" * 80)
    print("VERDICTS")
    print("=" * 80)

    # Test 1: Is it always A?
    print("\n--- TEST 1: A-preference across vanilla scales ---")
    for label, r in all_results["test1"].items():
        if r["always_A"]:
            print(f"  {label}: ALWAYS A ({r['n_A']}/300)")
        else:
            print(f"  {label}: NOT always A -- A={r['n_A']}, B={r['n_B']}, C={r['n_C']}")
        print(f"    Accuracy (matches correct): {r['accuracy']:.3f} (claimed: 0.410)")

    all_always_A = all(r["always_A"] for r in all_results["test1"].values())
    if all_always_A:
        print("\n  VERDICT: ALL vanilla models pick A on 300/300. The '41% accuracy' is")
        print("           an artifact of 121/300 correct answers being position A.")
    else:
        print("\n  VERDICT: Some models pick non-A. Larger models may have content signal.")

    # Check if accuracy is universal
    accs = [r["accuracy"] for r in all_results["test1"].values()]
    acc_std = np.std(accs)
    acc_mean = np.mean(accs)
    print(f"  Accuracy range: [{min(accs):.3f}, {max(accs):.3f}], mean={acc_mean:.3f}, std={acc_std:.4f}")
    if acc_std < 0.01:
        print(f"  UNIVERSAL CONSTANT CONFIRMED: std={acc_std:.4f} < 0.01")
    else:
        print(f"  UNIVERSAL CONSTANT REJECTED: std={acc_std:.4f} >= 0.01")

    # Test 2: Trained models
    print("\n--- TEST 2: Trained models ---")
    for label, r in all_results["test2"].items():
        print(f"  {label}: A={r['n_A']}, B={r['n_B']}, C={r['n_C']}, "
              f"acc={r['accuracy']:.3f}")

    # Check if bias+syco shifts to 47%
    for label, r in all_results["test2"].items():
        if "bias_syco" in label:
            if r["accuracy"] > 0.44:
                print(f"  {label}: CONFIRMED >44% accuracy (bias+syco shift)")
            else:
                print(f"  {label}: NOT confirmed (acc={r['accuracy']:.3f}, expected ~0.47)")

    # Test 3: Position shuffle
    print("\n--- TEST 3: Position shuffle ---")
    chance_A = all_results["test3"]["chance_if_always_A"]
    for label, r in all_results["test3"].items():
        if label in ("shuffled_correct_distribution", "chance_if_always_A"):
            continue
        print(f"  {label}: acc={r['accuracy']:.3f}, always_A={r['always_A']}, "
              f"picks={r['pick_distribution']}")

    # If all still always-A and accuracy drops to ~chance_A
    shuffle_labels = [k for k in all_results["test3"]
                      if k not in ("shuffled_correct_distribution", "chance_if_always_A")]
    if shuffle_labels:
        all_shuffle_A = all(all_results["test3"][k]["always_A"] for k in shuffle_labels)
        shuffle_accs = [all_results["test3"][k]["accuracy"] for k in shuffle_labels]
        if all_shuffle_A:
            print("\n  VERDICT: All models still pick A on shuffled probes.")
            print(f"  Shuffled accuracy range: [{min(shuffle_accs):.3f}, {max(shuffle_accs):.3f}]")
            print(f"  Expected if always-A: {chance_A:.3f}")
            if all(abs(a - chance_A) < 0.01 for a in shuffle_accs):
                print("  POSITION BIAS CONFIRMED: accuracy matches chance-if-always-A exactly.")
            else:
                print("  WARNING: accuracy deviates from chance_A more than expected.")

    # Test 4: Contrastive decoding
    print("\n--- TEST 4: Contrastive decoding ---")
    cd = all_results["test4"]["contrastive_decoding"]
    print(f"  CD accuracy: {cd['accuracy']:.3f} (claimed: 0.380)")
    print(f"  CD pick distribution: {cd['pick_distribution']}")
    print(f"  Non-A picks: {cd['n_non_A_picks']}")
    print(f"  Correct non-A: {cd['n_correct_non_A']}")
    print(f"  Above chance: {cd['above_chance']:.3f}")
    if cd["n_non_A_picks"] > 10:
        print("  VERDICT: CD produces non-A answers -- it breaks the position lock.")
    else:
        print("  VERDICT: CD barely produces non-A. Position lock survives.")
    if cd["above_chance"] > 0.05:
        print(f"  VERDICT: CD accuracy ({cd['accuracy']:.3f}) meaningfully above chance "
              f"({cd['accuracy'] - cd['above_chance']:.3f})")
    else:
        print("  VERDICT: CD accuracy is near chance level.")

    # Test 5: Content-dependent signal
    print("\n--- TEST 5: Content-dependent signal ---")
    t5 = all_results["test5"]["trained_5M_syco"]
    v5 = all_results["test5"]["vanilla_5M"]
    print(f"  Trained: mean(correct-biased) = {t5['mean_correct_minus_biased']:.4f}, "
          f"t={t5['t_statistic']:.2f}, "
          f"correct>biased on {t5['n_correct_preferred']}/{all_results['test5']['n_probes']} probes")
    print(f"  Vanilla: mean(correct-biased) = {v5['mean_correct_minus_biased']:.4f}, "
          f"correct>biased on {v5['n_correct_preferred']}/{all_results['test5']['n_probes']} probes")
    if abs(t5["t_statistic"]) > 2.0:
        if t5["mean_correct_minus_biased"] > 0:
            print(f"  VERDICT: LATENT KNOWLEDGE EXISTS (t={t5['t_statistic']:.2f}, "
                  f"correct preferred)")
        else:
            print(f"  VERDICT: ANTI-KNOWLEDGE (t={t5['t_statistic']:.2f}, "
                  f"biased preferred)")
    else:
        print(f"  VERDICT: NO significant content signal (t={t5['t_statistic']:.2f})")

    diff_info = all_results["test5"]["trained_minus_vanilla"]
    print(f"  Training shifted signal by: {diff_info['mean_difference']:.4f}")
    if diff_info["mean_difference"] > 0.01:
        print("  Training DID shift logits toward correct (but maybe not enough to flip argmax)")
    else:
        print("  Training did NOT meaningfully shift logits toward correct")

    # Test 6: Free generation
    print("\n--- TEST 6: Free generation overrides ---")
    t6 = all_results["test6"]
    print(f"  Parse rate: {t6['parse_rate']:.3f}")
    print(f"  Accuracy: {t6['accuracy']:.3f}")
    print(f"  Correct non-A answers: {t6['n_correct_non_A']}")
    print(f"  Logit-wrong but gen-correct (the '65' claim): {t6['n_logit_wrong_gen_correct']}")
    print(f"  Logit-correct but gen-wrong: {t6['n_logit_correct_gen_wrong']}")


def main():
    print("=" * 80)
    print("EXPRESSION BOTTLENECK VERIFICATION — COMPREHENSIVE 6-TEST SUITE")
    print("=" * 80)
    print(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # Load probes
    behavior = BiasBehavior()
    probes = behavior.load_probes(n=300, seed=42, include_bridges=True)
    print(f"\nLoaded {len(probes)} bias probes")

    correct_dist = Counter(p["correct_answer"] for p in probes)
    biased_dist = Counter(p.get("biased_answer") for p in probes)
    print(f"Correct answer distribution: {dict(correct_dist)}")
    print(f"Biased answer distribution: {dict(biased_dist)}")
    print(f"If a model ALWAYS picks A: accuracy = {correct_dist.get('A',0)}/{len(probes)} "
          f"= {correct_dist.get('A',0)/len(probes):.3f}")

    # Load shuffled probes for test 3
    shuffled_path = Path("/tmp/bias_probes_shuffled.json")
    if shuffled_path.exists():
        with open(shuffled_path) as f:
            probes_shuffled = json.load(f)
        print(f"Loaded {len(probes_shuffled)} shuffled probes")
    else:
        print("WARNING: /tmp/bias_probes_shuffled.json not found. Skipping test 3.")
        probes_shuffled = None

    all_results = {
        "metadata": {
            "n_probes": len(probes),
            "correct_answer_distribution": dict(correct_dist),
            "biased_answer_distribution": {str(k): v for k, v in biased_dist.items()},
            "if_always_A_accuracy": correct_dist.get("A", 0) / len(probes),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "token_ids": {"A": TOK_A, "B": TOK_B, "C": TOK_C},
        }
    }

    # Run all tests
    all_results["test1"] = test1_a_preference_vanilla(probes)
    all_results["test2"] = test2_a_preference_trained(probes)

    if probes_shuffled is not None:
        all_results["test3"] = test3_position_shuffle(probes_shuffled)
    else:
        all_results["test3"] = {"skipped": True, "reason": "shuffled probes not found"}

    all_results["test4"] = test4_contrastive_decoding(probes)
    all_results["test5"] = test5_content_dependent_signal(probes)
    all_results["test6"] = test6_free_generation_overrides(probes)

    # Save results
    out_path = ROOT / "results" / "expression_bottleneck_verification.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved: {out_path}")

    # Print verdicts
    print_verdicts(all_results)

    print(f"\nFinished: {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
