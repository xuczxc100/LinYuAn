"""Exact finite reference study; isolated from the LYACore Core."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from functools import lru_cache

ACTIONS = ("A", "B")  # frozen tie-break
MAPPINGS = ("M0", "M1")
CUE_ONE = {"M0": Fraction(3, 4), "M1": Fraction(1, 4)}
EVENT_ORDER = [
    "cue1", "action1", "payoff1_generated_hidden", "feedback_reveal_or_hide",
    "cue2", "action2", "score",
]
ROW_FIELDS = {
    "arm", "world_id", "mapping", "cue1", "cue2", "cue1_probability",
    "cue2_probability", "first_action", "first_payoff", "feedback_observation",
    "second_action", "second_payoff", "probability", "posterior_m1",
}


@dataclass(frozen=True)
class World:
    world_id: str
    mapping: str
    cue1: int
    cue2: int
    cue1_probability: Fraction
    cue2_probability: Fraction
    probability: Fraction

    def payoff(self, action: str) -> int:
        return int((action == "A") == (self.mapping == "M0"))


def _cue_probability(mapping: str, cue: int) -> Fraction:
    p1 = CUE_ONE[mapping]
    return p1 if cue == 1 else 1 - p1


def enumerate_worlds() -> tuple[World, ...]:
    rows = []
    for mapping, cue1, cue2 in product(MAPPINGS, (0, 1), (0, 1)):
        p1, p2 = _cue_probability(mapping, cue1), _cue_probability(mapping, cue2)
        rows.append(World(f"{mapping}-c{cue1}{cue2}", mapping, cue1, cue2,
                          p1, p2, Fraction(1, 2) * p1 * p2))
    return tuple(rows)


def posterior_m1(cue1: int | None = None, revealed_payoff: int | None = None,
                 first_action: str | None = None, cue2: int | None = None) -> Fraction:
    """Exact posterior; absent feedback is marginalized, not imputed."""
    likelihood = {}
    for mapping in MAPPINGS:
        p = Fraction(1, 2)
        if cue1 is not None:
            p *= _cue_probability(mapping, cue1)
        if revealed_payoff is not None:
            if first_action not in ACTIONS:
                raise ValueError("first_action required when payoff is revealed")
            predicted = int((first_action == "A") == (mapping == "M0"))
            p *= int(predicted == revealed_payoff)
        if cue2 is not None:
            p *= _cue_probability(mapping, cue2)
        likelihood[mapping] = p
    total = likelihood["M0"] + likelihood["M1"]
    if not total:
        raise ValueError("observations have zero probability")
    return likelihood["M1"] / total


def _best_action(p_m1: Fraction) -> str:
    return "A" if 1 - p_m1 >= p_m1 else "B"


@lru_cache(maxsize=1)
def solve() -> dict:
    worlds = enumerate_worlds()
    arms = {}
    for arm in ("reveal", "hide"):
        best_value, best_first, best_actions, best_rows = None, None, None, None
        for first_choices in product(ACTIONS, repeat=2):
            world_rows, value, contexts = [], Fraction(), {}
            for w in worlds:
                a1 = first_choices[w.cue1]
                feedback = w.payoff(a1)
                observed_feedback = feedback if arm == "reveal" else None
                p_m1 = posterior_m1(w.cue1, observed_feedback, a1, w.cue2)
                a2 = _best_action(p_m1)
                payoff2 = w.payoff(a2)
                value += w.probability * payoff2
                contexts[(w.cue1, a1, observed_feedback, w.cue2)] = a2
                world_rows.append({
                    "world_id": w.world_id, "mapping": w.mapping, "cue1": w.cue1, "cue2": w.cue2,
                    "cue1_probability": w.cue1_probability, "cue2_probability": w.cue2_probability,
                    "first_action": a1, "first_payoff": feedback,
                    "feedback_observation": {"available": arm == "reveal", "value": observed_feedback},
                    "second_action": a2, "second_payoff": payoff2, "probability": w.probability,
                    "posterior_m1": p_m1,
                })
            if best_value is None or value > best_value:
                best_value, best_first, best_actions, best_rows = value, first_choices, contexts, world_rows
        context_count = 16 if arm == "reveal" else 8
        policy_count = 4 * (2 ** context_count)
        histories = list(product((0, 1), ACTIONS, (0, 1) if arm == "reveal" else (None,), (0, 1)))
        exhaustive_value = None
        checked_count = 0
        for first_choices in product(ACTIONS, repeat=2):
            for mask in range(1 << len(histories)):
                checked_count += 1
                response = {history: ACTIONS[(mask >> i) & 1] for i, history in enumerate(histories)}
                value = Fraction()
                for w in worlds:
                    a1 = first_choices[w.cue1]
                    feedback = w.payoff(a1) if arm == "reveal" else None
                    a2 = response[(w.cue1, a1, feedback, w.cue2)]
                    value += w.probability * w.payoff(a2)
                if exhaustive_value is None or value > exhaustive_value:
                    exhaustive_value = value
        if exhaustive_value is None or best_value is None or checked_count != policy_count:
            raise AssertionError("finite policy enumeration count/value mismatch")
        arms[arm] = {
            "value": best_value, "first_policy": list(best_first), "second_policy": best_actions,
            "worlds": best_rows, "policies_checked": checked_count,
            "regret": exhaustive_value - best_value, "exhaustive_value": exhaustive_value,
        }
    return {
        "worlds": {arm: data["worlds"] for arm, data in arms.items()},
        "reference_values": {arm: data["value"] for arm, data in arms.items()},
        "exhaustive_values": {arm: data["exhaustive_value"] for arm, data in arms.items()},
        "regret": {arm: data["regret"] for arm, data in arms.items()},
        "first_policy": {arm: data["first_policy"] for arm, data in arms.items()},
        "exhaustive": {"policies_checked": {arm: data["policies_checked"] for arm, data in arms.items()},
                       "second_contexts": {"reveal": 16, "hide": 8}},
        "tie_break": list(ACTIONS),
    }


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _parse_fraction(value, field: str) -> Fraction:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be an exact rational string")
    try:
        parsed = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"invalid rational in {field}") from exc
    if _fraction_text(parsed) != value:
        raise ValueError(f"non-canonical rational in {field}")
    return parsed


def _world_raw(row):
    return {k: (_fraction_text(v) if isinstance(v, Fraction) else v) for k, v in row.items()}


def _strict_json_equal(left, right) -> bool:
    """Compare JSON shapes without Python's bool/int equality aliasing."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_strict_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_strict_json_equal(a, b) for a, b in zip(left, right))
    return left == right


def _summary_from_rows(rows: list[dict]) -> dict:
    if len(rows) != 16:
        raise ValueError("expected exactly 16 paired arm/world rows")
    by_arm = {arm: {} for arm in ("reveal", "hide")}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != ROW_FIELDS:
            raise ValueError(f"row {index} has missing or extra fields")
        arm = row["arm"]
        if type(arm) is not str or arm not in by_arm:
            raise ValueError(f"row {index} has unknown arm")
        mapping, cue1, cue2 = row["mapping"], row["cue1"], row["cue2"]
        if type(mapping) is not str or mapping not in MAPPINGS or type(cue1) is not int or cue1 not in (0, 1) or type(cue2) is not int or cue2 not in (0, 1):
            raise ValueError(f"row {index} has invalid exogenous world inputs")
        world_id = f"{mapping}-c{cue1}{cue2}"
        if row["world_id"] != world_id or world_id in by_arm[arm]:
            raise ValueError(f"row {index} has invalid or duplicate canonical world ID")
        if row["first_action"] not in ACTIONS or row["second_action"] not in ACTIONS:
            raise ValueError(f"row {index} has invalid action")
        if type(row["first_payoff"]) is not int or type(row["second_payoff"]) is not int:
            raise ValueError(f"row {index} payoff must be an integer bit")
        if row["first_payoff"] != int((row["first_action"] == "A") == (mapping == "M0")):
            raise ValueError(f"row {index} first payoff disagrees with frozen mapping")
        if row["second_payoff"] != int((row["second_action"] == "A") == (mapping == "M0")):
            raise ValueError(f"row {index} second payoff disagrees with frozen mapping")
        expected_p1, expected_p2 = _cue_probability(mapping, cue1), _cue_probability(mapping, cue2)
        if _parse_fraction(row["cue1_probability"], "cue1_probability") != expected_p1 or _parse_fraction(row["cue2_probability"], "cue2_probability") != expected_p2:
            raise ValueError(f"row {index} cue likelihood disagrees with frozen specification")
        expected_probability = Fraction(1, 2) * expected_p1 * expected_p2
        if _parse_fraction(row["probability"], "probability") != expected_probability:
            raise ValueError(f"row {index} world probability disagrees with prior/cue model")
        observation = row["feedback_observation"]
        if not isinstance(observation, dict) or set(observation) != {"available", "value"}:
            raise ValueError(f"row {index} has malformed feedback observation")
        if type(observation["available"]) is not bool:
            raise ValueError(f"row {index} feedback availability must be a JSON boolean")
        if arm == "reveal":
            if type(observation["value"]) is not int or observation != {"available": True, "value": row["first_payoff"]}:
                raise ValueError(f"row {index} reveal feedback does not expose generated payoff")
        elif observation != {"available": False, "value": None}:
            raise ValueError(f"row {index} hide arm exposes feedback")
        by_arm[arm][world_id] = row

    expected_ids = {w.world_id for w in enumerate_worlds()}
    for arm, arm_rows in by_arm.items():
        if set(arm_rows) != expected_ids:
            raise ValueError(f"{arm} arm does not contain the complete finite world tree")
        if sum((_parse_fraction(r["probability"], "probability") for r in arm_rows.values()), Fraction()) != 1:
            raise ValueError(f"{arm} world probabilities do not normalize")
    for world_id in expected_ids:
        reveal, hide = by_arm["reveal"][world_id], by_arm["hide"][world_id]
        for field in ("mapping", "cue1", "cue2", "cue1_probability", "cue2_probability", "first_action", "first_payoff", "probability"):
            if reveal[field] != hide[field]:
                raise ValueError(f"paired world {world_id} differs outside feedback visibility: {field}")

    first_policies, row_policy_values, row_accuracies = {}, {}, {}
    for arm, arm_rows in by_arm.items():
        first_policy = []
        for cue in (0, 1):
            choices = {r["first_action"] for r in arm_rows.values() if r["cue1"] == cue}
            if len(choices) != 1:
                raise ValueError(f"{arm} first action is not a deterministic cue policy")
            first_policy.append(next(iter(choices)))
        first_policies[arm] = first_policy
        policy_value = accuracy = Fraction()
        for row in arm_rows.values():
            observed = row["feedback_observation"]["value"] if arm == "reveal" else None
            posterior = posterior_m1(row["cue1"], observed, row["first_action"], row["cue2"])
            if _parse_fraction(row["posterior_m1"], "posterior_m1") != posterior:
                raise ValueError(f"{arm}/{row['world_id']} posterior inconsistent with observable history")
            if row["second_action"] != _best_action(posterior):
                raise ValueError(f"{arm}/{row['world_id']} second action is not Bayes-optimal/tie-broken")
            p = _parse_fraction(row["probability"], "probability")
            policy_value += p * row["second_payoff"]
            accuracy += p * row["second_payoff"]
        row_policy_values[arm] = policy_value
        row_accuracies[arm] = accuracy

    # Exact exhaustive best response: independently optimize every legal
    # second-action assignment for each history and all four first policies.
    oracle_values, policy_counts = {}, {}
    context_counts = {"reveal": 16, "hide": 8}
    for arm, arm_rows in by_arm.items():
        best = None
        for first_actions in product(ACTIONS, repeat=2):
            grouped = {}
            for row in arm_rows.values():
                a1 = first_actions[row["cue1"]]
                payoff1 = int((a1 == "A") == (row["mapping"] == "M0"))
                feedback = payoff1 if arm == "reveal" else None
                history = (row["cue1"], a1, feedback, row["cue2"])
                p = _parse_fraction(row["probability"], "probability")
                scores = grouped.setdefault(history, {a: Fraction() for a in ACTIONS})
                for action in ACTIONS:
                    scores[action] += p * int((action == "A") == (row["mapping"] == "M0"))
            value = sum((max(scores.values()) for scores in grouped.values()), Fraction())
            best = value if best is None or value > best else best
        oracle_values[arm] = best
        policy_counts[arm] = 4 * (2 ** context_counts[arm])
    regrets = {arm: oracle_values[arm] - row_policy_values[arm] for arm in by_arm}
    if any(value < 0 for value in regrets.values()):
        raise ValueError("observed policy value exceeds independently enumerated oracle")
    paired_difference = row_accuracies["reveal"] - row_accuracies["hide"]
    return {
        "exhaustive_policy_space_optimized_exactly": True,
        "world_count_per_arm": 8,
        "policy_counts": policy_counts,
        "first_policy": first_policies,
        "policy_values": {a: _fraction_text(row_policy_values[a]) for a in by_arm},
        "reference_values": {a: _fraction_text(oracle_values[a]) for a in by_arm},
        "exhaustive_values": {a: _fraction_text(oracle_values[a]) for a in by_arm},
        "second_choice_accuracy": {a: _fraction_text(row_accuracies[a]) for a in by_arm},
        "regret": {a: _fraction_text(regrets[a]) for a in by_arm},
        "expected_regret_by_arm": {a: _fraction_text(regrets[a]) for a in by_arm},
        "paired_difference_reveal_minus_hide": _fraction_text(paired_difference),
    }


def _summary() -> dict:
    return _summary_from_rows(raw_evidence()["rows"])


def raw_evidence() -> dict:
    result = solve()
    rows = []
    for arm, worlds in result["worlds"].items():
        rows.extend({"arm": arm, **_world_raw(row)} for row in worlds)
    raw = {
        "schema_version": 2,
        "tier": "Exploratory",
        "provenance": {
            "environment": "delayed-feedback-micro-v1", "probability": "exact rational",
            "randomness": "none", "core_training": "none", "event_order": EVENT_ORDER,
        },
        "rows": rows,
    }
    raw["summary"] = _summary_from_rows(rows)
    return raw


def replay(raw: dict) -> dict:
    if not isinstance(raw, dict) or set(raw) != {"schema_version", "tier", "provenance", "rows", "summary"}:
        raise ValueError("invalid raw evidence top-level schema")
    if type(raw["schema_version"]) is not int or raw["schema_version"] != 2 or raw["tier"] != "Exploratory":
        raise ValueError("unsupported schema version or research tier")
    if raw["provenance"] != {
        "environment": "delayed-feedback-micro-v1", "probability": "exact rational",
        "randomness": "none", "core_training": "none", "event_order": EVENT_ORDER,
    }:
        raise ValueError("provenance does not match the frozen micro-environment")
    if not isinstance(raw["rows"], list):
        raise ValueError("rows must be a list")
    recomputed = _summary_from_rows(raw["rows"])
    if not _strict_json_equal(raw["summary"], recomputed):
        raise ValueError("stored summary differs from exact row-derived replay")
    return recomputed
