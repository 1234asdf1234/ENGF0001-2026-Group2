import argparse
import ast
import itertools
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple, Any

import pandas as pd

import model_multi


FAULT_THERM = "therm_voltage_bias"
FAULT_HEATER = "heater_power_loss"
FAULT_PH = "ph_offset_bias"
FAULTS = [FAULT_THERM, FAULT_HEATER, FAULT_PH]


TUNING_PROFILES: Dict[str, List[Dict[str, Any]]] = {
    "heater_tuning": [
        {
            "name": "strict_default",
            "therm_guard_floor": 0.97,
            "var_setpoints_any_fp_ceiling": 20,
            "grid": {
                "TAU_FLOOR": [3.0, 3.5, 4.0, 4.5],
                "LOW_FRACTION": [0.70, 0.80, 0.90],
                "WINDOW_N": [6, 8],
                "WINDOW_ON": [2, 3],
                "WINDOW_OFF_CONSEC": [2, 3],
            },
        },
        {
            "name": "balanced_relaxed",
            "therm_guard_floor": 0.95,
            "var_setpoints_any_fp_ceiling": 80,
            "grid": {
                "TAU_FLOOR": [2.5, 3.0, 3.5, 4.0, 4.5],
                "LOW_FRACTION": [0.65, 0.75, 0.85, 0.95],
                "WINDOW_N": [5, 6, 8, 10],
                "WINDOW_ON": [2, 3, 4],
                "WINDOW_OFF_CONSEC": [2, 3, 4],
            },
        },
        {
            "name": "wide_last_resort",
            "therm_guard_floor": 0.90,
            "var_setpoints_any_fp_ceiling": 300,
            "grid": {
                "TAU_FLOOR": [2.0, 2.5, 3.0, 3.5, 4.0, 5.0],
                "LOW_FRACTION": [0.60, 0.70, 0.80, 0.90, 0.98],
                "WINDOW_N": [4, 6, 8, 10, 12],
                "WINDOW_ON": [1, 2, 3, 4],
                "WINDOW_OFF_CONSEC": [1, 2, 3, 4],
            },
        },
    ],
    "ph_tuning": [
        {
            "name": "strict_default",
            "therm_guard_floor": 0.97,
            "var_setpoints_any_fp_ceiling": 20,
            "grid": {
                "PH_STEP_MULT": [2.0, 2.5, 3.0],
                "PH_STEP_FLOOR": [10.0, 12.0, 14.0],
                "PH_CLEAR_MULT": [2.0, 2.5, 3.0],
                "PH_CLEAR_FLOOR": [18.0, 20.0, 22.0],
                "PH_ONSET_GATE": [0.0, 0.01, 0.02],
                "PH_CLEAR_PH_GUARD": [0.0, 0.02, 0.05],
            },
        },
        {
            "name": "balanced_relaxed",
            "therm_guard_floor": 0.95,
            "var_setpoints_any_fp_ceiling": 80,
            "grid": {
                "PH_STEP_MULT": [1.5, 2.0, 2.5, 3.0],
                "PH_STEP_FLOOR": [8.0, 10.0, 12.0, 14.0],
                "PH_CLEAR_MULT": [1.5, 2.0, 2.5, 3.0],
                "PH_CLEAR_FLOOR": [14.0, 16.0, 18.0, 20.0, 22.0],
                "PH_ONSET_GATE": [-0.01, 0.0, 0.01, 0.02],
                "PH_CLEAR_PH_GUARD": [-0.05, 0.0, 0.02, 0.05, 0.10],
            },
        },
        {
            "name": "wide_last_resort",
            "therm_guard_floor": 0.90,
            "var_setpoints_any_fp_ceiling": 300,
            "grid": {
                "PH_STEP_MULT": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
                "PH_STEP_FLOOR": [6.0, 8.0, 10.0, 12.0, 14.0],
                "PH_CLEAR_MULT": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
                "PH_CLEAR_FLOOR": [10.0, 14.0, 18.0, 22.0, 26.0],
                "PH_ONSET_GATE": [-0.03, -0.01, 0.0, 0.01, 0.03],
                "PH_CLEAR_PH_GUARD": [-0.10, -0.05, 0.0, 0.05, 0.10, 0.15],
            },
        },
    ],
}


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    @property
    def specificity(self) -> float:
        d = self.tn + self.fp
        return self.tn / d if d else 0.0

    @property
    def f1(self) -> float:
        p = self.precision
        r = self.recall
        d = p + r
        return (2.0 * p * r / d) if d else 0.0


@dataclass
class CandidateResult:
    phase: str
    params: Dict[str, float]
    objective: float
    target_conf: Confusion
    per_dataset_target: Dict[str, Confusion]
    guard_therm_f1: float
    guard_vs_fp_any: int


@contextmanager
def temporary_model_constants(overrides: Dict[str, float]):
    """Temporarily override module constants during one tuning trial."""
    original = {name: getattr(model_multi, name) for name in overrides}
    try:
        for name, value in overrides.items():
            setattr(model_multi, name, value)
        yield
    finally:
        for name, value in original.items():
            setattr(model_multi, name, value)


def parse_fault_names(value) -> List[str]:
    if isinstance(value, list):
        items = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        items = ast.literal_eval(text)
    else:
        return []

    names = []
    for item in items:
        if isinstance(item, dict):
            name = item.get("name")
            if isinstance(name, str) and name:
                names.append(name)
    return names


def compute_confusion(actual_faults: List[List[str]], predicted_faults: List[List[str]], fault: str) -> Confusion:
    c = Confusion()
    for actual, predicted in zip(actual_faults, predicted_faults):
        is_actual = fault in actual
        is_predicted = fault in predicted
        if is_actual and is_predicted:
            c.tp += 1
        elif (not is_actual) and is_predicted:
            c.fp += 1
        elif (not is_actual) and (not is_predicted):
            c.tn += 1
        else:
            c.fn += 1
    return c


def compute_any_fault_confusion(actual_faults: List[List[str]], predicted_faults: List[List[str]]) -> Confusion:
    c = Confusion()
    for actual, predicted in zip(actual_faults, predicted_faults):
        has_actual = len(actual) > 0
        has_predicted = len(predicted) > 0
        if has_actual and has_predicted:
            c.tp += 1
        elif (not has_actual) and has_predicted:
            c.fp += 1
        elif (not has_actual) and (not has_predicted):
            c.tn += 1
        else:
            c.fn += 1
    return c


def evaluate_on_dataset(detector, df: pd.DataFrame) -> Tuple[Dict[str, Confusion], Confusion]:
    if "faults.last_active" not in df.columns:
        data = df.copy()
        data["faults.last_active"] = ["[]"] * len(data)
    else:
        data = df

    predicted_faults = detector.alarms(data)
    actual_faults = [parse_fault_names(v) for v in data["faults.last_active"].tolist()]

    per_fault = {fault: compute_confusion(actual_faults, predicted_faults, fault) for fault in FAULTS}
    any_fault = compute_any_fault_confusion(actual_faults, predicted_faults)
    return per_fault, any_fault


def evaluate_candidate(
    phase: str,
    detector,
    datasets: Dict[str, pd.DataFrame],
    target_fault: str,
) -> CandidateResult:
    per_dataset_target = {}
    target_total = Confusion()
    therm_total = Confusion()
    vs_any_fp = 0

    for name, df in datasets.items():
        per_fault, any_fault = evaluate_on_dataset(detector, df)
        tgt = per_fault[target_fault]
        thm = per_fault[FAULT_THERM]

        per_dataset_target[name] = tgt
        target_total.tp += tgt.tp
        target_total.fp += tgt.fp
        target_total.tn += tgt.tn
        target_total.fn += tgt.fn

        therm_total.tp += thm.tp
        therm_total.fp += thm.fp
        therm_total.tn += thm.tn
        therm_total.fn += thm.fn

        if "variable_setpoints" in name:
            vs_any_fp += any_fault.fp

    # Objective emphasizes both precision and recall with stronger penalty for false alarms.
    objective = 1.5 * target_total.f1 + 0.5 * target_total.recall + 0.5 * target_total.precision

    return CandidateResult(
        phase=phase,
        params={},
        objective=objective,
        target_conf=target_total,
        per_dataset_target=per_dataset_target,
        guard_therm_f1=therm_total.f1,
        guard_vs_fp_any=vs_any_fp,
    )


def format_confusion_line(c: Confusion) -> str:
    return (
        f"TP={c.tp:5d} FP={c.fp:5d} TN={c.tn:5d} FN={c.fn:5d} | "
        f"P={c.precision:.4f} R={c.recall:.4f} F1={c.f1:.4f}"
    )


def print_banner(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def print_candidate_table(results: List[CandidateResult], target_fault: str, top_k: int) -> None:
    print_banner(f"Top {min(top_k, len(results))} candidates for {target_fault}")
    if not results:
        print("No valid candidates were found.")
        return

    print(
        "rank | objective | target F1 | target P | target R | therm F1 (guard) | "
        "var_setpoints any-FP"
    )
    print("-" * 88)
    for i, res in enumerate(results[:top_k], start=1):
        c = res.target_conf
        print(
            f"{i:>4d} | {res.objective:9.4f} | {c.f1:9.4f} | {c.precision:8.4f} | "
            f"{c.recall:8.4f} | {res.guard_therm_f1:15.4f} | {res.guard_vs_fp_any:17d}"
        )
        print(f"     params: {res.params}")


def print_best_details(best: CandidateResult, target_fault: str) -> None:
    print_banner(f"Best candidate details: {target_fault}")
    print(f"Objective score: {best.objective:.4f}")
    print(f"Parameters: {best.params}")
    print(f"Combined target metrics: {format_confusion_line(best.target_conf)}")
    print(f"Therm guard F1 (combined): {best.guard_therm_f1:.4f}")
    print(f"Variable_setpoints any-fault FP: {best.guard_vs_fp_any}")

    print("\nPer-dataset target metrics:")
    for name, c in best.per_dataset_target.items():
        print(f"- {name:24s} {format_confusion_line(c)}")


def run_phase(
    phase_name: str,
    datasets: Dict[str, pd.DataFrame],
    train_df: pd.DataFrame,
    target_fault: str,
    grid: Dict[str, Iterable[float]],
    fixed_overrides: Dict[str, float],
    therm_f1_guard_floor: float,
    var_setpoints_any_fp_ceiling: int,
) -> Tuple[CandidateResult, List[CandidateResult]]:
    keys = list(grid.keys())
    candidates = []

    for values in itertools.product(*(grid[k] for k in keys)):
        trial = dict(zip(keys, values))
        overrides = dict(fixed_overrides)
        overrides.update(trial)

        with temporary_model_constants(overrides):
            detector = model_multi.learn(train_df)
            result = evaluate_candidate(phase_name, detector, datasets, target_fault)
            result.params = dict(overrides)

        # Guardrails to avoid degraded therm behavior or unstable healthy stream behavior.
        if result.guard_therm_f1 < therm_f1_guard_floor:
            continue
        if result.guard_vs_fp_any > var_setpoints_any_fp_ceiling:
            continue

        candidates.append(result)

    candidates.sort(key=lambda r: r.objective, reverse=True)
    if not candidates:
        raise RuntimeError(
            f"No candidate survived guards in {phase_name}. "
            "Relax guard thresholds or widen the parameter ranges."
        )
    return candidates[0], candidates


def run_phase_with_fallback(
    phase_name: str,
    datasets: Dict[str, pd.DataFrame],
    train_df: pd.DataFrame,
    target_fault: str,
    fixed_overrides: Dict[str, float],
    profile_overrides: List[Dict[str, Any]],
    cli_therm_guard_floor: float,
    cli_varset_any_fp_ceiling: int,
) -> Tuple[CandidateResult, List[CandidateResult], str]:
    """Try tuning profiles sequentially until one yields at least one valid candidate."""
    errors = []

    for profile in profile_overrides:
        profile_name = str(profile["name"])
        therm_guard_floor = max(float(profile["therm_guard_floor"]), cli_therm_guard_floor)
        varset_any_fp_ceiling = min(int(profile["var_setpoints_any_fp_ceiling"]), cli_varset_any_fp_ceiling)

        print_banner(f"{phase_name}: trying profile '{profile_name}'")
        print(
            f"Guardrails in use: therm F1 >= {therm_guard_floor:.3f}, "
            f"variable_setpoints any-FP <= {varset_any_fp_ceiling}"
        )

        try:
            best, candidates = run_phase(
                phase_name=phase_name,
                datasets=datasets,
                train_df=train_df,
                target_fault=target_fault,
                grid=profile["grid"],
                fixed_overrides=fixed_overrides,
                therm_f1_guard_floor=therm_guard_floor,
                var_setpoints_any_fp_ceiling=varset_any_fp_ceiling,
            )
            return best, candidates, profile_name
        except RuntimeError as exc:
            errors.append(f"- {profile_name}: {exc}")
            print(f"No survivors for profile '{profile_name}'. Switching to next profile...")

    raise RuntimeError(
        f"All fallback profiles failed for {phase_name}.\n" + "\n".join(errors)
    )


def load_datasets(base_dir: Path) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    train_df = pd.read_csv(base_dir / "nofaults_large.csv")
    datasets = {
        "single_fault_large": pd.read_csv(base_dir / "single_fault.csv"),
        "three_faults_large": pd.read_csv(base_dir / "three_faults_large.csv"),
        "variable_setpoints_large": pd.read_csv(base_dir / "variable_setpoints_large.csv"),
    }
    return train_df, datasets


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Tune heater_power_loss and ph_offset_bias separately using grid search "
            "with friendly summary output."
        )
    )
    parser.add_argument("--top-k", type=int, default=10, help="How many top candidates to display.")
    parser.add_argument(
        "--therm-guard-floor",
        type=float,
        default=0.0,
        help="Optional stricter lower bound for therm guard F1. 0 keeps profile defaults.",
    )
    parser.add_argument(
        "--varset-any-fp-ceiling",
        type=int,
        default=10**9,
        help="Optional stricter upper bound for variable_setpoints any-fault FP. Large default keeps profile defaults.",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    train_df, datasets = load_datasets(base_dir)

    print_banner("Fault tuner starting")
    print("This script tunes two fault detectors separately:")
    print("1) heater_power_loss")
    print("2) ph_offset_bias")
    print("No files are modified. Results are printed to the console.")

    # Baseline from current model constants.
    baseline_detector = model_multi.learn(train_df)
    base_heater = evaluate_candidate("baseline", baseline_detector, datasets, FAULT_HEATER)
    base_ph = evaluate_candidate("baseline", baseline_detector, datasets, FAULT_PH)

    print_banner("Baseline snapshot")
    print(f"heater_power_loss: {format_confusion_line(base_heater.target_conf)}")
    print(f"ph_offset_bias   : {format_confusion_line(base_ph.target_conf)}")

    # Phase A: heater-only tuning with automatic fallback profiles.
    best_heater, heater_candidates, heater_profile = run_phase_with_fallback(
        phase_name="heater_tuning",
        datasets=datasets,
        train_df=train_df,
        target_fault=FAULT_HEATER,
        fixed_overrides={},
        profile_overrides=TUNING_PROFILES["heater_tuning"],
        cli_therm_guard_floor=args.therm_guard_floor,
        cli_varset_any_fp_ceiling=args.varset_any_fp_ceiling,
    )

    print(f"\nSelected profile for heater tuning: {heater_profile}")
    print_candidate_table(heater_candidates, FAULT_HEATER, args.top_k)
    print_best_details(best_heater, FAULT_HEATER)

    # Phase B: pH-only tuning, while keeping heater best overrides fixed.
    heater_fixed = {
        k: best_heater.params[k]
        for k in ["TAU_FLOOR", "LOW_FRACTION", "WINDOW_N", "WINDOW_ON", "WINDOW_OFF_CONSEC"]
    }
    best_ph, ph_candidates, ph_profile = run_phase_with_fallback(
        phase_name="ph_tuning",
        datasets=datasets,
        train_df=train_df,
        target_fault=FAULT_PH,
        fixed_overrides=heater_fixed,
        profile_overrides=TUNING_PROFILES["ph_tuning"],
        cli_therm_guard_floor=args.therm_guard_floor,
        cli_varset_any_fp_ceiling=args.varset_any_fp_ceiling,
    )

    print(f"\nSelected profile for pH tuning: {ph_profile}")
    print_candidate_table(ph_candidates, FAULT_PH, args.top_k)
    print_best_details(best_ph, FAULT_PH)

    print_banner("Recommended final override set")
    final_overrides = dict(best_ph.params)
    print(final_overrides)

    print("\nWhat to do next:")
    print("1) Copy the final constants into model_multi.py")
    print("2) Re-run metrics.py on all target datasets")
    print("3) Confirm improvements for heater_power_loss and ph_offset_bias")


if __name__ == "__main__":
    main()
