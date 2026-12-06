import os

# Each worker process is single-threaded; avoid BLAS/OpenMP oversubscription.
# Must be set before numpy/pandas are imported (also applies to spawned workers).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import ast
import itertools
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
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
            "stage1_samples": 120,
            "stage2_topk": 12,
            "stage2_neighbor_span": 1,
            "stage1_varset_any_fp_ceiling": 200,
            "grid": {
                "TAU_QUANTILE": [0.995, 0.998, 0.999],
                "TAU_FLOOR": [3.0, 3.5, 4.0, 4.5],
                "LOW_FRACTION": [0.70, 0.80, 0.90],
                "WINDOW_N": [6, 8],
                "WINDOW_ON": [2, 3],
                "WINDOW_OFF_CONSEC": [2, 3],
                "THERM_STEP_MULT": [4.5, 5.0, 5.5],
                "THERM_STEP_FLOOR": [12.0, 15.0, 18.0],
            },
        },
        {
            "name": "balanced_relaxed",
            "therm_guard_floor": 0.95,
            "var_setpoints_any_fp_ceiling": 80,
            "stage1_samples": 240,
            "stage2_topk": 18,
            "stage2_neighbor_span": 1,
            "stage1_varset_any_fp_ceiling": 400,
            "grid": {
                "TAU_QUANTILE": [0.990, 0.995, 0.998, 0.999],
                "TAU_FLOOR": [2.5, 3.0, 3.5, 4.0, 4.5],
                "LOW_FRACTION": [0.65, 0.75, 0.85, 0.95],
                "WINDOW_N": [5, 6, 8, 10],
                "WINDOW_ON": [2, 3, 4],
                "WINDOW_OFF_CONSEC": [2, 3, 4],
                "THERM_STEP_MULT": [4.0, 4.5, 5.0, 5.5, 6.0],
                "THERM_STEP_FLOOR": [10.0, 12.0, 15.0, 18.0],
            },
        },
        {
            "name": "wide_last_resort",
            "therm_guard_floor": 0.90,
            "var_setpoints_any_fp_ceiling": 300,
            "stage1_samples": 400,
            "stage2_topk": 24,
            "stage2_neighbor_span": 2,
            "stage1_varset_any_fp_ceiling": 800,
            "grid": {
                "TAU_QUANTILE": [0.985, 0.990, 0.995, 0.998, 0.999],
                "TAU_FLOOR": [2.0, 2.5, 3.0, 3.5, 4.0, 5.0],
                "LOW_FRACTION": [0.60, 0.70, 0.80, 0.90, 0.98],
                "WINDOW_N": [4, 6, 8, 10, 12],
                "WINDOW_ON": [1, 2, 3, 4],
                "WINDOW_OFF_CONSEC": [1, 2, 3, 4],
                "THERM_STEP_MULT": [3.5, 4.0, 4.5, 5.0, 5.5, 6.0],
                "THERM_STEP_FLOOR": [8.0, 10.0, 12.0, 15.0, 18.0, 22.0],
            },
        },
    ],
    "ph_tuning": [
        {
            "name": "strict_default",
            "therm_guard_floor": 0.97,
            "var_setpoints_any_fp_ceiling": 20,
            "stage1_samples": 120,
            "stage2_topk": 12,
            "stage2_neighbor_span": 1,
            "stage1_varset_any_fp_ceiling": 200,
            "grid": {
                "TAU_QUANTILE": [0.995, 0.998, 0.999],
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
            "stage1_samples": 220,
            "stage2_topk": 18,
            "stage2_neighbor_span": 1,
            "stage1_varset_any_fp_ceiling": 400,
            "grid": {
                "TAU_QUANTILE": [0.990, 0.995, 0.998, 0.999],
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
            "stage1_samples": 420,
            "stage2_topk": 24,
            "stage2_neighbor_span": 2,
            "stage1_varset_any_fp_ceiling": 800,
            "grid": {
                "TAU_QUANTILE": [0.985, 0.990, 0.995, 0.998, 0.999],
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


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #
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

    def add(self, other: "Confusion") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.tn += other.tn
        self.fn += other.fn


@dataclass
class CandidateResult:
    phase: str
    params: Dict[str, float]
    objective: float
    target_conf: Confusion
    per_dataset_target: Dict[str, Confusion]
    guard_therm_f1: float
    guard_vs_fp_any: int
    # False if the trial was abandoned early because the variable_setpoints
    # any-FP guard was already exceeded (guard_vs_fp_any is still exact).
    complete: bool = True
    soft_objective: float = 0.0
    regime_objective: float = 0.0
    rejection_reason: str = ""


@dataclass
class PreparedDataset:
    """A dataset with the ground truth parsed once, up front."""
    name: str
    df: pd.DataFrame
    actual: Dict[str, np.ndarray]   # fault -> bool array
    actual_any: np.ndarray          # bool array
    is_vs: bool
    regimes: Dict[str, np.ndarray]  # steady|transition|ramp -> bool array


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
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


def confusion_from_arrays(actual: np.ndarray, predicted: np.ndarray) -> Confusion:
    return Confusion(
        tp=int(np.count_nonzero(actual & predicted)),
        fp=int(np.count_nonzero(~actual & predicted)),
        tn=int(np.count_nonzero(~actual & ~predicted)),
        fn=int(np.count_nonzero(actual & ~predicted)),
    )


def confusion_from_arrays_mask(actual: np.ndarray, predicted: np.ndarray, mask: np.ndarray) -> Confusion:
    if not np.any(mask):
        return Confusion()
    return confusion_from_arrays(actual[mask], predicted[mask])


def infer_regimes(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Split rows into coarse operating regimes for regime-aware tuning."""
    n = len(df)
    if n == 0:
        empty = np.zeros(0, dtype=bool)
        return {"steady": empty, "transition": empty, "ramp": empty}

    def numeric_col(name: str) -> np.ndarray:
        if name not in df.columns:
            return np.full(n, np.nan, dtype=float)
        return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)

    temp_sp = numeric_col("setpoints.temperature_C")
    ph_sp = numeric_col("setpoints.pH")
    heater_pwm = numeric_col("actuators_avg.heater_pwm")

    dtemp_sp = np.abs(np.diff(temp_sp, prepend=np.nan))
    dph_sp = np.abs(np.diff(ph_sp, prepend=np.nan))
    dheater = np.abs(np.diff(heater_pwm, prepend=np.nan))

    ramp = (np.nan_to_num(dtemp_sp, nan=0.0) > 0.03) | (np.nan_to_num(dph_sp, nan=0.0) > 0.01)
    transition = (~ramp) & (np.nan_to_num(dheater, nan=0.0) > 0.05)
    steady = ~(ramp | transition)

    return {
        "steady": steady,
        "transition": transition,
        "ramp": ramp,
    }


def prepare_dataset(name: str, df: pd.DataFrame) -> PreparedDataset:
    """Parse ground-truth faults once (the original re-parsed every row every trial)."""
    if "faults.last_active" not in df.columns:
        df = df.copy()
        df["faults.last_active"] = ["[]"] * len(df)

    memo: Dict[Any, List[str]] = {}
    parsed = []
    for v in df["faults.last_active"].tolist():
        key = v if isinstance(v, str) else id(v)
        if key not in memo:
            memo[key] = parse_fault_names(v)
        parsed.append(memo[key])

    n = len(parsed)
    actual = {
        f: np.fromiter((f in p for p in parsed), dtype=bool, count=n) for f in FAULTS
    }
    actual_any = np.fromiter((len(p) > 0 for p in parsed), dtype=bool, count=n)
    regimes = infer_regimes(df)
    return PreparedDataset(name, df, actual, actual_any, "variable_setpoints" in name, regimes)


def load_datasets(base_dir: Path) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    train_df = pd.read_csv(base_dir / "nofaults_large.csv")
    single_fault_path = base_dir / "single_fault_large.csv"
    if not single_fault_path.exists():
        single_fault_path = base_dir / "single_fault.csv"
    datasets = {
        "single_fault_large": pd.read_csv(single_fault_path),
        "three_faults_large": pd.read_csv(base_dir / "three_faults_large.csv"),
        "variable_setpoints_large": pd.read_csv(base_dir / "variable_setpoints_large.csv"),
    }
    return train_df, datasets


# --------------------------------------------------------------------------- #
# Worker side: per-process state + trial evaluation
# --------------------------------------------------------------------------- #
_STATE: Dict[str, Any] = {}


def _init_worker(base_dir: Path, reuse_detector: bool) -> None:
    """Load data once per process (not once per trial, not pickled per task)."""
    train_df, raw = load_datasets(base_dir)
    prepared = {name: prepare_dataset(name, df) for name, df in raw.items()}
    # Evaluate variable_setpoints sets first so the any-FP guard can short-circuit.
    order = sorted(prepared.values(), key=lambda d: 0 if d.is_vs else 1)
    _STATE.clear()
    _STATE.update(
        train_df=train_df,
        names=list(prepared.keys()),   # original order, for reporting
        order=order,
        detector=model_multi.learn(train_df) if reuse_detector else None,
    )


def _evaluate_trial(job: Tuple[Dict[str, float], str, Optional[int]]) -> CandidateResult:
    overrides, target_fault, vs_ceiling = job

    per_target: Dict[str, Confusion] = {}
    target_total = Confusion()
    therm_total = Confusion()
    vs_fp = 0
    complete = True
    regime_totals = {
        "steady": Confusion(),
        "transition": Confusion(),
        "ramp": Confusion(),
    }

    with temporary_model_constants(overrides):
        detector = _STATE["detector"]
        if detector is None:
            detector = model_multi.learn(_STATE["train_df"])

        for ds in _STATE["order"]:
            # All VS datasets are done before the first non-VS one: the guard is exact here.
            if (not ds.is_vs) and vs_ceiling is not None and vs_fp > vs_ceiling:
                complete = False
                break

            predicted = detector.alarms(ds.df)
            n = len(predicted)

            p_target = np.fromiter((target_fault in p for p in predicted), dtype=bool, count=n)
            p_therm = np.fromiter((FAULT_THERM in p for p in predicted), dtype=bool, count=n)

            tgt = confusion_from_arrays(ds.actual[target_fault], p_target)
            thm = confusion_from_arrays(ds.actual[FAULT_THERM], p_therm)
            per_target[ds.name] = tgt
            target_total.add(tgt)
            therm_total.add(thm)

            for regime_name, mask in ds.regimes.items():
                regime_totals[regime_name].add(
                    confusion_from_arrays_mask(ds.actual[target_fault], p_target, mask)
                )

            if ds.is_vs:
                p_any = np.fromiter((len(p) > 0 for p in predicted), dtype=bool, count=n)
                vs_fp += int(np.count_nonzero(~ds.actual_any & p_any))

    global_objective = 1.5 * target_total.f1 + 0.5 * target_total.recall + 0.5 * target_total.precision

    regime_scores: List[float] = []
    for rc in regime_totals.values():
        support = rc.tp + rc.fp + rc.tn + rc.fn
        if support == 0:
            continue
        regime_scores.append(1.2 * rc.f1 + 0.4 * rc.recall + 0.4 * rc.precision)

    regime_objective = (sum(regime_scores) / len(regime_scores)) if regime_scores else global_objective
    objective = 0.6 * global_objective + 0.4 * regime_objective

    return CandidateResult(
        phase="trial",
        params=dict(overrides),
        objective=objective,
        target_conf=target_total,
        per_dataset_target={n: per_target[n] for n in _STATE["names"] if n in per_target},
        guard_therm_f1=therm_total.f1,
        guard_vs_fp_any=vs_fp,
        complete=complete,
        soft_objective=objective,
        regime_objective=regime_objective,
    )


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# Search driver (main process)
# --------------------------------------------------------------------------- #
Cache = Dict[Tuple[str, Tuple[Tuple[str, float], ...]], CandidateResult]


def cache_key(target_fault: str, overrides: Dict[str, float]):
    return (target_fault, tuple(sorted(overrides.items())))


def run_trials(
    executor: Optional[ProcessPoolExecutor],
    workers: int,
    jobs: List[Tuple[Dict[str, float], str, Optional[int]]],
    label: str,
) -> List[CandidateResult]:
    n = len(jobs)
    if n == 0:
        return []
    if executor is None:
        it = map(_evaluate_trial, jobs)
    else:
        chunk = max(1, n // (workers * 8))
        it = executor.map(_evaluate_trial, jobs, chunksize=chunk)

    out: List[CandidateResult] = []
    step = max(1, n // 10)
    for i, res in enumerate(it, start=1):
        out.append(res)
        if i % step == 0 or i == n:
            print(f"  {label}: {i}/{n} trials", flush=True)
    return out


def build_trials(grid: Dict[str, Iterable[float]], fixed_overrides: Dict[str, float]) -> List[Dict[str, float]]:
    keys = list(grid.keys())
    trials = []
    for values in itertools.product(*(grid[k] for k in keys)):
        overrides = dict(fixed_overrides)
        overrides.update(zip(keys, values))
        trials.append(overrides)
    return trials


def soft_score(res: CandidateResult, therm_floor: float, varset_ceiling: int) -> float:
    """Penalized score used for exploratory ranking before hard filtering."""
    therm_shortfall = max(0.0, therm_floor - res.guard_therm_f1)
    vs_excess = max(0, res.guard_vs_fp_any - varset_ceiling)
    incomplete_penalty = 0.05 if not res.complete else 0.0
    score = res.objective - 3.0 * therm_shortfall - 0.0015 * float(vs_excess) - incomplete_penalty
    return score


def make_local_refinement_trials(
    anchors: List[Dict[str, float]],
    grid: Dict[str, Iterable[float]],
    fixed_overrides: Dict[str, float],
    neighbor_span: int,
) -> List[Dict[str, float]]:
    """Create local 1-D neighbor trials around top anchors on each tunable axis."""
    if not anchors:
        return []

    grid_lists = {k: list(v) for k, v in grid.items()}
    seen = set()
    out = []

    def add_trial(trial: Dict[str, float]) -> None:
        key = tuple(sorted(trial.items()))
        if key in seen:
            return
        seen.add(key)
        out.append(trial)

    for anchor in anchors:
        base = dict(anchor)
        add_trial(base)

        for param, values in grid_lists.items():
            current = base[param]
            try:
                idx = values.index(current)
            except ValueError:
                continue

            for delta in range(-neighbor_span, neighbor_span + 1):
                if delta == 0:
                    continue
                j = idx + delta
                if j < 0 or j >= len(values):
                    continue
                trial = dict(base)
                trial[param] = values[j]
                add_trial(trial)

    # Keep fixed_overrides unchanged in case callers pass super-sets.
    for trial in out:
        for k, v in fixed_overrides.items():
            trial[k] = v
    return out


def run_phase(
    executor: Optional[ProcessPoolExecutor],
    workers: int,
    cache: Cache,
    phase_name: str,
    target_fault: str,
    grid: Dict[str, Iterable[float]],
    fixed_overrides: Dict[str, float],
    therm_f1_guard_floor: float,
    var_setpoints_any_fp_ceiling: int,
    stage1_samples: int,
    stage2_topk: int,
    stage2_neighbor_span: int,
    stage1_varset_any_fp_ceiling: int,
    rng_seed: int,
) -> Tuple[CandidateResult, List[CandidateResult], Dict[str, int]]:
    trials = build_trials(grid, fixed_overrides)
    rng = np.random.default_rng(rng_seed)

    # Stage 1: broad exploratory sample with relaxed early-stop ceiling.
    stage1_count = min(max(1, stage1_samples), len(trials))
    if stage1_count == len(trials):
        stage1_trials = trials
    else:
        picks = rng.choice(len(trials), size=stage1_count, replace=False)
        stage1_trials = [trials[i] for i in picks]

    stage1_todo = []
    for o in stage1_trials:
        hit = cache.get(cache_key(target_fault, o))
        if hit is None or (not hit.complete and hit.guard_vs_fp_any <= stage1_varset_any_fp_ceiling):
            stage1_todo.append(o)

    print(
        f"  stage1: sampled {len(stage1_trials)}/{len(trials)} trials, "
        f"{len(stage1_trials) - len(stage1_todo)} reused, {len(stage1_todo)} to run"
    )
    jobs = [(o, target_fault, stage1_varset_any_fp_ceiling) for o in stage1_todo]
    for res in run_trials(executor, workers, jobs, f"{phase_name}/stage1"):
        cache[cache_key(target_fault, res.params)] = res

    stage1_ranked = []
    for o in stage1_trials:
        res = cache[cache_key(target_fault, o)]
        s = soft_score(res, therm_f1_guard_floor, var_setpoints_any_fp_ceiling)
        stage1_ranked.append((s, o))
    stage1_ranked.sort(key=lambda x: x[0], reverse=True)

    anchors = [overrides for _, overrides in stage1_ranked[: max(1, stage2_topk)]]

    # Stage 2: local refinement around top stage1 anchors, then strict filtering.
    stage2_trials = make_local_refinement_trials(
        anchors=anchors,
        grid=grid,
        fixed_overrides=fixed_overrides,
        neighbor_span=max(1, stage2_neighbor_span),
    )
    stage2_todo = []
    for o in stage2_trials:
        hit = cache.get(cache_key(target_fault, o))
        if hit is None or (not hit.complete and hit.guard_vs_fp_any <= var_setpoints_any_fp_ceiling):
            stage2_todo.append(o)

    print(
        f"  stage2: local refine {len(stage2_trials)} trials, "
        f"{len(stage2_trials) - len(stage2_todo)} reused, {len(stage2_todo)} to run"
    )
    jobs = [(o, target_fault, var_setpoints_any_fp_ceiling) for o in stage2_todo]
    for res in run_trials(executor, workers, jobs, f"{phase_name}/stage2"):
        cache[cache_key(target_fault, res.params)] = res

    rejection = {
        "incomplete_vs_early_stop": 0,
        "failed_therm_guard": 0,
        "failed_varset_guard": 0,
        "survived": 0,
    }
    candidates = []
    for o in stage2_trials:
        res = cache[cache_key(target_fault, o)]
        res.phase = phase_name
        res.soft_objective = soft_score(res, therm_f1_guard_floor, var_setpoints_any_fp_ceiling)

        if not res.complete:
            res.rejection_reason = "incomplete_vs_early_stop"
            rejection["incomplete_vs_early_stop"] += 1
            continue
        if res.guard_therm_f1 < therm_f1_guard_floor:
            res.rejection_reason = "failed_therm_guard"
            rejection["failed_therm_guard"] += 1
            continue
        if res.guard_vs_fp_any > var_setpoints_any_fp_ceiling:
            res.rejection_reason = "failed_varset_guard"
            rejection["failed_varset_guard"] += 1
            continue

        res.rejection_reason = "survived"
        rejection["survived"] += 1
        candidates.append(res)

    candidates.sort(key=lambda r: r.objective, reverse=True)  # stable: ties keep grid order
    if not candidates:
        raise RuntimeError(
            f"No candidate survived guards in {phase_name}. "
            "Relax guard thresholds or widen the parameter ranges."
        )
    return candidates[0], candidates, rejection


def run_phase_with_fallback(
    executor: Optional[ProcessPoolExecutor],
    workers: int,
    phase_name: str,
    target_fault: str,
    fixed_overrides: Dict[str, float],
    profile_overrides: List[Dict[str, Any]],
    cli_therm_guard_floor: float,
    cli_varset_any_fp_ceiling: int,
    base_seed: int,
) -> Tuple[CandidateResult, List[CandidateResult], str]:
    """Try tuning profiles sequentially until one yields at least one valid candidate."""
    errors = []
    cache: Cache = {}

    for profile_idx, profile in enumerate(profile_overrides):
        profile_name = str(profile["name"])
        therm_guard_floor = max(float(profile["therm_guard_floor"]), cli_therm_guard_floor)
        varset_any_fp_ceiling = min(int(profile["var_setpoints_any_fp_ceiling"]), cli_varset_any_fp_ceiling)

        print_banner(f"{phase_name}: trying profile '{profile_name}'")
        print(
            f"Guardrails in use: therm F1 >= {therm_guard_floor:.3f}, "
            f"variable_setpoints any-FP <= {varset_any_fp_ceiling}"
        )

        try:
            best, candidates, rejection = run_phase(
                executor=executor,
                workers=workers,
                cache=cache,
                phase_name=phase_name,
                target_fault=target_fault,
                grid=profile["grid"],
                fixed_overrides=fixed_overrides,
                therm_f1_guard_floor=therm_guard_floor,
                var_setpoints_any_fp_ceiling=varset_any_fp_ceiling,
                stage1_samples=int(profile.get("stage1_samples", 120)),
                stage2_topk=int(profile.get("stage2_topk", 12)),
                stage2_neighbor_span=int(profile.get("stage2_neighbor_span", 1)),
                stage1_varset_any_fp_ceiling=int(profile.get("stage1_varset_any_fp_ceiling", varset_any_fp_ceiling)),
                rng_seed=base_seed + profile_idx * 9973,
            )
            print("Rejection diagnostics:")
            print(f"- incomplete_vs_early_stop: {rejection['incomplete_vs_early_stop']}")
            print(f"- failed_therm_guard     : {rejection['failed_therm_guard']}")
            print(f"- failed_varset_guard    : {rejection['failed_varset_guard']}")
            print(f"- survived               : {rejection['survived']}")
            return best, candidates, profile_name
        except RuntimeError as exc:
            errors.append(f"- {profile_name}: {exc}")
            print(f"No survivors for profile '{profile_name}'. Switching to next profile...")

    raise RuntimeError(
        f"All fallback profiles failed for {phase_name}.\n" + "\n".join(errors)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Tune heater_power_loss and ph_offset_bias separately using parallel grid search "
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
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes. 1 runs serially in-process (useful for debugging).",
    )
    parser.add_argument(
        "--reuse-detector",
        action="store_true",
        help=(
            "EXPERIMENTAL: call model_multi.learn() once per worker instead of once per trial. "
            "Only valid if learn() does not depend on the tuned constants. Off by default; "
            "check that results match a run without it before trusting it."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stage-1 sampling and profile reproducibility.",
    )
    args = parser.parse_args()
    workers = max(1, args.workers)

    base_dir = Path(__file__).resolve().parent

    print_banner("Fault tuner starting")
    print("This script tunes two fault detectors separately:")
    print("1) heater_power_loss")
    print("2) ph_offset_bias")
    print(f"Workers: {workers}. No files are modified. Results are printed to the console.")

    # The main process also needs the data (baseline run, and the serial path).
    _init_worker(base_dir, args.reuse_detector)

    executor = None
    if workers > 1:
        executor = ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(base_dir, args.reuse_detector),
        )

    try:
        # Baseline from current model constants.
        base_heater = _evaluate_trial(({}, FAULT_HEATER, None))
        base_ph = _evaluate_trial(({}, FAULT_PH, None))

        print_banner("Baseline snapshot")
        print(f"heater_power_loss: {format_confusion_line(base_heater.target_conf)}")
        print(f"ph_offset_bias   : {format_confusion_line(base_ph.target_conf)}")

        # Phase A: heater-only tuning with automatic fallback profiles.
        best_heater, heater_candidates, heater_profile = run_phase_with_fallback(
            executor=executor,
            workers=workers,
            phase_name="heater_tuning",
            target_fault=FAULT_HEATER,
            fixed_overrides={},
            profile_overrides=TUNING_PROFILES["heater_tuning"],
            cli_therm_guard_floor=args.therm_guard_floor,
            cli_varset_any_fp_ceiling=args.varset_any_fp_ceiling,
            base_seed=args.seed,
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
            executor=executor,
            workers=workers,
            phase_name="ph_tuning",
            target_fault=FAULT_PH,
            fixed_overrides=heater_fixed,
            profile_overrides=TUNING_PROFILES["ph_tuning"],
            cli_therm_guard_floor=args.therm_guard_floor,
            cli_varset_any_fp_ceiling=args.varset_any_fp_ceiling,
            base_seed=args.seed + 12345,
        )
    finally:
        if executor is not None:
            executor.shutdown()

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