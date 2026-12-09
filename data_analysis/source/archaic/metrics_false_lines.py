import argparse
import ast
from typing import Dict, List

import pandas as pd

from model_multi import learn


FAULT_NAMES = [
    "therm_voltage_bias",
    "heater_power_loss",
    "ph_offset_bias",
]


def parse_fault_names(value) -> List[str]:
    """Parse one faults.last_active cell into a list of fault-name strings."""
    if isinstance(value, list):
        items = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            items = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return []
    else:
        return []

    names = []
    for item in items:
        if isinstance(item, dict):
            name = item.get("name")
            if isinstance(name, str) and name:
                names.append(name)
    return names


def detect_faults(detector, df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["predicted_faults"] = [faults for faults in detector.alarms(out)]
    return out


def print_fault_metrics_and_false_lines(actual_faults: List[List[str]], predicted_faults: List[List[str]]) -> None:
    print("=== Per-Fault Metrics + False Lines (0-based row index) ===")
    for fault in FAULT_NAMES:
        tp = fp = tn = fn = 0
        fp_lines = []
        fn_lines = []

        for idx, (actual, predicted) in enumerate(zip(actual_faults, predicted_faults)):
            is_actual = fault in actual
            is_predicted = fault in predicted

            if is_actual and is_predicted:
                tp += 1
            elif (not is_actual) and is_predicted:
                fp += 1
                fp_lines.append(idx)
            elif (not is_actual) and (not is_predicted):
                tn += 1
            else:
                fn += 1
                fn_lines.append(idx)

        print(f"\n{fault}: TP={tp}, FP={fp}, TN={tn}, FN={fn}")
        print(f"  FP lines ({len(fp_lines)}): {fp_lines}")
        print(f"  FN lines ({len(fn_lines)}): {fn_lines}")


def print_overall_metrics_and_false_lines(actual_faults: List[List[str]], predicted_faults: List[List[str]]) -> None:
    tp = fp = tn = fn = 0
    fp_lines = []
    fn_lines = []

    for idx, (actual, predicted) in enumerate(zip(actual_faults, predicted_faults)):
        has_actual = len(actual) > 0
        has_predicted = len(predicted) > 0

        if has_actual and has_predicted:
            tp += 1
        elif (not has_actual) and has_predicted:
            fp += 1
            fp_lines.append(idx)
        elif (not has_actual) and (not has_predicted):
            tn += 1
        else:
            fn += 1
            fn_lines.append(idx)

    print("\n=== Overall (Any Fault) ===")
    print(f"TP={tp}, FP={fp}, TN={tn}, FN={fn}")
    print(f"FP lines ({len(fp_lines)}): {fp_lines}")
    print(f"FN lines ({len(fn_lines)}): {fn_lines}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute confusion metrics and emit row lines that trigger FP/FN."
    )
    parser.add_argument(
        "--train",
        default="nofaults_large.csv",
        help="Fault-free training CSV used to learn the detector.",
    )
    parser.add_argument(
        "--eval",
        default="variable_setpoints_large.csv",
        help="Evaluation CSV to score and print false lines for.",
    )
    parser.add_argument(
        "--show-predictions",
        action="store_true",
        help="Print predicted_faults for every row (can be verbose).",
    )
    args = parser.parse_args()

    train_df = pd.read_csv(args.train)
    detector = learn(train_df)

    eval_df = pd.read_csv(args.eval)
    scored_df = detect_faults(detector, eval_df)

    if "faults.last_active" in scored_df.columns:
        actual_faults = [parse_fault_names(v) for v in scored_df["faults.last_active"].tolist()]
    else:
        actual_faults = [[] for _ in range(len(scored_df))]

    predicted_faults = scored_df["predicted_faults"].tolist()

    if args.show_predictions:
        print("=== Predicted Faults By Line (0-based row index) ===")
        for idx, pred in enumerate(predicted_faults):
            print(f"{idx}: {pred}")

    print_fault_metrics_and_false_lines(actual_faults, predicted_faults)
    print_overall_metrics_and_false_lines(actual_faults, predicted_faults)


if __name__ == "__main__":
    main()
