#!/usr/bin/env python3
"""Run a controlled Stage 1 seed sweep and record a reproducible ranking."""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np
import torch

import capture_stage1_trajectory as trajectory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=36.0)
    parser.add_argument("--command-speed", type=float, default=0.4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--minimum-contact-rate", type=float, default=0.80)
    parser.add_argument(
        "--failure-terminations",
        action="store_true",
        help=(
            "Keep posture/contact failure checks active while removing timeout "
            "and the short training arena boundary"
        ),
    )
    parser.add_argument("seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 42])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seed values must be unique")
    if not 0.0 <= args.minimum_contact_rate <= 1.0:
        parser.error("--minimum-contact-rate must be between 0 and 1")
    return args


def rollout_args(args: argparse.Namespace, seed: int, output_dir: Path) -> argparse.Namespace:
    return argparse.Namespace(
        checkpoint=args.checkpoint,
        output_dir=output_dir,
        seed=seed,
        duration=args.duration,
        sample_interval=6.0,
        snapshot_spacing=0.62,
        command_speed=args.command_speed,
        device=args.device,
        view_name="overhead",
        azimuth=90.0,
        elevation=-89.0,
        fovy=42.0,
        width=2400,
        height=1350,
        camera_padding=1.65,
        force_rollout=True,
        no_frames=True,
        continue_after_termination=True,
        keep_failure_terminations=args.failure_terminations,
        timeline_strip=False,
    )


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = trajectory.sha256_file(args.checkpoint)

    # Import once so all seed trials use the same task registry and runtime.
    import mjlab.tasks  # noqa: F401

    rows: list[dict[str, object]] = []
    for seed in args.seeds:
        output_dir = args.output_root / f"seed_{seed}"
        output_dir.mkdir(parents=True, exist_ok=True)
        trial_args = rollout_args(args, seed, output_dir)
        arrays, metadata, raw_env = trajectory.capture_rollout(
            trial_args, checkpoint_hash
        )
        trajectory.save_rollout(
            arrays,
            metadata,
            output_dir / "rollout_states.npz",
            output_dir / "rollout_metadata.json",
            output_dir / "trajectory.csv",
        )
        contact_rate = float(metadata["any_foot_on_board_rate"])
        final_contact = bool(metadata["final_any_foot_on_board"])
        survived_full_duration = bool(
            float(metadata["actual_duration_s"]) >= args.duration - 1.0e-9
        )
        eligible = (
            contact_rate >= args.minimum_contact_rate
            and final_contact
            and (survived_full_duration or not args.failure_terminations)
        )
        termination_reason = ""
        for key, value in metadata.get("termination_log", {}).items():
            if key.startswith("Episode_Termination/") and float(value) > 0.0:
                termination_reason = key.removeprefix("Episode_Termination/")
                break
        rows.append(
            {
                "seed": seed,
                "eligible": eligible,
                "survived_full_duration": survived_full_duration,
                "actual_duration_s": metadata["actual_duration_s"],
                "termination_reason": termination_reason,
                "max_board_xy_distance_m": metadata["max_board_xy_distance_m"],
                "max_board_xy_distance_time_s": metadata[
                    "max_board_xy_distance_time_s"
                ],
                "net_board_xy_distance_m": metadata["net_board_xy_distance_m"],
                "board_xy_path_length_m": metadata["board_xy_path_length_m"],
                "any_foot_on_board_rate": contact_rate,
                "final_any_foot_on_board": final_contact,
                "output_dir": str(output_dir),
            }
        )
        raw_env.close()
        del arrays, metadata, raw_env
        gc.collect()
        torch.cuda.empty_cache()

    eligible_rows = [row for row in rows if bool(row["eligible"])]
    winner = max(
        eligible_rows if eligible_rows else rows,
        key=(
            (lambda row: (
                float(row["actual_duration_s"]),
                float(row["max_board_xy_distance_m"]),
                float(row["net_board_xy_distance_m"]),
            ))
            if args.failure_terminations
            else (lambda row: (
                float(row["max_board_xy_distance_m"]),
                float(row["net_board_xy_distance_m"]),
                float(row["board_xy_path_length_m"]),
            ))
        ),
    )
    for row in rows:
        row["selected"] = int(row["seed"]) == int(winner["seed"])
    rows.sort(key=lambda row: float(row["max_board_xy_distance_m"]), reverse=True)

    selection_metric = (
        "full-duration failure-free survival, then maximum board displacement"
        if args.failure_terminations
        else "maximum board-center XY distance from its start"
    )
    eligibility_rule = (
        f"survived {args.duration:.0f} s with posture/contact failures active; "
        f"any-foot board contact rate >= {args.minimum_contact_rate:.0%}; "
        "contact present in final state"
        if args.failure_terminations
        else (
            f"any-foot board contact rate >= {args.minimum_contact_rate:.0%} "
            "and contact present in final state"
        )
    )
    selection_provenance = {
        "tested_seeds": args.seeds,
        "selection_metric": selection_metric,
        "eligibility_rule": eligibility_rule,
        "selected_seed": int(winner["seed"]),
        "winner_met_eligibility_rule": bool(winner["eligible"]),
    }
    winner_metadata_path = Path(str(winner["output_dir"])) / "rollout_metadata.json"
    winner_metadata = json.loads(winner_metadata_path.read_text(encoding="utf-8"))
    winner_metadata["seed_selection"] = selection_provenance
    winner_metadata_path.write_text(
        json.dumps(winner_metadata, indent=2) + "\n", encoding="utf-8"
    )

    csv_path = args.output_root / "seed_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "duration_s": args.duration,
        "command_speed_mps": args.command_speed,
        "terminations_disabled": not args.failure_terminations,
        "failure_terminations_enabled": args.failure_terminations,
        "tested_seeds": args.seeds,
        "selection_metric": selection_provenance["selection_metric"],
        "eligibility_rule": selection_provenance["eligibility_rule"],
        "selected_seed": int(winner["seed"]),
        "results": rows,
    }
    json_path = args.output_root / "seed_comparison.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\nSEED SWEEP RESULTS")
    print(
        "seed eligible selected duration_s termination max_xy_m net_xy_m "
        "path_m contact_rate final_contact"
    )
    for row in rows:
        print(
            f"{int(row['seed']):4d} {str(row['eligible']):>8} "
            f"{str(row['selected']):>8} "
            f"{float(row['actual_duration_s']):10.2f} "
            f"{str(row['termination_reason'] or '-'):>20} "
            f"{float(row['max_board_xy_distance_m']):8.3f} "
            f"{float(row['net_board_xy_distance_m']):8.3f} "
            f"{float(row['board_xy_path_length_m']):7.3f} "
            f"{float(row['any_foot_on_board_rate']):12.3f} "
            f"{str(row['final_any_foot_on_board']):>13}"
        )
    print(f"selected seed: {int(winner['seed'])}")
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
