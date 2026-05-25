from __future__ import annotations

import argparse
import csv
from datetime import datetime
import statistics
from dataclasses import dataclass
from pathlib import Path

from .cli import DEFAULT_VERILOG
from .engine import EngineConfig, MasterRTLEngine


@dataclass(frozen=True)
class RunRecord:
    mode: str
    seed: int
    iterations: int
    rollout_depth: int
    best_reward: float
    best_action: str
    explored_nodes: int


def _parse_csv_ints(value: str) -> list[int]:
    out: list[int] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        out.append(int(token))
    return out


def _parse_csv_strs(value: str) -> list[str]:
    out: list[str] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        out.append(token)
    return out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Seed sweep with mean/std summary")
    parser.add_argument("--policy-modes", type=str, default="single,hdlforge_baseline")
    parser.add_argument("--seeds", type=str, default="")
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--iterations-list", type=str, default="")
    parser.add_argument("--rollout-depth", type=int, default=3)
    parser.add_argument("--mcts-exploration", type=float, default=1.2)
    parser.add_argument(
        "--mcts-rollout-policy",
        type=str,
        default="greedy",
        choices=["greedy", "random"],
    )
    parser.add_argument("--mcts-rollout-branching", type=int, default=3)
    parser.add_argument("--input", type=str, default="")
    parser.add_argument("--memory-root", type=str, default=".masterrtl/seed_sweep")
    parser.add_argument("--output-csv", type=str, default="")
    parser.add_argument("--output-report-md", type=str, default="")
    parser.add_argument("--timing-violation-threshold", type=float, default=-0.15)
    parser.add_argument(
        "--surrogate-backend",
        type=str,
        default="heuristic",
        choices=["heuristic", "rtl_timer_xgb"],
    )
    parser.add_argument("--rtl-timer-timing-model", type=str, default="")
    parser.add_argument("--rtl-timer-area-model", type=str, default="")
    parser.add_argument("--rtl-timer-power-model", type=str, default="")
    parser.add_argument("--enable-yosys-calibration", action="store_true")
    parser.add_argument("--yosys-sample-every", type=int, default=50)
    parser.add_argument("--yosys-max-samples", type=int, default=40)
    parser.add_argument("--yosys-bin", type=str, default="yosys")
    parser.add_argument("--yosys-target-logic-levels", type=int, default=35)
    return parser


def _std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return statistics.stdev(values)


def _summarize(records: list[RunRecord]) -> dict[str, dict[str, float]]:
    by_mode: dict[str, list[RunRecord]] = {}
    for r in records:
        by_mode.setdefault(r.mode, []).append(r)
    summary: dict[str, dict[str, float]] = {}
    for mode, items in by_mode.items():
        rewards = [x.best_reward for x in items]
        root_count = sum(1 for x in items if x.best_action == "root")
        summary[mode] = {
            "n": float(len(items)),
            "reward_mean": statistics.mean(rewards) if rewards else float("nan"),
            "reward_std": _std(rewards),
            "reward_best": max(rewards) if rewards else float("nan"),
            "reward_worst": min(rewards) if rewards else float("nan"),
            "root_rate": root_count / max(1, len(items)),
        }
    return summary


def _summarize_with_iterations(
    records: list[RunRecord],
) -> dict[tuple[int, str], dict[str, float]]:
    by_bucket: dict[tuple[int, str], list[RunRecord]] = {}
    for r in records:
        by_bucket.setdefault((r.iterations, r.mode), []).append(r)
    summary: dict[tuple[int, str], dict[str, float]] = {}
    for key, items in by_bucket.items():
        rewards = [x.best_reward for x in items]
        root_count = sum(1 for x in items if x.best_action == "root")
        summary[key] = {
            "n": float(len(items)),
            "reward_mean": statistics.mean(rewards) if rewards else float("nan"),
            "reward_std": _std(rewards),
            "reward_best": max(rewards) if rewards else float("nan"),
            "reward_worst": min(rewards) if rewards else float("nan"),
            "root_rate": root_count / max(1, len(items)),
        }
    return summary


def _write_csv_outputs(
    records: list[RunRecord],
    summary: dict[str, dict[str, float]],
    modes: list[str],
    output_csv: str,
    summary_by_iter: dict[tuple[int, str], dict[str, float]] | None = None,
    iterations_list: list[int] | None = None,
) -> tuple[Path, Path]:
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    runs_path = out_path
    summary_path = out_path.with_name(f"{out_path.stem}.summary{out_path.suffix or '.csv'}")

    with runs_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "mode",
                "seed",
                "iterations",
                "rollout_depth",
                "best_reward",
                "best_action",
                "explored_nodes",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r.mode,
                    r.seed,
                    r.iterations,
                    r.rollout_depth,
                    f"{r.best_reward:.6f}",
                    r.best_action,
                    r.explored_nodes,
                ]
            )

    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        has_multi_budget = bool(iterations_list and len(iterations_list) > 1 and summary_by_iter)
        if has_multi_budget:
            writer.writerow(
                [
                    "iterations",
                    "mode",
                    "n",
                    "reward_mean",
                    "reward_std",
                    "reward_best",
                    "reward_worst",
                    "root_rate",
                ]
            )
            for iters in iterations_list or []:
                for mode in modes:
                    s = summary_by_iter.get((iters, mode), {}) if summary_by_iter else {}
                    if not s:
                        continue
                    writer.writerow(
                        [
                            iters,
                            mode,
                            int(s["n"]),
                            f"{s['reward_mean']:.6f}",
                            f"{s['reward_std']:.6f}",
                            f"{s['reward_best']:.6f}",
                            f"{s['reward_worst']:.6f}",
                            f"{s['root_rate']:.6f}",
                        ]
                    )
        else:
            writer.writerow(
                [
                    "mode",
                    "n",
                    "reward_mean",
                    "reward_std",
                    "reward_best",
                    "reward_worst",
                    "root_rate",
                ]
            )
            for mode in modes:
                s = summary.get(mode)
                if s is None:
                    continue
                writer.writerow(
                    [
                        mode,
                        int(s["n"]),
                        f"{s['reward_mean']:.6f}",
                        f"{s['reward_std']:.6f}",
                        f"{s['reward_best']:.6f}",
                        f"{s['reward_worst']:.6f}",
                        f"{s['root_rate']:.6f}",
                    ]
                )
    return runs_path, summary_path


def _write_markdown_report(
    output_path: str,
    records: list[RunRecord],
    modes: list[str],
    seeds: list[int],
    iterations_list: list[int],
    summary: dict[str, dict[str, float]],
    summary_by_iter: dict[tuple[int, str], dict[str, float]] | None = None,
) -> Path:
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    has_multi_budget = len(iterations_list) > 1 and summary_by_iter is not None

    lines: list[str] = []
    lines.append("# Seed Sweep Report")
    lines.append("")
    lines.append(f"- Generated: {datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"- Policy modes: {', '.join(modes)}")
    lines.append(f"- Seeds: {', '.join(str(x) for x in seeds)}")
    lines.append(f"- Iterations: {', '.join(str(x) for x in iterations_list)}")
    lines.append("")
    lines.append("## Overall Summary")
    lines.append("")
    lines.append("| mode | n | reward_mean | reward_std | reward_best | reward_worst | root_rate |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for mode in modes:
        s = summary.get(mode)
        if s is None:
            continue
        lines.append(
            f"| {mode} | {int(s['n'])} | {s['reward_mean']:.6f} | {s['reward_std']:.6f} | "
            f"{s['reward_best']:.6f} | {s['reward_worst']:.6f} | {s['root_rate']:.6f} |"
        )

    if "single" in modes and "hdlforge_baseline" in modes:
        s_base = summary.get("single")
        s_hdl = summary.get("hdlforge_baseline")
        if s_base and s_hdl:
            delta = s_hdl["reward_mean"] - s_base["reward_mean"]
            rel = (delta / abs(s_base["reward_mean"]) * 100.0) if s_base["reward_mean"] != 0 else 0.0
            lines.append("")
            lines.append(
                f"Overall delta (`hdlforge_baseline - single`): **{delta:.6f}** "
                f"({rel:.2f}% relative to |single mean|)."
            )

    if has_multi_budget:
        lines.append("")
        lines.append("## By Budget")
        lines.append("")
        lines.append("| iterations | mode | n | reward_mean | reward_std | reward_best | reward_worst | root_rate |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
        for iters in iterations_list:
            for mode in modes:
                s = summary_by_iter.get((iters, mode), {}) if summary_by_iter else {}
                if not s:
                    continue
                lines.append(
                    f"| {iters} | {mode} | {int(s['n'])} | {s['reward_mean']:.6f} | {s['reward_std']:.6f} | "
                    f"{s['reward_best']:.6f} | {s['reward_worst']:.6f} | {s['root_rate']:.6f} |"
                )
            if "single" in modes and "hdlforge_baseline" in modes and summary_by_iter is not None:
                s_base = summary_by_iter.get((iters, "single"))
                s_hdl = summary_by_iter.get((iters, "hdlforge_baseline"))
                if s_base and s_hdl:
                    delta = s_hdl["reward_mean"] - s_base["reward_mean"]
                    rel = (delta / abs(s_base["reward_mean"]) * 100.0) if s_base["reward_mean"] != 0 else 0.0
                    lines.append(
                        f"| {iters} | delta(hdlforge-single) | - | {delta:.6f} | - | - | - | {rel:.2f}% rel |"
                    )

    lines.append("")
    lines.append(f"Total runs: {len(records)}")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    args = _build_parser().parse_args()
    modes = _parse_csv_strs(args.policy_modes)
    if not modes:
        raise SystemExit("No policy modes provided.")

    if args.seeds.strip():
        seeds = _parse_csv_ints(args.seeds)
    else:
        seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))
    if not seeds:
        raise SystemExit("No seeds provided.")
    if args.iterations_list.strip():
        iterations_list = _parse_csv_ints(args.iterations_list)
    else:
        iterations_list = [args.iterations]
    if not iterations_list:
        raise SystemExit("No iterations provided.")

    if args.input:
        verilog_code = Path(args.input).read_text(encoding="utf-8")
    else:
        verilog_code = DEFAULT_VERILOG

    memory_root = Path(args.memory_root)
    memory_root.mkdir(parents=True, exist_ok=True)

    records: list[RunRecord] = []
    for iters in iterations_list:
        for mode in modes:
            for seed in seeds:
                memory_path = memory_root / f"failure_memory.{mode}.iter{iters}.seed{seed}.json"
                if memory_path.exists():
                    memory_path.unlink()
                config = EngineConfig(
                    iterations=iters,
                    rollout_depth=args.rollout_depth,
                    mcts_exploration=args.mcts_exploration,
                    mcts_rollout_policy=args.mcts_rollout_policy,
                    mcts_rollout_branching=max(1, args.mcts_rollout_branching),
                    random_seed=seed,
                    memory_path=str(memory_path),
                    timing_violation_threshold=args.timing_violation_threshold,
                    enable_semantic_penalty=False,
                    semantic_penalty_scale=0.0,
                    surrogate_backend=args.surrogate_backend,
                    rtl_timer_timing_model=args.rtl_timer_timing_model,
                    rtl_timer_area_model=args.rtl_timer_area_model,
                    rtl_timer_power_model=args.rtl_timer_power_model,
                    enable_yosys_calibration=args.enable_yosys_calibration,
                    yosys_sample_every=args.yosys_sample_every,
                    yosys_max_samples=args.yosys_max_samples,
                    yosys_bin=args.yosys_bin,
                    yosys_target_logic_levels=args.yosys_target_logic_levels,
                    policy_mode=mode,
                )
                engine = MasterRTLEngine(config=config)
                result = engine.optimize(verilog_code)
                records.append(
                    RunRecord(
                        mode=mode,
                        seed=seed,
                        iterations=iters,
                        rollout_depth=args.rollout_depth,
                        best_reward=result.best_reward,
                        best_action=result.best_action,
                        explored_nodes=result.explored_nodes,
                    )
                )
                print(
                    f"[run] iterations={iters} mode={mode} seed={seed} reward={result.best_reward:.4f} "
                    f"action={result.best_action} nodes={result.explored_nodes}"
                )

    summary = _summarize(records)
    summary_by_iter = _summarize_with_iterations(records) if len(iterations_list) > 1 else None
    print("\n=== Seed Sweep Summary ===")
    if len(iterations_list) > 1 and summary_by_iter is not None:
        print("iterations,mode,n,reward_mean,reward_std,reward_best,reward_worst,root_rate")
        for iters in iterations_list:
            for mode in modes:
                s = summary_by_iter.get((iters, mode))
                if s is None:
                    continue
                print(
                    f"{iters},{mode},{int(s['n'])},{s['reward_mean']:.4f},{s['reward_std']:.4f},"
                    f"{s['reward_best']:.4f},{s['reward_worst']:.4f},{s['root_rate']:.4f}"
                )
    else:
        print("mode,n,reward_mean,reward_std,reward_best,reward_worst,root_rate")
        for mode in modes:
            s = summary.get(mode)
            if s is None:
                continue
            print(
                f"{mode},{int(s['n'])},{s['reward_mean']:.4f},{s['reward_std']:.4f},"
                f"{s['reward_best']:.4f},{s['reward_worst']:.4f},{s['root_rate']:.4f}"
            )

    if args.output_csv.strip():
        runs_path, summary_path = _write_csv_outputs(
            records,
            summary,
            modes,
            args.output_csv,
            summary_by_iter=summary_by_iter,
            iterations_list=iterations_list,
        )
        print(f"\nSaved run CSV    : {runs_path}")
        print(f"Saved summary CSV: {summary_path}")

    if args.output_report_md.strip():
        report_path = _write_markdown_report(
            args.output_report_md,
            records,
            modes,
            seeds,
            iterations_list,
            summary,
            summary_by_iter=summary_by_iter,
        )
        print(f"Saved report MD  : {report_path}")


if __name__ == "__main__":
    main()
