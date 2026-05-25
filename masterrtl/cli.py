from __future__ import annotations

import argparse

from .engine import EngineConfig, MasterRTLEngine

DEFAULT_VERILOG = """\
module demo(input clk, input rst_n, input [31:0] a, input [31:0] b, output reg [31:0] y);
  wire [31:0] s;
  assign s = a + b;
  always @(posedge clk) begin
    if (!rst_n) begin
      y = 0;
    end else begin
      if (a[0]) begin
        y = s;
      end
    end
  end
endmodule
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MasterRTL prototype CLI")
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--rollout-depth", type=int, default=3)
    parser.add_argument("--mcts-exploration", type=float, default=1.2)
    parser.add_argument(
        "--mcts-rollout-policy",
        type=str,
        default="greedy",
        choices=["greedy", "random"],
    )
    parser.add_argument("--mcts-rollout-branching", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory-path", type=str, default=".masterrtl/failure_memory.json")
    parser.add_argument("--timing-violation-threshold", type=float, default=-0.15)
    parser.add_argument("--surrogate-backend", type=str, default="heuristic", choices=["heuristic", "rtl_timer_xgb"])
    parser.add_argument("--rtl-timer-timing-model", type=str, default="")
    parser.add_argument("--rtl-timer-area-model", type=str, default="")
    parser.add_argument("--rtl-timer-power-model", type=str, default="")
    parser.add_argument("--enable-yosys-calibration", action="store_true")
    parser.add_argument("--yosys-sample-every", type=int, default=50)
    parser.add_argument("--yosys-max-samples", type=int, default=40)
    parser.add_argument("--yosys-bin", type=str, default="yosys")
    parser.add_argument("--yosys-target-logic-levels", type=int, default=35)
    parser.add_argument(
        "--policy-mode",
        type=str,
        default="single",
        choices=["single", "multi_agent", "hdlforge_baseline"],
    )
    parser.add_argument("--input", type=str, default="")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.input:
        with open(args.input, "r", encoding="utf-8") as f:
            verilog_code = f.read()
    else:
        verilog_code = DEFAULT_VERILOG

    config = EngineConfig(
        iterations=args.iterations,
        rollout_depth=args.rollout_depth,
        mcts_exploration=args.mcts_exploration,
        mcts_rollout_policy=args.mcts_rollout_policy,
        mcts_rollout_branching=max(1, args.mcts_rollout_branching),
        memory_path=args.memory_path,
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
        policy_mode=args.policy_mode,
        random_seed=args.seed,
    )
    engine = MasterRTLEngine(config=config)
    result = engine.optimize(verilog_code)

    print("=== MasterRTL Optimization Result ===")
    print(f"best_reward   : {result.best_reward:.4f}")
    print(f"best_action   : {result.best_action}")
    print(f"explored_nodes: {result.explored_nodes}")
    print(f"stored_patterns: {', '.join(result.stored_fail_patterns) or '(none)'}")
    print("\n--- Best Verilog ---")
    print(result.best_code)


if __name__ == "__main__":
    main()
