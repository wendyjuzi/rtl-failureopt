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
    parser.add_argument("--memory-path", type=str, default=".masterrtl/failure_memory.json")
    parser.add_argument("--timing-violation-threshold", type=float, default=-0.15)
    parser.add_argument("--disable-semantic-penalty", action="store_true")
    parser.add_argument("--surrogate-backend", type=str, default="heuristic", choices=["heuristic", "rtl_timer_xgb"])
    parser.add_argument("--rtl-timer-timing-model", type=str, default="")
    parser.add_argument("--rtl-timer-area-model", type=str, default="")
    parser.add_argument("--rtl-timer-power-model", type=str, default="")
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
        memory_path=args.memory_path,
        timing_violation_threshold=args.timing_violation_threshold,
        enable_semantic_penalty=not args.disable_semantic_penalty,
        surrogate_backend=args.surrogate_backend,
        rtl_timer_timing_model=args.rtl_timer_timing_model,
        rtl_timer_area_model=args.rtl_timer_area_model,
        rtl_timer_power_model=args.rtl_timer_power_model,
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
