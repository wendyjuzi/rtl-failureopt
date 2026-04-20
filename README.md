# FailureOpt Prototype (MasterRTL-style Search Loop)

This repository contains a minimal runnable prototype that implements your idea:

- Treat RTL generation as **constrained combinational optimization**.
- Use a fast **Verilog -> SOG -> Surrogate** evaluator (mocked with static features).
- Run **MCTS** with an LLM-like policy generator.
- Keep a persistent **failure memory** to hard-prune known bad patterns.
- Apply **semantic penalties** and **critical-path failure feedback** for better MCTS guidance.
- Use **AST-node targeted repair mutations** to recover from repeated bad branches.
- Support a **rtl-timer style surrogate backend** (`heuristic` or `rtl_timer_xgb`).

## Quick start

```powershell
python -m masterrtl.cli --iterations 120 --rollout-depth 3
```

Optional:

```powershell
python -m masterrtl.cli --input your_design.v --timing-violation-threshold -0.12 --disable-semantic-penalty
```

Use rtl-timer backend:

```powershell
python -m masterrtl.cli --surrogate-backend rtl_timer_xgb --rtl-timer-timing-model path\\to\\timing.json --rtl-timer-area-model path\\to\\area.json
```

## Project structure

- `masterrtl/sog.py`: Verilog to simple operator graph + feature extraction.
- `masterrtl/surrogate.py`: fast PPA surrogate prediction (WNS/area).
- `masterrtl/failure_memory.py`: failure pattern extraction + persistent storage.
- `masterrtl/policy.py`: LLM-policy mock action generator and rewriter.
- `masterrtl/mcts.py`: MCTS loop (selection/expansion/simulation/backprop).
- `masterrtl/ast_utils.py`: pyverilog AST analysis + pattern localization.
- `masterrtl/engine.py`: top-level optimization engine.
- `masterrtl/cli.py`: runnable demo.

## Notes

- This is a research prototype, not a sign-off flow.
- You can later replace the mock policy and surrogate with real models.
