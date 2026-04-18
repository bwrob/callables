# Hardware-Accelerated Portfolio Risk Engine: QuantLib to JAX

## Overview

The goal was to design a production-grade pricing architecture capable of valuing massive, randomized portfolios of exotic fixed-income instruments (callable bonds) under Hull-White interest rate dynamics. The system needed to achieve numerical parity with the undisputed industry standard (QuantLib) while delivering orders of magnitude faster execution by leveraging modern hardware acceleration (GPU/TPU/Apple Silicon) via Google's JAX compiler.

## Repository Structure

```text
/
├── configs/
│   └── default_config.json    # JSON configuration for the pricing engine
├── src/
│   ├── config.py              # Pydantic models for configuration
│   ├── ql_engine.py          # QuantLib extraction and pricing logic
│   ├── jax_engine.py         # JAX-based Hull-White engine
│   ├── portfolio.py          # Portfolio generation utilities
│   └── utils.py              # Shared utilities (e.g., date helpers)
├── main.py                   # Orchestrator and runner
├── pyproject.toml
└── README.md
```

## How to Run

1.  **Install dependencies:**
    ```bash
    uv sync
    ```

2.  **Run the benchmark:**
    ```bash
    uv run main.py
    ```

    You can optionally provide a custom configuration file:
    ```bash
    uv run main.py configs/my_custom_config.json
    ```

## Performance & Accuracy

The engine achieves high performance by:
- **Vectorized Callability ("The Infinity Mask"):** Eliminates compiler-breaking `if` statements.
- **Global Grid & BLAS3 MatMul:** Processes tens of thousands of bonds simultaneously.
- **Micro-Discounting:** Preserves exact Present Value after grid-snapping.

Current benchmarks show significant speedups over single-threaded QuantLib (depending on hardware) while maintaining penny-perfect parity across randomized portfolios.
