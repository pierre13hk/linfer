# linfer
a small project to learn more about what inference engines such as vLLM and sglang
actually do, while practicing rust and performance optimization techniques like SIMD.
Unit tests and the CLI are written with / by claude, other sections are manually coded.

# requirements
* an arm mac
* rust

# CLI
to get text output:
```
cargo run --release "once upon a time" --model HuggingFaceTB/SmolLM2-360M -n 200
```

to run with profiling enabled and to generate a flame graph
```
cargo flamegraph --profile profiling -- -n 20
open flamegraph.svg
```

Cli options include:
* `-n`: the number of output tokens
* `--model`: the model in the SmolLM2 to run
* `-h`: help

# ressources
## MLP
https://www.3blue1brown.com/lessons/mlp/

## SIMD
* https://en.algorithmica.org/hpc/simd/
* https://support.arm.com/architectures/instruction-sets/intrinsics#q=%20
