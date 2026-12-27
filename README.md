# linfer
a small project to learn more about what inference engines such as vLLM and sglang
actually do, while practicing rust and performance optimization techniques like SIMD.
Unit tests and the CLI are written with / by claude, other sections are manually coded.
# CLI
to get text output with the default `HuggingFaceTB/SmolLM2-135M` model:
```
cargo run --release "once upon a time" -n 200
```

to run with profiling enabled and to generate a flame graph
```
cargo flamegraph --profile profiling -- -n 20
open flamegraph.svg
```


# ressources
## MLP
https://www.3blue1brown.com/lessons/mlp/

## SIMD
* https://en.algorithmica.org/hpc/simd/
* https://support.arm.com/architectures/instruction-sets/intrinsics#q=%20
