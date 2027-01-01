# Cornerstone SIMD population sweep

[Explore the interactive chart](results/index.html) · [Population CSV](results/populations.csv) · [Bevy table CSV](results/tables.csv) · [Original kernel CSV](results/before.csv) · [Unconditional broadcast experiment](results/always.csv)

AMD Ryzen 7 9800X3D, Windows x86-64, rustc 1.95.0 (LLVM 22.1.2). Each entry is the median of nine samples in **nanoseconds per point** unless indicated otherwise. Lower is better. All three explicit instruction sets were available.

## What changed

The affine transform broadcasts the twelve coefficients of the first three matrix rows once for long runs. The first experiment applied that to every length. For short spans the setup cost dominated. The current implementation uses the same SIMD width and broadcasts on demand below **24 full register groups**. This tuning choice corresponds to 96, 192 and 384 f32 points for SSE2, AVX and AVX-512 respectively, and half those counts for f64. The decision is local to each width, so a narrow tail stays cheap. The threshold is a heuristic from this machine, not a universal crossover.

The SIMD code also splits and validates coordinate slices before entering the transform and distance loops. The AVX-512 affine loop keeps its long-run broadcasts in registers. Regression tests exercise lengths immediately below, at and above all four boundaries.

| f32 points | Original auto | Always pre-broadcast | Final auto | Speed vs original |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1.628 | 3.897 | 1.535 | 1.06× |
| 16 | 0.790 | 2.470 | 0.730 | 1.08× |
| 31 | 0.859 | 2.253 | 0.742 | 1.16× |
| 32 | 0.493 | 1.246 | 0.489 | 1.01× |
| 64 | 0.302 | 0.652 | 0.282 | 1.07× |
| 128 | 0.206 | 0.368 | 0.206 | 1.00× |
| 256 | 0.169 | 0.223 | 0.169 | 1.00× |
| 512 | 0.148 | 0.165 | 0.117 | 1.26× |
| 1,024 | 0.139 | 0.118 | 0.097 | 1.44× |
| 4,096 | 0.136 | 0.092 | 0.090 | 1.51× |
| 16,384 | 0.191 | 0.099 | 0.099 | 1.93× |
| 262,147 | 0.129 | 0.126 | 0.127 | 1.01× |
| 4,194,304 | 0.320 | 0.213 | 0.308 | 1.04× |

At 16,384 f32 points, explicit SSE2 improved from 0.445 to 0.286 ns/point and beat the portable 0.320. Auto reached 0.099. At 31 points auto was slower than portable for both scaled addition and distance. At 4,194,304 points the integration results across the explicit paths were within 5% of one another. Avoid generalizing the transform speedup to every operation or CPU.

## Affine transforms by population

The width labels are caps. Each explicit path takes full groups at the widest supported width up to its cap, then smaller widths and finally individual points. Auto uses the normal public API, selecting AVX-512 on this machine when there are enough points. It runs the same kernels as the AVX-512 cap. Modest differences between these columns include measurement variation and the API call path.

### Single precision

| Points | Unvectorized | Portable | Native | SSE2 | AVX | AVX-512 | Auto |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11.072 | 11.633 | 15.271 | 11.658 | 11.609 | 11.707 | 11.926 |
| 4 | 3.973 | 3.906 | 4.761 | 3.290 | 3.290 | 3.287 | 3.116 |
| 8 | 2.747 | 2.797 | 3.145 | 1.770 | 1.646 | 1.633 | 1.535 |
| 15 | 2.173 | 1.335 | 2.385 | 1.278 | 1.208 | 1.264 | 1.300 |
| 16 | 2.127 | 1.213 | 2.385 | 1.046 | 0.838 | 0.751 | 0.730 |
| 17 | 2.138 | 1.087 | 1.104 | 1.091 | 0.946 | 0.882 | 0.891 |
| 31 | 1.845 | 0.794 | 1.263 | 0.817 | 0.766 | 0.709 | 0.742 |
| 32 | 1.839 | 0.811 | 1.265 | 0.699 | 0.558 | 0.444 | 0.489 |
| 33 | 1.844 | 0.707 | 0.598 | 0.734 | 0.607 | 0.480 | 0.521 |
| 63 | 1.692 | 0.542 | 0.653 | 0.645 | 0.498 | 0.436 | 0.438 |
| 64 | 1.681 | 0.556 | 0.665 | 0.561 | 0.376 | 0.282 | 0.282 |
| 65 | 1.691 | 0.501 | 0.366 | 0.581 | 0.394 | 0.303 | 0.301 |
| 127 | 1.613 | 0.421 | 0.385 | 0.375 | 0.340 | 0.270 | 0.273 |
| 128 | 1.615 | 0.422 | 0.394 | 0.341 | 0.291 | 0.198 | 0.206 |
| 256 | 1.580 | 0.371 | 0.241 | 0.318 | 0.162 | 0.168 | 0.169 |
| 512 | 1.555 | 0.340 | 0.174 | 0.307 | 0.151 | 0.120 | 0.117 |
| 1,024 | 1.545 | 0.326 | 0.143 | 0.290 | 0.129 | 0.098 | 0.097 |
| 4,096 | 1.543 | 0.339 | 0.105 | 0.297 | 0.142 | 0.090 | 0.090 |
| 16,384 | 1.661 | 0.320 | 0.106 | 0.286 | 0.124 | 0.099 | 0.099 |
| 65,536 | 1.596 | 0.325 | 0.128 | 0.286 | 0.140 | 0.104 | 0.103 |
| 262,147 | 1.537 | 0.321 | 0.104 | 0.289 | 0.146 | 0.129 | 0.127 |
| 1,048,576 | 1.585 | 0.324 | 0.130 | 0.295 | 0.219 | 0.214 | 0.215 |
| 4,194,304 | 1.577 | 0.355 | 0.271 | 0.331 | 0.323 | 0.327 | 0.308 |

### Double precision

| Points | Unvectorized | Portable | Native | SSE2 | AVX | AVX-512 | Auto |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10.779 | 11.560 | 14.453 | 11.609 | 11.609 | 11.597 | 11.780 |
| 4 | 4.083 | 4.089 | 4.843 | 3.445 | 3.387 | 3.436 | 3.085 |
| 8 | 2.736 | 2.222 | 3.336 | 2.249 | 1.933 | 1.439 | 1.524 |
| 16 | 2.130 | 1.336 | 1.768 | 1.508 | 1.103 | 0.977 | 0.922 |
| 31 | 1.851 | 0.996 | 0.923 | 1.164 | 0.963 | 0.852 | 0.836 |
| 32 | 1.836 | 0.962 | 0.937 | 1.079 | 0.751 | 0.556 | 0.563 |
| 64 | 1.699 | 0.779 | 0.578 | 0.702 | 0.569 | 0.432 | 0.450 |
| 128 | 1.621 | 0.692 | 0.391 | 0.625 | 0.354 | 0.329 | 0.329 |
| 256 | 1.583 | 0.681 | 0.333 | 0.614 | 0.299 | 0.240 | 0.237 |
| 512 | 1.561 | 0.655 | 0.244 | 0.579 | 0.263 | 0.204 | 0.204 |
| 1,024 | 1.548 | 0.682 | 0.200 | 0.585 | 0.282 | 0.194 | 0.193 |
| 4,096 | 1.668 | 0.663 | 0.192 | 0.584 | 0.253 | 0.195 | 0.196 |
| 16,384 | 1.796 | 0.643 | 0.251 | 0.573 | 0.266 | 0.203 | 0.204 |
| 262,147 | 1.538 | 0.651 | 0.210 | 0.580 | 0.381 | 0.319 | 0.323 |
| 4,194,304 | 1.609 | 0.714 | 0.628 | 0.686 | 0.666 | 0.662 | 0.641 |

## All kernels by range

Each cell is the median of the portable time divided by automatic dispatch time at each measured size. Each size receives equal weight. **Above 1× means auto was faster.** The last row has six widely spaced sizes, so consult the individual measurements when sizing large buffers.

| Points | Sizes | f32 affine | f32 scaled add | f32 distance² | f64 affine | f64 scaled add | f64 distance² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–15 | 15 | 1.10× | 0.94× | 0.87× | 1.10× | 0.97× | 0.89× |
| 16–31 | 16 | 1.22× | 0.99× | 0.90× | 1.27× | 1.12× | 0.97× |
| 32–63 | 32 | 1.32× | 1.11× | 0.91× | 1.52× | 1.32× | 1.12× |
| 64–128 | 65 | 1.51× | 1.33× | 1.11× | 1.89× | 1.48× | 1.40× |
| 129–512 | 48 | 2.30× | 1.64× | 1.85× | 2.97× | 1.94× | 2.20× |
| 513–4,096 | 56 | 4.04× | 1.58× | 2.73× | 3.35× | 1.57× | 1.87× |
| 8,192–4,194,304 | 6 | 2.83× | 1.10× | 1.38× | 2.35× | 1.08× | 1.20× |

## Bevy table fragmentation

The [standalone Bevy 0.20.1 experiment](../../benchmarks/ecs/src/main.rs) holds 16,384 entities constant. Dense marker combinations create actual tables. Each coordinate is a separate transparent component. The program checks the table sizes and traverses a cached contiguous query for each kernel with normal mutable change tracking. The final table can be shorter. These are **microseconds per full traversal** with automatic dispatch, including table and query overhead. World setup, archetype migration, scheduling, rendering and GPU transfers are excluded.

| Rows per table | Tables | Affine µs | Scaled add µs | Distance² µs |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2,048 | 115.80 | 126.92 | 84.67 |
| 15 | 1,093 | 76.75 | 83.40 | 51.68 |
| 16 | 1,024 | 49.74 | 60.13 | 41.47 |
| 17 | 964 | 53.88 | 64.10 | 37.75 |
| 24 | 683 | 47.01 | 53.55 | 37.25 |
| 31 | 529 | 36.02 | 44.39 | 22.69 |
| 32 | 512 | 27.70 | 31.95 | 18.54 |
| 33 | 497 | 33.72 | 36.55 | 18.31 |
| 48 | 342 | 22.64 | 23.23 | 12.84 |
| 63 | 261 | 18.24 | 22.30 | 10.49 |
| 64 | 256 | 15.13 | 18.25 | 9.08 |
| 65 | 253 | 15.65 | 21.63 | 8.84 |
| 96 | 171 | 10.71 | 14.23 | 5.91 |
| 127 | 130 | 10.32 | 12.11 | 5.93 |
| 128 | 128 | 8.85 | 12.10 | 5.24 |
| 256 | 64 | 6.64 | 7.25 | 3.59 |
| 512 | 32 | 5.31 | 5.65 | 2.83 |
| 1,024 | 16 | 4.35 | 4.72 | 2.35 |
| 4,096 | 4 | 3.77 | 3.73 | 1.87 |
| 16,384 | 1 | 3.32 | 3.32 | 1.60 |

With 512 tables of 32 rows the affine traversal took 27.70 µs, versus 3.32 µs for one table. Reducing unnecessary fragmentation can matter more than optimizing a single arithmetic kernel. This experiment measures separate traversals, not a simulated game frame.

## Reproduction

Run `pwsh -File benchmarks/run.ps1` at the Cornerstone root to generate a fresh chart and two CSVs under `target/measurements`. The isolated Bevy project has its own lockfile and needs its packages cached or accessible on first use. The math crate remains dependency-free. The original and unconditional experiment CSVs are historical controls collected with this harness before settling on the final loop.

- [Population sweep](benches/populations.rs) covers 1–128 by 1, 136–512 by 8, 576–4,096 by 64, then 8,192, 16,384, 65,536, 262,147, 1,048,576 and 4,194,304. All 238 sizes run with f32 and f64. Each of seven paths measures all three kernels.
- [Timing code](benches/support/mod.rs) rotates backend order between samples, warms once per sample, then repeats the full call floor(196,608 / population) times clamped to 1–8,192. Time includes validation, dispatch and tails. Math inputs are reset outside timing. The Bevy world persists across traversals.
- Portable calls `Backend::Scalar` with normal release optimization, including automatic SIMD. Native builds that loop with `-Ctarget-cpu=native`. Unvectorized disables LLVM loop and SLP vectorization with `-Cno-vectorize-loops -Cno-vectorize-slp`. The controls run separately and are diagnostic. The Bevy benchmark runs the five production-build paths.
- Run `cargo bench --locked --bench transforms` for the shorter layout check. At 16,384 f32 points, packing and unpacking four-wide groups separately cost 0.183 and 0.195 ns/point. Repacking each group of 16 around an individual dispatch cost 2.612 ns/point, compared with 0.580 for the direct interleaved loop. Prefer persistent columns for repeated operations.
- Inspect release code with `cargo rustc --locked -p cornerstone-math --release --lib -- --emit=asm`. Rerun on target hardware before using small timing differences as policy.
