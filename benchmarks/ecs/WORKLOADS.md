# Field-level SoA across complete ticks

The split layout and its bulk math reduced median tick time by **29.9%**
across 24 paired cases. It cleared the comparison threshold in 23. The
largest strategy case was inconclusive. At 65,536 entities its split
layout finished faster in four of seven runs, saving a median 4.9%.

The comparison covers eight synthetic gameplay workloads on a Linux
x86-64 host. These timings measure the ECS and simulation systems.
They exclude an application scheduler, graphics driver, draw submission,
broad-phase pair generation and contact resolution.

## Paired time saved by split fields

| Workload | 1,024 entities | 16,384 entities | 65,536 entities |
| --- | ---: | ---: | ---: |
| Light changes | 32.6% | 34.3% | 23.3% |
| Heavy changes | 11.8% | 22.7% | 12.1% |
| Arena | 29.1% | 39.1% | 25.5% |
| Projectiles | 40.3% | 41.0% | 35.8% |
| Particles | 44.8% | 45.9% | 40.1% |
| Crowd | 23.9% | 22.0% | 16.4% |
| Mostly static | 34.6% | 44.3% | 30.7% |
| Strategy | 8.7% | 14.5% | 4.9% |

[Tick timings](workloads.csv) · [Isolated systems](systems.csv) · [Per-run medians](samples.csv) · [Source](src/bin/workloads.rs)

Both worlds use the same ECS, cached dense queries, batched
ID reads, batched edits, packed optional groups, fused integration where
applicable and preallocated interleaved snapshots. Position and velocity
are two ordinary three-float components in the baseline. The split world
uses two logical components with three float columns each. It also uses
Cornerstone's SIMD-capable math. The percentages measure the combined
effect of representation and the kernels it enables. The baseline uses
optimized Rust loops over slices and allows compiler vectorization.

The [earlier row-based benchmark](README.md) interleaves the snapshot one
entity at a time. Here both paths fill contiguous spans in place. The split
path transposes four columns with SSE on x86-64, preserving the health
word bit for bit. Both layouts use the same 16-byte record. Dense changes
move common columns once per source table, and the simulation keeps
short-lived shield and timer data together in a separate packed group.
Position, velocity and collider retain separate membership.

### Where time goes

In the 16,384-entity arena, split movement took 0.301 ns per input entity
versus 1.197 for ordinary movement. Sphere testing took 0.132 versus 1.071,
and snapshot extraction took 0.418 versus 1.289. Random position reads
took 0.443 versus 0.339. In the heavy-change scene, the structural edit
pass took 3.320 versus 3.266. Read-heavy or frequently changing populations
still merit measurement before choosing a layout.

The systems sweep measures phases separately in fresh worlds. Its
`OrderedLookups` variant clusters a reusable request list by table and row
before timing. This excludes the cost of sorting. The full ticks use the
original request order. Isolated timings do not add up to whole ticks.

## Scene definitions

All entities start with position and health. Velocity is present only on
movers. A quarter have an initial status except in the particle scene.
Every tick reads target positions, integrates movers, computes a collision
result, applies damage and filtered healing, updates packed buffs, applies
membership changes or recycling, then writes the snapshot. Position reads
use deterministic target lists and reduce XYZ to a checksum as a proxy
for AI reads. Light and heavy use a strided permutation. The other scenes
use seeded pseudo-random targets. Reads and collision results are consumed
in the timed loop.

| Scene | Movers | Initial colliders | Targets per tick | Changes per tick |
| --- | ---: | ---: | ---: | --- |
| Light | 100% | 50% | 1/16 | 1/256 each for status and collider |
| Heavy | 100% | 50% | 1/16 | 1/16 each for status and collider |
| Arena | 75% | 75% | 1/16 | 1/64 each for status, collider and buff |
| Projectiles | 87.5% | 100% | 1/64 | Despawn and replace 1/128 |
| Particles | 100% | 0% | None | Despawn and replace 1/64 |
| Crowd | 75% | 75% | 1/8 | 1/32 each for status, collider and buff |
| Mostly static | 12.5% | 100% | 1/64 | 1/256 each for status and buff |
| Strategy | 25% | 50% | 1/2 | 1/32 each for status, collider and buff |

Status, collider and buff edits use disjoint sets, alternating between
insertion and removal on successive ticks. Projectiles, particles and
crowds update velocity under uniform acceleration and drag in the same
pass as movement. Light and heavy preserve the previous scalar collision
checksum. The other scenes count sphere overlaps against a query sphere.
The split kernel uses AVX and POPCNT when available and a scalar tail.

## Reproduction

Run these from the repository root. Each command prints one CSV.

```sh
cargo test --release --locked --manifest-path benchmarks/ecs/Cargo.toml --bin workloads
cargo run --release --locked --manifest-path benchmarks/ecs/Cargo.toml --bin workloads
cargo run --release --locked --manifest-path benchmarks/ecs/Cargo.toml --bin workloads -- --systems
```

Before timing, the harness compares six ticks at 1,031 entities for each
scene, including per-ID positions, velocities, health, collision results,
lookup checksums and every snapshot word. Separate tests cover the scalar
math fallback, SIMD tails and table moves.

Measurements used stable Rust 1.95.0, the default release profile, and a
single logical CPU of a shared AMD EPYC 9V74 Linux host. The timer warms
up both worlds, calibrates an equal even iteration count, and takes 12
samples in alternating order. Each process reports median nanoseconds
per input entity. The reported times are medians across seven processes
for ticks and five for systems. For each process the saving is
`100 * (1 - soa / ordinary)`. The CSV reports the median of those paired
percentages, which can differ from the ratio of the two time medians.
The 29.9% figure weights each scene and size equally. A clear tick win
requires at least 5% median savings and five faster runs out of seven.
Treat this as a practical threshold on a noisy host.
