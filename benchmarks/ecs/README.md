# ECS benchmarks

For the optimized plain and split layouts, see [full tick results](WORKLOADS.md).
The earlier comparison below preserves the original row-based extraction
workload. These CSVs predate the bulk and SIMD changes.

## Original three-library comparison

Run these from the repository root on stable Rust. The first command builds
the plain benchmark without a dependency on Cornerstone math. The second
keeps those three cases and adds a fourth world with split positions and
velocities and Cornerstone's movement kernel. The last command uses that
kernel across all three libraries.

```sh
cargo run --release --locked --manifest-path benchmarks/ecs/Cargo.toml --no-default-features --bin compare
cargo run --release --locked --manifest-path benchmarks/ecs/Cargo.toml --bin compare
cargo run --release --locked --manifest-path benchmarks/ecs/Cargo.toml --bin kernel
```

The original Bevy table sweep is still the default for `benchmarks/run.ps1`.

| File | What it measures |
| --- | --- |
| [baseline.csv](baseline.csv) | Ordinary Rust components with the math dependency disabled |
| [results.csv](results.csv) | Ordinary components and the local SoA + math variant timed together |
| [kernel.csv](kernel.csv) | All libraries providing slices to the same math kernel |
| [before.csv](before.csv) | The plain benchmark on the local library before the filter, query and spawn changes |

### Historical results

The target for the **plain baseline** was at most 20% more time per tick
than the faster of Bevy and hecs at each size and change rate. The local
ECS had the lowest median in all six comparisons on this host.

| Entities | Changes | Local before | Local baseline | Bevy ECS | hecs |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,024 | Light | 8.782 | 4.410 | 5.505 | 7.093 |
| 1,024 | Heavy | 11.041 | 8.549 | 14.420 | 16.585 |
| 16,384 | Light | 8.163 | 4.866 | 5.879 | 6.750 |
| 16,384 | Heavy | 12.875 | 10.159 | 18.038 | 18.099 |
| 65,536 | Light | 8.820 | 6.198 | 7.650 | 8.098 |
| 65,536 | Heavy | 14.946 | 11.107 | 17.037 | 18.037 |

All times are ns per input entity. The before column comes from a separate
build of the same harness against the original working tree. The other
three columns come from the no-math build. Timings varied between runs on
the shared host, so small differences deserve caution.

The biggest improvement came from resolving sparse filters once per
table and combining membership bits in groups of 64. At 16,384 entities
the filtered pass fell from 2.121 to 0.235 ns per input entity. Bevy and
hecs still finished that pass in 0.173 and 0.165 ns. The masks cost an
extra bit per indexed row and must be updated during membership changes.
At the same size, a status toggle rose from 23.464 to 25.489 ns and a
dense toggle rose from 104.476 to 116.338 ns. Both remain faster than
the other libraries. Row queries now borrow slices once per table.
Spawning uses an ordered map for the small set of registered bundles.

### Earlier results with split movement and row-based extraction

These local comparisons use the two columns timed together in the math
build at 16,384 entities. Absolute timings differ from the separate
baseline build.

| Workload | Plain | SoA + math |
| --- | ---: | ---: |
| Movement | 1.215 | 0.276 |
| Position lookup | 10.218 | 13.441 |
| Dense toggle | 104.269 | 116.466 |
| Light tick | 5.107 | 6.442 |
| Heavy tick | 9.410 | 11.020 |

Movement alone was 4.4 times as fast with split fields. Gathering single
positions and moving components between tables cost more. Across the six
tick cases, the plain layout was faster in five. Use ordinary components
as the starting point for this mix of gameplay operations. Consider split
fields for large populations that spend most of their time in bulk math.

## Workload

The baseline stores position and velocity as separate newtypes around
`[f32; 3]`. Each ECS runs the same scalar Rust function over ordinary
components using its normal row query API. Compiler optimizations are
enabled. The optional fourth world uses two `Vec3` newtypes, each stored
as three scalar columns. It calls `Vector::add_scaled` on borrowed batches.
All other systems still use row queries or entity IDs. Compare the two local
columns **within results.csv** to measure the combined cost of layout and
kernel changes under the same conditions.

Every entity starts with position, velocity and health. Half also have a
collider and one quarter have a status. Bevy ECS 0.20.1 and the local ECS
use sparse status components. hecs 0.11.4 stores them in archetypes.
Bevy uses cached query states and its usual change tracking. The local ECS
and hecs create queries inside the measured loops.

A tick runs these operations in order.

1. Read positions by ID for one sixteenth of the population.
2. Move all entities and accumulate a squared-distance checksum for colliders.
3. Update health and the status counter for affected entities. Heal entities
   with a collider and without a status.
4. Add statuses and colliders on disjoint sets, removing them on the following
   tick. The light case changes 2 in 256 entities and the heavy case 2 in 16.
5. Extract positions and health to a reused snapshot vector.

Before timing, each backend checks four ticks against a scalar reference,
including individual ID reads, the extracted state and the collision sum.
The same check runs under `cargo test --release --manifest-path benchmarks/ecs/Cargo.toml --bin compare`.

## Reading the numbers

Values are nanoseconds per input entity. Lower is faster. Tick and query
rows use the full population, including nonmatches. The lookup pass reads
each position in a repeatable permutation. Each toggle measures an insert
and immediate removal per selected entity. The spawn/despawn pass creates
an extra population, then despawns it in insertion order, and reports time
per pair. The movement-only layout sweep uses 16,384 entities divided
evenly among 1, 64 and 512 dense tables using marker components.

The separate kernel control uses Bevy contiguous queries and hecs
archetype columns over six scalar components. The local ECS supplies the
same six slices from two logical components. The harness verifies nonempty
table counts. This control measures the cost of feeding the same kernel.

## Measurement

The CSVs contain medians across five runs on one logical CPU of an AMD
EPYC 9V74 Linux x86-64 cloud host, using Rust 1.95.0 and Cargo's standard
release profile. Each run warms up and calibrates per workload, then times
12 samples, rotating the library order. Each backend executes the same
even number of iterations per sample, targeting about 4 ms on average.
Setup, validation and initial population are outside the timers. Results
can vary with host scheduling, CPU and compiler. These are single-threaded
simulation workloads without rendering or an application scheduler.
