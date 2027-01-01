# Cornerstone technical plan

Cornerstone is a Rust engine and Vulkan renderer for a third-person action RPG. The first playable target is one small room with a follow camera, collision, a dodge, one attack, one enemy, and a restart. A separate procedural terrain scene exercises the renderer with a repeatable camera path, animated parent-child transforms, shared materials, and indexed geometry. Both scenes run through the same engine.

## Stack and first target

| Area | Choice |
| --- | --- |
| Toolchain | Stable Rust, edition 2024, Cargo workspace, and a committed lockfile. Record the exact Rust toolchain after the first clean dependency build. |
| Renderer | `vulkano` 0.35.2 with Vulkan 1.3 and dynamic rendering. Use `vulkano-shaders` 0.35.0 for GLSL-to-SPIR-V and generated shader interfaces. |
| Window and input | `winit` 0.30. Use `ApplicationHandler` and the supported `raw-window-handle` 0.6 path into Vulkano. |
| Engine ECS | `sparsey` 0.13.4 for entities, sparse sets, grouped storage and queries. Cornerstone runs the simulation and owns the application loop. |
| First supported target | Windows x86-64 on a Vulkan-capable desktop. Keep scalar math and headless simulation portable. Qualify Linux after the first Windows demo. |

These crate versions are starting pins. The first implementation should resolve them together on stable Rust, record the lockfile and toolchain, and document the shader compiler and Vulkan validation dependencies from a clean build. A headless Cargo build and a GPU launch are distinct checks. [Vulkano 0.35.2](https://docs.rs/vulkano/latest/vulkano/) · [Vulkano shader tooling](https://docs.rs/vulkano-shaders/latest/vulkano_shaders/) · [winit application lifecycle](https://docs.rs/winit/latest/winit/application/trait.ApplicationHandler.html) · [Sparsey grouped storage](https://github.com/LechintanTudor/sparsey#great-performance-with-grouped-storages)

## What to carry forward

| Source | Cornerstone design |
| --- | --- |
| Fdnany engine | Preserve the scene hierarchy and resolve parent transforms before children. Keep a CPU-side asset preparation stage and an explicit GPU upload stage. |
| Fdnany renderer | Preserve the idea behind its render matrix. Keep renderable membership in the scene and derive a visible draw list for each view and pass. Keep camera, material, and object data at their respective update frequencies. Retain axis and transform debug drawing. |
| JARPG engine | Carry forward fixed-size typed math and the typed frame handoff between gameplay and drawing. |
| JARPG renderer | Use shared geometry buffers with mesh ranges. Keep GPU work and resource reuse tied to explicit completion. Reuse the ideas from the legacy Vulkan harness through Vulkano's resource APIs. |

[Fdnany render matrix](../Fdnany/JEngine/JEngineLib/World.cpp) · [Fdnany asset staging](../Fdnany/JEngine/JEngineLib/ResourceManagement.cpp) · [JARPG frame handoff](../jarpg/jgl/include/jgl/frame_data.hpp) · [JARPG buffer views](../jarpg/core_old/include/graphics/buffer.h)

## 1. Math and numerical storage

Cornerstone carries forward [JARPG's nested vectors](../jarpg/jgl/include/jgl/math.hpp) and [typed fixtures](../jarpg/jgl/test/math.cpp). The math crate is dependency-free. It keeps geometry dimensions fixed at compile time, tracks the number of entities at runtime, and chooses SIMD width at execution time. The first implementation targets stable Rust 1.95.0 on Windows x86-64.

### One vector representation

[Vector](crates/math/src/vector.rs) is a transparent wrapper over an array. [Matrix](crates/math/src/matrix.rs) is an alias for a nested vector. [Vector::pack](crates/math/src/batch.rs) produces that same representation from a fixed array of points. A caller chooses the interpretation by naming the operation. Equal shapes are deliberately interchangeable, so use domain types at engine boundaries where confusing a transform and four points would be harmful.

| Rust spelling | Meaning |
| --- | --- |
| `Vector<T, D>` | One D-dimensional value |
| `Matrix<T, R, C>` | R rows of C coefficients, stored as `Vector<Vector<T, C>, R>` |
| `Vector<Vector<T, L>, D>` | D rows of L coordinates, one column per point |
| `Vector<Vec<T>, D>` | D owned, growable columns |
| `Columns<'a, T, D>` or `ColumnsMut<'a, T, D>` | D borrowed slices, stored as `Vector<&'a [T], D>` or `Vector<&'a mut [T], D>` |
| `UnitQuat<T>` | A checked quaternion with private coefficients. `Quat<T>` remains a shorthand. |

Use named arithmetic throughout. `add`, `sub`, `scale` and `mul_elements` act on values. `dot` reduces the outer dimension, so two packed inputs produce one result per lane. `mul_vector` and `matmul` perform linear algebra with compile-time inner dimension checks. For example, a 2×3 matrix can map L packed 3D points directly to L packed 2D points. Fixed `pack` and `unpack` use the same const transpose. Keep `to_shader_columns` explicit at the GPU boundary. Constructors that previously used the tuple struct spelling `Matrix([...])` use `Matrix::from_rows([...])` or `Matrix::from([...])`.

Keep comparisons, normalization and trigonometry off the basic arithmetic trait. Preserve scalar overflow semantics and use `Wrapping` for modular integer fixtures. Keep normalized rotation construction checked. If we later batch normalization, report validity per lane.

### Full SoA and SIMD

Keep one uninterrupted column per coordinate within each owned population or grouped ECS query. Borrow the columns in place, check all lengths before writing, and use caller-owned output buffers. No temporary population, fixed storage block size or mandatory per-tick transpose is needed. Interleaved points remain useful at import and gameplay boundaries. Use the direct affine loop for these, since repeatedly packing and dispatching tiny groups adds overhead.

```rust
use cornerstone_math::{Mat4, Vec3, Vector};

let mut position: Vector<Vec<f32>, 3> = Vector([vec![0., 1.], vec![1., 2.], vec![2., 3.]]);
let velocity = Vector([vec![2., 2.], vec![0., 0.], vec![1., 1.]]);
position.columns_mut().add_scaled(velocity.columns(), 0.5);
Mat4::translation(Vec3::Y).transform_points_soa(position.columns_mut());
let mut distance_sq = [0.; 2];
position.columns().distance_squared_into(Vec3::ZERO, &mut distance_sq);
```

The [population API](crates/math/src/columns.rs) accelerates three 3D kernels for both float precisions. These are an affine point transform, scaled addition for integration and squared distance to a common origin. [The backend](crates/math/src/simd.rs) shares each intrinsic loop across widths and precisions. Cache runtime detection and choose the widest available implementation that fits the remaining data. A request for a specific backend sets an upper bound and rejects unavailable features. The portable Rust loop remains eligible for compiler vectorization.

| Maximum backend | f32 lanes | f64 lanes |
| --- | ---: | ---: |
| AVX-512F | 16 | 8 |
| AVX | 8 | 4 |
| SSE2 | 4 | 2 |
| Portable | 1 | 1 |

For 31 single-precision points on an AVX-512 machine, process 16, 8, 4 and three individual points. For one shader matrix a four-register shuffle suffices. Keep unaligned access, instruction guards and unsafe code local to the backend. Other targets and builds without the default `simd` feature use portable Rust. Future integer and ARM specializations must check the features of the actual instructions they use. [Rust architecture intrinsics](https://doc.rust-lang.org/std/arch/)

### Conventions and validation

Use a right-handed, Y-up world and camera forward −Z. Matrices store rows and act on column vectors. Compose hierarchies with `parent.matmul(local)`. Apply scale, rotation and translation in that order. Use a positive-height Vulkan viewport with Y flipped in the projection. Reversed depth maps near to 1 and far to 0, with optional infinite far, a zero clear and greater-or-equal comparison. Verify shader matrix order, layout and winding at the render boundary.

Preserve the [typed tables](crates/math/tests/fixtures.rs), [geometric invariants](crates/math/tests/geometry.rs), [bitwise shader and layout tests](crates/math/tests/layout.rs) and compile-fail dimension check. [Population tests](crates/math/tests/populations.rs) compare each available backend with independent scalar formulas on seeded inputs, skewed slice offsets, partial groups and empty ranges. Verify invalid lengths before writes, sentinel regions, non-finite isolation and nested matrix products.

Run `cargo test --workspace --locked` in debug and release with and without `--no-default-features`. Run `cargo bench --bench transforms --locked` in isolation and inspect generated assembly with `cargo rustc -p cornerstone-math --release --lib -- --emit=asm`. Record CPU, compiler, input counts and time per point, including interleaved conversion cost separately. See [the measured baseline](crates/math/BENCHMARKS.md). Recheck the backend policy on target hardware before specializing for small populations or memory bandwidth.

## 2. Workspace and frame boundary

| Crate | Responsibility |
| --- | --- |
| `cornerstone-math` | Nested vector math, full SoA columns, SIMD dispatch, fixtures and benchmarks. |
| `cornerstone-frame` | API-neutral snapshots, typed mesh/material handles, cameras, lights, bounds, and debug primitives. Depends on math. |
| `cornerstone-engine` | Sparsey world, storage layout, fixed update loop, hierarchy, input actions, assets in CPU form, movement, and combat rules. Depends on math and frame. |
| `cornerstone-render` | Vulkano device, presentation, GPU resources, draw extraction from snapshots, and command recording. Depends on math and frame. |
| `cornerstone-app` | winit application lifecycle, wiring, and the terrain and combat demo mode selection. Owns the event loop. |

The loop is **winit events → fixed simulation steps → owned render snapshot → Vulkano recording and presentation**. Start with one coordinating thread and small worker tasks for CPU file reads or decoding. The renderer gets typed asset handles and immutable frame data. Simulation owns gameplay state. Each window redraw can render the latest snapshot even when no simulation tick runs. GPU work stays asynchronous from the host through submission completion tracking.

### Position and velocity storage

Use full SoA for every simulated position and velocity, including the player, enemies, projectiles and particles. Store each as three private scalar columns (`X`, `Y`, `Z` for position and `Vx`, `Vy`, `Vz` for velocity). Create and remove each triple as one logical unit. Defer a separate `Vec3` component layout.

Gameplay code can read or write a single `Vec3` through an accessor. For example, enemy AI can read a target position and write a desired velocity. Bulk systems borrow the same columns directly when the query guarantees matching entity order. Other queries use per-entity access. Profiling can guide which queries to optimize without changing how entities store coordinates.

### Sparsey storage and queries

Use [Sparsey 0.13.4](https://docs.rs/sparsey/0.13.4/sparsey/) in `cornerstone-engine`. Keep ECS types out of math, frame and renderer APIs. Sparsey owns versioned entity IDs, component storage, queries and group maintenance. Cornerstone owns the fixed update order, shared simulation state, hierarchy rules and deferred structural changes.

**Separate composition from grouping.** Register every component type used by the scene, including the six coordinate types even in the ungrouped benchmark. Each component has its own dense array and a sparse index by entity. An enemy can gain `Poison`, lose `Stunned` or change AI state without splitting the movement arrays. A group keeps the entities with all its components in the same order at the front of each participating array. Joining or leaving a group can reorder rows. Store entity IDs across updates and borrow fresh views for each pass.

**Start with two nested groups.** Keep the [group layout](https://github.com/LechintanTudor/sparsey/blob/ab83dd5e973811fcdb8fd88d1fb168b84125edbe/src/component/group_layout.rs) in one engine function. Apply it during world construction before spawning entities.

```rust
fn movement_layout() -> sparsey::component::GroupLayout {
    let mut layout = sparsey::component::GroupLayout::default();
    layout.add_group::<(X, Y, Z)>();
    layout.add_group::<(X, Y, Z, Vx, Vy, Vz)>();
    layout
}
```

| Query | Initial access path |
| --- | --- |
| Position | Three matching slices for all positioned entities, including stationary objects |
| Position and velocity | Six matching slices for moving entities, passed directly to the integration kernel |
| Position and collider | Ordinary iteration joins the coordinates and collider by entity, including walls without velocity |
| Health and poison | Ordinary iteration visits only affected entities |

Groups sharing a component must nest. Position plus collider and position plus velocity overlap without either containing the other, so choose one for grouping. Both queries remain valid. Disjoint groups can coexist. Sparsey 0.13.4 supports up to 16 component types per group and 64 groups per world. Count each scalar column separately.

**Keep systems correct under any layout.** Use ordinary [query iteration](https://github.com/LechintanTudor/sparsey/blob/ab83dd5e973811fcdb8fd88d1fb168b84125edbe/src/query/query_all.rs) by default. Sparsey selects dense or sparse iteration automatically. For explicit SIMD, request `slice()` on the complete query. A filter such as excluding stunned enemies can prevent slice access. Fall back to iteration on that same query so all filters still apply. Never zip independent component arrays.

Start with a hand-written adapter. Define each coordinate as a private `#[repr(transparent)]` wrapper over `f32` with `bytemuck`'s `Pod` and `Zeroable` derives. Use checked slice casts in the engine. Keep the math crate dependency-free. The integration system can then handle both paths without packing or allocating.

```rust
use bytemuck::{cast_slice, cast_slice_mut};
use cornerstone_math::{Columns, ColumnsMut, Vector};

fn integrate(world: &sparsey::World, dt: f32) {
    let mut movers = world.query_all::<(&mut X, &mut Y, &mut Z, &Vx, &Vy, &Vz)>();
    if let Some((x, y, z, vx, vy, vz)) = movers.slice() {
        let p: ColumnsMut<'_, f32, 3> = Vector([cast_slice_mut(x), cast_slice_mut(y), cast_slice_mut(z)]);
        let v: Columns<'_, f32, 3> = Vector([cast_slice(vx), cast_slice(vy), cast_slice(vz)]);
        p.add_scaled(v, dt);
    } else {
        movers.for_each(|(x, y, z, vx, vy, vz)| {
            x.0 += vx.0 * dt;
            y.0 += vy.0 * dt;
            z.0 += vz.0 * dt;
        });
    }
}
```

### Layout validation and profiling

- Run the same seeded scene with no groups, the movement layout and a layout replacing the six-column group with `(X, Y, Z, Collider)`. Compare results by entity ID against a scalar reference. Exercise empty worlds, SIMD tails, stationary colliders, status changes, velocity removal and reinsertion, individual edits, despawn and ID reuse. Verify each logical triple stays complete and filtered queries process the right entities.
- Retrofit groups centrally. [`World::set_layout`](https://docs.rs/sparsey/0.13.4/sparsey/world/struct.World.html#method.set_layout) replaces the entire layout and visits every entity. Test regrouping a populated world in both directions. Use startup or loading boundaries for layout changes and time rebuilds separately.
- Compare complete fixed ticks across population sizes and rates of component changes. Include group maintenance, AI lookups, integration, collision, status effects and extraction. Record per-system times and how often queries yield slices. Choose the production layout from these results. The existing [Bevy table measurements](crates/math/BENCHMARKS.md) are historical comparisons only.

### Simulation and gameplay

- Run a sequential update loop in `cornerstone-engine` with a monotonic clock and a 60 Hz fixed timestep. Cap catch-up after stalls. Keep held input state separate from queued press/release edges so an edge is consumed once even when several ticks run before a redraw. Clear held input on focus loss.
- Run **input and AI intent → movement and collision → world transforms → combat detection → damage and status updates → structural changes → extraction**. Pass shared state such as time, input and combat events explicitly. Resolve movement modifiers into velocity before integration so the common case can use the full movement group.
- Queue spawns, despawns, reparenting and component additions or removals while queries are live. Drop views before applying the queue with exclusive world access. Define combat outcomes independently of dense row order. Use a stable tie-breaker for simultaneous hits.
- Store parent links by entity ID, reject cycles and resolve parents before children. Use the split position as local translation. Store rotation and scale separately and derive world transforms. After structural changes, resolve affected hierarchies before snapshot extraction. Define how a child detaches when its parent despawns.
- Keep colliders, health, combat state and renderable data independently composable. Start with one capsule-style player controller against static room geometry and one enemy with approach, telegraph, attack, and recovery states. Use tick-based attack windows and one-hit-per-swing tracking. Confirm the rules with headless scripted inputs before adding visuals.
- For the first combat scene, extract resolved transforms and a follow camera at tick boundaries. Add render interpolation for moving objects when the baseline is correct. Blend local translation, rotation, and scale and resolve the hierarchy for the presented pose where parent motion matters. Gameplay collision and hit detection stay on the fixed ticks.

## 3. Vulkan renderer

### Bootstrap and presentation

- Let winit own lifecycle and events. On the initial `resumed` event create the window and surface with Vulkano's `Surface::required_extensions` and `Surface::from_window`. Request and check the required Vulkan version, dynamic rendering feature, swapchain support, formats, and a graphics queue plus presentation support for the actual surface. Prefer one family supporting both. If graphics and present need separate families, use concurrent swapchain image sharing for the initial implementation.
- Start with FIFO presentation, a single forward opaque pass with color and depth, and a debug overlay. Derive extent, image count, and format from surface capabilities. On resize or an out-of-date swapchain, recreate size-dependent resources. Pause image acquisition at zero extent and resume on restore. Test repeated resize, minimize, restore, and clean close with validation enabled.
- Start with two frame slots. Each slot owns transient upload/data ranges and command resources until its submission is complete. Treat the acquired swapchain image index independently of the frame-slot index. Track presentation lifetime through the Vulkano submission path. If the renderer manages present-wait semaphores itself, use swapchain-image-based reuse or a supported presentation-completion mechanism. Keep old swapchain resources alive until their use retires. An acquire path that skips submission must leave the frame slot reusable.

[Vulkano surfaces](https://docs.rs/vulkano/latest/vulkano/swapchain/struct.Surface.html) · [Vulkan swapchain recreation](https://docs.vulkan.org/tutorial/latest/03_Drawing_a_triangle/04_Swap_chain_recreation.html) · [Presentation semaphore lifetime](https://docs.vulkan.org/guide/latest/swapchain_semaphore_reuse.html)

### Render items, bindings, and uploads

1. **Extract and cull.** A renderable holds a mesh handle, a material handle, and local bounds. The snapshot owns resolved transforms and cameras. Copy world-space bounds into frame-owned SoA columns once, preserve object IDs alongside them, and reuse the columns across camera and shadow views. Derive a flat visible list per view after frustum culling. A draw item carries pipeline and material IDs, mesh range, object-data index, and depth.
2. **Order and record.** Start with sorted direct indexed draws. For opaque items, group by pipeline, material bindings, and shared geometry buffers. Consider a coarse depth bucket where overdraw warrants it. In a later conventional alpha-blended pass, prioritize back-to-front depth order. Track the last bound pipeline, material, and geometry within each command buffer, and keep the renderer's state cache local to recording.
3. **Group resources by update frequency.** A view buffer provides camera data. Cache material descriptor sets by resource identity and compatible layout. Pack model transforms and object parameters into one per-frame storage buffer and pass a small object index with push constants for direct draws. Keep host-side math types out of GPU-visible structs and validate shader layout.
4. **Stage and retire.** CPU workers prepare mesh or texture data and publish it through a bounded queue. The renderer allocates, records copies from staging to device-local storage, and marks a handle ready after upload completion. Begin with upload work on the graphics queue. Render a placeholder for pending assets and retire replaced ranges only after their last GPU use. Use shared vertex/index allocations with explicit offset and count per mesh, following JARPG's buffer views.
5. **Measure before adding GPU-driven submission.** Record visible and culled objects, draws, bind counts, uploaded bytes, CPU extraction/sort/record time, and GPU pass time on the fixed terrain camera path. Instance repeated meshes if draw recording dominates. Consider multi-draw indirect for compatible geometry in shared buffers when profiling shows the CPU recording cost still matters and the required device features are present.

[Khronos pipeline guidance](https://docs.vulkan.org/guide/latest/common_pitfalls.html) · [Descriptor and buffer management](https://docs.vulkan.org/samples/latest/samples/performance/descriptor_management/README.html) · [Multi-draw indirect](https://docs.vulkan.org/samples/latest/samples/performance/multi_draw_indirect/README.html)

## 4. Implementation milestones

| Milestone | Done when |
| --- | --- |
| **M0 — Math port and build baseline** | A clean Windows clone resolves the pinned crates and builds the workspace. Scalar matrix and transform fixtures pass. Every available SIMD width matches the reference for both float precisions, including tails. Record bulk and conversion benchmarks separately. |
| **M1 — First Vulkan frame** | winit launches the app and Vulkano draws an indexed primitive with depth. A known transformed mesh confirms shader layout, winding, and projection. Resize, minimize/restore, and close pass a validation-layer smoke test. |
| **M2 — Engine and renderer integration** | The Sparsey world feeds procedural terrain and an animated hierarchy into the render snapshot. The fixed camera path exercises frustum culling, sorted draws, asset uploads, debug geometry, and frame metrics. Verify grouped and ungrouped integration agree by entity under churn. Capture a reference profile with validation disabled. |
| **M3 — Playable combat room** | The player can move, dodge, land a timed attack, take damage, defeat one enemy, and restart. Headless tests cover input edges across catch-up ticks, parent-child transforms, attack window boundaries, and single-hit rules. Reuse the terrain snapshot and draw path. Compare complete ticks across group layouts on the same scripted encounter and record the chosen layout. |

Use `cargo fmt --check`, `cargo clippy --workspace --all-targets`, and `cargo test --workspace --locked` in CI. Run the GPU smoke checks on a known Vulkan machine and keep the hardware, driver, resolution, and camera path with each performance baseline. Record CPU and GPU frame times separately. Set performance targets after collecting the first baseline.

Animation blending, save/load, streaming worlds, advanced lighting, and GPU-driven culling follow the first room. Choose animation and physics integrations when their requirements come from the playable slice.
