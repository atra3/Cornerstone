# Cornerstone technical plan

Cornerstone is a Rust engine and Vulkan renderer for a third-person action RPG. The first playable target is one small room with a follow camera, collision, a dodge, one attack, one enemy, and a restart. A separate procedural terrain scene exercises the renderer with a repeatable camera path, animated parent-child transforms, shared materials, and indexed geometry. Both scenes run through the same engine.

**Current status.** The [workspace](Cargo.toml) contains math, the custom ECS and its derive crate. The [threaded CPU example](crates/ecs/examples/render_snapshot.rs) demonstrates selective snapshots and visibility checks. The application loop, Vulkan renderer and playable scenes below are planned.

## Renderer terminology

| Term | Meaning |
| --- | --- |
| ECS snapshot | A read-only copy of selected entity component system data from one simulation tick. |
| `Model` | A reusable resource containing a mesh, a composition of child models or level-of-detail (LOD) alternatives. |
| `Surface` | A range of indexed geometry paired with a material. A mesh contains one or more surfaces. |
| `Instance` | A child model and its transform relative to its parent. |
| `Renderable` | The ECS component that selects an entity’s root model. The entity supplies its world transform separately. |
| `FrameObject` | A root placement for this frame, with a world transform and an optional offset into the animation pose buffer. |
| `View` | Read-only camera or shadow inputs. Its matrices, viewport and frustum determine projection and culling. |
| Pass | A rendering operation for a view, such as writing shadow depth or drawing opaque surfaces. |
| `Frame` | Renderer-owned storage for one redraw. Views share object and joint buffers. Each view has separate group membership and a blended list. |
| `DrawTable` | A persistent table of opaque and alpha-masked draws for one pass, ordered by pipeline, material and geometry. |
| `DrawEntry` | One potential instanced draw. It identifies a surface, its transform relative to the root and its draw group. |
| `DrawGroup` | A set of entries that always draw the same placements. Their surfaces and local transforms can differ. |
| `Visibility` | The renderer’s result for one view and pass. It holds visible object indices and a range into those indices for each draw group. That range is the group’s **instance span**. |
| Blended draw list | Transparent items sorted back to front for the current view. |

## Stack and first target

| Area | Choice |
| --- | --- |
| Toolchain | Stable Rust, edition 2024, Cargo workspace, and a committed lockfile. Record the exact Rust toolchain after the first clean dependency build. |
| Renderer | `vulkano` 0.35.2 with Vulkan 1.3 and dynamic rendering. Use `vulkano-shaders` 0.35.0 for GLSL-to-SPIR-V and generated shader interfaces. |
| Window and input | `winit` 0.30. Use `ApplicationHandler` and the supported `raw-window-handle` 0.6 path into Vulkano. |
| Engine ECS | Cornerstone’s standalone [`ecs`](crates/ecs/README.md) and `ecs-derive` crates provide dense tables, sparse components, split numerical fields, typed queries and caller-owned snapshots. |
| First supported target | Windows x86-64 on a Vulkan-capable desktop. Keep scalar math and headless simulation portable. Qualify Linux after the first Windows demo. |

The window and Vulkan versions are starting pins. Resolve them together on stable Rust, record the lockfile and toolchain, and document the shader compiler and Vulkan validation dependencies from a clean build. A headless Cargo build and a GPU launch are distinct checks. [Vulkano 0.35.2](https://docs.rs/vulkano/latest/vulkano/) · [Vulkano shader tooling](https://docs.rs/vulkano-shaders/latest/vulkano_shaders/) · [winit application lifecycle](https://docs.rs/winit/latest/winit/application/trait.ApplicationHandler.html)

## What to carry forward

| Source | Cornerstone design |
| --- | --- |
| Fdnany engine | Preserve the scene hierarchy and resolve parent transforms before children. Keep a CPU-side asset preparation stage and an explicit GPU upload stage. |
| Fdnany renderer | Preserve material and geometry ordering in a persistent `DrawTable` per pass. Compute visible instance membership per view. Keep camera, material, and object data at their respective update frequencies. Retain axis and transform debug drawing. |
| JARPG engine | Carry forward fixed-size typed math and the typed frame handoff between gameplay and drawing. |
| JARPG renderer | Use shared geometry buffers with mesh ranges. Keep GPU work and resource reuse tied to explicit completion. Reuse the ideas from the legacy Vulkan harness through Vulkano's resource APIs. |

[Fdnany draw grouping](../Fdnany/JEngine/JEngineLib/World.cpp) · [Fdnany asset staging](../Fdnany/JEngine/JEngineLib/ResourceManagement.cpp) · [JARPG frame handoff](../jarpg/jgl/include/jgl/frame_data.hpp) · [JARPG buffer views](../jarpg/core_old/include/graphics/buffer.h)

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

Keep one uninterrupted column per coordinate within each owned population or dense ECS table. Borrow the columns in place, check all lengths before writing, and use caller-owned output buffers. No temporary population, fixed storage block size or mandatory per-tick transpose is needed. Interleaved points remain useful at import and gameplay boundaries. Use the direct affine loop for these, since repeatedly packing and dispatching tiny groups adds overhead.

```rust
use cornerstone_math::{Mat4, Vec3, Vector};

let mut position: Vector<Vec<f32>, 3> = Vector([vec![0., 1.], vec![1., 2.], vec![2., 3.]]);
let velocity = Vector([vec![2., 2.], vec![0., 0.], vec![1., 1.]]);
position.columns_mut().add_scaled(velocity.columns(), 0.5);
Mat4::translation(Vec3::Y).transform_points_soa(position.columns_mut());
let mut distance_sq = [0.; 2];
position.columns().distance_squared_into(Vec3::ZERO, &mut distance_sq);
```

The [population API](crates/math/src/columns.rs) accelerates three 3D kernels for both float precisions. These are an affine point transform, scaled addition for integration and squared distance to a common origin. Single-precision columns also support fused integration, sphere overlap counts and four-field interleaving. [The backend](crates/math/src/simd.rs) shares each intrinsic loop across widths and precisions. Cache runtime detection and choose the widest available implementation that fits the remaining data. A request for a specific backend sets an upper bound and rejects unavailable features. The portable Rust loop remains eligible for compiler vectorization.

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

**The simulation owns the mutable world. The engine publishes a complete, read-only selection of its dense columns. The renderer borrows those columns long enough to prepare its own work.** This lets the next simulation tick run while rendering still uses an earlier tick. The cost is one copy of the selected data per publication, including objects that turn out to be off screen.

| Crate | Status and responsibility |
| --- | --- |
| [`cornerstone-math`](crates/math) | Implemented. Fixed-size geometry, borrowed numerical columns and runtime SIMD dispatch. |
| [`ecs`](crates/ecs) and [`ecs-derive`](crates/ecs-derive) | Implemented. Standalone storage, typed queries, component derives and selective snapshots. The caller supplies scheduling and buffers. |
| `cornerstone-frame` | Planned. API-neutral mesh and material handles, view data, borrowed instance and light batches, and debug primitives. Depends on math. |
| `cornerstone-engine` | Planned. Owns the ECS world, fixed ticks, hierarchy, gameplay, CPU assets and snapshot exchange. Its integration code adapts snapshot queries to frame types. Depends on ECS, math and frame. |
| `cornerstone-render` | Planned. Owns the `DrawTable` for each pass, per-view visibility, blended draw lists, GPU resources, Vulkano recording and presentation. Depends on math and frame. |
| `cornerstone-app` | Planned. Owns the winit event loop, input routing, window lifecycle, thread coordination and demo selection. |

### Why publish before culling?

[Halley](https://github.com/amzeratul/halley/blob/8a87c733c17ac3b9ce6879240c6a08a5929341b4/src/engine/core/src/game/core.cpp#L480-L523) overlaps update and rendering using separate frame data and waits for the update to finish. [Doom 3 BFG](https://github.com/id-Software/DOOM-3-BFG/blob/8aef31523b2b259a28e1cfeb4b27481d4b40a289/neo/framework/common_frame.cpp#L622-L645) overlaps command generation with execution of the previous frame’s commands. [Dagor](https://github.com/GaijinEntertainment/DagorEngine/blob/9639942de5a8e5b01d91977f60ed82cda22d5f41/prog/daNetGame/render/drawScene.cpp#L140-L235) transfers entity manager ownership to a worker and waits where systems can conflict.

Cornerstone publishes before visibility work so a slow camera or shadow pass can keep reading a consistent tick while simulation changes the live world. Direct live-world culling saves the capture copy but holds simulation borrows during view preparation. Keep that path as the CPU benchmark comparison.

### Custom ECS storage and queries

Each distinct set of dense components defines a table. Its entity IDs and component columns share row order. A dense membership change moves an entity between tables. Removing a row can move another entity into its place. Retain generation-checked IDs across ticks and reacquire slices for each query.

Use `#[derive(Component)]` for ordinary values such as mesh handles and colliders. Declare `Position(Vec3)` and `Velocity(Vec3)` separately with `#[component(soa(f32, 3))]`. Each has one component identity and three contiguous scalar columns per table. Gameplay can read one vector by ID. Movement and collision can both borrow positions in batches, even when some colliders have no velocity. See the [actor, projectile and wall example](ECS_EXAMPLES.md).

| Operation | Access pattern |
| --- | --- |
| Movement | `world.query::<(&mut Position, &Velocity)>()?.batches(…)` lends aligned position and velocity columns for each matching table. Pass them to the math kernel directly. |
| Collision | Query `(&Position, &Collider)` in batches. The stationary wall participates alongside moving actors. |
| Optional status | Use `#[component(sparse)]` for short-lived effects. Adding or removing one leaves dense rows in place. Use `each` for mixed queries or sparse filters and `packed` for a single sparse component. |
| Bulk edits | Use `read_many`, `insert_batch` and `remove_batch` for large lists. Keep single-entity operations for small edits. |

Ordinary dense queries cache table and column indices. Treat each callback as a distinct aligned range. Never zip results from independent queries. For independent work **within a tick**, [`World::split_queries`](crates/ecs/README.md#sharing-a-world-between-systems) lends compatible views to scoped workers without copying component values. Shared reads can overlap. A writer needs exclusive access, so collision reading positions follows movement. Finish all borrows before structural changes.

### Simulation and gameplay

Use a monotonic clock and a 60 Hz fixed timestep. Cap catch-up after stalls. Keep held input separate from queued press and release edges, consume each edge once and clear held input on focus loss.

1. Resolve input, AI intent and movement modifiers. Integrate movement, resolve collisions and compute world transforms parent first. Store parent links by entity ID, reject cycles and define detachment on parent despawn.
2. Run combat detection, damage and status updates. Use tick-based attack windows, one hit per swing and stable tie-breakers for simultaneous hits. Keep results independent of row order.
3. Apply deferred spawns, despawns, component changes and reparenting after queries finish. Resolve affected transforms and recompute world bounds from the final pose and local geometry. Update the follow camera before publishing the tick.

Start with one capsule-style player controller, static room geometry and one enemy with approach, telegraph, attack and recovery states. Test scripted encounters headlessly.

### Selective snapshots

For work **across ticks**, build a reusable [`SnapshotLayout`](crates/ecs/src/snapshot.rs) in the engine. The following excerpt uses the component names from the [CPU example](crates/ecs/examples/support/mod.rs). The game layout will also select camera and light components.

```rust
let layout = SnapshotLayout::new()
    .include::<Transform>()
    .include::<Bounds>()
    .include::<Mesh>()
    .include::<Material>();
let mut snapshot = WorldSnapshot::new();

// The producer refills a buffer it exclusively owns.
world.snapshot_into(&layout, &mut snapshot);

// After publication, the consumer borrows aligned slices from that buffer.
snapshot.query::<(&Bounds, &Transform, &Mesh, &Material)>()
    .batches(|ids, bounds, transforms, meshes, materials| {
        // Adapt this table's slices to a borrowed instance batch.
    });
```

The layout selects a **union**. Adding the camera type captures camera-only tables alongside mesh tables. Each contributing table copies IDs once and each selected column in row order, including separate slices for split fields. Each batch query requires **all** requested types. A table with only transforms still incurs a copy if transforms are selected. Measure captured rows separately from drawable and visible rows.

Built-in ordinary snapshot components require `Copy + Send + Sync`. Keep sparse gameplay state and thread-local resources in the live world. Each destination reuses its allocations for a stable layout and population. The snapshot remains valid through later world edits, entity reuse and world destruction. A copied asset handle still needs an independently managed resource lifetime.

### Publishing at independent rates

The [threaded proof of concept](crates/ecs/examples/render_snapshot.rs) uses one producer, one reader and three caller-owned buffers. The engine controls the exchange. The ECS performs the copy and starts no threads.

```text
Simulation owns writable buffer     Pending buffer      Reader owns stable buffer
update → capture tick N       ⇄    latest complete   ⇄    query → cull → prepare
```

- Publish the tick number, snapshot and any per-entity animation palettes together. Exchange buffer ownership under a short lock. Copying and culling run outside it. The producer can replace an unread pending tick while the reader holds its own buffer.
- The example waits for a newer tick. The planned redraw loop can reuse the current snapshot when no tick has completed and take the newest complete one when several are pending. Deliver one-shot events that must survive skipped ticks separately. A synchronized two-buffer mode can serve as a comparison for latency and debugging.
- Start with resolved tick poses. For interpolation, consider publishing the previous and current local poses together for moving objects. This preserves consecutive samples when the reader skips publications. Reset history for spawns, teleports and reparenting. Resolve the presented hierarchy, camera and conservative bounds consistently. Keep collision and hit detection on fixed ticks. Measure camera and input latency before enabling interpolation by default.

| Lifetime | Reuse condition |
| --- | --- |
| CPU snapshot, three buffers in the example | The reader has released all borrows and exchanged its buffer. A retained snapshot can serve more redraws. |
| GPU frame slot, two planned initially | Submission using its upload ranges, object data and command resources has completed. |
| Swapchain image, count chosen from surface capabilities | The presentation system makes the image available through acquisition. Track presentation completion separately. |

### Verification and optimization

Run the [snapshot tests](crates/ecs/tests/snapshots.rs), threaded example and [benchmark](crates/ecs/benches/snapshots.rs) from the workspace root.

```sh
cargo test --locked -p ecs --test snapshots
cargo run --locked --release -p ecs --example render_snapshot
cargo bench --locked -p ecs --bench snapshots
```

Compare direct world culling with snapshot culling for identical counts and checksums. Test table migration, swap removal, stale IDs, omitted types, layout changes and allocation reuse. Exercise fast and slow readers and verify that every observed tick is internally consistent and the final publication arrives.

The [CPU baseline](crates/ecs/README.md#benchmark-baseline) measured 1.166 ms median for selected columns at 100,000 entities (96 bytes per row) and 2.365 ms for all columns (160 bytes per row). These single-threaded Linux VM timings exclude exchange and GPU work. The [full-tick ECS workloads](benchmarks/ecs/WORKLOADS.md) use a different interleaved output. Profile the integrated path on Windows, including capture time, bytes copied, buffer growth, lock waits, skipped ticks and snapshot age at presentation.

**Future optimization only.** Every capture currently copies all selected columns. If profiling warrants [versioned columns](ECS_REQUIREMENTS.md#selective-snapshots), compare against the version in the specific destination being refilled. Invalidate reuse on world, table, membership or row-order changes. Verify against full copies under churn and skipped ticks. Separately evaluate generating derived transforms and bounds directly into publishable storage where simulation readers can still access them safely.

## 3. Vulkan renderer

### Bootstrap and presentation

- Let winit own lifecycle and events. On the initial `resumed` event create the window and surface with Vulkano's `Surface::required_extensions` and `Surface::from_window`. Request and check the required Vulkan version, dynamic rendering feature, swapchain support, formats, and a graphics queue plus presentation support for the actual surface. Prefer one family supporting both. If graphics and present need separate families, use concurrent swapchain image sharing for the initial implementation.
- Start with FIFO presentation, a single forward opaque pass with color and depth, and a debug overlay. Derive extent, image count, and format from surface capabilities. On resize or an out-of-date swapchain, recreate size-dependent resources. Pause image acquisition at zero extent and resume on restore. Test repeated resize, minimize, restore, and clean close with validation enabled.
- Start with two frame slots. Each slot owns transient upload/data ranges and command resources until its submission is complete. Treat the acquired swapchain image index independently of the frame-slot index. Track presentation lifetime through the Vulkano submission path. If the renderer manages present-wait semaphores itself, use swapchain-image-based reuse or a supported presentation-completion mechanism. Keep old swapchain resources alive until their use retires. An acquire path that skips submission must leave the frame slot reusable.

[Vulkano surfaces](https://docs.rs/vulkano/latest/vulkano/swapchain/struct.Surface.html) · [Vulkan swapchain recreation](https://docs.vulkan.org/tutorial/latest/03_Drawing_a_triangle/04_Swap_chain_recreation.html) · [Presentation semaphore lifetime](https://docs.vulkan.org/guide/latest/swapchain_semaphore_reuse.html)

### Resources, instances, views and passes

Keep the renderer usable from a model viewer or procedural scene without constructing an ECS world. The engine integration layer translates read-only snapshot queries into the same borrowed batches that other scene producers can supply. Keep ECS component wrappers and entity IDs in this layer. Through `cornerstone-frame`, lend aligned bounds columns and a row accessor for the typed model handle, world transform and optional pose slice. The renderer assigns frame-local object indices. The following flow is the planned Vulkan integration. The existing example stops at CPU visibility and a checksum.

```text
ECS snapshot → engine adapter ─┐
Terrain and vegetation arrays ─┼→ collect → finish visibility → record → submit → present
Debug geometry and effects ────┘     ↑                            ↑
                                    views                 persistent DrawTable
```

- **Resources** have lifetimes across frames. The asset system prepares CPU meshes, textures and material descriptions. The renderer resolves typed handles to shared geometry ranges, GPU images, pipelines and compatible bindings. Keep Vulkan objects out of gameplay components.
- **Instances** place resources in the world. One enemy can supply body, armour and weapon instances. Terrain patches, grass and individual sparks can come from specialized arrays. Give an emitter or interactive tree an entity when it needs gameplay identity.
- **Views** supply camera or shadow transforms, projection, viewport and frustum. Gameplay can hide an object globally. An object outside the main camera can still cast a shadow. Keep visibility and LOD decisions local to each view.
- **Passes** use per-view `Visibility` to select entries in the `DrawTable`. Build each table when models load, ordering opaque and alpha-masked entries by pipeline, material and geometry. Keep blended items in a separate per-view list. Start with explicit Rust functions for opaque drawing and the debug overlay. Consider a frame graph when shadow, lighting and post-processing dependencies justify automatic resource scheduling.

### Preparing and submitting a frame

The [renderer walkthrough](RENDERER_APPROACH.md#from-snapshot-to-presentation) traces a camera and shadow view through the same frame.

1. **Begin the frame.** Take the latest complete publication or reuse the previous one. Build read-only views from its camera and lights. Acquire a presentation image for the redraw, use a completed frame slot and clear its working arrays. Keep model data, group numbering and draw tables consistent for the frame.
2. **Collect visible objects.** For each borrowed batch, the renderer tests the four sphere columns against each view’s frustum. Read a root’s placement only if it passes at least one test. Append one `FrameObject` and its optional joint matrices to frame storage. For each matching view, select LOD branches, append the object index once per selected pass and group, and collect blended surfaces separately. Finish any workers borrowing a batch before its callback returns. After all batches, the engine can release the snapshot.
3. **Finish visibility.** Pack each pass’s group members into `Visibility.object_indices` and store one range per group in `Visibility.spans`. Sort each view’s conventional alpha-blended items back to front across producers and materials.
4. **Record draws.** Convert transforms with `to_shader_columns` when staging frame data. Bind the view and the pass’s packed indices. Walk the persistent `DrawTable` in order, skipping empty spans. Each remaining entry issues one indexed draw using the span’s start and length as first instance and instance count. Record shadow passes before their consumers and camera opaque and masked draws before blended draws. Cache material descriptors by resource identity and compatible layout, and track bound state locally to each command buffer.
5. **Submit and present.** Submit the recorded commands and queue presentation. Reuse a frame slot only after GPU completion. Track swapchain image availability independently. Retained snapshots and in-flight GPU work must both keep referenced resource versions alive.

Start with graphics-queue uploads from staging to device-local storage. CPU workers publish prepared assets through a bounded queue. Use shared vertex and index allocations with explicit mesh ranges. Show a placeholder until upload completion.

Validate shader layout, winding and reversed depth with a known transformed mesh. On the fixed terrain path, profile culling, index packing, blended sorting, uploads, recording, draw and bind counts, and GPU pass timings separately from snapshot publication. Evaluate persistent GPU slots and multi-draw indirect after measuring the baseline and checking device support.

[Khronos pipeline guidance](https://docs.vulkan.org/guide/latest/common_pitfalls.html) · [Descriptor and buffer management](https://docs.vulkan.org/samples/latest/samples/performance/descriptor_management/README.html) · [Multi-draw indirect](https://docs.vulkan.org/samples/latest/samples/performance/multi_draw_indirect/README.html)

## 4. Implementation milestones

| Milestone | Done when |
| --- | --- |
| **M0 — Math, ECS and build baseline** | A clean Windows clone builds the workspace. Verify dense and sparse queries, split views and snapshot isolation. Reproduce the threaded example and record the snapshot baseline. Scalar matrix and transform fixtures pass. Every available SIMD width matches the reference for both float precisions, including tails. Record bulk and conversion benchmarks separately. |
| **M1 — First Vulkan frame** | winit launches the app and Vulkano draws an indexed primitive with depth from a standalone instance batch. A known transformed mesh confirms shader layout, winding, and projection. Resize, minimize/restore, and close pass a validation-layer smoke test. |
| **M2 — Engine and renderer integration** | Render an animated hierarchy from ECS snapshots alongside procedural terrain supplied directly as batches. Verify matching visibility across live and captured data, independent tick and redraw rates, and safe buffer reuse. Profile culling, `DrawTable` traversal, uploads, debug geometry and presentation latency on the fixed camera path with validation disabled. |
| **M3 — Playable combat room** | The player can move, dodge, land a timed attack, take damage, defeat one enemy, and restart. Headless tests cover input edges across catch-up ticks, parent-child transforms, attack window boundaries, and single-hit rules. Use the same snapshot exchange and draw path as the terrain demo. Verify combat outcomes across redraw rates and skipped publications. Measure complete ticks and input latency on the scripted encounter. |

Use `cargo fmt --check`, `cargo clippy --workspace --all-targets`, and `cargo test --workspace --locked` in CI. Run the GPU smoke checks on a known Vulkan machine and keep the hardware, driver, resolution, and camera path with each performance baseline. Record CPU and GPU frame times separately. Set performance targets after collecting the first baseline.

Animation blending, save/load, streaming worlds, advanced lighting, and GPU-driven culling follow the first room. Choose animation and physics integrations when their requirements come from the playable slice.
