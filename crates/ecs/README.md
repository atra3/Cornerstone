# ecs

A standalone ECS for stable Rust. The library uses safe Rust and has no
runtime dependencies. The companion derive crate uses syn and quote.

```rust
use ecs::{Component, World};

#[derive(Component)]
#[component(soa(f32, 3))]
struct Position([f32; 3]);

#[derive(Component)]
#[component(soa(f32, 3))]
struct Velocity([f32; 3]);

#[derive(Component)]
#[component(sparse)]
struct Frozen;

let mut world = World::new();
let id = world.spawn((Position([0.; 3]), Velocity([1., 2., 3.])));
world.query::<(&mut Position, &Velocity)>()?.batches(|ids, p, v| {
    for (axis, speed) in p.into_iter().zip(v) {
        for i in 0..ids.len() {
            axis[i] += speed[i];
        }
    }
});
assert_eq!(world.read::<Position>(id)?.0, [1., 2., 3.]);
world.insert(id, Frozen)?;
world.query::<(&mut Position,)>()?.without::<Frozen>().each(|_, [x, _, _]| *x += 1.);
assert_eq!(world.read::<Position>(id)?.0[0], 1.);
# Ok::<(), ecs::AccessError>(())
```

- Spawn tuples of zero through eight distinct components. Use `insert` to
  add more. A dense membership change moves the entity between tables.
  Keep the ID across changes. Iteration order can change after a removal.
- Ordinary values use one vector per table. Split components use one vector
  per field. The derive accepts a single-field newtype around an array or
  a vector supporting array conversion and `AsRef` as in Cornerstone.
- Sparse components have a packed column and a two-way index inside each
  table. Adding or removing a sparse value leaves dense rows untouched.
  Dense moves carry sparse values and repair both indices. A membership
  bit per indexed dense row lets filters test 64 rows at a time.
- Select one through six references. `batches` takes dense requests and
  dense filters. `each` also handles sparse components and filters. It
  borrows each column once per table and starts at the smallest requested
  sparse set when available.
  Mutable split items are arrays of scalar references. Shared split items are values.
- Query creation rejects conflicting accesses. Finish the query before
  applying structural changes. Row and slice borrows cannot escape a callback.

```compile_fail
use ecs::{Component, World};
#[derive(Component)]
struct Health(u32);
let mut world = World::new();
let mut escaped = None;
world.query::<(&mut Health,)>().unwrap().batches(|_, h| escaped = Some(h));
```

```compile_fail
use ecs::{Component, World};
#[derive(Component)]
struct Health(u32);
let mut world = World::new();
world.query::<(&Health,)>().unwrap().each(|id, _| world.despawn(id).unwrap());
```

## Sharing a world between systems

Declare each system's reads and writes in the scheduler with
[`World::split_queries`]. Rust checks each view against the receiving
function's signature. Here the movement system uses one query to sum wind
sources and another to move the bodies. The animation system can run at the
same time because it touches separate components.

```rust
use ecs::{Component, QueryView, World, select};

#[derive(Component)] struct Position(f32);
#[derive(Component)] struct Velocity(f32);
#[derive(Component)] struct Wind(f32);
#[derive(Component)] struct Animation(f32);
#[derive(Component)] struct PlaybackRate(f32);

fn simulate(
    mut bodies: QueryView<'_, (&mut Position, &Velocity)>,
    mut winds: QueryView<'_, (&Wind,)>,
) {
    let mut drift = 0.;
    winds.each(|_, wind| drift += wind.0);
    bodies.each(|_, p, v| p.0 += v.0 + drift);
}

fn animate(mut animation: QueryView<'_, (&mut Animation, &PlaybackRate)>) {
    animation.each(|_, a, rate| a.0 += rate.0);
}

let mut world = World::new();
let actor = world.spawn((Position(0.), Velocity(2.), Animation(0.), PlaybackRate(0.5)));
world.spawn((Wind(1.),));

let (movement, winds, animation) = world.split_queries((
    select::<(&mut Position, &Velocity)>(),
    select::<(&Wind,)>(),
    select::<(&mut Animation, &PlaybackRate)>(),
))?;

std::thread::scope(|scope| {
    scope.spawn(move || simulate(movement, winds));
    animate(animation);
});
assert_eq!(world.read::<Position>(actor)?.0, 3.);
assert_eq!(world.read::<Animation>(actor)?.0, 0.5);
# Ok::<(), ecs::AccessError>(())
```

A split returns two to four views in request order. Shared reads can repeat.
A write requires exclusive access across the whole split, including views
passed to the same system. Filters only test membership. For example, a
collision query that reads `Position` must wait until movement finishes.

Concrete conflicts fail during type checking. Look for `CompatibleAccess` in
the compiler's E0283 message to identify the pair. When generic parameters
hide a conflict, `split_queries` returns [`QueryConflict`] before lending any
views. It also converts to [`AccessError::ConflictingAccess`] with `?`.

Views support the same `each`, `batches` and `packed` operations as ordinary
queries. Splitting builds a list of borrowed columns per view. No component
values are copied. The ECS starts no threads. A view can move to a scoped
worker if the storage it reads is `Sync` and the storage it writes is `Send`.
The rest of the world can contain thread-local data.

## Bulk operations

Ordinary dense queries cache matching tables and column indices in the world. Adding
a table extends the plan on its next use. A plan never stores pointers or row
numbers. Sparse joins still choose a driver from current membership counts.

Use `read_many` to resolve a component once per table and read a list of IDs
in order. For a reusable list whose order is unimportant, `order_by_storage`
clusters IDs by table and row. Structural edits may reduce that locality.

`insert_batch` adds or replaces one component type. `remove_batch` drops that
type. Duplicate or stale IDs and missing removals fail before any edits.
For dense moves, the world records the swap-removal order and replays it
one column at a time. For small edits the individual methods avoid the
temporary per-table lists and duplicate detection bitset.

```rust
use ecs::{Component, Group, World};

#[derive(Component)] struct Health(u32);
#[derive(Component)] struct Shield(u32);
#[derive(Component)] struct Timer(u16);

let mut world = World::new();
let mut ids = [world.spawn((Health(10),)), world.spawn((Health(20),))];
world.order_by_storage(&mut ids)?;
let hp: Result<Vec<_>, _> = world.read_many::<Health>(&ids).collect();
assert_eq!(hp?[0].0, 10);

type Buff = Group<Shield, Timer>;
world.insert_batch(ids.map(|id| (id, Group(Shield(5), Timer(2)))))?;
world.query::<(&mut Buff,)>()?.packed(|table, rows, (shields, timers)| {
    for (i, &row) in rows.iter().enumerate() {
        let id = table[row];
        timers[i].0 -= 1;
        assert!(ids.contains(&id) && shields[i].0 == 5);
    }
});
world.remove_batch::<Buff>(&ids)?;
# Ok::<(), ecs::AccessError>(())
```

`Group<A, B>` is an opt-in sparse component with two independently packed
columns per table. Both members have one lifetime and are queried through
the group type. Adding this group never relocates dense components.
Use separate components when membership must vary independently. In
particular, keep position, velocity and collider separate for overlapping
dense queries. `packed` also works on a single ordinary sparse component.
Its packed row `i` maps to `table[rows[i]]`. Use `each` for mixed joins.


## Selective world snapshots

Capture selected dense columns into caller-owned buffers. Sparse components stay in the live world. Snapshot queries support one to six shared component references and return read-only batches directly.

```rust
use ecs::{Component, SnapshotLayout, World, WorldSnapshot};

#[derive(Component, Clone, Copy)]
struct Mesh(u32);
#[derive(Component)]
struct Inventory(Vec<String>);

let mut world = World::new();
let actor = world.spawn((Mesh(7), Inventory(Vec::new())));
let layout = SnapshotLayout::new().include::<Mesh>();
let mut frame = WorldSnapshot::new();

world.snapshot_into(&layout, &mut frame);
world.set(actor, Mesh(8)).unwrap();

let mut visible = Vec::new();
frame.query::<(&Mesh,)>().batches(|ids, meshes| {
    visible.extend(ids.iter().zip(meshes).map(|(&id, mesh)| (id, mesh.0)));
});
assert_eq!(visible, [(actor, 7)]);
```

A layout selects a **union** of component types. A table containing only a camera can contribute alongside a table of meshes. Each contributing table supplies its IDs once, plus the selected columns in the same row order. A query requires **all** requested types in a table. Omitted types produce no matching batches. Rows can move between publications, so keep entity IDs for cross-frame identity.

Selected ordinary components require `Copy + Send + Sync`. Unselected components can own thread-local data. Split numerical components use `Fields<S, N>` and copy each scalar slice separately. The caller owns each destination and can refill it after readers release it. The first capture allocates storage. Repeating the layout reuses capacity until a column grows beyond it. Changing the layout drops excluded columns.

A copied handle still refers to an external resource. The caller must keep referenced assets alive while readers or GPU work need them. The snapshot owns the captured values and has no borrow of the world.

### Run from the workspace root

```sh
cargo run --locked --release -p ecs --example render_snapshot
cargo bench --locked -p ecs --bench snapshots
```

The CPU example moves one entity in a 10,000-object scene for 120 ticks. A producer, a pending slot and a consumer each own one buffer. The mutex protects the swap. The consumer checks visibility outside the lock and may skip superseded ticks. Its final tick must be 120. This latest-state policy works for complete snapshots. One-shot events that must reach the renderer need separate delivery.

### Benchmark baseline

The benchmark runs on one thread. It checks visibility counts and checksums against the live world, then reports operation times in nanoseconds. Each case warms up for 12 iterations and records 201 samples. Snapshot cases rotate through three caller-owned buffers. The combined case times copying and culling together. The benchmark excludes handoff, GPU work and world construction.

The scene uses two tables and an orthographic view with 11% visibility. Each selected row has an 8-byte entity ID, a 64-byte transform, four scalar bounds columns and two 4-byte handles. Copying all components adds 64 bytes of simulated gameplay data and a zero-sized marker on one table. Both captures exclude the entity allocator and mutable world bookkeeping.

One release run on a shared Linux x86-64 Xeon Platinum 8370C VM with rustc 1.95.0 produced these timings in **milliseconds**, shown as median / p95. The VM showed substantial scheduling variation. Recheck on target hardware before setting budgets.

| Operation | 10,000 entities | 100,000 entities |
|---|---:|---:|
| Live cull | 0.009 / 0.009 | 0.179 / 0.384 |
| All columns copied | 0.105 / 0.299 | 2.365 / 3.189 |
| Selected columns copied | 0.059 / 0.160 | 1.166 / 1.864 |
| Snapshot cull | 0.012 / 0.019 | 0.210 / 0.457 |
| Selected copy and cull | 0.074 / 0.202 | 1.644 / 2.607 |
