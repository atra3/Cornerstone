# An ECS interface for Cornerstone

These examples propose a standalone Rust ECS for the [compatibility requirements](ECS_REQUIREMENTS.md).
Gameplay reads one `Position` by ID, movement borrows its XYZ columns, and collision reads those same columns alongside colliders.
Cornerstone owns the fixed tick, math kernels, hierarchy, deferred changes and frame extraction.

The `ecs` derives and methods are API sketches. Read the snippets in sequence inside a function returning `Result<(), AccessError>`.
[Run the room example](#run-the-room-example) to try the same scene with the existing Bevy experiment.

## 1. Spawn the room

```rust
use cornerstone_math::{Columns, ColumnsMut, Vec3, Vector};
use ecs::{AccessError, Component, Entity, World};

#[derive(Component)]
#[component(soa)]
struct Position([f32; 3]);

#[derive(Component)]
#[component(soa)]
struct Velocity([f32; 3]);

#[derive(Component)]
struct Collider(f32); // radius

#[derive(Component)]
#[component(sparse)]
struct Poison(u8); // ticks remaining

let mut world = World::new();
let actor = world.spawn((
    Position([1., 0., 2.]),
    Velocity([60., 0., -30.]),
    Collider(0.5),
));
let projectile = world.spawn((Position([0., 1., 0.]), Velocity([0., 30., -120.])));
let wall = world.spawn((Position([4., 0., -3.]), Collider(2.)));

world.insert(actor, Poison(1))?;
```

The array specifies the field count at compile time. In a table of *n* entities, `Position` owns three scalar columns of length *n*, in XYZ order. They share one component identity and move together. `Velocity` has its own independent triple. A caller cannot remove just X.

Ordinary components such as `Collider` default to dense storage. Only dense component types determine the table. Adding or removing `Poison` leaves the actor in the same table.

## 2. Integrate position and velocity

Resolve movement modifiers into velocity before this pass, as in the [fixed update order](TECHNICAL_PLAN.md#simulation-and-gameplay). The common movement query can then stay dense.

```rust
fn integrate(world: &mut World, dt: f32) {
    for (_ids, (position, velocity)) in world.query_mut::<(&mut Position, &Velocity)>().ranges() {
        let p: ColumnsMut<'_, f32, 3> = Vector(position);
        let v: Columns<'_, f32, 3> = Vector(velocity);
        p.add_scaled(v, dt);
    }
}

integrate(&mut world, 1. / 60.);
```

Each iteration borrows `&[Entity]`, `[&mut [f32]; 3]` and `[&[f32]; 3]` together. `Vector` wraps the slice references directly. The [existing math kernel](crates/math/src/columns.rs) handles SIMD dispatch and tails without a copy or transpose.

`ranges()` visits every matching entity exactly once across zero or more contiguous ranges. Within a range, every slice has the same length and row *i* belongs to `ids[i]`. The actor and projectile can come from different tables. An empty query runs the loop zero times.

## 3. Read the updated colliders

```rust
fn visit_colliders(world: &World, mut visit: impl FnMut(Entity, Vec3, &Collider)) {
    for (ids, (position, shapes)) in world.query::<(&Position, &Collider)>().ranges() {
        let centers: Columns<'_, f32, 3> = Vector(position);
        let shapes: &[Collider] = shapes;
        for (row, &id) in ids.iter().enumerate() {
            visit(id, centers.get_vector(row), &shapes[row]);
        }
    }
}

visit_colliders(&world, |id, center, shape| {
    println!("{id:?} at {center:?}, radius {}", shape.0);
});
```

The wall has no velocity, so only the collision pass visits it. The projectile has no collider, so only the movement pass visits it. Compare results by ID because the order and range boundaries can differ between passes.

| Entity | Movement | Position after one tick | Collision |
| --- | --- | --- | --- |
| Actor | Yes | `[2., 0., 1.5]` | Radius 0.5 |
| Projectile | Yes | `[0., 1.5, -2.]` | Absent |
| Wall | No | `[4., 0., -3.]` | Radius 2 |

## 4. Apply a sparse status and defer removal

Use `rows()` for mixed dense and sparse access. To exercise both filters after the compatibility check, give all three entities health and poison. The projectile lacks a collider and the wall is immune.

```rust
#[derive(Component)]
struct Health(u16);

#[derive(Component)]
#[component(sparse)]
struct Immune;

for id in [actor, projectile, wall] {
    world.insert(id, Health(10))?;
}
world.insert(projectile, Poison(1))?;
world.insert(wall, Poison(1))?;
world.insert(wall, Immune)?;

let mut expired = Vec::new();
for (id, (health, poison)) in world
    .query_mut::<(&mut Health, &mut Poison)>()
    .with::<Collider>()
    .without::<Immune>()
    .rows()
{
    health.0 = health.0.saturating_sub(1);
    poison.0 = poison.0.saturating_sub(1);
    if poison.0 == 0 {
        expired.push(id);
    }
}

// Cornerstone's structural change phase, after the query borrow ends.
for id in expired {
    world.remove::<Poison>(id)?;
}
assert_eq!(world.get::<Health>(actor)?.0, 9);
```

`query` takes `&World` for reads and `query_mut` takes `&mut World` for writes. Query construction rejects conflicting access such as `(&mut Health, &Health)` before yielding any references. Structural edits require `&mut World`, so they cannot invalidate a live view. Sparse terms or filters use `rows()` to preserve every filter even when the matches have gaps.

## 5. Edit by ID and handle a stale target

```rust
// Aim to reach the target in one second.
let here = Vec3::from(world.get::<Position>(actor)?.0);
let target = Vec3::from(world.get::<Position>(wall)?.0);
world.insert(actor, Velocity(target.sub(here).0))?;

// Stop and resume. A dense table move preserves the entity and its position.
let saved = world.remove::<Velocity>(actor)?;
assert!(matches!(
    world.get::<Velocity>(actor),
    Err(AccessError::MissingComponent)
));
assert_eq!(world.get::<Position>(actor)?.0, here.0);
world.insert(actor, saved)?;

world.despawn(projectile)?;
let next = world.spawn((Position([0., 1., 0.]),));
assert_ne!(projectile, next);
assert!(matches!(
    world.get::<Position>(projectile),
    Err(AccessError::StaleEntity)
));
```

`get` returns a shared reference for ordinary components and a single value for a split component. `insert` adds or replaces a whole component. `remove` returns the previous value. A missing component on a live entity yields `MissingComponent`. A despawned ID yields `StaleEntity` even if the allocator reuses its slot. Keep generational IDs across ticks and borrow fresh views for each pass.

## Where the interface comes from

| Rust ECS | Idea carried into the proposal |
| --- | --- |
| [hecs 0.10.5](https://docs.rs/hecs/0.10.5/hecs/struct.World.html) | Tuple spawns, typed queries and ordinary Rust functions fit Cornerstone's explicit update order. |
| [Sparsey 0.13.4](https://docs.rs/sparsey/0.13.4/sparsey/query/struct.QueryAll.html) | Request related slices in one query and keep inclusion and exclusion filters separate from fetched data. |
| [Bevy ECS 0.20.1](https://docs.rs/bevy_ecs/0.20.1/bevy_ecs/query/struct.QueryState.html#method.contiguous_iter_mut) | Iterate contiguous ranges across tables. [Sparse components](https://docs.rs/bevy_ecs/0.20.1/bevy_ecs/storage/struct.TableId.html) can vary among entities in the same table. |

The [technical plan](TECHNICAL_PLAN.md#sparsey-storage-and-queries) starts with nested Sparsey groups for position and movement. Movement and collision overlap on position, and neither group contains the other. Sparsey therefore uses an ordinary join for collision in that layout. The proposed interface asks for both queries as ranges. A dense table can contribute to either pass or both, with one copy of each position.

## Run the room example

From the repository root, run the [executable check](benchmarks/ecs/examples/room.rs) in the isolated benchmark workspace.

```sh
cargo run --locked --manifest-path benchmarks/ecs/Cargo.toml --target-dir target --example room
```

The check uses Bevy's table iterators and Cornerstone's `add_scaled`. It checks both queries by ID, moves the actor into the wall's table, and forces slot reuse to test stale IDs. The private adapter bundles six scalar components into two triples. A native implementation of the proposed API would enforce each triple's identity and lifecycle in the ECS itself.
