# Using Cornerstone’s ECS

These Rust sketches show how engine code would use our proposed standalone `ecs` crate. The API is still being designed. The examples follow the actor, projectile and wall from the [compatibility check](ECS_REQUIREMENTS.md#compatibility-check).

| Gameplay task | Proposed API |
| --- | --- |
| Read one actor's position | `world.get::<Position>(actor)?` |
| Update health and poison together | `world.query_mut::<(&mut Health, &mut Poison)>().rows()` |
| Borrow movement columns in bulk | `world.query_mut::<(&mut Position, &Velocity)>().ranges()` |

## 1. Spawn the room

```rust
use cornerstone_math::{Columns, ColumnsMut, Vec3, Vector};
use ecs::{AccessError, Component, World};

#[derive(Component)]
#[component(soa)]
struct Position([f32; 3]);

#[derive(Component)]
#[component(soa)]
struct Velocity([f32; 3]);

#[derive(Component)]
struct Collider {
    radius: f32,
}

#[derive(Component)]
#[component(sparse)]
struct Poison {
    ticks_left: u16,
}

let mut world = World::new();
let actor = world.spawn((
    Position([1., 0., 2.]),
    Velocity([60., 0., -30.]),
    Collider { radius: 0.5 },
));
let projectile = world.spawn((Position([0., 1., 0.]), Velocity([0., 30., -120.])));
let wall = world.spawn((Position([4., 0., -3.]), Collider { radius: 2. }));

world.insert(actor, Poison { ticks_left: 1 })?;
```

The array specifies the field count at compile time. In a table of *n* entities, `Position` owns three scalar columns of length *n*, in XYZ order. They share one component identity and move together. `Velocity` has its own independent triple. A caller cannot remove just X.

Ordinary components such as `Collider` default to dense storage. Only dense component types determine the table. Adding or removing `Poison` leaves the actor in the same table.

## 2. Integrate position and velocity

Resolve movement modifiers into velocity before this pass, as in the [fixed update order](TECHNICAL_PLAN.md#simulation-and-gameplay). The common movement query can then stay dense.

```rust
fn integrate(world: &mut World, dt: f32) {
    let movers = world.query_mut::<(&mut Position, &Velocity)>();
    for (_ids, (position, velocity)) in movers.ranges() {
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
let solids = world.query::<(&Position, &Collider)>();
for (ids, (position, shapes)) in solids.ranges() {
    let centers: Columns<'_, f32, 3> = Vector(position);
    for (row, &id) in ids.iter().enumerate() {
        collision.add_sphere(id, centers.get_vector(row), shapes[row].radius);
    }
}
```

The engine's collision system gets the updated actor and the stationary wall. Each range pairs the XYZ columns with a `&[Collider]` slice in the same row order. Across passes, use IDs to identify entities because the order and range boundaries can change.

| Entity | Movement | Position after one tick | Collision |
| --- | --- | --- | --- |
| Actor | Yes | `[2., 0., 1.5]` | Radius 0.5 |
| Projectile | Yes | `[0., 1.5, -2.]` | Absent |
| Wall | No | `[4., 0., -3.]` | Radius 2 |

## 4. Apply a sparse status and defer removal

Give the actor health and apply one tick of poison. The query borrows dense `Health` and sparse `Poison` together. It checks for a collider and excludes immune entities without borrowing either filter component.

```rust
#[derive(Component)]
struct Health {
    hp: u16,
}

#[derive(Component)]
#[component(sparse)]
struct Immune;

world.insert(actor, Health { hp: 10 })?;

let mut expired = Vec::new();
for (id, (health, poison)) in world
    .query_mut::<(&mut Health, &mut Poison)>()
    .with::<Collider>()
    .without::<Immune>()
    .rows()
{
    if poison.ticks_left > 0 {
        health.hp = health.hp.saturating_sub(1);
        poison.ticks_left -= 1;
    }
    if poison.ticks_left == 0 {
        expired.push(id);
    }
}

// Cornerstone's structural change phase, after the query borrow ends.
for id in expired {
    world.remove::<Poison>(id)?;
}
assert_eq!(world.get::<Health>(actor)?.hp, 9);
```

`query` takes `&World` for reads and `query_mut` takes `&mut World` for writes. Query construction rejects conflicting access such as `(&mut Health, &Health)` before yielding any references. Structural edits require `&mut World`, so they cannot invalidate a live view. Sparse terms or filters use `rows()` to preserve every filter even when the matches have gaps.

## 5. Edit by ID and handle a stale target

```rust
// Steer the actor toward the projectile's current position.
let Position(here) = world.get::<Position>(actor)?;
let Position(target) = world.get::<Position>(projectile)?;
let delta = Vec3::from(target).sub(Vec3::from(here));
world.insert(actor, Velocity(delta.0))?;

// Stop and resume. A dense table move preserves the entity and its position.
let saved = world.remove::<Velocity>(actor)?;
assert!(matches!(
    world.get::<Velocity>(actor),
    Err(AccessError::MissingComponent)
));
assert_eq!(world.get::<Position>(actor)?.0, here);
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
