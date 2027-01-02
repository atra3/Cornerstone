# Using the ECS in Cornerstone

For the [threaded snapshot example and benchmark](crates/ecs/README.md#selective-world-snapshots), see the ECS crate.

Gameplay reads one `Position(Vec3)` at a time. Movement borrows the same positions as three writable slices. Collision reads those slices alongside the colliders.

These Rust sketches follow the [actor, projectile and wall](ECS_REQUIREMENTS.md#compatibility-check) through one fixed tick. The [standalone ECS](crates/ecs) implements the API and derives shown here. The [Cornerstone math operations](crates/math/src/columns.rs) already exist.

| Task | Access |
| --- | --- |
| Steer one actor | `world.read::<Position>(id)?` and `world.set(id, Velocity(v))?` |
| Integrate positions using velocity | `world.query::<(&mut Position, &Velocity)>()?.batches(…)` |
| Apply poison to eligible entities | `world.query::<(&mut Health, &mut Poison)>()?.each(…)` |

## Spawn the room

```rust
use cornerstone_math::{Vec3, Vector};
use ecs::{AccessError, Component, World};

#[derive(Component)]
#[component(soa(f32, 3))]
struct Position(Vec3);

#[derive(Component)]
#[component(soa(f32, 3))]
struct Velocity(Vec3);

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
    Position(Vector([1., 0., 2.])),
    Velocity(Vector([60., 0., -30.])),
    Collider { radius: 0.5 },
));
let projectile = world.spawn((
    Position(Vec3::Y),
    Velocity(Vector([0., 30., -120.])),
));
let wall = world.spawn((Position(Vector([4., 0., -3.])), Collider { radius: 2. }));

world.insert(actor, Poison { ticks_left: 1 })?;
```

Each distinct set of dense component types gets a table. Ordinary components such as `Collider` default to dense storage. Adding or removing sparse `Poison` leaves the actor's table and row unchanged.

| Entity | Dense components | Movement | Collision |
| --- | --- | --- | --- |
| Actor | Position, velocity, collider | Read velocity, update position | Read position and collider |
| Projectile | Position, velocity | Read velocity, update position | Skip |
| Wall | Position, collider | Skip | Read position and collider |

Every column in a table shares one entity order. For *n* positions, `soa(f32, 3)` gives three `f32` columns of length *n* in XYZ order. The field count is fixed at compile time. The row count changes as entities enter and leave the table.

`Position` and `Velocity` can be added or removed independently. Each has one component identity and its three fields always move together. Cornerstone converts between `Vec3` and `[f32; 3]` for individual values, keeping the ECS independent of Cornerstone.

## Move the actor and projectile

Cornerstone resolves movement modifiers into velocity before [integration](TECHNICAL_PLAN.md#simulation-and-gameplay). The query selects the components and their access modes. `batches` lends the system a contiguous range at a time.

```rust
fn integrate(world: &mut World, dt: f32) -> Result<(), AccessError> {
    world
        .query::<(&mut Position, &Velocity)>()?
        .batches(|_, position, velocity| {
            Vector(position).add_scaled(Vector(velocity), dt);
        });
    Ok(())
}

integrate(&mut world, 1. / 60.)?;
```

The callback receives `&[Entity]`, `[&mut [f32]; 3]` and `[&[f32]; 3]` together. Movement ignores the IDs. Wrapping the two arrays of slice references in `Vector` gives the math kernel its `ColumnsMut` and `Columns` directly, without copying or transposing coordinates.

A query can yield several batches. Each matching entity appears exactly once. An empty query makes no calls. Within a batch, every slice has the same length and row `i` belongs to `ids[i]`.

## Read the updated actor and the stationary wall

The actor matches both queries. The second pass reads its updated position from the same table and picks up the wall from another table. Here `collision` is Cornerstone's collision system.

```rust
world
    .query::<(&Position, &Collider)>()?
    .batches(|ids, position, colliders| {
        let centers = Vector(position);
        for (row, &id) in ids.iter().enumerate() {
            collision.add_sphere(id, centers.get_vector(row), colliders[row].radius);
        }
    });
```

Each batch pairs `[&[f32]; 3]` with `&[Collider]`. Use the entity ID to identify a sphere across passes because the query order and batch boundaries can change.

| Entity | Position after one tick | Sphere radius |
| --- | --- | --- |
| Actor | `[2., 0., 1.5]` | 0.5 |
| Projectile | `[0., 1.5, -2.]` | No collider |
| Wall | `[4., 0., -3.]` | 2.0 |

## Apply poison and defer its removal

Adding dense `Health` moves the actor to a new table. Its ID stays valid and still identifies its sparse `Poison`. Use `each` to join the two components, require a collider and skip immune entities.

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
world
    .query::<(&mut Health, &mut Poison)>()?
    .with::<Collider>()
    .without::<Immune>()
    .each(|id, health, poison| {
        if poison.ticks_left > 0 {
            health.hp = health.hp.saturating_sub(1);
            poison.ticks_left -= 1;
        }
        if poison.ticks_left == 0 {
            expired.push(id);
        }
    });

// Cornerstone applies queued structural changes after the query ends.
for id in expired {
    world.remove::<Poison>(id)?;
}
assert_eq!(world.read::<Health>(actor)?.hp, 9);
```

`each` visits matching entities individually. Sparse components and sparse filters can leave gaps in a table, so `batches` is available only when all requested components and filters are dense.

Query construction rejects conflicting access such as `(&mut Health, &Health)` before lending any views. Borrowed slices and references cannot escape the callback. Structural changes require exclusive world access, so the engine queues IDs while the query runs.

## Steer, stop and resume by ID

A single read of a split component gathers one value. An ordinary component such as `Health` yields a shared reference. Here the actor aims to cover the displacement to the projectile in one second.

```rust
let Position(here) = world.read::<Position>(actor)?;
let Position(target) = world.read::<Position>(projectile)?;
world.set(actor, Velocity(target.sub(here)))?;

let saved = world.remove::<Velocity>(actor)?;
assert!(matches!(
    world.read::<Velocity>(actor),
    Err(AccessError::MissingComponent)
));
assert_eq!(world.read::<Position>(actor)?.0, here);
world.insert(actor, saved)?;
```

`set` updates an existing component in place. `remove` returns the whole value. Without velocity, the actor drops out of movement but still participates in collision. `insert` restores velocity, and the same actor ID matches both queries again.

## Reject a despawned target

```rust
world.despawn(projectile)?;
let next = world.spawn((Position(Vec3::Y),));
assert_ne!(next, projectile);
assert!(matches!(
    world.read::<Position>(projectile),
    Err(AccessError::StaleEntity)
));
```

Reading velocity from the live actor while stopped returns `MissingComponent`. Reading any component through the despawned projectile's ID returns `StaleEntity`. Even if the allocator reuses the slot, the new entity has a different generation.
