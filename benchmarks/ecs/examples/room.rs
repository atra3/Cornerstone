//! Executable counterpart to ECS_EXAMPLES.md using the existing Bevy experiment.
//! Only the adapter at the end needs to know about the six scalar components.
use bevy_ecs::prelude::*;
use cornerstone_math::{Columns, ColumnsMut, Vec3, Vector};
use std::collections::HashMap;

use storage::{Position, Velocity, colliders, movers};

#[derive(Component)]
struct Collider(f32);

#[derive(Component)]
struct Health(u16);

#[derive(Component)]
#[component(storage = "SparseSet")]
struct Poison(u8);

#[derive(Component)]
#[component(storage = "SparseSet")]
struct Immune;

fn main() {
    let mut world = World::new();
    movers(&mut world, |_, _, _| panic!("empty world"));
    colliders(&mut world, |_, _, _| panic!("empty world"));

    let actor = world
        .spawn((
            Position::from([1., 0., 2.]),
            Velocity::from([60., 0., -30.]),
            Collider(0.5),
        ))
        .id();
    let projectile = world
        .spawn((
            Position::from([0., 1., 0.]),
            Velocity::from([0., 30., -120.]),
        ))
        .id();
    let wall = world
        .spawn((Position::from([4., 0., -3.]), Collider(2.)))
        .id();

    let tables =
        |world: &World| [actor, projectile, wall].map(|id| world.entity(id).location().table_id);
    let before = tables(&world);
    world.entity_mut(actor).insert(Poison(1));
    assert_eq!(tables(&world), before);

    // Remove each expected ID exactly once, independently of table and row order.
    let mut moving = HashMap::from([(actor, [2., 0., 1.5]), (projectile, [0., 1.5, -2.])]);
    movers(&mut world, |ids, position, velocity| {
        let mut p: ColumnsMut<'_, f32, 3> = Vector(position);
        let v: Columns<'_, f32, 3> = Vector(velocity);
        assert!(p.0.iter().all(|axis| axis.len() == ids.len()));
        p.columns_mut().add_scaled(v, 1. / 60.);
        for (i, id) in ids.iter().enumerate() {
            assert_eq!(moving.remove(id), Some(p.get_vector(i).0));
        }
    });
    assert!(moving.is_empty());

    check_colliders(&mut world, actor, wall);

    // Only the actor matches. The projectile lacks a collider and the wall is immune.
    for id in [actor, projectile, wall] {
        world.entity_mut(id).insert(Health(10));
    }
    let with_health = tables(&world);
    world.entity_mut(projectile).insert(Poison(1));
    world.entity_mut(wall).insert((Poison(1), Immune));
    assert_eq!(tables(&world), with_health);

    // The engine owns the queue. Apply it only after the mixed query finishes.
    let mut expired = Vec::new();
    let mut poisoned = world
        .query_filtered::<(Entity, &mut Health, &mut Poison), (With<Collider>, Without<Immune>)>();
    for (id, mut health, mut poison) in poisoned.iter_mut(&mut world) {
        health.0 = health.0.saturating_sub(1);
        poison.0 = poison.0.saturating_sub(1);
        if poison.0 == 0 {
            expired.push(id);
        }
    }
    assert_eq!(expired, [actor]);
    for id in expired {
        world.entity_mut(id).remove::<Poison>();
    }
    assert_eq!(tables(&world), with_health);
    assert!(world.get::<Poison>(actor).is_none());
    assert_eq!(world.get::<Health>(actor).unwrap().0, 9);

    // Read two single values for AI and replace the actor's complete velocity.
    let here = Vec3::from(Position::read(&world, actor).unwrap());
    let target = Vec3::from(Position::read(&world, wall).unwrap());
    world
        .entity_mut(actor)
        .insert(Velocity::from(target.sub(here).0));

    // Moving to the wall's table and back must preserve the actor's identity.
    let velocity = world.entity_mut(actor).take::<Velocity>().unwrap();
    assert_eq!(tables(&world)[0], with_health[2]);
    check_colliders(&mut world, actor, wall);
    world.entity_mut(actor).insert(velocity);
    assert_eq!(tables(&world), with_health);
    assert_eq!(Position::read(&world, actor), Some(here.0));

    // Force reuse of the same slot without relying on allocator order.
    let replacement = world.despawn_no_free(projectile).unwrap();
    world
        .spawn_at(replacement, Position::from([0., 1., 0.]))
        .unwrap();
    assert_eq!(replacement.index(), projectile.index());
    assert_ne!(replacement, projectile);
    assert_eq!(Position::read(&world, replacement), Some([0., 1., 0.]));
    assert!(Position::read(&world, projectile).is_none());
    println!("Verified movement, collision, sparse status changes and entity lifetimes.");
}

fn check_colliders(world: &mut World, actor: Entity, wall: Entity) {
    let mut solid = HashMap::from([(actor, ([2., 0., 1.5], 0.5)), (wall, ([4., 0., -3.], 2.))]);
    colliders(world, |ids, position, shapes| {
        assert!(position.iter().all(|axis| axis.len() == ids.len()));
        assert_eq!(shapes.len(), ids.len());
        for (i, id) in ids.iter().enumerate() {
            let center = Vector(position).get_vector(i);
            assert_eq!(solid.remove(id), Some((center.0, shapes[i].0)));
        }
    });
    assert!(solid.is_empty());
}

mod storage {
    use super::Collider;
    use bevy_ecs::prelude::*;
    use bytemuck::{Pod, Zeroable, cast_slice, cast_slice_mut};

    // Bevy bundles keep the example's field edits together by convention.
    // The proposed ECS would give each triple one component identity.
    macro_rules! fields {
        ($($name:ident),*) => {$(
            #[derive(Component, Clone, Copy, Pod, Zeroable)]
            #[repr(transparent)]
            struct $name(f32);
        )*};
    }
    fields!(X, Y, Z, Vx, Vy, Vz);

    #[derive(Bundle)]
    pub struct Position(X, Y, Z);
    #[derive(Bundle)]
    pub struct Velocity(Vx, Vy, Vz);

    impl Position {
        pub fn read(world: &World, id: Entity) -> Option<[f32; 3]> {
            let entity = world.get_entity(id).ok()?;
            Some([
                entity.get::<X>()?.0,
                entity.get::<Y>()?.0,
                entity.get::<Z>()?.0,
            ])
        }
    }

    impl From<[f32; 3]> for Position {
        fn from([x, y, z]: [f32; 3]) -> Self {
            Self(X(x), Y(y), Z(z))
        }
    }

    impl From<[f32; 3]> for Velocity {
        fn from([x, y, z]: [f32; 3]) -> Self {
            Self(Vx(x), Vy(y), Vz(z))
        }
    }

    pub fn movers(
        world: &mut World,
        mut visit: impl FnMut(&[Entity], [&mut [f32]; 3], [&[f32]; 3]),
    ) {
        let mut query = world.query::<(Entity, &mut X, &mut Y, &mut Z, &Vx, &Vy, &Vz)>();
        for (ids, mut x, mut y, mut z, vx, vy, vz) in query.contiguous_iter_mut(world).unwrap() {
            visit(
                ids,
                [
                    cast_slice_mut(&mut x),
                    cast_slice_mut(&mut y),
                    cast_slice_mut(&mut z),
                ],
                [cast_slice(vx), cast_slice(vy), cast_slice(vz)],
            );
        }
    }

    pub fn colliders(
        world: &mut World,
        mut visit: impl FnMut(&[Entity], [&[f32]; 3], &[Collider]),
    ) {
        let mut query = world.query::<(Entity, &X, &Y, &Z, &Collider)>();
        for (ids, x, y, z, shapes) in query.contiguous_iter(world).unwrap() {
            visit(ids, [cast_slice(x), cast_slice(y), cast_slice(z)], shapes);
        }
    }
}
