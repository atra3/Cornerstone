//! Full SoA on Bevy tables, isolated from the engine dependency graph.
#[path = "../../../crates/math/benches/support/mod.rs"]
mod support;
use bevy_ecs::prelude::*;
use bytemuck::{Pod, Zeroable, cast_slice, cast_slice_mut};
use cornerstone_math::{Columns, ColumnsMut, Mat4, Quat, Vec3, Vector};
use support::time;

const TOTAL: usize = 16_384;
macro_rules! fields {
    ($($name:ident),*) => {$(
        #[derive(Component,Clone,Copy,Pod,Zeroable)]
        #[repr(transparent)]
        struct $name(f32);
    )*};
}
fields!(X, Y, Z, Vx, Vy, Vz, Distance);
#[derive(Component)]
struct Bit<const I: usize>;

fn setup(rows: usize) -> World {
    let mut world = World::new();
    assert!(TOTAL.div_ceil(rows) <= 2048);
    for i in 0..TOTAL {
        let table = i / rows;
        let mut entity = world.spawn((
            X((i % 113) as f32),
            Y((i % 71) as f32),
            Z((i % 83) as f32),
            Vx(1.),
            Vy(-2.),
            Vz(3.),
            Distance(0.),
        ));
        // Distinct combinations of dense marker components create real tables.
        macro_rules! mark {
            ($($bit:literal),*)=>{$(
                if table & (1<<$bit)!=0 {entity.insert(Bit::<$bit>);}
            )*};
        }
        mark!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
    }
    world
}

fn main() {
    let cases = support::cases();
    println!("{}", support::HEADER);
    let m = Mat4::from_trs(
        Vector([0.1, 0.3, -0.5]),
        Quat::from_axis_angle(Vec3::ONE, 0.17).unwrap(),
        Vec3::ONE,
    );
    for rows in [
        8, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 256, 512, 1024, 4096, TOTAL,
    ] {
        let mut world = setup(rows);
        let mut transform = world.query::<(&mut X, &mut Y, &mut Z)>();
        let mut movement = world.query::<(&mut X, &mut Y, &mut Z, &Vx, &Vy, &Vz)>();
        let mut distance = world.query::<(&X, &Y, &Z, &mut Distance)>();
        let counts: Vec<_> = transform
            .contiguous_iter(&world)
            .unwrap()
            .map(|(x, _, _)| x.len())
            .filter(|&n| n > 0)
            .collect();
        assert_eq!(counts.iter().sum::<usize>(), TOTAL);
        assert_eq!(counts.len(), TOTAL.div_ceil(rows));
        assert!(counts.iter().all(|&n| n == rows || n == TOTAL % rows));
        support::compare("f32", TOTAL, rows, counts.len(), &cases, |case| {
            // Keep Bevy's normal mutable change tracking. Setup, spawning and
            // construction of QueryState are outside the timed traversals.
            let affine = time(TOTAL, || {
                for (mut x, mut y, mut z) in transform.contiguous_iter_mut(&mut world).unwrap() {
                    let p: ColumnsMut<'_, f32, 3> = Vector([
                        cast_slice_mut(&mut x),
                        cast_slice_mut(&mut y),
                        cast_slice_mut(&mut z),
                    ]);
                    match case.cap {
                        Some(b) => m.transform_points_soa_with(p, b),
                        None => m.transform_points_soa(p),
                    }
                }
            });
            let integration = time(TOTAL, || {
                for (mut x, mut y, mut z, vx, vy, vz) in
                    movement.contiguous_iter_mut(&mut world).unwrap()
                {
                    let p: ColumnsMut<'_, f32, 3> = Vector([
                        cast_slice_mut(&mut x),
                        cast_slice_mut(&mut y),
                        cast_slice_mut(&mut z),
                    ]);
                    let v: Columns<'_, f32, 3> =
                        Vector([cast_slice(vx), cast_slice(vy), cast_slice(vz)]);
                    match case.cap {
                        Some(b) => p.add_scaled_with(v, 0.001, b),
                        None => p.add_scaled(v, 0.001),
                    }
                }
            });
            let dist = time(TOTAL, || {
                for (x, y, z, mut d) in distance.contiguous_iter_mut(&mut world).unwrap() {
                    let p: Columns<'_, f32, 3> =
                        Vector([cast_slice(x), cast_slice(y), cast_slice(z)]);
                    let out = cast_slice_mut(&mut d);
                    match case.cap {
                        Some(b) => p.distance_squared_into_with(Vec3::ONE, out, b),
                        None => p.distance_squared_into(Vec3::ONE, out),
                    }
                }
            });
            std::hint::black_box(&world);
            [affine, integration, dist]
        });
    }
}
