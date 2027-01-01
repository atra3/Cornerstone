//! Run with cargo run --release --bin kernel. Output is ns per input entity.
use bevy_ecs::prelude::{Component, World};
use cornerstone_math::{Vec3, Vector};
use std::hint::black_box;
#[path = "support/timing.rs"]
mod timing;

#[derive(ecs::Component, Clone, Copy)]
#[component(soa(f32, 3))]
struct P(Vec3);
#[derive(ecs::Component, Clone, Copy)]
#[component(soa(f32, 3))]
struct V(Vec3);
fn main() {
    println!("population,operation,ecs,bevy_ecs,hecs");
    for tables in [1, 64, 512] {
        same_kernel(16384, tables)
    }
}

// Give every library the exact same SoA kernel, including a fragmented case.
fn same_kernel(n: usize, tables: usize) {
    use bytemuck::{Pod, Zeroable, cast_slice, cast_slice_mut};
    macro_rules! scalar {
        ($($t:ident),+) => {$(
            #[derive(Component,Clone,Copy,Pod,Zeroable)]
            #[repr(transparent)]
            struct $t(f32);
        )+};
    }
    scalar!(X, Y, Z, Dx, Dy, Dz);
    #[derive(Component, ecs::Component)]
    struct Marker<const I: usize>;

    let mut a = ecs::World::new();
    let mut b = World::new();
    let mut c = hecs::World::new();
    for i in 0..n {
        let p = P(Vector([(i % 113) as f32, 2., 3.]));
        let v = V(Vector([1., -2., 3.]));
        let [x, y, z] = p.0.0;
        let [dx, dy, dz] = v.0.0;
        let scalars = (X(x), Y(y), Z(z), Dx(dx), Dy(dy), Dz(dz));
        let e = a.spawn((p, v));
        let mut f = b.spawn(scalars);
        let g = c.spawn(scalars);
        let t = i / (n / tables);
        macro_rules! mark {
            ($($bit:literal),+) => {$(
                if t & (1 << $bit) != 0 {
                    a.insert(e,Marker::<$bit>).unwrap();
                    f.insert(Marker::<$bit>);
                    c.insert_one(g,Marker::<$bit>).unwrap();
                }
            )+};
        }
        mark!(0, 1, 2, 3, 4, 5, 6, 7, 8);
    }
    let mut motion = b.query::<(&mut X, &mut Y, &mut Z, &Dx, &Dy, &Dz)>();
    let mut batches = 0;
    a.query::<(&P, &V)>().unwrap().batches(|ids, _, _| {
        batches += 1;
        assert_eq!(ids.len(), n / tables);
    });
    assert_eq!(batches, tables);
    assert_eq!(
        motion
            .contiguous_iter(&b)
            .unwrap()
            .filter(|t| !t.0.is_empty())
            .count(),
        tables
    );
    assert_eq!(c.archetypes().filter(|t| !t.is_empty()).count(), tables);
    let mut local = || {
        a.query::<(&mut P, &V)>()
            .unwrap()
            .batches(|_, p, v| Vector(p).add_scaled(Vector(v), 0.125));
    };
    let mut bevy = || {
        for (mut x, mut y, mut z, dx, dy, dz) in motion.contiguous_iter_mut(&mut b).unwrap() {
            Vector([
                cast_slice_mut::<X, f32>(&mut x),
                cast_slice_mut(&mut y),
                cast_slice_mut(&mut z),
            ])
            .add_scaled(
                Vector([cast_slice(dx), cast_slice(dy), cast_slice(dz)]),
                0.125,
            );
        }
    };
    let mut hecs = || {
        for t in c.archetypes().filter(|t| !t.is_empty()) {
            let mut x = t.get::<&mut X>().unwrap();
            let mut y = t.get::<&mut Y>().unwrap();
            let mut z = t.get::<&mut Z>().unwrap();
            let dx = t.get::<&Dx>().unwrap();
            let dy = t.get::<&Dy>().unwrap();
            let dz = t.get::<&Dz>().unwrap();
            Vector([
                cast_slice_mut::<X, f32>(&mut x),
                cast_slice_mut(&mut y),
                cast_slice_mut(&mut z),
            ])
            .add_scaled(
                Vector([cast_slice(&dx), cast_slice(&dy), cast_slice(&dz)]),
                0.125,
            );
        }
    };
    timing::race(
        n,
        &format!("soa_{tables}_tables"),
        n,
        &mut [&mut local, &mut bevy, &mut hecs],
    );
    black_box((a, b, c));
}
