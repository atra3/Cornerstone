//! Steady-state timings with three caller-owned destinations. No threads,
//! GPU, scene construction, allocation warmup or printing in timed regions.
#[path = "../examples/support/mod.rs"]
mod support;

use ecs::{Entity, WorldSnapshot};
use std::{hint::black_box, time::Instant};
use support::{Bounds, Material, Mesh, Simulation, Transform, Visible};

fn measure(n: u32, label: &str, mut run: impl FnMut(usize)) {
    let mut times = [0u128; 201];
    for i in 0..12 {
        run(i % 3);
    }
    for (i, t) in times.iter_mut().enumerate() {
        let start = Instant::now();
        run(i % 3);
        *t = start.elapsed().as_nanos();
    }
    times.sort_unstable();
    println!("{n},{label},{},{}", times[100], times[190]);
}

fn main() {
    let bytes = size_of::<Entity>()
        + size_of::<Transform>()
        + size_of::<Mesh>()
        + size_of::<Material>()
        + size_of::<[f32; 4]>();
    println!(
        "# bytes per row: selected {bytes}, all {}",
        bytes + size_of::<Simulation>()
    );
    println!("rows,operation,median_ns,p95_ns");
    for n in [10_000, 100_000] {
        let (mut world, _) = support::scene(n);
        let selected = support::render_layout();
        let full = support::render_layout()
            .include::<Simulation>()
            .include::<support::Dynamic>();
        let mut buffers: [WorldSnapshot; 3] = std::array::from_fn(|_| WorldSnapshot::new());
        let mut direct = || {
            let mut out = Visible::default();
            world
                .query::<(&Bounds, &Transform, &Mesh, &Material)>()
                .unwrap()
                .batches(|_, b, t, m, a| support::cull(&mut out, b, t, m, a));
            out
        };
        let reference = direct();
        assert_eq!(reference.count, n as usize * 11 / 100);
        measure(n, "live_cull", |_| {
            black_box(direct());
        });
        for (label, layout) in [("all_copy", &full), ("selected_copy", &selected)] {
            measure(n, label, |i| {
                world.snapshot_into(layout, &mut buffers[i]);
                black_box(&buffers[i]);
            });
            for snapshot in &buffers {
                assert_eq!(support::visible(snapshot), reference);
                let expected = if label == "all_copy" {
                    u64::from(n) * u64::from(n - 1) / 2
                } else {
                    0
                };
                assert_eq!(support::simulation_checksum(snapshot), expected);
            }
        }
        measure(n, "snapshot_cull", |i| {
            black_box(support::visible(&buffers[i]));
        });
        measure(n, "selected_copy_and_cull", |i| {
            world.snapshot_into(&selected, &mut buffers[i]);
            black_box(support::visible(&buffers[i]));
        });
    }
}
