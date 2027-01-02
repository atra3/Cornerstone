//! CPU-only proof of concept. A single producer and a single reader each
//! own one buffer. A mutex protects only the exchange with the third buffer.
mod support;
use ecs::WorldSnapshot;
use std::{
    mem::swap,
    sync::{Condvar, Mutex},
    thread,
};

#[derive(Default)]
struct Frame {
    tick: u32,
    scene: WorldSnapshot,
}

fn main() {
    const LAST: u32 = 120;
    let (mut world, actor) = support::scene(10_000);
    let layout = support::render_layout();
    let mut write = Frame::default();
    let middle = Mutex::new(Frame::default());
    let ready = Condvar::new();

    thread::scope(|scope| {
        let renderer = scope.spawn(|| {
            let mut read = Frame::default();
            let mut consumed = 0;
            while read.tick < LAST {
                {
                    let mut pending = ready
                        .wait_while(middle.lock().unwrap(), |p| p.tick <= read.tick)
                        .unwrap();
                    swap(&mut *pending, &mut read);
                }
                // The simulation can publish again during culling.
                let visible = support::visible(&read.scene);
                assert_eq!(read.scene.len(), 10_000);
                assert_eq!(visible.count, 1100 + usize::from(read.tick % 2 == 1));
                assert_eq!(support::simulation_checksum(&read.scene), 0);
                consumed += 1;
            }
            consumed
        });

        for tick in 1..=LAST {
            let (transform, bounds) = support::pose(if tick % 2 == 1 { 0. } else { -50. });
            world.set(actor, transform).unwrap();
            world.set(actor, bounds).unwrap();
            world.snapshot_into(&layout, &mut write.scene);
            write.tick = tick;
            swap(&mut *middle.lock().unwrap(), &mut write);
            ready.notify_one();
        }
        let consumed = renderer.join().unwrap();
        println!(
            "Published {LAST}, rendered {consumed}, skipped {}, final tick {LAST}",
            LAST - consumed
        );
    });
}
