//! Compare ordinary gameplay components. The math feature adds a fourth
//! world with split positions and velocities and the Cornerstone kernel.
use bevy_ecs::prelude::Component;
use std::hint::black_box;

#[path = "support/backends.rs"]
mod backends;
#[path = "support/timing.rs"]
mod timing;

#[derive(Component, ecs::Component, Clone, Copy)]
struct Position([f32; 3]);
#[derive(Component, ecs::Component, Clone, Copy)]
struct Velocity([f32; 3]);
#[derive(Component, ecs::Component, Clone, Copy)]
struct Hp(u32);
#[derive(Component, Clone, Copy)]
#[component(storage = "SparseSet")]
struct Status(u32);
impl ecs::Component for Status {
    type Columns = Vec<Self>;
    const SPARSE: bool = true;
}
#[derive(Component, ecs::Component, Clone, Copy)]
struct Collider(f32);
#[derive(Component, ecs::Component)]
struct Marker<const I: usize>;

fn spawn(i: usize) -> (Position, Velocity, Hp) {
    (Position([i as f32, 2., 3.]), Velocity([1., -2., 3.]), Hp(0))
}
fn integrate(p: &mut Position, v: &Velocity) {
    for k in 0..3 {
        p.0[k] += v.0[k] * 0.125;
    }
}
fn distance([x, y, z]: [f32; 3], col: &Collider) -> f32 {
    x * x + y * y + z * z - col.0
}
fn damage(h: &mut Hp, s: &mut Status) {
    h.0 = h.0.wrapping_add(s.0);
    s.0 = s.0.wrapping_add(1);
}
fn heal(h: &mut Hp) {
    h.0 = h.0.wrapping_add(2);
}

type Snapshot = Vec<([f32; 3], u32)>;

trait Backend: Default {
    type Id: Copy;
    fn spawn(&mut self, i: usize) -> Self::Id;
    fn despawn(&mut self, id: Self::Id);
    fn mark<const I: usize>(&mut self, id: Self::Id);
    fn collider(&mut self, id: Self::Id, enabled: bool);
    fn status(&mut self, id: Self::Id, enabled: bool);
    fn position(&self, id: Self::Id) -> [f32; 3];
    fn movement(&mut self);
    fn collision(&mut self) -> f32;
    fn damage(&mut self);
    fn heal(&mut self);
    fn extract(&mut self, out: &mut Snapshot);
}

struct Scene<B: Backend> {
    db: B,
    ids: Vec<B::Id>,
    scratch: Vec<B::Id>,
    frame: Snapshot,
    add: bool,
}
impl<B: Backend> Scene<B> {
    // Use either the gameplay mix, or an exact number of distinct layouts.
    fn new(n: usize, tables: Option<usize>) -> Self {
        let mut db = B::default();
        let mut ids = Vec::with_capacity(n);
        for i in 0..n {
            let id = db.spawn(i);
            if let Some(count) = tables {
                let table = i / (n / count);
                macro_rules! mark {
                    ($($bit:literal),+) => {$(
                        if table & (1 << $bit) != 0 { db.mark::<$bit>(id) }
                    )+};
                }
                mark!(0, 1, 2, 3, 4, 5, 6, 7, 8);
            } else {
                if i % 2 == 0 {
                    db.collider(id, true)
                }
                if i % 4 == 0 {
                    db.status(id, true)
                }
            }
            ids.push(id);
        }
        Self {
            db,
            ids,
            scratch: Vec::with_capacity(n),
            frame: Vec::with_capacity(n),
            add: true,
        }
    }

    fn lookups(&self, stride: usize) {
        for i in (0..self.ids.len()).step_by(stride) {
            let id = self.ids[(i * 7919) & (self.ids.len() - 1)];
            black_box(self.db.position(id));
        }
    }

    fn cycle(&mut self) {
        for i in 0..self.ids.len() {
            self.scratch.push(self.db.spawn(i));
        }
        for id in self.scratch.drain(..) {
            self.db.despawn(id);
        }
    }
    fn change(&mut self, stride: usize) {
        // Change disjoint sets. Leave components attached for the next tick.
        for &id in self.ids.iter().skip(1).step_by(stride) {
            self.db.status(id, self.add);
        }
        for &id in self.ids.iter().skip(3).step_by(stride) {
            self.db.collider(id, self.add);
        }
        self.add = !self.add;
    }
    fn tick(&mut self, stride: usize) {
        self.lookups(16);
        self.db.movement();
        black_box(self.db.collision());
        self.db.damage();
        self.db.heal();
        self.change(stride);
        self.frame.clear();
        self.db.extract(&mut self.frame);
        black_box(&self.frame);
    }
}

fn verify<B: Backend>() {
    // Independent scalar oracle. Check every entity after each change,
    // including the tick when previously attached statuses first run.
    let mut scene = Scene::<B>::new(256, None);
    let mut health = [0_u32; 256];
    for tick in 1..=4 {
        scene.tick(16);
        assert_eq!(scene.frame.len(), 256);
        scene.frame.sort_by_key(|(p, _)| p[0] as usize);
        let dt = tick as f32 * 0.125;
        let mut collision = 0.;
        for (i, hp) in health.iter_mut().enumerate() {
            let p = [i as f32 + dt, 2. - 2. * dt, 3. + 3. * dt];
            if i % 4 == 0 {
                *hp += tick;
            } else if i % 2 == 0 || (tick % 2 == 0 && i % 16 == 3) {
                *hp += 2;
            } else if tick % 2 == 0 && i % 16 == 1 {
                *hp += 1;
            }
            if i % 2 == 0 || (tick % 2 == 1 && i % 16 == 3) {
                collision += distance(p, &Collider(0.5));
            }
            assert_eq!(scene.db.position(scene.ids[i]), p);
            assert_eq!(scene.frame[i], (p, *hp));
        }
        // The summation order depends on table order.
        assert!((scene.db.collision() - collision).abs() < 0.00001 * collision);
    }
}

fn compare(n: usize, tables: Option<usize>) {
    use backends::*;
    let mut a = Scene::<Local<Position>>::new(n, tables);
    let mut b = Scene::<Bevy>::new(n, tables);
    let mut c = Scene::<hecs::World>::new(n, tables);
    #[cfg(feature = "math")]
    let mut d = Scene::<Local<SplitPosition>>::new(n, tables);
    macro_rules! race {
        ($name:expr,$units:expr,|$s:ident| $body:expr) => {
            timing::race(
                n,
                $name,
                $units,
                &mut [
                    &mut || {
                        let $s = &mut a;
                        $body;
                    },
                    &mut || {
                        let $s = &mut b;
                        $body;
                    },
                    &mut || {
                        let $s = &mut c;
                        $body;
                    },
                    #[cfg(feature = "math")]
                    &mut || {
                        let $s = &mut d;
                        $body;
                    },
                ],
            )
        };
    }
    if let Some(t) = tables {
        race!(&format!("movement_{t}_tables"), n, |s| s.db.movement());
    } else {
        race!("tick_light", n, |s| s.tick(256));
        race!("tick_heavy", n, |s| s.tick(16));
        race!("movement", n, |s| s.db.movement());
        race!("collision", n, |s| black_box(s.db.collision()));
        race!("status", n, |s| s.db.damage());
        race!("filtered", n, |s| s.db.heal());
        race!("lookup", n, |s| s.lookups(1));
        race!("status_toggle", n / 16, |s| {
            for &id in s.ids.iter().skip(1).step_by(16) {
                s.db.status(id, true);
                s.db.status(id, false);
            }
        });
        race!("dense_toggle", n / 16, |s| {
            for &id in s.ids.iter().skip(3).step_by(16) {
                s.db.collider(id, true);
                s.db.collider(id, false);
            }
        });
        race!("spawn_despawn", n, |s| s.cycle());
    }
    black_box((a, b, c));
    #[cfg(feature = "math")]
    black_box(d);
}

fn verify_worlds() {
    use backends::*;
    verify::<Local<Position>>();
    verify::<Bevy>();
    verify::<hecs::World>();
    #[cfg(feature = "math")]
    verify::<Local<SplitPosition>>();
}
#[test]
fn matches_scalar_simulation() {
    verify_worlds();
}

fn main() {
    verify_worlds();
    print!("population,operation,ecs,bevy_ecs,hecs");
    #[cfg(feature = "math")]
    print!(",ecs_soa_math");
    println!();
    for n in [1024, 16384, 65536] {
        compare(n, None);
    }
    for tables in [1, 64, 512] {
        compare(16384, Some(tables));
    }
}
