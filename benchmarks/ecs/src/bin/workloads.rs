//! Same game logic, query caching, structural edits and snapshot format in
//! both worlds. Only the representation of position and velocity changes.
use bytemuck::{Pod, Zeroable, cast_slice};
use cornerstone_math::Vector;
use ecs::{Component, Entity, Group, World};
use std::{hint::black_box, marker::PhantomData};

#[path = "support/timing.rs"]
mod timing;

#[repr(transparent)]
#[derive(Component, Copy, Clone, Pod, Zeroable)]
struct Health(u32);
#[repr(transparent)]
#[derive(Component, Copy, Clone, Pod, Zeroable)]
struct Collider(f32);
#[derive(Component)]
#[component(sparse)]
struct Status(u32);
#[derive(Component)]
struct Shield(u32);
#[derive(Component)]
struct Timer(u32);
type Buff = Group<Shield, Timer>;

#[derive(Component)]
struct Position([f32; 3]);
#[derive(Component)]
struct Velocity([f32; 3]);
#[derive(Component)]
#[component(soa(f32, 3))]
struct SplitPosition([f32; 3]);
#[derive(Component)]
#[component(soa(f32, 3))]
struct SplitVelocity([f32; 3]);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Scene {
    Light,
    Heavy,
    Arena,
    Projectiles,
    Particles,
    Crowd,
    Static,
    Strategy,
}
use Scene::*;
const SCENES: [Scene; 8] = [
    Light,
    Heavy,
    Arena,
    Projectiles,
    Particles,
    Crowd,
    Static,
    Strategy,
];
impl Scene {
    fn legacy(self) -> bool {
        matches!(self, Light | Heavy)
    }
    fn mobile(self, i: usize) -> bool {
        match self {
            Arena | Crowd => !i.is_multiple_of(4),
            Projectiles => !i.is_multiple_of(8),
            Static => i % 8 == 7,
            Strategy => i % 4 == 3,
            _ => true,
        }
    }
    fn collider(self, i: usize) -> bool {
        match self {
            Light | Heavy | Strategy => i.is_multiple_of(2),
            Particles => false,
            Projectiles | Static => true,
            Arena | Crowd => i % 4 != 3,
        }
    }
    fn lookup_stride(self) -> usize {
        match self {
            Strategy => 2,
            Crowd => 8,
            Particles => 0,
            Projectiles | Static => 64,
            _ => 16,
        }
    }
    fn change_stride(self) -> usize {
        match self {
            Heavy => 16,
            Light | Static => 256,
            Arena => 64,
            Crowd | Strategy => 32,
            _ => 0,
        }
    }
    fn recycle_stride(self) -> usize {
        match self {
            Particles => 64,
            Projectiles => 128,
            _ => 0,
        }
    }
    fn acceleration(self) -> Option<[f32; 3]> {
        match self {
            Particles | Projectiles => Some([0., -9.8125, 0.]),
            Crowd => Some([0.125, 0., -0.25]),
            _ => None,
        }
    }
}

const CENTER: [f32; 3] = [10., 0., -2.];
const RADIUS: f32 = 12.;
const RETENTION: f32 = 0.99609375;
const DT: f32 = 1. / 64.;
type Read<'a, P> = <<P as Component>::Columns as ecs::Columns<P>>::Read<'a>;
type FrameRow = [f32; 4];

trait Layout: Component {
    type Speed: Component;
    fn pair(p: [f32; 3], v: [f32; 3]) -> (Self, Self::Speed);
    fn coords(p: Read<'_, Self>) -> [f32; 3];
    fn speed(v: Read<'_, Self::Speed>) -> [f32; 3];
    fn step(w: &mut World, scene: Scene);
    fn collisions(w: &mut World, scene: Scene) -> (usize, f32);
    fn snapshot(w: &mut World, out: &mut [FrameRow]);
}

impl Layout for Position {
    type Speed = Velocity;
    fn pair(p: [f32; 3], v: [f32; 3]) -> (Self, Velocity) {
        (Self(p), Velocity(v))
    }
    fn coords(p: &Self) -> [f32; 3] {
        p.0
    }
    fn speed(v: &Velocity) -> [f32; 3] {
        v.0
    }
    fn step(w: &mut World, scene: Scene) {
        if let Some(a) = scene.acceleration() {
            w.query::<(&mut Self, &mut Velocity)>()
                .unwrap()
                .batches(|_, p, v| {
                    for (p, v) in p.iter_mut().zip(v) {
                        for (k, acc) in a.into_iter().enumerate() {
                            v.0[k] = (v.0[k] + acc * DT) * RETENTION;
                            p.0[k] += v.0[k] * DT;
                        }
                    }
                });
        } else {
            let dt = if scene.legacy() { 0.125 } else { DT };
            w.query::<(&mut Self, &Velocity)>()
                .unwrap()
                .batches(|_, p, v| {
                    for (p, v) in p.iter_mut().zip(v) {
                        for k in 0..3 {
                            p.0[k] += v.0[k] * dt;
                        }
                    }
                });
        }
    }
    fn collisions(w: &mut World, scene: Scene) -> (usize, f32) {
        let (mut hits, mut sum) = (0, 0.);
        w.query::<(&Self, &Collider)>().unwrap().batches(|_, p, c| {
            if scene.legacy() {
                for (p, c) in p.iter().zip(c) {
                    let [x, y, z] = p.0;
                    sum += x * x + y * y + z * z - c.0;
                }
            } else {
                hits += p
                    .iter()
                    .zip(c)
                    .filter(|(p, c)| {
                        let [x, y, z] = p.0;
                        let (x, y, z) = (x - CENTER[0], y - CENTER[1], z - CENTER[2]);
                        let r = c.0 + RADIUS;
                        x * x + y * y + z * z <= r * r
                    })
                    .count()
            }
        });
        (hits, sum)
    }
    fn snapshot(w: &mut World, mut out: &mut [FrameRow]) {
        w.query::<(&Self, &Health)>().unwrap().batches(|ids, p, h| {
            let dst = out.split_off_mut(..ids.len()).unwrap();
            for ((d, p), h) in dst.iter_mut().zip(p).zip(h) {
                let [x, y, z] = p.0;
                *d = [x, y, z, f32::from_bits(h.0)];
            }
        });
        assert!(out.is_empty());
    }
}
impl Layout for SplitPosition {
    type Speed = SplitVelocity;
    fn pair(p: [f32; 3], v: [f32; 3]) -> (Self, SplitVelocity) {
        (Self(p), SplitVelocity(v))
    }
    fn coords(p: Self) -> [f32; 3] {
        p.0
    }
    fn speed(v: SplitVelocity) -> [f32; 3] {
        v.0
    }
    fn step(w: &mut World, scene: Scene) {
        if let Some(a) = scene.acceleration() {
            w.query::<(&mut Self, &mut SplitVelocity)>()
                .unwrap()
                .batches(|_, p, v| Vector(p).integrate(Vector(v), Vector(a), RETENTION, DT));
        } else {
            let dt = if scene.legacy() { 0.125 } else { DT };
            w.query::<(&mut Self, &SplitVelocity)>()
                .unwrap()
                .batches(|_, p, v| Vector(p).add_scaled(Vector(v), dt));
        }
    }
    fn collisions(w: &mut World, scene: Scene) -> (usize, f32) {
        let (mut hits, mut sum) = (0, 0.);
        w.query::<(&Self, &Collider)>()
            .unwrap()
            .batches(|_, [x, y, z], c| {
                if scene.legacy() {
                    for (((&x, &y), &z), c) in x.iter().zip(y).zip(z).zip(c) {
                        sum += x * x + y * y + z * z - c.0;
                    }
                } else {
                    hits += Vector([x, y, z]).count_overlaps(cast_slice(c), Vector(CENTER), RADIUS);
                }
            });
        (hits, sum)
    }
    fn snapshot(w: &mut World, mut out: &mut [FrameRow]) {
        w.query::<(&Self, &Health)>()
            .unwrap()
            .batches(|ids, [x, y, z], h| {
                let dst = out.split_off_mut(..ids.len()).unwrap();
                Vector([x, y, z, cast_slice(h)]).interleave_into(dst);
            });
        assert!(out.is_empty());
    }
}

struct Simulation<L> {
    w: World,
    scene: Scene,
    ids: Vec<Entity>,
    targets: Vec<Entity>,
    statuses: Vec<Entity>,
    colliders: Vec<Entity>,
    buffs: Vec<Entity>,
    frame: Vec<FrameRow>,
    tick: usize,
    layout: PhantomData<L>,
}

impl<L: Layout> Simulation<L> {
    fn spawn(w: &mut World, scene: Scene, i: usize) -> Entity {
        let (p, v) = L::pair(
            [
                (i % 113) as f32 - 40.,
                (i % 13) as f32 - 6.,
                (i % 71) as f32 - 35.,
            ],
            [1., -2., 3.],
        );
        let id = if scene.mobile(i) {
            w.spawn((p, v, Health(0)))
        } else {
            w.spawn((p, Health(0)))
        };
        if scene.collider(i) {
            w.insert(id, Collider(0.5)).unwrap()
        }
        if scene != Particles && i.is_multiple_of(4) {
            w.insert(id, Status(1)).unwrap()
        }
        id
    }
    fn new(scene: Scene, n: usize) -> Self {
        let mut w = World::new();
        let ids: Vec<_> = (0..n).map(|i| Self::spawn(&mut w, scene, i)).collect();
        let mut targets = Vec::new();
        let mut seed = 4711_u32;
        let stride = scene.lookup_stride();
        if let Some(count) = n.checked_div(stride) {
            for i in 0..count {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let mut j = if scene.legacy() {
                    (i * stride * 7919) % n
                } else {
                    (seed >> 8) as usize % n
                };
                // Keep target IDs alive when recycling projectiles.
                if scene.recycle_stride() != 0 && j % scene.recycle_stride() == 7 {
                    j -= 1;
                }
                targets.push(ids[j]);
            }
        }
        let changes = |offset| -> Vec<_> {
            let stride = scene.change_stride();
            if stride == 0 {
                return vec![];
            }
            ids.iter().copied().skip(offset).step_by(stride).collect()
        };
        let statuses = changes(1);
        let colliders = if scene == Static { vec![] } else { changes(3) };
        let buffs = if scene.legacy() { vec![] } else { changes(5) };
        Self {
            w,
            scene,
            ids,
            targets,
            statuses,
            colliders,
            buffs,
            frame: vec![[0.; 4]; n],
            tick: 0,
            layout: PhantomData,
        }
    }
    fn changes(&mut self) {
        let w = &mut self.w;
        if self.tick.is_multiple_of(2) {
            w.insert_batch(self.statuses.iter().map(|&id| (id, Status(1))))
                .unwrap();
            w.insert_batch(self.colliders.iter().map(|&id| (id, Collider(0.5))))
                .unwrap();
            w.insert_batch(
                self.buffs
                    .iter()
                    .map(|&id| (id, Group(Shield(100), Timer(10)))),
            )
            .unwrap();
        } else {
            w.remove_batch::<Status>(&self.statuses).unwrap();
            w.remove_batch::<Collider>(&self.colliders).unwrap();
            w.remove_batch::<Buff>(&self.buffs).unwrap();
        }
        let step = self.scene.recycle_stride();
        if step != 0 {
            for i in (7..self.ids.len()).step_by(step) {
                w.despawn(self.ids[i]).unwrap();
                self.ids[i] = Self::spawn(w, self.scene, i);
            }
        }
    }

    fn lookups(&self) -> f32 {
        let mut aim = 0.;
        if !self.targets.is_empty() {
            for p in self.w.read_many::<L>(&self.targets) {
                let [x, y, z] = L::coords(p.unwrap());
                aim += x + y + z;
            }
        }
        aim
    }

    fn run(&mut self) -> (usize, f32, f32) {
        let aim = self.lookups();
        let w = &mut self.w;
        L::step(w, self.scene);
        let (hits, sum) = L::collisions(w, self.scene);
        w.query::<(&mut Health, &mut Status)>()
            .unwrap()
            .each(|_, h, s| {
                h.0 = h.0.wrapping_add(s.0);
                s.0 = s.0.wrapping_add(1);
            });
        w.query::<(&mut Health,)>()
            .unwrap()
            .with::<Collider>()
            .without::<Status>()
            .each(|_, h| h.0 = h.0.wrapping_add(2));
        if !self.buffs.is_empty() {
            w.query::<(&mut Buff,)>()
                .unwrap()
                .packed(|_, _, (shields, timers)| {
                    for (s, t) in shields.iter_mut().zip(timers) {
                        s.0 += 1;
                        t.0 -= 1;
                    }
                });
        }
        self.changes();
        L::snapshot(&mut self.w, &mut self.frame);
        self.tick += 1;
        black_box(&self.frame);
        (hits, sum, aim)
    }
}

fn verify(scene: Scene) {
    let mut a = Simulation::<Position>::new(scene, 1031);
    let mut b = Simulation::<SplitPosition>::new(scene, 1031);
    for _ in 0..6 {
        assert_eq!(a.run(), b.run());
        for (x, y) in a.frame.iter().zip(&b.frame) {
            assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits));
        }
        for (&i, &j) in a.ids.iter().zip(&b.ids) {
            assert_eq!(
                a.w.read::<Position>(i).unwrap().0,
                b.w.read::<SplitPosition>(j).unwrap().0
            );
            assert_eq!(
                a.w.read::<Velocity>(i).map(Position::speed),
                b.w.read::<SplitVelocity>(j).map(SplitPosition::speed)
            );
            assert_eq!(
                a.w.read::<Health>(i).unwrap().0,
                b.w.read::<Health>(j).unwrap().0
            );
        }
    }
}
#[test]
fn same_simulation() {
    for scene in SCENES {
        verify(scene);
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    Tick,
    Movement,
    Collision,
    Extraction,
    Lookups,
    OrderedLookups,
    Changes,
}

impl<L: Layout> Simulation<L> {
    fn measure(&mut self, phase: Phase) {
        match phase {
            Phase::Tick => {
                black_box(self.run());
            }
            Phase::Movement => L::step(&mut self.w, self.scene),
            Phase::Collision => {
                black_box(L::collisions(&mut self.w, self.scene));
            }
            Phase::Extraction => {
                L::snapshot(&mut self.w, &mut self.frame);
                black_box(&self.frame);
            }
            Phase::Lookups | Phase::OrderedLookups => {
                black_box(self.lookups());
            }
            Phase::Changes => {
                self.changes();
                self.tick += 1;
            }
        }
    }
}

fn main() {
    let systems = std::env::args().any(|a| a == "--systems");
    println!("population,case,ordinary,soa");
    for scene in SCENES {
        if systems && !matches!(scene, Heavy | Arena | Strategy) {
            continue;
        }
        verify(scene);
        let phases: &[Phase] = if systems {
            &[
                Phase::Movement,
                Phase::Collision,
                Phase::Extraction,
                Phase::Lookups,
                Phase::OrderedLookups,
                Phase::Changes,
            ]
        } else {
            &[Phase::Tick]
        };
        for n in [1024, 16384, 65536] {
            for &phase in phases {
                let mut a = Simulation::<Position>::new(scene, n);
                let mut b = Simulation::<SplitPosition>::new(scene, n);
                if phase == Phase::OrderedLookups {
                    a.w.order_by_storage(&mut a.targets).unwrap();
                    b.w.order_by_storage(&mut b.targets).unwrap();
                }
                timing::race(
                    n,
                    &format!("{scene:?}_{phase:?}"),
                    n,
                    &mut [&mut || a.measure(phase), &mut || b.measure(phase)],
                );
                black_box((a, b));
            }
        }
    }
}
