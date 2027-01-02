//! Shared deterministic CPU scene. All objects have render data. Half also
//! carry a marker, making two distinct dense tables.
use ecs::{Component, Entity, SnapshotLayout, World, WorldSnapshot};

#[derive(Component, Clone, Copy)]
pub struct Transform(pub [f32; 16]);
#[derive(Component, Clone, Copy)]
pub struct Mesh(pub u32);
#[derive(Component, Clone, Copy)]
pub struct Material(pub u32);
#[derive(Component, Clone, Copy)]
pub struct Simulation(pub [u32; 16]);
#[derive(Component, Clone, Copy)]
pub struct Dynamic;
#[derive(Component)]
#[component(soa(f32, 4))]
pub struct Bounds(pub [f32; 4]);

pub fn pose(x: f32) -> (Transform, Bounds) {
    let mut m = [0.; 16];
    for i in [0, 5, 10, 15] {
        m[i] = 1.;
    }
    m[3] = x;
    m[11] = -10.;
    (Transform(m), Bounds([x, 0., -10., 0.25]))
}

pub fn scene(count: u32) -> (World, Entity) {
    let mut world = World::new();
    let mut first = None;
    for i in 0..count {
        let (transform, bounds) = pose((i % 100) as f32 - 50.);
        let mesh = Mesh(i % 11);
        let material = Material(i % 7);
        let sim = Simulation([i; 16]);
        let id = if i % 2 == 0 {
            world.spawn((transform, bounds, mesh, material, sim, Dynamic))
        } else {
            world.spawn((transform, bounds, mesh, material, sim))
        };
        first.get_or_insert(id);
    }
    (world, first.unwrap())
}

pub fn render_layout() -> SnapshotLayout {
    SnapshotLayout::new()
        .include::<Transform>()
        .include::<Bounds>()
        .include::<Mesh>()
        .include::<Material>()
}

#[derive(Debug, Default, PartialEq)]
pub struct Visible {
    pub count: usize,
    pub checksum: u64,
}

// Sphere vs orthographic view. Only visible rows need object data.
pub fn cull(
    out: &mut Visible,
    bounds: [&[f32]; 4],
    transforms: &[Transform],
    meshes: &[Mesh],
    materials: &[Material],
) {
    let [x, y, z, r] = bounds;
    for i in 0..x.len() {
        if x[i].abs() > 5. + r[i]
            || y[i].abs() > 5. + r[i]
            || z[i] - r[i] > -1.
            || z[i] + r[i] < -100.
        {
            continue;
        }
        out.count += 1;
        out.checksum +=
            u64::from(transforms[i].0[3].to_bits() ^ meshes[i].0 ^ (materials[i].0 << 16));
    }
}

pub fn visible(frame: &WorldSnapshot) -> Visible {
    let mut out = Visible::default();
    frame
        .query::<(&Bounds, &Transform, &Mesh, &Material)>()
        .batches(|_, b, t, m, a| cull(&mut out, b, t, m, a));
    out
}

pub fn simulation_checksum(frame: &WorldSnapshot) -> u64 {
    let mut sum = 0;
    frame.query::<(&Simulation,)>().batches(|_, data| {
        sum += data.iter().map(|s| u64::from(s.0[0])).sum::<u64>();
    });
    sum
}
