use super::*;
use bevy_ecs::prelude::{QueryState, With, Without, World};
use std::marker::PhantomData;

type Read<'a, P> = <<P as ecs::Component>::Columns as ecs::Columns<P>>::Read<'a>;

trait LocalPosition: ecs::Component {
    type Speed: ecs::Component;
    fn pair(p: Position, v: Velocity) -> (Self, Self::Speed);
    fn coords(p: Read<'_, Self>) -> [f32; 3];
    fn movement(world: &mut ecs::World);
}
impl LocalPosition for Position {
    type Speed = Velocity;
    fn pair(p: Position, v: Velocity) -> (Self, Self::Speed) {
        (p, v)
    }
    fn coords(p: &Position) -> [f32; 3] {
        p.0
    }
    fn movement(world: &mut ecs::World) {
        world
            .query::<(&mut Position, &Velocity)>()
            .unwrap()
            .each(|_, p, v| integrate(p, v));
    }
}

#[cfg(feature = "math")]
#[derive(ecs::Component)]
#[component(soa(f32, 3))]
pub struct SplitPosition(cornerstone_math::Vec3);
#[cfg(feature = "math")]
#[derive(ecs::Component)]
#[component(soa(f32, 3))]
pub struct SplitVelocity(cornerstone_math::Vec3);
#[cfg(feature = "math")]
impl LocalPosition for SplitPosition {
    type Speed = SplitVelocity;
    fn pair(p: Position, v: Velocity) -> (Self, Self::Speed) {
        (Self(p.0.into()), SplitVelocity(v.0.into()))
    }
    fn coords(p: Self) -> [f32; 3] {
        p.0.0
    }
    fn movement(world: &mut ecs::World) {
        use cornerstone_math::Vector;
        world
            .query::<(&mut Self, &SplitVelocity)>()
            .unwrap()
            .batches(|_, p, v| Vector(p).add_scaled(Vector(v), 0.125));
    }
}

pub struct Local<P>(ecs::World, PhantomData<P>);
impl<P> Default for Local<P> {
    fn default() -> Self {
        Self(ecs::World::new(), PhantomData)
    }
}
impl<P: LocalPosition> Backend for Local<P> {
    type Id = ecs::Entity;
    fn spawn(&mut self, i: usize) -> Self::Id {
        let (p, v, h) = spawn(i);
        let (p, v) = P::pair(p, v);
        self.0.spawn((p, v, h))
    }
    fn despawn(&mut self, id: Self::Id) {
        self.0.despawn(id).unwrap();
    }
    fn mark<const I: usize>(&mut self, id: Self::Id) {
        self.0.insert(id, Marker::<I>).unwrap();
    }
    fn collider(&mut self, id: Self::Id, enabled: bool) {
        if enabled {
            self.0.insert(id, Collider(0.5)).unwrap();
        } else {
            self.0.remove::<Collider>(id).unwrap();
        }
    }
    fn status(&mut self, id: Self::Id, enabled: bool) {
        if enabled {
            self.0.insert(id, Status(1)).unwrap();
        } else {
            self.0.remove::<Status>(id).unwrap();
        }
    }
    fn position(&self, id: Self::Id) -> [f32; 3] {
        P::coords(self.0.read::<P>(id).unwrap())
    }
    fn movement(&mut self) {
        P::movement(&mut self.0)
    }
    fn collision(&mut self) -> f32 {
        let mut sum = 0.;
        self.0
            .query::<(&P, &Collider)>()
            .unwrap()
            .each(|_, p, c| sum += distance(P::coords(p), c));
        sum
    }
    fn damage(&mut self) {
        self.0
            .query::<(&mut Hp, &mut Status)>()
            .unwrap()
            .each(|_, h, s| damage(h, s));
    }
    fn heal(&mut self) {
        self.0
            .query::<(&mut Hp,)>()
            .unwrap()
            .with::<Collider>()
            .without::<Status>()
            .each(|_, h| heal(h));
    }
    fn extract(&mut self, out: &mut Snapshot) {
        self.0
            .query::<(&P, &Hp)>()
            .unwrap()
            .each(|_, p, h| out.push((P::coords(p), h.0)));
    }
}

type Healing = QueryState<&'static mut Hp, (With<Collider>, Without<Status>)>;
pub struct Bevy {
    world: World,
    motion: QueryState<(&'static mut Position, &'static Velocity)>,
    collision: QueryState<(&'static Position, &'static Collider)>,
    status: QueryState<(&'static mut Hp, &'static mut Status)>,
    heal: Healing,
    extract: QueryState<(&'static Position, &'static Hp)>,
}
impl Default for Bevy {
    fn default() -> Self {
        let mut world = World::new();
        Self {
            motion: world.query(),
            collision: world.query(),
            status: world.query(),
            heal: world.query_filtered(),
            extract: world.query(),
            world,
        }
    }
}
impl Backend for Bevy {
    type Id = bevy_ecs::entity::Entity;
    fn spawn(&mut self, i: usize) -> Self::Id {
        self.world.spawn(spawn(i)).id()
    }
    fn despawn(&mut self, id: Self::Id) {
        self.world.despawn(id);
    }
    fn mark<const I: usize>(&mut self, id: Self::Id) {
        self.world.entity_mut(id).insert(Marker::<I>);
    }
    fn collider(&mut self, id: Self::Id, enabled: bool) {
        let mut e = self.world.entity_mut(id);
        if enabled {
            e.insert(Collider(0.5));
        } else {
            e.remove::<Collider>();
        }
    }
    fn status(&mut self, id: Self::Id, enabled: bool) {
        let mut e = self.world.entity_mut(id);
        if enabled {
            e.insert(Status(1));
        } else {
            e.remove::<Status>();
        }
    }
    fn position(&self, id: Self::Id) -> [f32; 3] {
        self.world.get::<Position>(id).unwrap().0
    }
    fn movement(&mut self) {
        for (mut p, v) in self.motion.iter_mut(&mut self.world) {
            integrate(&mut p, v)
        }
    }
    fn collision(&mut self) -> f32 {
        let mut sum = 0.;
        for (p, c) in self.collision.iter(&self.world) {
            sum += distance(p.0, c)
        }
        sum
    }
    fn damage(&mut self) {
        for (mut h, mut s) in self.status.iter_mut(&mut self.world) {
            damage(&mut h, &mut s)
        }
    }
    fn heal(&mut self) {
        for mut h in self.heal.iter_mut(&mut self.world) {
            heal(&mut h)
        }
    }
    fn extract(&mut self, out: &mut Snapshot) {
        for (p, h) in self.extract.iter(&self.world) {
            out.push((p.0, h.0))
        }
    }
}

impl Backend for hecs::World {
    type Id = hecs::Entity;
    fn spawn(&mut self, i: usize) -> Self::Id {
        self.spawn(spawn(i))
    }
    fn despawn(&mut self, id: Self::Id) {
        self.despawn(id).unwrap();
    }
    fn mark<const I: usize>(&mut self, id: Self::Id) {
        self.insert_one(id, Marker::<I>).unwrap();
    }
    fn collider(&mut self, id: Self::Id, enabled: bool) {
        if enabled {
            self.insert_one(id, Collider(0.5)).unwrap();
        } else {
            self.remove_one::<Collider>(id).unwrap();
        }
    }
    fn status(&mut self, id: Self::Id, enabled: bool) {
        if enabled {
            self.insert_one(id, Status(1)).unwrap();
        } else {
            self.remove_one::<Status>(id).unwrap();
        }
    }
    fn position(&self, id: Self::Id) -> [f32; 3] {
        self.get::<&Position>(id).unwrap().0
    }
    fn movement(&mut self) {
        for (p, v) in self.query_mut::<(&mut Position, &Velocity)>() {
            integrate(p, v)
        }
    }
    fn collision(&mut self) -> f32 {
        let mut sum = 0.;
        for (p, c) in self.query_mut::<(&Position, &Collider)>() {
            sum += distance(p.0, c)
        }
        sum
    }
    fn damage(&mut self) {
        for (h, s) in self.query_mut::<(&mut Hp, &mut Status)>() {
            damage(h, s)
        }
    }
    fn heal(&mut self) {
        for h in self
            .query_mut::<&mut Hp>()
            .with::<&Collider>()
            .without::<&Status>()
        {
            heal(h)
        }
    }
    fn extract(&mut self, out: &mut Snapshot) {
        for (p, h) in self.query_mut::<(&Position, &Hp)>() {
            out.push((p.0, h.0))
        }
    }
}
