//! Resolve heterogeneous columns on the owner thread.
//! Only typed borrows and immutable row metadata enter a query view.
use super::*;
use std::{any::type_name, fmt};

/// How a selection borrows a component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessMode {
    Read,
    Write,
}

/// Two incompatible requests in a split. Query positions start at one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryConflict {
    pub component: &'static str,
    pub first: (usize, AccessMode),
    pub second: (usize, AccessMode),
}
impl fmt::Display for QueryConflict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (a, x) = self.first;
        let (b, y) = self.second;
        write!(
            f,
            "conflicting access to {} (query {a} {x:?}, query {b} {y:?})",
            self.component
        )
    }
}
impl std::error::Error for QueryConflict {}
impl From<QueryConflict> for AccessError {
    fn from(_: QueryConflict) -> Self {
        Self::ConflictingAccess
    }
}

/// A typed request with no world borrow.
pub struct QuerySpec<Q, F = ()>(PhantomData<fn() -> (Q, F)>);

/// Describe one query for [`World::split_queries`]. Use a tuple of one to
/// six references, just as for [`World::query`]. For example,
/// `select::<(&mut A, &B)>()` requests write access to `A` and read access to `B`.
pub fn select<Q: Selection>() -> QuerySpec<Q> {
    QuerySpec(PhantomData)
}
impl<Q, F> QuerySpec<Q, F> {
    /// Require the component to be present without borrowing its value.
    pub fn with<C: Component>(self) -> QuerySpec<Q, (F, Filter<C, true>)> {
        QuerySpec(PhantomData)
    }
    /// Require the component to be absent.
    pub fn without<C: Component>(self) -> QuerySpec<Q, (F, Filter<C, false>)> {
        QuerySpec(PhantomData)
    }
}

// Each distinct component has a single slot. Duplicate readers copy the
// shared reference. Taking a writer consumes its unique reference.
struct Slot<'w> {
    key: TypeId,
    first: (usize, AccessMode),
    data: Option<Borrow<'w>>,
}
#[derive(Default)]
pub struct Requests<'w>(Vec<Slot<'w>>);
impl<'w> Requests<'w> {
    pub(super) fn add<A: Access>(&mut self, n: usize) -> Result<usize, QueryConflict> {
        let key = TypeId::of::<A::C>();
        let mode = if A::WRITE {
            AccessMode::Write
        } else {
            AccessMode::Read
        };
        if let Some((i, slot)) = self.0.iter().enumerate().find(|(_, s)| s.key == key) {
            if A::WRITE || slot.first.1 == AccessMode::Write {
                return Err(QueryConflict {
                    component: type_name::<A::C>(),
                    first: slot.first,
                    second: (n, mode),
                });
            }
            return Ok(i);
        }
        self.0.push(Slot {
            key,
            first: (n, mode),
            data: None,
        });
        Ok(self.0.len() - 1)
    }
    fn load(&mut self, dense: &'w mut [Column], sparse: &'w mut [Column]) {
        for slot in &mut self.0 {
            slot.data = None;
        }
        for col in dense.iter_mut().chain(sparse) {
            if let Some(slot) = self.0.iter_mut().find(|s| s.key == col.key) {
                slot.data = Some(match slot.first.1 {
                    AccessMode::Write => Borrow::Exclusive(col.data.as_mut()),
                    AccessMode::Read => Borrow::Shared(col.data.as_ref()),
                });
            }
        }
    }
    pub(super) fn get(&mut self, i: usize) -> Option<Borrow<'w>> {
        let data = &mut self.0[i].data;
        match data {
            Some(Borrow::Shared(x)) => Some(Borrow::Shared(*x)),
            _ => data.take(),
        }
    }
}

// Compare all pairs of references, including pairs inside the same selection.
// A compatible pair has one possible marker. If the compiler can prove an
// overlap, two impls match and inference fails (E0283). Generic type parameters
// can hide equality, so Requests::add must still check the actual TypeIds.
pub struct Allowed;
pub struct ConflictingBorrow;
pub trait CompatibleAccess<Rhs, Check> {}
impl<L, R> CompatibleAccess<R, Allowed> for L {}
impl<C> CompatibleAccess<&mut C, ConflictingBorrow> for &C {}
impl<C> CompatibleAccess<&C, ConflictingBorrow> for &mut C {}
impl<C> CompatibleAccess<&mut C, ConflictingBorrow> for &mut C {}

pub trait CompatibleWithAll<Rest, Check> {}
impl<A> CompatibleWithAll<(), ()> for A {}
impl<A, B, Rest, Pair, Others> CompatibleWithAll<(B, Rest), (Pair, Others)> for A where
    A: CompatibleAccess<B, Pair> + CompatibleWithAll<Rest, Others>
{
}

pub trait Disjoint<Check> {}
impl Disjoint<()> for () {}
impl<A, Rest, HeadCheck, TailCheck> Disjoint<(HeadCheck, TailCheck)> for (A, Rest)
where
    A: CompatibleWithAll<Rest, HeadCheck>,
    Rest: Disjoint<TailCheck>,
{
}

pub trait SplitQueries {
    type Accesses;
    type Views<'w>;
    fn split(self, world: &mut World) -> Result<Self::Views<'_>, QueryConflict>;
}

macro_rules! split {
    ($($i:tt => $q:ident:$f:ident:$view:ident),+) => {
        impl<$($q: Selection, $f: Filters),+> SplitQueries for ($(QuerySpec<$q, $f>,)+) {
            type Accesses = split!(@list $($q),+);
            type Views<'w> = ($(QueryView<'w, $q, $f>,)+);

            fn split(self, world: &mut World) -> Result<Self::Views<'_>, QueryConflict> {
                let mut requests = Requests::default();
                let slots = ($($q::register(&mut requests, $i + 1)?,)+);
                $(let mut $view = Vec::new();)+

                for table in &mut world.tables {
                    if table.ids.is_empty() {
                        continue;
                    }
                    let matches = [$($f::matches_table(&|key| table.has(key))),+];
                    if !matches.contains(&true) {
                        continue;
                    }
                    requests.load(&mut table.columns, &mut table.sparse.columns);
                    $(
                        if matches[$i] && let Some(held) = $q::take(&slots.$i, &mut requests) {
                            $view.push(ViewTable {
                                ids: &table.ids,
                                indices: &table.sparse.indices,
                                held,
                            });
                        }
                    )+
                }
                Ok(($(QueryView { parts: $view, filter: PhantomData },)+))
            }
        }
    };
    (@list) => { () };
    (@list $head:ident $(, $rest:ident)*) => {
        <$head as Selection>::AppendTo<split!(@list $($rest),*)>
    };
}
split!(0 => A:F:a, 1 => B:G:b);
split!(0 => A:F:a, 1 => B:G:b, 2 => C:H:c);
split!(0 => A:F:a, 1 => B:G:b, 2 => C:H:c, 3 => D:I:d);

impl World {
    /// Borrow two to four independent queries together, in request order.
    ///
    /// Each view can be passed to a system, used locally, or moved into a
    /// scoped thread. The caller decides how many views each system takes.
    /// Access is checked across the whole split, even within one selection.
    /// Any number of readers can share a component. A writer needs sole
    /// access to that component, even when filters would separate the rows.
    ///
    /// Concrete conflicts cause an inference error (E0283) mentioning
    /// `CompatibleAccess` and the conflicting pair. If different generic
    /// parameters resolve to the same component, this method returns a
    /// [`QueryConflict`] before borrowing any columns.
    ///
    /// ```rust
    /// use ecs::{Component, World, select};
    /// #[derive(Component)] struct Position(f32);
    /// #[derive(Component)] struct Velocity(f32);
    /// #[derive(Component)] struct Animation(f32);
    /// #[derive(Component)] struct PlaybackRate(f32);
    /// let mut world = World::new();
    /// let id = world.spawn((Position(0.), Velocity(1.), Animation(0.), PlaybackRate(2.)));
    /// let (mut movement, mut animation) = world.split_queries((
    ///     select::<(&mut Position, &Velocity)>(),
    ///     select::<(&mut Animation, &PlaybackRate)>(),
    /// ))?;
    /// std::thread::scope(|scope| {
    ///     scope.spawn(move || movement.each(|_, p, v| p.0 += v.0));
    ///     animation.each(|_, a, rate| a.0 += rate.0);
    /// });
    /// assert_eq!(world.read::<Position>(id)?.0, 1.);
    /// assert_eq!(world.read::<Animation>(id)?.0, 2.);
    /// # Ok::<(), ecs::AccessError>(())
    /// ```
    ///
    /// A writer excludes readers, including aliases of the same type.
    ///
    /// ```compile_fail,E0283
    /// use ecs::{Component, World, select};
    /// #[derive(Component)] struct A;
    /// type Alias = A;
    /// let _ = World::new().split_queries((select::<(&mut A,)>(), select::<(&Alias,)>()));
    /// ```
    ///
    /// The scheduler must grant the access the system expects.
    ///
    /// ```compile_fail,E0308
    /// use ecs::{Component, QueryView, World, select};
    /// #[derive(Component)] struct Position;
    /// #[derive(Component)] struct Velocity;
    /// fn integrate(_: QueryView<'_, (&mut Position, &Velocity)>) {}
    /// let mut world = World::new();
    /// let (movement, _) = world.split_queries((
    ///     select::<(&Position, &Velocity)>(),
    ///     select::<(&Velocity,)>(),
    /// )).unwrap();
    /// integrate(movement);
    /// ```
    ///
    /// Filters do not permit two writers.
    ///
    /// ```compile_fail,E0283
    /// use ecs::{Component, World, select};
    /// #[derive(Component)] struct A;
    /// #[derive(Component)] struct Tag;
    /// let _ = World::new().split_queries((
    ///     select::<(&mut A,)>().with::<Tag>(),
    ///     select::<(&mut A,)>().without::<Tag>(),
    /// ));
    /// ```
    ///
    /// Repeated access within a selection follows the same rules.
    ///
    /// ```compile_fail,E0283
    /// use ecs::{Component, World, select};
    /// #[derive(Component)] struct A;
    /// #[derive(Component)] struct B;
    /// let _ = World::new().split_queries((select::<(&B,)>(), select::<(&A, &mut A)>()));
    /// ```
    ///
    /// Structural changes must wait until the last use of every view.
    ///
    /// ```compile_fail,E0499
    /// use ecs::{Component, World, select};
    /// #[derive(Component)] struct A;
    /// let mut world = World::new();
    /// let (mut first, _) = world.split_queries((select::<(&A,)>(), select::<(&A,)>())).unwrap();
    /// world.spawn((A,));
    /// first.each(|_, _| {});
    /// ```
    ///
    /// A view borrowing thread-local data must stay on its owner thread.
    ///
    /// ```compile_fail,E0277
    /// use ecs::{Component, World, select};
    /// #[derive(Component)] struct Local(std::rc::Rc<()>);
    /// #[derive(Component)] struct A;
    /// let mut world = World::new();
    /// let (mut local, _) = world.split_queries((select::<(&Local,)>(), select::<(&A,)>())).unwrap();
    /// std::thread::scope(|s| {
    ///     s.spawn(move || local.each(|_, _| {}));
    /// });
    /// ```
    pub fn split_queries<S: SplitQueries, NoConflictingAccess>(
        &mut self,
        specs: S,
    ) -> Result<S::Views<'_>, QueryConflict>
    where
        S::Accesses: Disjoint<NoConflictingAccess>,
    {
        specs.split(self)
    }
}
