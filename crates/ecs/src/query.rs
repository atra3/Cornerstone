pub(crate) mod split;
use super::*;
use split::{QueryConflict, Requests};
use std::marker::PhantomData;

pub struct Query<'w, Q, F = ()> {
    world: &'w mut World,
    marker: PhantomData<(Q, F)>,
}

struct ViewTable<'w, H> {
    ids: &'w [Entity],
    indices: &'w [(TypeId, Index)],
    held: H,
}

/// A reusable query borrowed by [`World::split_queries`].
///
/// The view contains only typed column borrows and immutable row metadata.
/// A scoped worker can take it if shared columns are `Sync` and exclusive
/// columns are `Send`. Other columns in the world are irrelevant.
#[must_use]
pub struct QueryView<'w, Q: Selection, F = ()> {
    parts: Vec<ViewTable<'w, Q::Held<'w>>>,
    filter: PhantomData<fn() -> F>,
}

// Encode filters in the query type so unfiltered loops have no predicate
// or allocation, and dense predicates run only once per table.
pub struct Filter<C, const PRESENT: bool>(PhantomData<C>);
pub trait Filters: 'static {
    const DENSE: bool;
    fn matches_table(has: &impl Fn(TypeId) -> bool) -> bool;
    fn mask<'a>(lookup: impl Fn(TypeId) -> &'a [u64] + Copy) -> impl Fn(usize) -> u64;
}
impl Filters for () {
    const DENSE: bool = true;
    fn matches_table(_: &impl Fn(TypeId) -> bool) -> bool {
        true
    }
    fn mask<'a>(_: impl Fn(TypeId) -> &'a [u64] + Copy) -> impl Fn(usize) -> u64 {
        |_| u64::MAX
    }
}
impl<F: Filters, C: Component, const P: bool> Filters for (F, Filter<C, P>) {
    const DENSE: bool = F::DENSE && !C::SPARSE;
    fn matches_table(has: &impl Fn(TypeId) -> bool) -> bool {
        F::matches_table(has) && (C::SPARSE || has(TypeId::of::<C>()) == P)
    }
    fn mask<'a>(lookup: impl Fn(TypeId) -> &'a [u64] + Copy) -> impl Fn(usize) -> u64 {
        let previous = F::mask(lookup);
        let words = if C::SPARSE {
            lookup(TypeId::of::<C>())
        } else {
            &[]
        };
        move |word| {
            let matched = previous(word);
            if !C::SPARSE {
                return matched;
            }
            let present = words.get(word).copied().unwrap_or(0);
            matched & if P { present } else { !present }
        }
    }
}

// A packed driver already skips unoccupied rows. Otherwise intersect
// whole words of membership bits and only visit selected dense rows.
#[inline]
fn visit_rows<F: Filters>(
    count: usize,
    indices: &[(TypeId, Index)],
    driver: Option<&Index>,
    mut visit: impl FnMut(usize, usize),
) {
    let mask = F::mask(|k| sparse_index(indices, k).map_or(&[], |i| &i.presence));
    if let Some(index) = driver {
        for (packed, &row) in index.dense.iter().enumerate() {
            if F::DENSE || mask(row / 64) & (1 << (row % 64)) != 0 {
                visit(row, packed);
            }
        }
    } else if F::DENSE {
        for row in 0..count {
            visit(row, row);
        }
    } else {
        for start in (0..count).step_by(64) {
            let valid = u64::MAX >> (64 - (count - start).min(64));
            let mut matches = mask(start / 64) & valid;
            while matches != 0 {
                let row = start + matches.trailing_zeros() as usize;
                visit(row, row);
                matches &= matches - 1;
            }
        }
    }
}

impl<'w, Q, F> Query<'w, Q, F> {
    pub fn with<C: Component>(self) -> Query<'w, Q, (F, Filter<C, true>)> {
        Query {
            world: self.world,
            marker: PhantomData,
        }
    }
    pub fn without<C: Component>(self) -> Query<'w, Q, (F, Filter<C, false>)> {
        Query {
            world: self.world,
            marker: PhantomData,
        }
    }
}

pub trait Selection {
    fn validate() -> Result<(), AccessError>;

    /// Component references followed by the rest of a split, for conflict checking.
    type AppendTo<Tail>;
    /// Column borrows for one matching table.
    type Held<'w>;
    /// Indices into the split's shared request list, resolved once per split.
    type Slots;
    fn register(requests: &mut Requests<'_>, query: usize) -> Result<Self::Slots, QueryConflict>;
    fn take<'w>(slots: &Self::Slots, requests: &mut Requests<'w>) -> Option<Self::Held<'w>>;
}
impl World {
    pub fn query<Q: Selection>(&mut self) -> Result<Query<'_, Q>, AccessError> {
        Q::validate()?;
        Ok(Query {
            world: self,
            marker: PhantomData,
        })
    }
}

// Split the table once, before the row loop. Each exclusive column has
// exactly one destination. Shared requests may repeat.
pub enum Borrow<'a> {
    Shared(&'a dyn Any),
    Exclusive(&'a mut dyn Any),
}
fn borrow_columns<'a, const N: usize>(
    dense: &'a mut [Column],
    sparse: &'a mut [Column],
    keys: [(TypeId, bool); N],
) -> Option<[Borrow<'a>; N]> {
    let mut out = [const { None }; N];
    for col in dense.iter_mut().chain(sparse) {
        for (slot, &(key, write)) in out.iter_mut().zip(&keys) {
            if key == col.key && write {
                *slot = Some(Borrow::Exclusive(col.data.as_mut()));
                break;
            }
            if key == col.key {
                let data = col.data.as_ref() as &dyn Any;
                for (slot, &(k, _)) in out.iter_mut().zip(&keys) {
                    if k == key {
                        *slot = Some(Borrow::Shared(data))
                    }
                }
                break;
            }
        }
    }
    out.iter()
        .all(Option::is_some)
        .then(|| out.map(Option::unwrap))
}

// Tables are append-only and column order is immutable. Cache indices,
// never addresses or row counts. A new table extends each plan on demand.
#[derive(Default)]
struct Plan<const N: usize> {
    scanned: usize,
    matches: Vec<(usize, [usize; N])>,
}
impl World {
    fn dense_batches<F: Filters, const N: usize>(
        &mut self,
        cache_key: TypeId,
        keys: [(TypeId, bool); N],
        mut visit: impl FnMut(&[Entity], [Borrow<'_>; N]),
    ) {
        let plan = self
            .plans
            .entry(cache_key)
            .or_insert_with(|| Box::<Plan<N>>::default())
            .downcast_mut::<Plan<N>>()
            .unwrap();
        'table: for (i, table) in self.tables.iter().enumerate().skip(plan.scanned) {
            if !F::matches_table(&|k| table.has(k)) {
                continue;
            }
            let mut indices = [0; N];
            for (out, (key, _)) in indices.iter_mut().zip(keys) {
                let Some(index) = table.columns.iter().position(|c| c.key == key) else {
                    continue 'table;
                };
                *out = index;
            }
            plan.matches.push((i, indices));
        }
        plan.scanned = self.tables.len();
        for &(table, indices) in &plan.matches {
            let table = &mut self.tables[table];
            if table.ids.is_empty() {
                continue;
            }
            let columns = match table.columns.get_disjoint_mut(indices) {
                Ok(cols) => {
                    let mut mode = keys.into_iter();
                    cols.map(|c| {
                        if mode.next().unwrap().1 {
                            Borrow::Exclusive(c.data.as_mut())
                        } else {
                            Borrow::Shared(c.data.as_ref())
                        }
                    })
                }
                // Repeated shared reads are valid.
                Err(_) => borrow_columns(&mut table.columns, &mut [], keys).unwrap(),
            };
            visit(&table.ids, columns);
        }
    }
}

pub trait Access {
    type C: Component;
    const WRITE: bool;
    type Item<'a>;
    type Batch<'a>;
    // A view holds the typed column and can lend batches repeatedly.
    type Held<'w>;
    fn hold(b: Borrow<'_>) -> Self::Held<'_>;
    fn unpack(b: Borrow<'_>) -> Self::Batch<'_>;
    fn lend<'a>(column: &'a mut Self::Held<'_>) -> Self::Batch<'a>;
    fn item<'a>(data: &'a mut Self::Batch<'_>, row: usize) -> Self::Item<'a>;
}
impl<C: Component> Access for &C {
    type C = C;
    const WRITE: bool = false;
    type Item<'a> = <C::Columns as Columns<C>>::Read<'a>;
    type Batch<'a> = <C::Columns as Columns<C>>::Slice<'a>;
    type Held<'w> = &'w C::Columns;
    fn hold(b: Borrow<'_>) -> Self::Held<'_> {
        let Borrow::Shared(data) = b else {
            unreachable!()
        };
        &data.downcast_ref::<Storage<C>>().unwrap().0
    }
    fn unpack(b: Borrow<'_>) -> Self::Batch<'_> {
        Self::hold(b).slice()
    }
    fn lend<'a>(column: &'a mut Self::Held<'_>) -> Self::Batch<'a> {
        column.slice()
    }
    fn item<'a>(data: &'a mut Self::Batch<'_>, row: usize) -> Self::Item<'a> {
        C::Columns::read_at(data, row)
    }
}
impl<C: Component> Access for &mut C {
    type C = C;
    const WRITE: bool = true;
    type Item<'a> = <C::Columns as Columns<C>>::Write<'a>;
    type Batch<'a> = <C::Columns as Columns<C>>::SliceMut<'a>;
    type Held<'w> = &'w mut C::Columns;
    fn hold(b: Borrow<'_>) -> Self::Held<'_> {
        let Borrow::Exclusive(data) = b else {
            unreachable!()
        };
        &mut data.downcast_mut::<Storage<C>>().unwrap().0
    }
    fn unpack(b: Borrow<'_>) -> Self::Batch<'_> {
        Self::hold(b).slice_mut()
    }
    fn lend<'a>(column: &'a mut Self::Held<'_>) -> Self::Batch<'a> {
        column.slice_mut()
    }
    fn item<'a>(data: &'a mut Self::Batch<'_>, row: usize) -> Self::Item<'a> {
        C::Columns::write_at(data, row)
    }
}

fn sparse_index(indices: &[(TypeId, Index)], key: TypeId) -> Option<&Index> {
    indices.iter().find(|x| x.0 == key).map(|x| &x.1)
}

macro_rules! query {
    // Append the component references to the list used to check split queries.
    (@list $tail:ty;) => { $tail };
    (@list $tail:ty; $head:ident $(, $rest:ident)*) => {
        ($head, query!(@list $tail; $($rest),*))
    };
    (@slot $t:ident) => { usize };
    ($($t:ident:$v:ident:$idx:ident),+) => {
        impl<$($t: Access),+> Selection for ($($t,)+) {
            fn validate() -> Result<(), AccessError> {
                let keys = [$((TypeId::of::<$t::C>(), $t::WRITE)),+];
                for (i, &(key, write)) in keys.iter().enumerate() {
                    if keys[..i].iter().any(|&(k, w)| key == k && (write || w)) {
                        return Err(ConflictingAccess)
                    }
                }
                Ok(())
            }

            type AppendTo<Tail> = query!(@list Tail; $($t),+);
            type Held<'w> = ($($t::Held<'w>,)+);
            type Slots = ($(query!(@slot $t),)+);

            fn register(requests: &mut Requests<'_>, query: usize) -> Result<Self::Slots, QueryConflict> {
                Ok(($(requests.add::<$t>(query)?,)+))
            }

            fn take<'w>(slots: &Self::Slots, requests: &mut Requests<'w>) -> Option<Self::Held<'w>> {
                let &($($v,)+) = slots;
                Some(($($t::hold(requests.get($v)?),)+))
            }
        }

        impl<F: Filters, $($t: Access),+> Query<'_, ($($t,)+), F> {
            /// Visit nonempty contiguous tables. Only dense selections and filters qualify.
            pub fn batches(&mut self, visit: impl for<'a> FnMut(&'a [Entity], $($t::Batch<'a>),+)) {
                const { assert!(F::DENSE $(&& !$t::C::SPARSE)+, "use each for sparse queries") };
                self.dense(visit);
            }

            fn dense(&mut self, mut visit: impl for<'a> FnMut(&'a [Entity], $($t::Batch<'a>),+)) {
                let keys = [$((TypeId::of::<$t::C>(), $t::WRITE)),+];
                let plan = TypeId::of::<(F, ($($t::C,)+))>();
                self.world.dense_batches::<F,_>(plan, keys, |ids, [$($v),+]| {
                    visit(ids, $($t::unpack($v)),+);
                });
            }

            /// Visit the intersection of all requested components and filters.
            pub fn each(&mut self, mut visit: impl for<'a> FnMut(Entity, $($t::Item<'a>),+)) {
                if F::DENSE $(&& !$t::C::SPARSE)+ {
                    self.dense(|ids, $(mut $v),+| {
                        for (row, &id) in ids.iter().enumerate() {
                            visit(id, $($t::item(&mut $v, row)),+);
                        }
                    });
                    return;
                }
                let keys = [$((TypeId::of::<$t::C>(), $t::WRITE)),+];
                for table in &mut self.world.tables {
                    if table.ids.is_empty() || !F::matches_table(&|k| table.has(k)) {
                        continue;
                    }
                    let sparse = &mut table.sparse;
                    let extra: &mut [Column] = if $($t::C::SPARSE)||+ {
                        &mut sparse.columns
                    } else {
                        &mut []
                    };
                    let Some([$($v),+]) = borrow_columns(&mut table.columns, extra, keys)
                        else { continue };
                    Self::visit_table(
                        &table.ids, &sparse.indices, ($($t::unpack($v),)+), &mut visit,
                    );
                }
            }

            #[inline]
            fn visit_table(
                ids: &[Entity], indices: &[(TypeId, Index)],
                columns: ($($t::Batch<'_>,)+),
                visit: &mut impl for<'a> FnMut(Entity, $($t::Item<'a>),+),
            ) {
                let ($(mut $v,)+) = columns;
                // Start with the smallest requested sparse set, if any.
                $(let $idx = if $t::C::SPARSE {
                    sparse_index(indices, TypeId::of::<$t::C>())
                } else { None };)+
                let driver = [$($idx),+].into_iter().flatten().min_by_key(|i| i.dense.len());
                visit_rows::<F>(ids.len(), indices, driver, |row, packed| {
                    $(let $idx = if let Some(index) = $idx {
                        if std::ptr::eq(index, driver.unwrap()) { packed }
                        else if let Some(i) = index.row(row) { i }
                        else { return }
                    } else { row };)+
                    visit(ids[row], $($t::item(&mut $v, $idx)),+);
                });
            }
        }

        impl<F: Filters, $($t: Access),+> QueryView<'_, ($($t,)+), F> {
            /// Visit nonempty dense tables, borrowing the view for this pass.
            pub fn batches(&mut self, mut visit: impl for<'a> FnMut(&'a [Entity], $($t::Batch<'a>),+)) {
                const { assert!(F::DENSE $(&& !$t::C::SPARSE)+, "use each for sparse queries") };
                for part in &mut self.parts {
                    let ($($v,)+) = &mut part.held;
                    visit(part.ids, $($t::lend($v)),+);
                }
            }

            /// Visit all rows matching the selection and its filters.
            pub fn each(&mut self, mut visit: impl for<'a> FnMut(Entity, $($t::Item<'a>),+)) {
                for part in &mut self.parts {
                    let ($($v,)+) = &mut part.held;
                    Query::<($($t,)+), F>::visit_table(
                        part.ids, part.indices, ($($t::lend($v),)+), &mut visit,
                    );
                }
            }
        }
    };
}
query!(A:a:ia);
query!(A:a:ia,B:b:ib);
query!(A:a:ia,B:b:ib,C:c:ic);
query!(A:a:ia,B:b:ib,C:c:ic,D:d:id_d);
query!(A:a:ia,B:b:ib,C:c:ic,D:d:id_d,E:e:ie);
query!(A:a:ia,B:b:ib,C:c:ic,D:d:id_d,E:e:ie,G:g:ig);

impl<A: Access> Query<'_, (A,)> {
    /// Visit a sparse component's packed slices. The second argument maps
    /// each packed row to its entity via `ids[rows[i]]`.
    pub fn packed(
        &mut self,
        mut visit: impl for<'a> FnMut(&'a [Entity], &'a [usize], A::Batch<'a>),
    ) {
        const { assert!(A::C::SPARSE, "use batches for dense components") };
        let key = TypeId::of::<A::C>();
        for table in &mut self.world.tables {
            let sparse = &mut table.sparse;
            let Some(i) = sparse.indices.iter().position(|x| x.0 == key) else {
                continue;
            };
            let rows = &sparse.indices[i].1.dense;
            if rows.is_empty() {
                continue;
            }
            let col = &mut sparse.columns[i];
            let data = if A::WRITE {
                Borrow::Exclusive(col.data.as_mut())
            } else {
                Borrow::Shared(col.data.as_ref())
            };
            visit(&table.ids, rows, A::unpack(data));
        }
    }
}

impl<A: Access> QueryView<'_, (A,)> {
    /// Visit packed sparse values and their table row indices.
    pub fn packed(
        &mut self,
        mut visit: impl for<'a> FnMut(&'a [Entity], &'a [usize], A::Batch<'a>),
    ) {
        const { assert!(A::C::SPARSE, "use batches for dense queries") };
        for part in &mut self.parts {
            let rows = &sparse_index(part.indices, TypeId::of::<A::C>())
                .unwrap()
                .dense;
            if !rows.is_empty() {
                visit(part.ids, rows, A::lend(&mut part.held.0));
            }
        }
    }
}
