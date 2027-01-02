#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
mod batch;
mod columns;
mod group;
mod snapshot;
pub use group::Group;
pub use snapshot::{SnapshotLayout, SnapshotQuery, WorldSnapshot};
mod query;
pub use columns::*;
pub use ecs_derive::Component;
pub use query::split::{AccessMode, QueryConflict, QuerySpec, select};
pub use query::{Query, QueryView};
use std::{
    any::{Any, TypeId},
    collections::BTreeMap,
};

/// A presence filter on a query view. The last filter wraps any earlier filters.
pub type With<C, F = ()> = (F, query::Filter<C, true>);
/// An absence filter on a query view. The last filter wraps any earlier filters.
pub type Without<C, F = ()> = (F, query::Filter<C, false>);

/// A single type identity and storage policy. Use the Component derive
/// for dense values, sparse values or a split numerical newtype.
pub trait Component: Sized + 'static {
    type Columns: Columns<Self>;
    const SPARSE: bool = false;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// Stable within its originating world. Despawning invalidates all copies.
pub struct Entity {
    index: u32,
    generation: u32,
}
impl Entity {
    fn index(self) -> usize {
        self.index as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessError {
    StaleEntity,
    MissingComponent,
    ConflictingAccess,
    DuplicateEntity,
}
impl std::fmt::Display for AccessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for AccessError {}
use AccessError::*;

#[derive(Clone, Copy)]
struct Location {
    table: u32,
    row: u32,
}
struct Slot {
    generation: u32,
    location: Option<Location>,
}

trait Erased: Any {
    fn empty(&self) -> Box<dyn Erased>;
    fn transfer(&mut self, row: usize, dest: &mut dyn Erased);
    fn transfer_many(&mut self, rows: &[usize], dest: &mut dyn Erased);
    fn discard(&mut self, row: usize);
}
struct Storage<C: Component>(C::Columns);
impl<C: Component> Erased for Storage<C> {
    fn empty(&self) -> Box<dyn Erased> {
        Box::new(Self(Default::default()))
    }
    fn transfer(&mut self, row: usize, dest: &mut dyn Erased) {
        self.0.transfer(
            row,
            &mut (dest as &mut dyn Any).downcast_mut::<Self>().unwrap().0,
        )
    }
    fn transfer_many(&mut self, rows: &[usize], dest: &mut dyn Erased) {
        let dst = (dest as &mut dyn Any).downcast_mut::<Self>().unwrap();
        self.0.transfer_many(rows, &mut dst.0);
    }
    fn discard(&mut self, row: usize) {
        self.0.take(row);
    }
}

struct Column {
    key: TypeId,
    data: Box<dyn Erased>,
}
impl Column {
    fn new<C: Component>() -> Self {
        Self {
            key: TypeId::of::<C>(),
            data: Box::new(Storage::<C>(Default::default())),
        }
    }
    fn get_mut<C: Component>(&mut self) -> &mut C::Columns {
        &mut (self.data.as_mut() as &mut dyn Any)
            .downcast_mut::<Storage<C>>()
            .unwrap()
            .0
    }
}

#[derive(Default)]
struct Table {
    sparse: Sparse,
    transitions: Vec<(TypeId, usize)>,
    ids: Vec<Entity>,
    columns: Vec<Column>,
}
impl Table {
    fn has(&self, key: TypeId) -> bool {
        self.columns.iter().any(|c| c.key == key)
    }
    fn column<C: Component>(&mut self) -> Option<&mut C::Columns> {
        self.columns
            .iter_mut()
            .find(|c| c.key == TypeId::of::<C>())
            .map(Column::get_mut::<C>)
    }
    fn unlink(&mut self, row: usize, slots: &mut [Slot]) {
        // The last dense row inherits the gap. Sparse values stay packed.
        let last = self.ids.len() - 1;
        for (_, index) in &mut self.sparse.indices {
            if let Some(packed) = index.row(last) {
                index.clear(last);
                index.link(row, packed);
                index.dense[packed] = row;
            }
        }
        self.ids.swap_remove(row);
        if let Some(id) = self.ids.get(row) {
            slots[id.index()].location.as_mut().unwrap().row = row as u32;
        }
    }
}

// rows[dense row] gives the packed sparse row or usize::MAX.
// dense[packed row] gives the dense row, including after a swap-remove.
#[derive(Default)]
struct Index {
    rows: Vec<usize>,
    dense: Vec<usize>,
    // Keep membership in 64-row words so filters can skip holes.
    presence: Vec<u64>,
}
impl Index {
    fn link(&mut self, row: usize, packed: usize) {
        self.rows[row] = packed;
        self.presence[row / 64] |= 1 << (row % 64);
    }
    fn clear(&mut self, row: usize) {
        self.rows[row] = usize::MAX;
        self.presence[row / 64] &= !(1 << (row % 64));
    }
    fn row(&self, dense_row: usize) -> Option<usize> {
        self.rows
            .get(dense_row)
            .copied()
            .filter(|&r| r != usize::MAX)
    }
    fn insert<C: Component>(&mut self, dense: usize, data: &mut C::Columns, value: C) {
        if let Some(row) = self.row(dense) {
            data.set(row, value)
        } else {
            data.push(value);
            self.add(dense)
        }
    }
    fn add(&mut self, dense_row: usize) {
        if dense_row >= self.rows.len() {
            self.rows.resize(dense_row + 1, usize::MAX);
            self.presence.resize(dense_row / 64 + 1, 0);
        }
        self.link(dense_row, self.dense.len());
        self.dense.push(dense_row);
    }
    fn remove(&mut self, dense_row: usize) -> Option<usize> {
        let row = self.row(dense_row)?;
        self.clear(dense_row);
        self.dense.swap_remove(row);
        if let Some(&moved) = self.dense.get(row) {
            self.rows[moved] = row;
        }
        Some(row)
    }
}
#[derive(Default)]
struct Sparse {
    columns: Vec<Column>,
    indices: Vec<(TypeId, Index)>,
}
impl Sparse {
    fn index(&self, key: TypeId) -> Option<&Index> {
        self.indices.iter().find(|x| x.0 == key).map(|x| &x.1)
    }
    fn entry(&mut self, key: TypeId, create: impl FnOnce() -> Column) -> (&mut Index, &mut Column) {
        let i = self
            .indices
            .iter()
            .position(|x| x.0 == key)
            .unwrap_or_else(|| {
                self.columns.push(create());
                self.indices.push((key, Index::default()));
                self.indices.len() - 1
            });
        (&mut self.indices[i].1, &mut self.columns[i])
    }
    fn insert<C: Component>(&mut self, dense: usize, value: C) {
        let (index, col) = self.entry(TypeId::of::<C>(), Column::new::<C>);
        index.insert(dense, col.get_mut::<C>(), value);
    }
    fn unlink(&mut self, dense: usize, mut dest: Option<&mut Table>) {
        for ((key, index), col) in self.indices.iter_mut().zip(&mut self.columns) {
            let Some(row) = index.remove(dense) else {
                continue;
            };
            if let Some(dst) = &mut dest {
                let (new_index, target) = dst.sparse.entry(*key, || Column {
                    key: *key,
                    data: col.data.empty(),
                });
                new_index.add(dst.ids.len());
                col.data.transfer(row, target.data.as_mut());
            } else {
                col.data.discard(row)
            }
        }
    }
}

#[derive(Default)]
/// Owns all entities and columns. Use [`World::split_queries`] to borrow independent views together.
pub struct World {
    slots: Vec<Slot>,
    free: Vec<u32>,
    tables: Vec<Table>,
    bundles: BTreeMap<TypeId, usize>,
    plans: BTreeMap<TypeId, Box<dyn Any>>,
}

impl World {
    pub fn new() -> Self {
        Self::default()
    }
    fn locate(&self, id: Entity) -> Result<Location, AccessError> {
        self.slots
            .get(id.index())
            .filter(|s| s.generation == id.generation)
            .and_then(|s| s.location)
            .ok_or(StaleEntity)
    }
    fn table(&mut self, columns: Vec<Column>) -> usize {
        if let Some(i) = self
            .tables
            .iter()
            .position(|t| t.columns.len() == columns.len() && columns.iter().all(|c| t.has(c.key)))
        {
            return i;
        }
        assert!(
            self.tables.len() < u32::MAX as usize,
            "table capacity exceeded"
        );
        self.tables.push(Table {
            columns,
            ..Default::default()
        });
        self.tables.len() - 1
    }
    /// Spawn a tuple of distinct components. Panics for duplicate types.
    pub fn spawn<B: Bundle>(&mut self, bundle: B) -> Entity {
        let key = TypeId::of::<B>();
        let table = if let Some(&t) = self.bundles.get(&key) {
            t
        } else {
            let t = B::register(self);
            self.bundles.insert(key, t);
            t
        };
        let index = self.free.pop().unwrap_or_else(|| {
            let i = self
                .slots
                .len()
                .try_into()
                .expect("entity capacity exceeded");
            self.slots.push(Slot {
                generation: 0,
                location: None,
            });
            i
        });
        let slot = &mut self.slots[index as usize];
        let id = Entity {
            index,
            generation: slot.generation,
        };
        let ids = &mut self.tables[table].ids;
        slot.location = Some(Location {
            table: table as u32,
            row: ids.len() as u32,
        });
        ids.push(id);
        bundle.append(bundle::Destination(&mut self.tables[table]));
        id
    }
    pub fn despawn(&mut self, id: Entity) -> Result<(), AccessError> {
        let loc = self.locate(id)?;
        let table = &mut self.tables[loc.table as usize];
        for c in &mut table.columns {
            c.data.discard(loc.row as usize)
        }
        table.sparse.unlink(loc.row as usize, None);
        table.unlink(loc.row as usize, &mut self.slots);
        let slot = &mut self.slots[id.index()];
        slot.location = None;
        // Retire exhausted slots instead of wrapping onto an old handle.
        if let Some(next) = slot.generation.checked_add(1) {
            slot.generation = next;
            self.free.push(id.index);
        }
        Ok(())
    }
    /// Borrow an ordinary component or gather one numerical value.
    pub fn read<C: Component>(
        &self,
        id: Entity,
    ) -> Result<<C::Columns as Columns<C>>::Read<'_>, AccessError> {
        let loc = self.locate(id)?;
        let key = TypeId::of::<C>();
        let table = &self.tables[loc.table as usize];
        let (columns, row) = if C::SPARSE {
            (
                &table.sparse.columns,
                table
                    .sparse
                    .index(key)
                    .and_then(|i| i.row(loc.row as usize))
                    .ok_or(MissingComponent)?,
            )
        } else {
            (&table.columns, loc.row as usize)
        };
        let col = columns
            .iter()
            .find(|c| c.key == key)
            .ok_or(MissingComponent)?;
        Ok((col.data.as_ref() as &dyn Any)
            .downcast_ref::<Storage<C>>()
            .unwrap()
            .0
            .read(row))
    }
    /// Replace an existing component without changing membership.
    pub fn set<C: Component>(&mut self, id: Entity, value: C) -> Result<(), AccessError> {
        let loc = self.locate(id)?;
        if C::SPARSE {
            let key = TypeId::of::<C>();
            let sparse = &mut self.tables[loc.table as usize].sparse;
            let row = sparse
                .index(key)
                .and_then(|i| i.row(loc.row as usize))
                .ok_or(MissingComponent)?;
            sparse
                .columns
                .iter_mut()
                .find(|c| c.key == key)
                .unwrap()
                .get_mut::<C>()
                .set(row, value);
        } else {
            self.tables[loc.table as usize]
                .column::<C>()
                .ok_or(MissingComponent)?
                .set(loc.row as usize, value)
        }
        Ok(())
    }
    /// Add or replace a component, preserving the entity ID.
    pub fn insert<C: Component>(&mut self, id: Entity, value: C) -> Result<(), AccessError> {
        let loc = self.locate(id)?;
        if C::SPARSE {
            self.tables[loc.table as usize]
                .sparse
                .insert(loc.row as usize, value)
        } else if let Some(data) = self.tables[loc.table as usize].column::<C>() {
            data.set(loc.row as usize, value)
        } else {
            self.migrate::<C>(loc, id, true)
                .column::<C>()
                .unwrap()
                .push(value)
        }
        Ok(())
    }
    /// Detach the component and return ownership of its full value.
    pub fn remove<C: Component>(&mut self, id: Entity) -> Result<C, AccessError> {
        let loc = self.locate(id)?;
        if C::SPARSE {
            let key = TypeId::of::<C>();
            let sparse = &mut self.tables[loc.table as usize].sparse;
            let i = sparse
                .indices
                .iter()
                .position(|x| x.0 == key)
                .ok_or(MissingComponent)?;
            let row = sparse.indices[i]
                .1
                .remove(loc.row as usize)
                .ok_or(MissingComponent)?;
            return Ok(sparse.columns[i].get_mut::<C>().take(row));
        }
        let value = self.tables[loc.table as usize]
            .column::<C>()
            .ok_or(MissingComponent)?
            .take(loc.row as usize);
        self.migrate::<C>(loc, id, false);
        Ok(value)
    }
    fn destination<C: Component>(&mut self, from: usize, adding: bool) -> usize {
        let key = TypeId::of::<C>();
        if let Some(&(_, t)) = self.tables[from].transitions.iter().find(|x| x.0 == key) {
            t
        } else {
            let mut columns: Vec<_> = self.tables[from]
                .columns
                .iter()
                .filter(|c| c.key != key)
                .map(|c| Column {
                    key: c.key,
                    data: c.data.empty(),
                })
                .collect();
            if adding {
                columns.push(Column::new::<C>())
            }
            let t = self.table(columns);
            self.tables[from].transitions.push((key, t));
            self.tables[t].transitions.push((key, from));
            t
        }
    }

    // Toggle C. The caller handles C itself, all common columns move directly.
    fn migrate<C: Component>(&mut self, loc: Location, id: Entity, adding: bool) -> &mut Table {
        let key = TypeId::of::<C>();
        let from = loc.table as usize;
        let to = self.destination::<C>(from, adding);
        let [src, dst] = self.tables.get_disjoint_mut([from, to]).unwrap();
        for c in &mut src.columns {
            if c.key != key {
                let target = dst.columns.iter_mut().find(|d| d.key == c.key).unwrap();
                c.data.transfer(loc.row as usize, target.data.as_mut());
            }
        }
        src.sparse.unlink(loc.row as usize, Some(dst));
        src.unlink(loc.row as usize, &mut self.slots);
        self.slots[id.index()].location = Some(Location {
            table: to as u32,
            row: dst.ids.len() as u32,
        });
        dst.ids.push(id);
        dst
    }
}

mod bundle {
    use super::*;
    pub struct Destination<'a>(pub(super) &'a mut Table);
    pub trait Sealed: 'static {
        fn register(world: &mut World) -> usize;
        fn append(self, dest: Destination<'_>);
    }
    impl Sealed for () {
        fn register(world: &mut World) -> usize {
            world.table(vec![])
        }
        fn append(self, _: Destination<'_>) {}
    }
    macro_rules! bundle {
        ($($t:ident:$v:ident),+) => {
            impl<$($t: Component),+> Sealed for ($($t,)+) {
                fn register(world: &mut World) -> usize {
                    let keys = [$(TypeId::of::<$t>()),+];
                    for (i, k) in keys.iter().enumerate() {
                        assert!(!keys[..i].contains(k), "duplicate component");
                    }
                    let mut columns = vec![];
                    $(if !$t::SPARSE { columns.push(Column::new::<$t>()) })+
                    world.table(columns)
                }
                fn append(self, Destination(table): Destination<'_>) {
                    let ($($v,)+) = self;
                    $(if $t::SPARSE {
                        table.sparse.insert(table.ids.len() - 1, $v)
                    } else {
                        table.column::<$t>().unwrap().push($v)
                    })+
                }
            }
        };
    }
    bundle!(A:a);
    bundle!(A:a,B:b);
    bundle!(A:a,B:b,C:c);
    bundle!(A:a,B:b,C:c,D:d);
    bundle!(A:a,B:b,C:c,D:d,E:e);
    bundle!(A:a,B:b,C:c,D:d,E:e,F:f);
    bundle!(A:a,B:b,C:c,D:d,E:e,F:f,G:g);
    bundle!(A:a,B:b,C:c,D:d,E:e,F:f,G:g,H:h);
}
pub trait Bundle: bundle::Sealed {}
impl<B: bundle::Sealed> Bundle for B {}
