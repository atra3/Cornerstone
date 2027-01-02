use super::*;
use std::marker::PhantomData;

type Published = Box<dyn Any + Send + Sync>;

/// A union of dense component types. Unselected components need no Copy
/// or thread safety bounds. Handles identify external resources whose
/// lifetimes remain the caller's responsibility.
///
/// ```compile_fail
/// use ecs::{Component, SnapshotLayout};
/// #[derive(Component)]
/// struct Inventory(Vec<u32>);
/// let layout = SnapshotLayout::new().include::<Inventory>();
/// ```
#[derive(Default)]
pub struct SnapshotLayout {
    copies: BTreeMap<TypeId, fn(&Column, &mut CapturedTable)>,
}

impl SnapshotLayout {
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn include<C: Component>(mut self) -> Self
    where
        C::Columns: SnapshotColumns,
    {
        const { assert!(!C::SPARSE, "snapshot layouts require dense components") };
        self.copies.insert(TypeId::of::<C>(), |src, table| {
            let src_data: &dyn Any = src.data.as_ref();
            let source = &src_data.downcast_ref::<Storage<C>>().unwrap().0;
            let target = table
                .columns
                .entry(src.key)
                .or_insert_with(|| Box::<C::Columns>::default());
            target
                .downcast_mut::<C::Columns>()
                .unwrap()
                .copy_rows_from(source);
        });
        self
    }
}

#[derive(Default)]
struct CapturedTable {
    ids: Vec<Entity>,
    columns: BTreeMap<TypeId, Published>,
}

impl CapturedTable {
    fn get<C: Component>(&self) -> Option<&C::Columns> {
        self.columns.get(&TypeId::of::<C>())?.downcast_ref()
    }
}

/// Owns an immutable projection until the caller fills it again.
/// Queries for omitted columns yield no batches.
#[derive(Default)]
pub struct WorldSnapshot {
    tables: Vec<CapturedTable>,
}

impl WorldSnapshot {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.tables.iter().map(|t| t.ids.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.tables.iter().all(|t| t.ids.is_empty())
    }

    pub fn query<Q>(&self) -> SnapshotQuery<'_, Q> {
        SnapshotQuery {
            tables: &self.tables,
            marker: PhantomData,
        }
    }
}

impl World {
    /// Replace the destination with this world's selected data. Table indices
    /// are stable in a world, so each destination can reuse its own allocations.
    /// Changing the layout or source world invalidates any obsolete columns.
    pub fn snapshot_into(&self, layout: &SnapshotLayout, dst: &mut WorldSnapshot) {
        dst.tables
            .resize_with(self.tables.len(), CapturedTable::default);
        for (src, out) in self.tables.iter().zip(&mut dst.tables) {
            out.columns
                .retain(|key, _| layout.copies.contains_key(key) && src.has(*key));
            out.ids.clear();
            if src.ids.is_empty() {
                continue;
            }
            for column in &src.columns {
                if let Some(copy) = layout.copies.get(&column.key) {
                    copy(column, out);
                }
            }
            if !out.columns.is_empty() {
                out.ids.extend_from_slice(&src.ids);
            }
        }
    }
}

/// Read-only intersection of selected component types.
pub struct SnapshotQuery<'a, Q> {
    tables: &'a [CapturedTable],
    marker: PhantomData<Q>,
}

type Slice<'a, C> = <<C as Component>::Columns as Columns<C>>::Slice<'a>;

macro_rules! query {
    ($($t:ident: $v:ident),+) => {
        impl<$($t: Component),+> SnapshotQuery<'_, ($(&$t,)+)> {
            pub fn batches(self, mut visit: impl for<'a> FnMut(&'a [Entity], $(Slice<'a, $t>),+)) {
                const { assert!($(!$t::SPARSE)&&+, "snapshot queries require dense components") };
                for table in self.tables {
                    if table.ids.is_empty() {
                        continue;
                    }
                    $(let Some($v) = table.get::<$t>() else { continue };)+
                    visit(&table.ids, $($v.slice()),+);
                }
            }
        }
    }
}

query!(A: a);
query!(A: a, B: b);
query!(A: a, B: b, C: c);
query!(A: a, B: b, C: c, D: d);
query!(A: a, B: b, C: c, D: d, E: e);
query!(A: a, B: b, C: c, D: d, E: e, F: f);
