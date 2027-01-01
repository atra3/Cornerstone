//! Bulk operations keep IDs as the public unit of work. All row numbers
//! used internally are local to the current borrow of the world.
use super::*;

impl World {
    /// Cluster an order-independent request list by current table and row.
    /// Later moves can reduce locality, but the IDs stay valid. A stale ID
    /// leaves the input untouched.
    pub fn order_by_storage(&self, ids: &mut [Entity]) -> Result<(), AccessError> {
        for &id in ids.iter() {
            self.locate(id)?;
        }
        ids.sort_unstable_by_key(|id| {
            let loc = self.slots[id.index()].location.unwrap();
            (loc.table, loc.row)
        });
        Ok(())
    }

    /// Resolve the column once per table, then gather in request order.
    /// Repeated IDs are fine. Each item has the same semantics as `read`.
    pub fn read_many<'a, C: Component>(
        &'a self,
        ids: &'a [Entity],
    ) -> impl ExactSizeIterator<Item = Result<<C::Columns as Columns<C>>::Read<'a>, AccessError>> + 'a
    {
        let key = TypeId::of::<C>();
        let columns: Vec<_> = self
            .tables
            .iter()
            .map(|table| {
                let (columns, index) = if C::SPARSE {
                    (&table.sparse.columns, Some(table.sparse.index(key)?))
                } else {
                    (&table.columns, None)
                };
                let column = columns.iter().find(|c| c.key == key)?;
                let storage = (column.data.as_ref() as &dyn Any)
                    .downcast_ref::<Storage<C>>()
                    .unwrap();
                Some((&storage.0, index))
            })
            .collect();
        ids.iter().map(move |&id| {
            let loc = self.locate(id)?;
            let (data, index) = columns[loc.table as usize].ok_or(MissingComponent)?;
            let mut row = loc.row as usize;
            if let Some(index) = index {
                row = index.row(row).ok_or(MissingComponent)?
            }
            Ok(data.read(row))
        })
    }

    /// Add or replace C on distinct entities. Validate the entire input
    /// before editing. Dense moves are grouped by source table.
    pub fn insert_batch<C: Component>(
        &mut self,
        values: impl IntoIterator<Item = (Entity, C)>,
    ) -> Result<(), AccessError> {
        self.edit_batch(true, values.into_iter().map(|(id, c)| (id, Some(c))))
    }

    /// Remove and drop C on distinct entities. An absent component, stale
    /// ID or repeated ID leaves all entities unchanged.
    pub fn remove_batch<C: Component>(&mut self, ids: &[Entity]) -> Result<(), AccessError> {
        self.edit_batch::<C>(false, ids.iter().map(|&id| (id, None)))
    }

    fn edit_batch<C: Component>(
        &mut self,
        adding: bool,
        edits: impl Iterator<Item = (Entity, Option<C>)>,
    ) -> Result<(), AccessError> {
        let mut edits = edits.peekable();
        if edits.peek().is_none() {
            return Ok(());
        }
        let key = TypeId::of::<C>();
        let mut groups: Vec<Vec<_>> = (0..self.tables.len()).map(|_| Vec::new()).collect();
        let mut seen = vec![0u64; self.slots.len().div_ceil(64)];
        for (id, value) in edits {
            let loc = self.locate(id)?;
            let word = &mut seen[id.index() / 64];
            let bit = 1 << (id.index() % 64);
            if *word & bit != 0 {
                return Err(DuplicateEntity);
            }
            *word |= bit;
            let table = loc.table as usize;
            if !adding {
                let src = &self.tables[table];
                if C::SPARSE {
                    src.sparse
                        .index(key)
                        .and_then(|i| i.row(loc.row as usize))
                        .ok_or(MissingComponent)?;
                } else if groups[table].is_empty() && !src.has(key) {
                    return Err(MissingComponent);
                }
            }
            groups[table].push((id, value));
        }

        let mut rows = Vec::new();
        for (from, edits) in groups.into_iter().enumerate() {
            if edits.is_empty() {
                continue;
            }
            let src = &mut self.tables[from];
            if C::SPARSE {
                let (index, col) = src.sparse.entry(key, Column::new::<C>);
                let data = col.get_mut::<C>();
                for (id, value) in edits {
                    let row = self.slots[id.index()].location.unwrap().row as usize;
                    if let Some(value) = value {
                        index.insert(row, data, value);
                    } else {
                        data.take(index.remove(row).unwrap());
                    }
                }
                continue;
            }
            if adding && let Some(data) = src.column::<C>() {
                for (id, value) in edits {
                    let row = self.slots[id.index()].location.unwrap().row as usize;
                    data.set(row, value.unwrap());
                }
                continue;
            }
            let to = self.destination::<C>(from, adding);
            let [src, dst] = self.tables.get_disjoint_mut([from, to]).unwrap();
            rows.clear();
            rows.reserve(edits.len());
            dst.ids.reserve(edits.len());
            // A swap can relocate another pending ID. Record the actual
            // removal sequence as we repair the entity and sparse indices.
            for &(id, _) in &edits {
                let row = self.slots[id.index()].location.unwrap().row as usize;
                rows.push(row);
                src.sparse.unlink(row, Some(dst));
                src.unlink(row, &mut self.slots);
                self.slots[id.index()].location = Some(Location {
                    table: to as u32,
                    row: dst.ids.len() as u32,
                });
                dst.ids.push(id);
            }
            for c in &mut src.columns {
                if c.key == key {
                    for &row in &rows {
                        c.data.discard(row)
                    }
                } else {
                    let target = dst.columns.iter_mut().find(|d| d.key == c.key).unwrap();
                    c.data.transfer_many(&rows, target.data.as_mut());
                }
            }
            if adding {
                let column = dst.column::<C>().unwrap();
                for (_, value) in edits {
                    column.push(value.unwrap())
                }
            }
        }
        Ok(())
    }
}
