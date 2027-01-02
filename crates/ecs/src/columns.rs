use std::array;

/// Storage for one logical component. Row operations apply to every field.
pub trait Columns<C>: Default + 'static {
    type Read<'a>;
    type Write<'a>;
    type Slice<'a>;
    type SliceMut<'a>;
    fn read(&self, i: usize) -> Self::Read<'_>;
    fn read_at<'a>(slice: &'a Self::Slice<'_>, i: usize) -> Self::Read<'a>;
    fn write_at<'a>(slice: &'a mut Self::SliceMut<'_>, i: usize) -> Self::Write<'a>;
    fn slice(&self) -> Self::Slice<'_>;
    fn slice_mut(&mut self) -> Self::SliceMut<'_>;
    fn push(&mut self, value: C);
    fn set(&mut self, i: usize, value: C);
    fn take(&mut self, i: usize) -> C;
    fn transfer(&mut self, i: usize, dest: &mut Self);
    /// Replay a sequence of swap-removals. Each index refers to the
    /// remaining rows after preceding removals.
    fn transfer_many(&mut self, rows: &[usize], dest: &mut Self) {
        for &i in rows {
            self.transfer(i, dest)
        }
    }
}

impl<C: 'static> Columns<C> for Vec<C> {
    type Read<'a> = &'a C;
    type Write<'a> = &'a mut C;
    type Slice<'a> = &'a [C];
    type SliceMut<'a> = &'a mut [C];
    fn read(&self, i: usize) -> &C {
        &self[i]
    }
    fn read_at<'a>(slice: &'a Self::Slice<'_>, i: usize) -> &'a C {
        &slice[i]
    }
    fn write_at<'a>(slice: &'a mut Self::SliceMut<'_>, i: usize) -> &'a mut C {
        &mut slice[i]
    }
    fn slice(&self) -> &[C] {
        self
    }
    fn slice_mut(&mut self) -> &mut [C] {
        self
    }
    fn push(&mut self, v: C) {
        Vec::push(self, v)
    }
    fn set(&mut self, i: usize, v: C) {
        self[i] = v
    }
    fn take(&mut self, i: usize) -> C {
        self.swap_remove(i)
    }
    fn transfer(&mut self, i: usize, dest: &mut Self) {
        dest.push(self.swap_remove(i))
    }
    fn transfer_many(&mut self, rows: &[usize], dest: &mut Self) {
        dest.reserve(rows.len());
        for &i in rows {
            dest.push(self.swap_remove(i))
        }
    }
}

/// Conversion between a gameplay value and its scalar fields.
pub trait Split<T, const N: usize> {
    fn from_array(a: [T; N]) -> Self;
    fn to_array(&self) -> [T; N];
}

/// N contiguous scalar buffers, all in the table's row order.
pub struct Fields<T, const N: usize>([Vec<T>; N]);
impl<T, const N: usize> Default for Fields<T, N> {
    fn default() -> Self {
        Self(array::from_fn(|_| Vec::new()))
    }
}

impl<T: Copy + 'static, const N: usize, C: Split<T, N>> Columns<C> for Fields<T, N> {
    type Read<'a> = C;
    type Write<'a> = [&'a mut T; N];
    type Slice<'a> = [&'a [T]; N];
    type SliceMut<'a> = [&'a mut [T]; N];
    fn read(&self, i: usize) -> C {
        C::from_array(self.0.each_ref().map(|v| v[i]))
    }
    fn read_at(slice: &Self::Slice<'_>, i: usize) -> C {
        C::from_array(slice.map(|v| v[i]))
    }
    fn write_at<'a>(slice: &'a mut Self::SliceMut<'_>, i: usize) -> Self::Write<'a> {
        slice.each_mut().map(|v| &mut v[i])
    }
    fn slice(&self) -> Self::Slice<'_> {
        self.0.each_ref().map(Vec::as_slice)
    }
    fn slice_mut(&mut self) -> Self::SliceMut<'_> {
        self.0.each_mut().map(Vec::as_mut_slice)
    }
    fn push(&mut self, v: C) {
        for (col, x) in self.0.iter_mut().zip(v.to_array()) {
            col.push(x)
        }
    }
    fn set(&mut self, i: usize, v: C) {
        for (col, x) in self.0.iter_mut().zip(v.to_array()) {
            col[i] = x
        }
    }
    fn take(&mut self, i: usize) -> C {
        C::from_array(self.0.each_mut().map(|v| v.swap_remove(i)))
    }
    fn transfer_many(&mut self, rows: &[usize], dest: &mut Self) {
        for (src, dst) in self.0.iter_mut().zip(&mut dest.0) {
            src.transfer_many(rows, dst)
        }
    }
    fn transfer(&mut self, i: usize, dest: &mut Self) {
        for (src, dst) in self.0.iter_mut().zip(&mut dest.0) {
            dst.push(src.swap_remove(i))
        }
    }
}

/// Opt-in publication for dense storage. Replace all rows with independent
/// values in source order, reusing previously allocated storage.
pub trait SnapshotColumns: Send + Sync {
    fn copy_rows_from(&mut self, source: &Self);
}

impl<T: Copy + Send + Sync> SnapshotColumns for Vec<T> {
    fn copy_rows_from(&mut self, source: &Self) {
        self.clear();
        self.extend_from_slice(source);
    }
}

impl<T: Copy + Send + Sync, const N: usize> SnapshotColumns for Fields<T, N> {
    fn copy_rows_from(&mut self, source: &Self) {
        for (dst, src) in self.0.iter_mut().zip(&source.0) {
            dst.copy_rows_from(src);
        }
    }
}
