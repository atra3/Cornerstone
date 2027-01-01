//! A group is one optional component with independently packed columns.
//! Its members share membership and never split a dense table.
use super::*;

/// A pair of components added and removed as one sparse unit. The members
/// retain their column layouts. Query the group by its full type.
pub struct Group<A, B>(pub A, pub B);

impl<A: Component, B: Component> Component for Group<A, B> {
    type Columns = (A::Columns, B::Columns);
    const SPARSE: bool = true;
}

impl<A: Component, B: Component> Columns<Group<A, B>> for (A::Columns, B::Columns) {
    type Read<'a> = (
        <A::Columns as Columns<A>>::Read<'a>,
        <B::Columns as Columns<B>>::Read<'a>,
    );
    type Write<'a> = (
        <A::Columns as Columns<A>>::Write<'a>,
        <B::Columns as Columns<B>>::Write<'a>,
    );
    type Slice<'a> = (
        <A::Columns as Columns<A>>::Slice<'a>,
        <B::Columns as Columns<B>>::Slice<'a>,
    );
    type SliceMut<'a> = (
        <A::Columns as Columns<A>>::SliceMut<'a>,
        <B::Columns as Columns<B>>::SliceMut<'a>,
    );
    fn read(&self, i: usize) -> Self::Read<'_> {
        (self.0.read(i), self.1.read(i))
    }
    fn read_at<'a>(s: &'a Self::Slice<'_>, i: usize) -> Self::Read<'a> {
        (A::Columns::read_at(&s.0, i), B::Columns::read_at(&s.1, i))
    }
    fn write_at<'a>(s: &'a mut Self::SliceMut<'_>, i: usize) -> Self::Write<'a> {
        (
            A::Columns::write_at(&mut s.0, i),
            B::Columns::write_at(&mut s.1, i),
        )
    }
    fn slice(&self) -> Self::Slice<'_> {
        (self.0.slice(), self.1.slice())
    }
    fn slice_mut(&mut self) -> Self::SliceMut<'_> {
        (self.0.slice_mut(), self.1.slice_mut())
    }
    fn push(&mut self, Group(a, b): Group<A, B>) {
        self.0.push(a);
        self.1.push(b);
    }
    fn set(&mut self, i: usize, Group(a, b): Group<A, B>) {
        self.0.set(i, a);
        self.1.set(i, b);
    }
    fn take(&mut self, i: usize) -> Group<A, B> {
        Group(self.0.take(i), self.1.take(i))
    }
    fn transfer(&mut self, i: usize, dest: &mut Self) {
        self.0.transfer(i, &mut dest.0);
        self.1.transfer(i, &mut dest.1);
    }
}
