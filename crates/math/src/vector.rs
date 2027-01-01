use crate::{Arithmetic, Real, Scalar, approx_eq};
use std::{
    array,
    ops::{Index, IndexMut},
};

/// Array-backed value. The element can itself be a vector, a buffer or a slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Vector<T, const N: usize>(pub [T; N]);

impl<T, const N: usize> AsRef<[T]> for Vector<T, N> {
    fn as_ref(&self) -> &[T] {
        &self.0
    }
}

impl<T, const N: usize> AsMut<[T]> for Vector<T, N> {
    fn as_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

impl<T, const N: usize> From<[T; N]> for Vector<T, N> {
    fn from(values: [T; N]) -> Self {
        Self(values)
    }
}

impl<T: Default, const N: usize> Default for Vector<T, N> {
    fn default() -> Self {
        Self(array::from_fn(|_| T::default()))
    }
}

impl<T, const N: usize> Index<usize> for Vector<T, N> {
    type Output = T;
    fn index(&self, index: usize) -> &T {
        &self.0[index]
    }
}

impl<T, const N: usize> IndexMut<usize> for Vector<T, N> {
    fn index_mut(&mut self, index: usize) -> &mut T {
        &mut self.0[index]
    }
}

impl<T, const N: usize> Vector<T, N> {
    pub fn map<U>(self, f: impl FnMut(T) -> U) -> Vector<U, N> {
        Vector(self.0.map(f))
    }
}

impl<T: Copy, const N: usize> Vector<T, N> {
    pub const fn splat(value: T) -> Self {
        Self([value; N])
    }
}

impl<T: Scalar, const N: usize> Vector<T, N> {
    pub const ZERO: Self = Self::splat(T::ZERO);
    pub const ONE: Self = Self::splat(T::ONE);

    /// Unit vector along the selected axis. Panics when the axis is out of bounds.
    pub const fn basis(axis: usize) -> Self {
        let mut result = Self::ZERO;
        result.0[axis] = T::ONE;
        result
    }
}

impl<T: Scalar> Vector<T, 3> {
    pub const X: Self = Self::basis(0);
    pub const Y: Self = Self::basis(1);
    pub const Z: Self = Self::basis(2);

    pub const fn extend(self, w: T) -> Vector<T, 4> {
        let [x, y, z] = self.0;
        Vector([x, y, z, w])
    }
    pub const fn point(self) -> Vector<T, 4> {
        self.extend(T::ONE)
    }
    pub const fn direction(self) -> Vector<T, 4> {
        self.extend(T::ZERO)
    }
}

impl<T: Scalar> Vector<T, 4> {
    pub const X: Self = Self::basis(0);
    pub const Y: Self = Self::basis(1);
    pub const Z: Self = Self::basis(2);
    pub const W: Self = Self::basis(3);
    pub const fn xyz(self) -> Vector<T, 3> {
        let [x, y, z, _] = self.0;
        Vector([x, y, z])
    }
}

impl<T: Scalar, const N: usize> Scalar for Vector<T, N> {
    const ZERO: Self = Self::splat(T::ZERO);
    const ONE: Self = Self::splat(T::ONE);
}

impl<T: Arithmetic, const N: usize> Arithmetic for Vector<T, N> {
    #[inline]
    fn plus(self, other: Self) -> Self {
        self.add(other)
    }
    #[inline]
    fn minus(self, other: Self) -> Self {
        self.sub(other)
    }
    #[inline]
    fn times(self, other: Self) -> Self {
        self.mul_elements(other)
    }
    #[inline]
    fn over(self, other: Self) -> Self {
        self.div_elements(other)
    }
}

impl<T: Arithmetic, const N: usize> Vector<T, N> {
    #[inline]
    fn zip_map(self, rhs: Self, mut f: impl FnMut(T, T) -> T) -> Self {
        Self(array::from_fn(|i| f(self[i], rhs[i])))
    }
    // Explicit operations keep matrix multiplication distinct from element-wise products.
    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        self.zip_map(rhs, T::plus)
    }
    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        self.zip_map(rhs, T::minus)
    }
    #[inline]
    pub fn mul_elements(self, rhs: Self) -> Self {
        self.zip_map(rhs, T::times)
    }
    #[inline]
    pub fn div_elements(self, rhs: Self) -> Self {
        self.zip_map(rhs, T::over)
    }
    #[inline]
    pub fn scale(self, factor: T) -> Self {
        self.map(|x| x.times(factor))
    }
    #[inline]
    pub fn divide(self, divisor: T) -> Self {
        self.map(|x| x.over(divisor))
    }
}

impl<T: Arithmetic + Scalar, const N: usize> Vector<T, N> {
    /// Reduce the outer dimension. Nested vectors retain one result per lane.
    #[inline]
    pub fn dot(self, rhs: Self) -> T {
        self.0
            .into_iter()
            .zip(rhs.0)
            .map(|(a, b)| a.times(b))
            .fold(T::ZERO, T::plus)
    }
    #[inline]
    pub fn length_squared(self) -> T {
        self.dot(self)
    }
}

impl<T: Arithmetic> Vector<T, 3> {
    pub fn cross(self, rhs: Self) -> Self {
        let [x, y, z] = self.0;
        let [a, b, c] = rhs.0;
        Self([
            y.times(c).minus(z.times(b)),
            z.times(a).minus(x.times(c)),
            x.times(b).minus(y.times(a)),
        ])
    }
}
impl<T: Real, const N: usize> Vector<T, N> {
    pub fn approx_eq(self, other: Self, epsilon: T) -> bool {
        self.0
            .into_iter()
            .zip(other.0)
            .all(|(a, b)| approx_eq(a, b, epsilon))
    }

    /// Scale first to avoid overflow and underflow when squaring components.
    pub fn try_normalize(self) -> Option<Self> {
        let scale = self.0.iter().fold(T::ZERO, |m, &v| m.max(v.abs()));
        if scale == T::ZERO || !scale.is_finite() {
            return None;
        }
        let scaled = self.divide(scale);
        let length = scaled.length_squared().sqrt();
        length.is_finite().then(|| scaled.divide(length))
    }
}
