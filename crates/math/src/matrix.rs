use crate::{Arithmetic, Real, Scalar, Vector};
use std::array;

/// Rows of column coefficients. Inner dimensions must agree at compile time.
///
/// ```compile_fail
/// use cornerstone_math::Matrix;
/// let a = Matrix::<f32, 2, 3>::ZERO;
/// let b = Matrix::<f32, 4, 2>::ZERO;
/// let _ = a.matmul(b);
/// ```
pub type Matrix<T, const R: usize, const C: usize> = Vector<Vector<T, C>, R>;

impl<T, const R: usize, const C: usize> From<[[T; C]; R]> for Matrix<T, R, C> {
    fn from(rows: [[T; C]; R]) -> Self {
        Vector(rows.map(Vector))
    }
}

impl<T: Copy, const R: usize, const C: usize> Matrix<T, R, C> {
    pub const fn row(&self, i: usize) -> Vector<T, C> {
        self.0[i]
    }
    pub fn column(&self, j: usize) -> Vector<T, R> {
        self.map(|row| row[j])
    }
    pub fn map_elements<U>(self, mut f: impl FnMut(T) -> U) -> Matrix<U, R, C> {
        self.map(|row| row.map(&mut f))
    }
}

impl<T: Scalar, const R: usize, const C: usize> Matrix<T, R, C> {
    pub const fn from_rows(rows: [[T; C]; R]) -> Self {
        let mut result = Self::ZERO;
        let mut i = 0;
        while i < R {
            result.0[i] = Vector(rows[i]);
            i += 1;
        }
        result
    }
    pub const fn transpose(&self) -> Matrix<T, C, R> {
        let mut result = Matrix::ZERO;
        let mut i = 0;
        while i < R {
            let mut j = 0;
            while j < C {
                result.0[j].0[i] = self.0[i].0[j];
                j += 1;
            }
            i += 1;
        }
        result
    }
}

impl<T: Scalar, const N: usize> Matrix<T, N, N> {
    pub const IDENTITY: Self = {
        let mut result = Self::ZERO;
        let mut i = 0;
        while i < N {
            result.0[i].0[i] = T::ONE;
            i += 1;
        }
        result
    };
    /// Extend by one homogeneous coordinate.
    pub const fn extend_identity<const M: usize>(&self) -> Matrix<T, M, M> {
        const {
            assert!(M == N + 1);
        }
        let mut result = Matrix::IDENTITY;
        let mut i = 0;
        while i < N {
            let mut j = 0;
            while j < N {
                result.0[i].0[j] = self.0[i].0[j];
                j += 1;
            }
            i += 1;
        }
        result
    }
    pub fn trace(&self) -> T
    where
        T: Arithmetic,
    {
        (0..N).fold(T::ZERO, |acc, i| acc.plus(self[i][i]))
    }
}
impl<T: Real, const R: usize, const C: usize> Matrix<T, R, C> {
    pub fn approx_eq_rows(&self, rhs: &Self, epsilon: T) -> bool {
        (0..R).all(|i| self[i].approx_eq(rhs[i], epsilon))
    }
}
impl<T: Arithmetic + Scalar, const R: usize, const C: usize> Matrix<T, R, C> {
    pub fn mul_vector(&self, rhs: Vector<T, C>) -> Vector<T, R> {
        self.map(|row| row.dot(rhs))
    }
    /// The columns of the right operand may also be independent input vectors.
    pub fn matmul<const K: usize>(&self, rhs: Matrix<T, C, K>) -> Matrix<T, R, K> {
        let cols = rhs.transpose();
        self.map(|row| Vector(array::from_fn(|j| row.dot(cols[j]))))
    }
}
