//! [Vector::pack] stores a fixed array of points as a nested vector.
//! The outer dimension counts coordinates and the inner one counts points.
//! Matrices act on column vectors. `parent.matmul(local)` applies local first.
//!
//! ```
//! use cornerstone_math::{Mat4, Vec3, Vector};
//! let points = [Vec3::X, Vec3::Z];
//! let packed = Vector::pack(points);
//! assert_eq!(packed.dot(packed), Vector([1., 1.]));
//! let moved = packed.transformed(&Mat4::translation(Vec3::Y));
//! assert_eq!(moved.unpack()[0], Vector([1., 1., 0.]));
//! ```
//!
//! Runtime populations borrow one full slice per coordinate. See [Columns] and [ColumnsMut].
//! Scalar overflow follows Rust rules. Use [std::num::Wrapping] for modular arithmetic.
//! The default `simd` feature enables runtime dispatch on x86-64.
//! Use `--no-default-features` to disable all explicit SIMD.

#![deny(unsafe_code)]

mod batch;
mod columns;
mod matrix;
#[allow(unsafe_code)]
mod simd;
mod transform;
mod vector;

pub use columns::{Columns, ColumnsMut};
pub use matrix::Matrix;
pub use simd::Backend;
pub use transform::UnitQuat;
pub type Quat<T = f32> = UnitQuat<T>;
pub use vector::Vector;

pub type Vec2 = Vector<f32, 2>;
pub type Vec3 = Vector<f32, 3>;
pub type Vec4 = Vector<f32, 4>;
pub type DVec2 = Vector<f64, 2>;
pub type DVec3 = Vector<f64, 3>;
pub type DVec4 = Vector<f64, 4>;
pub type Mat3 = Matrix<f32, 3, 3>;
pub type Mat4 = Matrix<f32, 4, 4>;
pub type Mat4x3 = Matrix<f32, 4, 3>;

/// Constants used for basis vectors, identities and homogeneous coordinates.
pub trait Scalar: Copy {
    const ZERO: Self;
    const ONE: Self;
}

/// Component-wise operations. Recursing into a vector preserves independent lanes.
/// These are separate from geometric products and comparisons.
pub trait Arithmetic: Copy {
    fn plus(self, other: Self) -> Self;
    fn minus(self, other: Self) -> Self;
    fn times(self, other: Self) -> Self;
    fn over(self, other: Self) -> Self;
}

macro_rules! native_arithmetic {
    () => {
        fn plus(self, other: Self) -> Self {
            self + other
        }
        fn minus(self, other: Self) -> Self {
            self - other
        }
        fn times(self, other: Self) -> Self {
            self * other
        }
        fn over(self, other: Self) -> Self {
            self / other
        }
    };
}

macro_rules! scalars {
    ($($ty:ty),*) => {$(
        impl Arithmetic for $ty {native_arithmetic!();}
        impl Scalar for $ty {
            const ZERO: Self = 0 as $ty;
            const ONE: Self = 1 as $ty;
        }
    )*};
}
scalars!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
);

impl<T: Scalar> Scalar for std::num::Wrapping<T> {
    const ZERO: Self = Self(T::ZERO);
    const ONE: Self = Self(T::ONE);
}

impl<T: Copy> Arithmetic for std::num::Wrapping<T>
where
    Self: std::ops::Add<Output = Self>
        + std::ops::Sub<Output = Self>
        + std::ops::Mul<Output = Self>
        + std::ops::Div<Output = Self>,
{
    native_arithmetic!();
}

/// Floating-point operations shared by single- and double-precision transforms.
pub trait Real:
    Scalar
    + Arithmetic
    + PartialOrd
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Neg<Output = Self>
{
    const PI: Self;
    fn sin_cos(self) -> (Self, Self);
    fn sqrt(self) -> Self;
    fn is_finite(self) -> bool;
    fn abs(self) -> Self;
    fn max(self, other: Self) -> Self;
}

macro_rules! real {
    ($ty:ident) => {
        impl Real for $ty {
            const PI: Self = std::$ty::consts::PI;
            fn sin_cos(self) -> (Self, Self) {
                self.sin_cos()
            }
            fn sqrt(self) -> Self {
                self.sqrt()
            }
            fn is_finite(self) -> bool {
                self.is_finite()
            }
            fn abs(self) -> Self {
                self.abs()
            }
            fn max(self, other: Self) -> Self {
                self.max(other)
            }
        }
    };
}
real!(f32);
real!(f64);

/// Combined absolute and relative tolerance. NaNs never compare equal.
pub fn approx_eq<T: Real>(a: T, b: T, epsilon: T) -> bool {
    epsilon.is_finite()
        && epsilon >= T::ZERO
        && (a == b
            || (a.is_finite()
                && b.is_finite()
                && (a - b).abs() <= epsilon * T::ONE.max(a.abs()).max(b.abs())))
}
