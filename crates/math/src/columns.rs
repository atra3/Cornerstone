//! Borrow complete SoA columns for one bulk operation. Inputs are checked
//! together before the first write. The sources and destinations cannot alias.
use crate::{Backend, Matrix, Vector, simd::Job};

/// One borrowed slice per coordinate. Owned buffers can use
/// `Vector<Vec<T>, D>` and lend their slices via [Vector::columns].
pub type Columns<'a, T, const D: usize> = Vector<&'a [T], D>;

/// Mutable full SoA columns. Each operation consumes the temporary borrow.
/// Use [Vector::columns_mut] again to reborrow the underlying storage.
///
/// ```
/// use cornerstone_math::{Mat4, Vec3, Vector};
/// let mut pos: Vector<Vec<f32>, 3> = Vector([vec![1., 2.], vec![3., 4.], vec![5., 6.]]);
/// let vel = Vector([vec![2.;2], vec![0.;2], vec![1.;2]]);
/// pos.columns_mut().add_scaled(vel.columns(), 0.5);
/// Mat4::translation(Vec3::Y).transform_points_soa(pos.columns_mut());
/// assert_eq!(pos.get_vector(1), Vector([3., 5., 6.5]));
/// let mut out = [0.;2];
/// pos.columns().distance_squared_into(Vec3::ZERO, &mut out);
/// assert_eq!(out[1], 76.25);
/// ```
pub type ColumnsMut<'a, T, const D: usize> = Vector<&'a mut [T], D>;

impl<S, const D: usize> Vector<S, D> {
    pub fn columns<T>(&self) -> Columns<'_, T, D>
    where
        S: AsRef<[T]>,
    {
        Vector(self.0.each_ref().map(AsRef::as_ref))
    }
    pub fn columns_mut<T>(&mut self) -> ColumnsMut<'_, T, D>
    where
        S: AsMut<[T]>,
    {
        Vector(self.0.each_mut().map(AsMut::as_mut))
    }
    /// Panics on a missing coordinate or a ragged population.
    pub fn get_vector<T: Copy>(&self, i: usize) -> Vector<T, D>
    where
        S: AsRef<[T]>,
    {
        let columns = self.columns();
        assert!(i < columns.checked_len());
        columns.map(|c| c[i])
    }
    /// Validate every coordinate before overwriting any of them.
    pub fn set_vector<T>(&mut self, i: usize, value: Vector<T, D>)
    where
        S: AsMut<[T]>,
    {
        let columns = self.columns_mut();
        assert!(i < columns.columns().checked_len());
        for (column, v) in columns.0.into_iter().zip(value.0) {
            column[i] = v;
        }
    }
}

impl<T, const D: usize> Columns<'_, T, D> {
    pub(crate) fn checked_len(&self) -> usize {
        let len = self.0.first().map_or(0, |x| x.len());
        assert!(
            self.0.iter().all(|c| c.len() == len),
            "unequal SoA column lengths"
        );
        len
    }
}

macro_rules! populations {
    ($t:ty, $run:ident) => {
        impl Matrix<$t, 4, 4> {
            /// Applies only the affine rows. Panics on unequal column lengths.
            pub fn transform_points_soa(&self, points: ColumnsMut<'_, $t, 3>) {
                self.transform_points_soa_with(points, Backend::best());
            }
            /// As above, with a specific maximum backend for testing or profiling.
            /// An unavailable backend is rejected before writing.
            pub fn transform_points_soa_with(
                &self,
                points: ColumnsMut<'_, $t, 3>,
                backend: Backend,
            ) {
                let n = points.columns().checked_len();
                crate::simd::$run(
                    Job::Transform {
                        points,
                        matrix: self,
                    },
                    n,
                    backend,
                );
            }
        }
        impl ColumnsMut<'_, $t, 3> {
            /// In-place self + velocity × dt. All six columns must have the same length.
            pub fn add_scaled(self, velocity: Columns<'_, $t, 3>, dt: $t) {
                self.add_scaled_with(velocity, dt, Backend::best());
            }
            pub fn add_scaled_with(self, velocity: Columns<'_, $t, 3>, dt: $t, backend: Backend) {
                let n = self.columns().checked_len();
                assert_eq!(n, velocity.checked_len(), "different population lengths");
                crate::simd::$run(
                    Job::Integrate {
                        points: self,
                        velocity,
                        dt,
                    },
                    n,
                    backend,
                );
            }
        }
        impl Columns<'_, $t, 3> {
            /// Writes one squared Euclidean distance per point. All lengths must match.
            pub fn distance_squared_into(self, origin: Vector<$t, 3>, out: &mut [$t]) {
                self.distance_squared_into_with(origin, out, Backend::best());
            }
            pub fn distance_squared_into_with(
                self,
                origin: Vector<$t, 3>,
                out: &mut [$t],
                backend: Backend,
            ) {
                let n = self.checked_len();
                assert_eq!(n, out.len(), "different output length");
                crate::simd::$run(
                    Job::Distance {
                        points: self,
                        origin,
                        out,
                    },
                    n,
                    backend,
                );
            }
        }
    };
}
populations!(f32, run_f32);
populations!(f64, run_f64);
