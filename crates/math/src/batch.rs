use crate::{Arithmetic, Mat4, Scalar, Vec3, Vector};

impl<T: Scalar, const D: usize, const L: usize> Vector<Vector<T, L>, D> {
    /// Transpose L points into D rows, one per coordinate.
    ///
    /// ```
    /// use cornerstone_math::Vector;
    /// let p = Vector::pack([Vector([1,2]), Vector([3,4])]);
    /// assert_eq!(p[0], Vector([1,3]));
    /// assert_eq!(p.dot(p), Vector([5,25]));
    /// ```
    pub const fn pack(points: [Vector<T, D>; L]) -> Self {
        Vector(points).transpose()
    }

    /// Restore the original point order from packed coordinate rows.
    pub const fn unpack(&self) -> [Vector<T, D>; L] {
        self.transpose().0
    }
}

impl<T: Arithmetic, const D: usize, const L: usize> Vector<Vector<T, L>, D> {
    /// Apply the same factors to each column.
    pub fn scale_rows(self, factors: Vector<T, D>) -> Self {
        self.mul_elements(factors.map(Vector::splat))
    }

    /// Divide each row by its corresponding factor.
    pub fn divide_rows(self, factors: Vector<T, D>) -> Self {
        self.div_elements(factors.map(Vector::splat))
    }
}

impl<const L: usize> Vector<Vector<f32, L>, 3> {
    /// Transform all L packed points using the bulk affine kernel.
    pub fn transformed(mut self, matrix: &Mat4) -> Self {
        matrix.transform_points_soa(self.columns_mut());
        self
    }
}

impl Mat4 {
    /// In-place convenience for interleaved input. Use transform_points_soa
    /// for persistent populations to avoid repeated layout conversions.
    pub fn transform_points(&self, points: &mut [Vec3]) {
        // Interleaved inputs are the compatibility path. A direct loop avoids
        // repacking and dispatching once for each tiny group of points.
        for p in points {
            *p = self.transform_point(*p);
        }
    }

    /// A shader mat4 has four columns. Keep upload order explicit.
    pub fn to_shader_columns(&self) -> [[f32; 4]; 4] {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        {
            crate::simd::shader_columns(self)
        }
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        {
            self.transpose().0.map(|row| row.0)
        }
    }
}
