use crate::{Matrix, Real, Vector};

/// Unit quaternion in (x, y, z, w) order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnitQuat<T = f32>(Vector<T, 4>);

impl<T: Real> UnitQuat<T> {
    pub const IDENTITY: Self = Self(Vector::<T, 4>::W);

    pub fn from_xyzw(value: Vector<T, 4>) -> Option<Self> {
        value.try_normalize().map(Self)
    }

    /// Accepts any finite nonzero axis. Angles are in radians.
    pub fn from_axis_angle(axis: Vector<T, 3>, radians: T) -> Option<Self> {
        if !radians.is_finite() {
            return None;
        }
        let (sine, cosine) = (radians / (T::ONE + T::ONE)).sin_cos();
        Some(Self(axis.try_normalize()?.scale(sine).extend(cosine)))
    }

    pub fn to_matrix(self) -> Matrix<T, 3, 3> {
        let [x, y, z, w] = self.0.0;
        let two = T::ONE + T::ONE;
        Matrix::from_rows([
            [
                T::ONE - two * (y * y + z * z),
                two * (x * y - z * w),
                two * (x * z + y * w),
            ],
            [
                two * (x * y + z * w),
                T::ONE - two * (x * x + z * z),
                two * (y * z - x * w),
            ],
            [
                two * (x * z - y * w),
                two * (y * z + x * w),
                T::ONE - two * (x * x + y * y),
            ],
        ])
    }
}

impl<T: Real> Matrix<T, 3, 3> {
    pub fn rotation_axis_angle(axis: Vector<T, 3>, radians: T) -> Option<Self> {
        UnitQuat::from_axis_angle(axis, radians).map(UnitQuat::to_matrix)
    }
}

impl<T: Real> Matrix<T, 4, 4> {
    pub fn translation(offset: Vector<T, 3>) -> Self {
        let mut matrix = Self::IDENTITY;
        for (row, value) in matrix.0.iter_mut().zip(offset.0) {
            row[3] = value;
        }
        matrix
    }

    /// Apply scale, then rotation, then translation.
    pub fn from_trs(translation: Vector<T, 3>, rotation: UnitQuat<T>, scale: Vector<T, 3>) -> Self {
        let mut result = Self::translation(translation);
        for (i, row) in rotation.to_matrix().0.into_iter().enumerate() {
            result[i].0[..3].copy_from_slice(&row.mul_elements(scale).0);
        }
        result
    }

    /// Affine point transform. Use `matrix.mul_vector(point.point())` for projective coordinates.
    pub fn transform_point(self, point: Vector<T, 3>) -> Vector<T, 3> {
        self.mul_vector(point.point()).xyz()
    }

    pub fn transform_direction(self, direction: Vector<T, 3>) -> Vector<T, 3> {
        self.mul_vector(direction.direction()).xyz()
    }

    /// Right-handed view matrix with local forward −Z. Rejects degenerate bases.
    pub fn look_at(eye: Vector<T, 3>, target: Vector<T, 3>, up: Vector<T, 3>) -> Option<Self> {
        let back = eye.sub(target).try_normalize()?;
        let right = up.try_normalize()?.cross(back).try_normalize()?;
        let up = back.cross(right);
        Some(Self::from([
            right.extend(-right.dot(eye)),
            up.extend(-up.dot(eye)),
            back.extend(-back.dot(eye)),
            Vector::<T, 4>::W,
        ]))
    }

    /// Reversed-Z Vulkan projection. Vertical FOV is in radians. Camera forward
    /// is −Z and a positive-height viewport requires the Y flip here.
    /// Near maps to 1. A finite far plane maps to 0, or use `None` for infinity.
    /// Returns `None` for invalid parameters or an unrepresentable projection.
    pub fn perspective_reverse_z(fov_y: T, aspect: T, near: T, far: Option<T>) -> Option<Self> {
        if !(fov_y > T::ZERO
            && fov_y < T::PI
            && aspect > T::ZERO
            && near > T::ZERO
            && aspect.is_finite()
            && near.is_finite())
        {
            return None;
        }

        let (sine, cosine) = (fov_y / (T::ONE + T::ONE)).sin_cos();
        let y = cosine / sine;
        let x = y / aspect;
        let (a, b) = match far {
            Some(far) if far.is_finite() && far > near => {
                let a = near / (far - near);
                if a == T::ZERO {
                    return None;
                }
                (a, near * (T::ONE + a))
            }
            Some(_) => return None,
            None => (T::ZERO, near),
        };
        if !x.is_finite() || x == T::ZERO || !y.is_finite() || !b.is_finite() {
            return None;
        }
        let z = T::ZERO;
        Some(Self::from_rows([
            [x, z, z, z],
            [z, -y, z, z],
            [z, z, a, b],
            [z, z, -T::ONE, z],
        ]))
    }
}
