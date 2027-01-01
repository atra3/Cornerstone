use cornerstone_math::{Mat4, Matrix, Vec3, Vector};
use std::array;

#[test]
fn packed_coordinates_keep_lane_order() {
    let points: [Vec3; 4] = [
        Vector([1., 2., 3.]),
        Vector([4., 5., 6.]),
        Vector([7., 8., 9.]),
        Vector([10., 11., 12.]),
    ];
    let packed = Vector::pack(points);
    assert_eq!(
        packed.0,
        [
            Vector([1., 4., 7., 10.]),
            Vector([2., 5., 8., 11.]),
            Vector([3., 6., 9., 12.])
        ]
    );
    assert_eq!(packed.unpack(), points);
    const EMPTY: Matrix<i32, 5, 0> = Vector::pack([]);
    assert_eq!(EMPTY.unpack(), []);
    assert_eq!(size_of_val(&packed), 48);
    assert_eq!(size_of::<Vec3>(), 12);
}

#[test]
fn rectangular_map_transforms_all_columns() {
    let transform = Matrix::from_rows([[2, -1, 3], [4, 0, 5]]);
    let inputs = [
        Vector([1, 2, 3]),
        Vector([4, 5, 6]),
        Vector([-1, 0, 2]),
        Vector([0, 0, 1]),
    ];
    let outputs: Matrix<i32, 2, 4> = transform.matmul(Vector::pack(inputs));
    assert_eq!(outputs.unpack(), inputs.map(|v| transform.mul_vector(v)));
    assert_eq!(outputs.0[0], Vector([9, 21, 4, 3]));
}

#[test]
fn shader_columns_preserve_float_bits() {
    let matrix = Matrix::from_rows([
        [1., -0., f32::INFINITY, 4.],
        [5., 6., 7., 8.],
        [9., 10., 11., 12.],
        [13., 14., f32::from_bits(0x7fc01234), 16.],
    ]);
    let columns = matrix.to_shader_columns();
    for (j, column) in columns.iter().enumerate() {
        for (i, value) in column.iter().enumerate() {
            assert_eq!(value.to_bits(), matrix[i][j].to_bits());
        }
    }
    assert_eq!(size_of_val(&columns), 64);
}

#[test]
fn seeded_affine_batches_match_each_individual_point() {
    // Reproducible, bounded coefficients. A non-orthogonal linear part exercises shear too.
    let mut seed = 0x6a09_e667_u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 1048576. - 8.
    };
    for count in (0..=33).chain([63, 64, 65, 1025]) {
        for offset in 0..4 {
            let mut matrix = Mat4::IDENTITY;
            for row in &mut matrix.0[..3] {
                *row = Vector(array::from_fn(|_| sample()));
            }
            let mut points: Vec<_> = (0..count + 4)
                .map(|_| Vector(array::from_fn(|_| sample())))
                .collect();
            let original = points.clone();
            let end = offset + count;
            matrix.transform_points(&mut points[offset..end]);
            assert_eq!(points[..offset], original[..offset]);
            assert_eq!(points[end..], original[end..]);
            for i in offset..end {
                let expected = matrix.transform_point(original[i]);
                // Absolute tolerance near zero, relative tolerance for larger coordinates.
                assert!(
                    points[i].approx_eq(expected, 1e-5),
                    "count {count}, offset {offset}, point {i}: {:?} vs {expected:?}",
                    points[i]
                );
            }
        }
    }
}
