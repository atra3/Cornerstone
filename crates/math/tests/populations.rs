//! Differential tests use plain scalar expressions independent of the dispatch code.
use cornerstone_math::{Backend, Columns, ColumnsMut, Matrix, Vector, approx_eq};

#[test]
fn scalar_nested_and_matrix_products_have_the_same_orientation() {
    let a = Matrix::from_rows([[1, 2, 3], [4, 5, 6]]);
    let b = Matrix::from_rows([[7, 8, 9], [10, 11, 12]]);
    assert_eq!(
        a.mul_elements(b),
        Matrix::from_rows([[7, 16, 27], [40, 55, 72]])
    );
    assert_eq!(a.dot(b), Vector([47, 71, 99]));
    assert_eq!(
        a.matmul(b.transpose()),
        Matrix::from_rows([[50, 68], [122, 167]])
    );
    let packed_rows: Vector<Vector<i32, 3>, 2> = b;
    assert_eq!(
        packed_rows.unpack(),
        [Vector([7, 10]), Vector([8, 11]), Vector([9, 12])]
    );
    let points = [Vector([1, 2, 3]), Vector([4, 3, 2])];
    let packed = Vector(points).transpose();
    let normals = Vector([Vector([1, 0, 0]), Vector([0, 1, 0])]).transpose();
    assert_eq!(
        packed.cross(normals).unpack(),
        [Vector([0, 3, -2]), Vector([-2, 0, 4])]
    );

    let maps = a.map_elements(|x| Vector([x, x * 2]));
    assert_eq!(
        maps.mul_vector(packed).unpack(),
        [a.mul_vector(points[0]), a.mul_vector(points[1]).scale(2)]
    );
    assert_eq!(
        maps.matmul(maps.transpose()).map_elements(|v| v[1]),
        a.matmul(a.transpose()).map_elements(|x| 4 * x)
    );
}

#[test]
fn columns_borrow_storage_and_reject_invalid_writes() {
    let mut values = Vector([vec![1_i32, 2], vec![3, 4]]);
    let mut edit: ColumnsMut<'_, i32, 2> = values.columns_mut();
    edit.set_vector(1, Vector([9, 8]));
    let view: Columns<'_, i32, 2> = values.columns();
    assert_eq!(view.get_vector(1), Vector([9, 8]));
    assert_eq!(view[0].as_ptr(), values[0].as_ptr());
    assert_eq!(values[1], [3, 8]);
    let mut p: Vector<Vec<f32>, 3> = Vector([vec![1.; 19], vec![2.; 19], vec![3.; 19]]);
    let before = p.clone();
    let fails = |f: &mut dyn FnMut()| {
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err())
    };
    fails(&mut || p.columns_mut().add_scaled(Vector([&[0.; 18][..]; 3]), 1.));
    fails(&mut || {
        p.columns()
            .distance_squared_into(Vector::ZERO, &mut [0.; 20])
    });
    for backend in Backend::ALL.into_iter().filter(|b| !b.is_available()) {
        fails(&mut || {
            p.columns_mut()
                .add_scaled_with(before.columns(), 1., backend)
        });
    }
    assert_eq!(p, before);
    p[2].pop();
    let before = p.clone();
    fails(&mut || cornerstone_math::Mat4::IDENTITY.transform_points_soa(p.columns_mut()));
    fails(&mut || p.set_vector(1, Vector::ZERO));
    assert_eq!(p, before);
}

macro_rules! comparisons {
    ($name:ident,$t:ty,$eps:literal) => {
        #[test]
        fn $name() {
            type Point = Vector<$t, 3>;
            type Buffers = Vector<Vec<$t>, 3>;
            let mut state = 124345u32;
            let mut random = || {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 8) as $t / 1048576. - 8.
            };
            // Each backend sees the same inputs. Include empty slices and every
            // combination of wide, narrow and scalar remainders.
            for n in (0..=35).chain([
                47, 48, 49, 63, 64, 65, 95, 96, 97, 127, 128, 129, 191, 192, 193, 383, 384, 385,
                1023, 1024, 1025,
            ]) {
                let mut make = || {
                    Buffers::default().map(|_| (0..n + 12).map(|_| random()).collect::<Vec<_>>())
                };
                let input = make();
                let velocity = make();
                let matrix = Matrix::<$t, 4, 4>::IDENTITY.map_elements(|_| random());
                let origin = Point::ZERO.map(|_| random());
                let dt = random();
                for offset in [0, 1, 3] {
                    let slice = |i: usize| offset + i..offset + i + n;
                    let src = Vector(std::array::from_fn(|i| &input[i][slice(i)]));
                    let vel = Vector(std::array::from_fn(|i| &velocity[i][slice(5 - i)]));
                    for backend in Backend::ALL.into_iter().filter(|b| b.is_available()) {
                        let mut transformed = input.clone();
                        let mut moved = input.clone();
                        let mut distances = vec![-1.0 as $t; n + 2];
                        let view = |p: &mut Buffers, op: &mut dyn FnMut(ColumnsMut<'_, $t, 3>)| {
                            let [x, y, z] = &mut p.0;
                            op(Vector([
                                &mut x[slice(0)],
                                &mut y[slice(1)],
                                &mut z[slice(2)],
                            ]));
                        };
                        view(&mut transformed, &mut |dst| {
                            matrix.transform_points_soa_with(dst, backend)
                        });
                        view(&mut moved, &mut |dst| dst.add_scaled_with(vel, dt, backend));
                        src.distance_squared_into_with(origin, &mut distances[1..n + 1], backend);
                        assert_eq!(distances[0], -1.);
                        assert_eq!(distances[n + 1], -1.);
                        for axis in 0..3 {
                            let range = slice(axis);
                            for values in [&moved, &transformed] {
                                assert_eq!(values[axis][..range.start], input[axis][..range.start]);
                                assert_eq!(values[axis][range.end..], input[axis][range.end..]);
                            }
                        }
                        for i in 0..n {
                            let mut d2 = 0.;
                            for axis in 0..3 {
                                let row = matrix[axis];
                                let k = slice(axis).start + i;
                                let expect = row[0] * src[0][i]
                                    + row[1] * src[1][i]
                                    + row[2] * src[2][i]
                                    + row[3];
                                let dx = src[axis][i] - origin[axis];
                                d2 += dx * dx;
                                assert!(
                                    approx_eq(transformed[axis][k], expect, $eps),
                                    "{backend:?} transform {n}/{i}"
                                );
                                assert!(
                                    approx_eq(
                                        moved[axis][k],
                                        src[axis][i] + vel[axis][i] * dt,
                                        $eps
                                    ),
                                    "{backend:?} movement {n}/{i}"
                                );
                            }
                            assert!(
                                approx_eq(distances[i + 1], d2, $eps),
                                "{backend:?} distance {n}/{i}"
                            );
                        }
                    }
                }
            }
        }
    };
}
// Combined relative/absolute tolerances, matching the geometric fixtures.
comparisons!(single_precision, f32, 1e-5);
comparisons!(double_precision, f64, 1e-13);

#[test]
fn exceptional_lanes_do_not_contaminate_neighbors() {
    let mut points: Vector<Vec<f32>, 3> = Vector([vec![1.; 35], vec![2.; 35], vec![3.; 35]]);
    points[0][2] = f32::NAN;
    points[1][16] = f32::INFINITY;
    points[2][34] = f32::NEG_INFINITY;
    for backend in Backend::ALL.into_iter().filter(|b| b.is_available()) {
        let mut output = [0.; 35];
        points
            .columns()
            .distance_squared_into_with(Vector::ZERO, &mut output, backend);
        for (i, v) in output.into_iter().enumerate() {
            match i {
                2 => assert!(v.is_nan()),
                16 | 34 => assert_eq!(v, f32::INFINITY),
                _ => assert_eq!(v, 14.),
            }
        }
    }
}

#[test]
fn fixed_batches_and_full_columns_agree_for_every_tail() {
    fn check<const N: usize>() {
        let m = Matrix::from_rows([
            [2., 1., -1., 5.],
            [1., 1., 3., -2.],
            [0., 4., -1., 8.],
            [0., 0., 0., 1.],
        ]);
        let points = std::array::from_fn::<_, N, _>(|i| Vector([i as f32, 1., -2.]));
        let result = Vector::pack(points).transformed(&m);
        assert_eq!(result.unpack(), points.map(|v| m.transform_point(v)));
        let mut d = [0.; N];
        result.columns().distance_squared_into(Vector::ZERO, &mut d);
        assert_eq!(Vector(d), result.length_squared());
    }
    check::<0>();
    check::<1>();
    check::<4>();
    check::<8>();
    check::<16>();
    check::<31>();
    check::<65>();
}

#[test]
fn dispatch_uses_the_widest_supported_backend() {
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    let expected =
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx") {
            Backend::Avx512
        } else if std::is_x86_feature_detected!("avx") {
            Backend::Avx
        } else {
            Backend::Sse2
        };
    #[cfg(not(all(target_arch = "x86_64", feature = "simd")))]
    let expected = Backend::Scalar;
    assert_eq!(Backend::best(), expected);
}

#[test]
fn overlap_snapshot_and_fused_step_match_scalar_including_tails() {
    for n in 0..=67 {
        let x: Vec<_> = (0..n).map(|i| i as f32 * 0.5 - 7.).collect();
        let y: Vec<_> = (0..n).map(|i| (i % 3) as f32).collect();
        let z = vec![2.; n];
        let r: Vec<_> = (0..n).map(|i| 0.25 * (i % 5) as f32).collect();
        let w: Vec<_> = (0..n)
            .map(|i| f32::from_bits([0, 0x80000000, 0x7fc12345, 0xffffffff][i % 4]))
            .collect();
        let mut out = vec![[0.; 4]; n];
        Vector([x.as_slice(), &y, &z, &w]).interleave_into(&mut out);
        for i in 0..n {
            assert_eq!(
                out[i].map(f32::to_bits),
                [x[i], y[i], z[i], w[i]].map(f32::to_bits)
            );
        }
        let hits = Vector([x.as_slice(), &y, &z]).count_overlaps(&r, Vector([1., 0., 2.]), 3.);
        let expected = (0..n)
            .filter(|&i| (x[i] - 1.).powi(2) + y[i].powi(2) <= (r[i] + 3.).powi(2))
            .count();
        assert_eq!(hits, expected);
        let mut p = Vector([x.clone(), y.clone(), z.clone()]);
        let mut v = Vector([vec![1.; n], vec![-2.; n], vec![3.; n]]);
        let acceleration = Vector([0., -9.8125, 0.25]);
        p.columns_mut()
            .integrate(v.columns_mut(), acceleration, 0.9, 0.125);
        for (axis, src) in [x, y, z].iter().enumerate() {
            let speed = ([1., -2., 3.][axis] + acceleration[axis] * 0.125) * 0.9;
            for (i, &initial) in src.iter().enumerate() {
                assert_eq!(v[axis][i], speed);
                assert_eq!(p[axis][i], initial + speed * 0.125);
            }
        }
    }
}
