//! Population sweep. Use benchmarks/run.ps1 to include the compiler controls.
mod support;
use cornerstone_math::{Matrix, Quat, Vector};
use std::hint::black_box;
use support::{Case, compare, time};

macro_rules! suite {
    ($name:ident,$t:ty) => {
        fn $name(n: usize, cases: &[Case]) {
            let matrix = Matrix::<$t, 4, 4>::from_trs(
                Vector([0.1, 0.3, -0.5]),
                Quat::from_axis_angle(Vector::ONE, 0.17).unwrap(),
                Vector::ONE,
            );
            let input: Vector<Vec<$t>, 3> = Vector([11, 23, 37])
                .map(|k| (0..n).map(|i| ((i * k) % 241) as $t - 120.).collect());
            let mut points = input.clone();
            let mut out = vec![0. as $t; n];
            let origin = Vector([1., 2., 3.]);
            compare(stringify!($t), n, n, 1, cases, |case| {
                points.clone_from(&input);
                let affine = time(n, || {
                    match case.cap {
                        Some(b) => matrix.transform_points_soa_with(points.columns_mut(), b),
                        None => matrix.transform_points_soa(points.columns_mut()),
                    }
                    black_box(&points);
                });
                points.clone_from(&input);
                let integration = time(n, || {
                    match case.cap {
                        Some(b) => points
                            .columns_mut()
                            .add_scaled_with(input.columns(), 0.001, b),
                        None => points.columns_mut().add_scaled(input.columns(), 0.001),
                    }
                    black_box(&points);
                });
                let distance = time(n, || {
                    match case.cap {
                        Some(b) => input
                            .columns()
                            .distance_squared_into_with(origin, &mut out, b),
                        None => input.columns().distance_squared_into(origin, &mut out),
                    }
                    black_box(&out);
                });
                [affine, integration, distance]
            });
        }
    };
}
suite!(single, f32);
suite!(double, f64);

fn main() {
    let cases = support::cases();
    println!("{}", support::HEADER);
    let sizes = (1..=128)
        .chain((136..=512).step_by(8))
        .chain((576..=4096).step_by(64))
        .chain([8192, 16384, 65536, 262147, 1048576, 4194304]);
    for n in sizes {
        single(n, &cases);
        double(n, &cases);
    }
}
