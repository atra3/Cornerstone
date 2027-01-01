//! Run with cargo bench --bench transforms. Reports median ns per point.
//! Each row measures a whole call, including dispatch, validation and tails.
//! Allocations and input resets stay outside the timed loop.
use cornerstone_math::{Backend, Mat4, Matrix, Quat, Vec3, Vector};
use std::{hint::black_box, time::Instant};

const SAMPLES: usize = 9;
fn measure(n: usize, mut run: impl FnMut()) -> f64 {
    let reps = (1_000_000 / n).clamp(1, 32768);
    run();
    let start = Instant::now();
    for _ in 0..reps {
        run();
    }
    start.elapsed().as_secs_f64() * 1e9 / (reps * n) as f64
}
fn median(samples: &mut [f64; SAMPLES]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[SAMPLES / 2]
}

fn layouts(n: usize) {
    let matrix = Mat4::from_trs(
        Vector([0.1, 0.3, -0.5]),
        Quat::from_axis_angle(Vec3::ONE, 0.17).unwrap(),
        Vec3::ONE,
    );
    let input: Vec<_> = (0..n)
        .map(|i| Vector([(i % 173) as f32, 2., -3.]))
        .collect();
    let (chunks, _) = input.as_chunks::<4>();
    let mut packed: Vec<_> = chunks.iter().copied().map(Vector::pack).collect();
    let mut out = input.clone();
    let mut times = [[0.; 4]; SAMPLES];
    for sample in &mut times {
        sample[0] = measure(n, || {
            for (src, dst) in black_box(chunks).iter().zip(&mut packed) {
                *dst = Vector::pack(*src);
            }
            black_box(&packed);
        });
        sample[1] = measure(n, || {
            for (src, dst) in black_box(&packed).iter().zip(out.as_chunks_mut::<4>().0) {
                *dst = src.unpack();
            }
            black_box(&out);
        });
        out.copy_from_slice(&input);
        sample[2] = measure(n, || {
            for group in out.as_chunks_mut::<16>().0 {
                *group = Vector::pack(*group).transformed(&matrix).unpack();
            }
            black_box(&out);
        });
        out.copy_from_slice(&input);
        sample[3] = measure(n, || {
            matrix.transform_points(&mut out);
            black_box(&out);
        });
    }
    for (i, op) in ["pack4", "unpack4", "AoS via 16", "AoS direct"]
        .iter()
        .enumerate()
    {
        println!(
            "f32 {n:>9} {op:>12} {:>10.4}",
            median(&mut times.map(|t| t[i]))
        );
    }
}

macro_rules! suite {
    ($name:ident,$t:ty) => {
        fn $name(n: usize, backends: &[Backend]) {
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
            let mut times = vec![[[0.; SAMPLES]; 3]; backends.len()];
            // Rotate backend order between samples to reduce warm-up bias.
            for s in 0..SAMPLES {
                for b in 0..backends.len() {
                    let j = (b + s) % backends.len();
                    let backend = backends[j];
                    points.clone_from(&input);
                    times[j][0][s] = measure(n, || {
                        matrix.transform_points_soa_with(points.columns_mut(), backend);
                        black_box(&points);
                    });
                    points.clone_from(&input);
                    times[j][1][s] = measure(n, || {
                        points
                            .columns_mut()
                            .add_scaled_with(input.columns(), 0.001, backend);
                        black_box(&points);
                    });
                    times[j][2][s] = measure(n, || {
                        input
                            .columns()
                            .distance_squared_into_with(origin, &mut out, backend);
                        black_box(&out);
                    });
                }
            }
            for (backend, t) in backends.iter().zip(&mut times) {
                let [a, b, c] = t.each_mut().map(median);
                println!(
                    "{} {n:>9} {:>12} {a:>10.4} {b:>10.4} {c:>10.4}",
                    stringify!($t),
                    if *backend == Backend::Scalar {
                        "Portable".to_string()
                    } else {
                        format!("{backend:?}")
                    }
                );
            }
        }
    };
}
suite!(single, f32);
suite!(double, f64);

fn main() {
    let available: Vec<_> = Backend::ALL
        .into_iter()
        .filter(|b| b.is_available())
        .collect();
    println!(
        "Maximum backend {:?}. Median ns/point over {SAMPLES} samples.",
        Backend::best()
    );
    println!("type    points      backend     affine  integrate   distance²");
    for n in [31, 1024, 16384, 262147, 4_194_304] {
        single(n, &available);
        double(n, &available);
    }
    println!("f32 layout comparison, ns/point");
    layouts(16384);
}
