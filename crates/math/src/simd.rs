//! One checked dispatch per population. All x86 instructions and unsafe
//! operations are contained in this module.
use crate::{Columns, ColumnsMut, Matrix, Real, Vector};

/// Maximum width for a bulk operation. The portable loop can be auto-vectorized.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Backend {
    Scalar,
    Sse2,
    Avx,
    Avx512,
}

impl Backend {
    pub const ALL: [Self; 4] = [Self::Scalar, Self::Sse2, Self::Avx, Self::Avx512];

    pub fn best() -> Self {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        {
            static BEST: std::sync::OnceLock<Backend> = std::sync::OnceLock::new();
            *BEST.get_or_init(|| {
                if !std::is_x86_feature_detected!("avx") {
                    Self::Sse2
                } else if std::is_x86_feature_detected!("avx512f") {
                    Self::Avx512
                } else {
                    Self::Avx
                }
            })
        }
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        Self::Scalar
    }

    pub fn is_available(self) -> bool {
        self <= Self::best()
    }
}

pub(crate) enum Job<'a, T> {
    Transform {
        points: ColumnsMut<'a, T, 3>,
        matrix: &'a Matrix<T, 4, 4>,
    },
    Integrate {
        points: ColumnsMut<'a, T, 3>,
        velocity: Columns<'a, T, 3>,
        dt: T,
    },
    Distance {
        points: Columns<'a, T, 3>,
        origin: Vector<T, 3>,
        out: &'a mut [T],
    },
}

fn scalar<T: Real>(job: Job<T>, start: usize, end: usize) {
    match job {
        Job::Transform {
            points: Vector([xs, ys, zs]),
            matrix,
        } => {
            for i in start..end {
                [xs[i], ys[i], zs[i]] = matrix.transform_point(Vector([xs[i], ys[i], zs[i]])).0;
            }
        }
        Job::Integrate {
            points,
            velocity,
            dt,
        } => {
            for (dst, src) in points.0.into_iter().zip(velocity.0) {
                for (a, b) in dst[start..end].iter_mut().zip(&src[start..end]) {
                    *a = *a + *b * dt;
                }
            }
        }
        Job::Distance {
            points: Vector([xs, ys, zs]),
            origin,
            out,
        } => {
            for i in start..end {
                out[i] = Vector([xs[i], ys[i], zs[i]]).sub(origin).length_squared();
            }
        }
    }
}

macro_rules! dispatch {
    ($name:ident,$t:ty,$base:literal,$sse:ident,$avx:ident,$avx512:ident) => {
        pub(crate) fn $name(job: Job<$t>, n: usize, backend: Backend) {
            assert!(
                backend.is_available(),
                "unavailable SIMD backend {backend:?}"
            );
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                let mut job = job;
                let mut start = 0;
                // SAFETY: best() requires AVX for both wider backends, and SSE2 is
                // baseline. Each call processes only full lanes of the given width.
                unsafe {
                    if backend >= Backend::Avx512 && n >= 4 * $base {
                        start = x86::$avx512(&mut job, start, n);
                    }
                    if backend >= Backend::Avx && n - start >= 2 * $base {
                        start = x86::$avx(&mut job, start, n);
                    }
                    if backend >= Backend::Sse2 && n - start >= $base {
                        start = x86::$sse(&mut job, start, n);
                    }
                }
                if start < n {
                    scalar(job, start, n);
                }
            }
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            scalar(job, 0, n);
        }
    };
}
dispatch!(run_f32, f32, 4, sse_ps, avx_ps, avx512_ps);
dispatch!(run_f64, f64, 2, sse_pd, avx_pd, avx512_pd);

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86 {
    use super::{Job, Vector};
    use core::arch::x86_64::*;

    // Empirical crossover in register groups, not a storage constraint.
    // See BENCHMARKS.md for the short-table and pre-broadcast measurements.
    const PREBROADCAST_GROUPS: usize = 24;

    // One set of loops for all widths and both precisions. No register ABI
    // crosses the target_feature boundary. Loads and stores accept unaligned
    // addresses. Check the full slice extent via array references before each
    // intrinsic so even an erroneous internal caller cannot pass a short buffer.
    macro_rules! kernel {
        ($name:ident,$feature:literal,$t:ty,$width:literal,$reg:ty,
         $load:ident,$store:ident,$splat:ident,$add:ident,$sub:ident,$mul:ident) => {
            #[target_feature(enable=$feature)]
            pub(super) fn $name(job: &mut Job<$t>, start: usize, n: usize) -> usize {
                let end = n - (n - start) % $width;
                let load = |group: &[$t; $width]| {
                    // SAFETY: group contains a full register of initialized values.
                    unsafe { $load(group.as_ptr()) }
                };
                let store = |group: &mut [$t; $width], value: $reg| {
                    // SAFETY: full register of exclusively borrowed writable memory.
                    unsafe { $store(group.as_mut_ptr(), value) }
                };
                match job {
                    Job::Transform {
                        points: Vector([xs, ys, zs]),
                        matrix,
                    } => {
                        let xx = xs[start..end].as_chunks_mut::<$width>().0;
                        let yy = ys[start..end].as_chunks_mut::<$width>().0;
                        let zz = zs[start..end].as_chunks_mut::<$width>().0;
                        // For short spans (including mixed-width tails), broadcast
                        // coefficients as needed. Amortize the register setup over
                        // longer spans. Both paths use the same explicit SIMD width.
                        let splat_row = |i: usize| matrix[i].0.map(|v| $splat(v));
                        let apply = |[a, b, c, d]: [$reg; 4], x, y, z| {
                            let ax = $mul(x, a);
                            let by = $mul(y, b);
                            let cz = $mul(z, c);
                            $add($add($add(ax, by), cz), d)
                        };
                        if xx.len() < PREBROADCAST_GROUPS {
                            for ((dx, dy), dz) in xx.iter_mut().zip(yy).zip(zz) {
                                let (x, y, z) = (load(dx), load(dy), load(dz));
                                store(dx, apply(splat_row(0), x, y, z));
                                store(dy, apply(splat_row(1), x, y, z));
                                store(dz, apply(splat_row(2), x, y, z));
                            }
                        } else {
                            let rows = [splat_row(0), splat_row(1), splat_row(2)];
                            for ((dx, dy), dz) in xx.iter_mut().zip(yy).zip(zz) {
                                let (x, y, z) = (load(dx), load(dy), load(dz));
                                store(dx, apply(rows[0], x, y, z));
                                store(dy, apply(rows[1], x, y, z));
                                store(dz, apply(rows[2], x, y, z));
                            }
                        }
                    }
                    Job::Integrate {
                        points,
                        velocity,
                        dt,
                    } => {
                        let factor = $splat(*dt);
                        for (dst, src) in points.0.iter_mut().zip(velocity.0) {
                            let dst = dst[start..end].as_chunks_mut::<$width>().0;
                            let src = src[start..end].as_chunks::<$width>().0;
                            for (d, v) in dst.iter_mut().zip(src) {
                                let result = $add(load(d), $mul(load(v), factor));
                                store(d, result);
                            }
                        }
                    }
                    Job::Distance {
                        points: Vector([xs, ys, zs]),
                        origin,
                        out,
                    } => {
                        let xx = xs[start..end].as_chunks::<$width>().0;
                        let yy = ys[start..end].as_chunks::<$width>().0;
                        let zz = zs[start..end].as_chunks::<$width>().0;
                        let dst = out[start..end].as_chunks_mut::<$width>().0;
                        let [a, b, c] = origin.0.map(|v| $splat(v));
                        for (((xs, ys), zs), out) in xx.iter().zip(yy).zip(zz).zip(dst) {
                            let x = $sub(load(xs), a);
                            let y = $sub(load(ys), b);
                            let z = $sub(load(zs), c);
                            store(out, $add($add($mul(x, x), $mul(y, y)), $mul(z, z)));
                        }
                    }
                }
                end
            }
        };
    }
    kernel!(
        sse_ps,
        "sse2",
        f32,
        4,
        __m128,
        _mm_loadu_ps,
        _mm_storeu_ps,
        _mm_set1_ps,
        _mm_add_ps,
        _mm_sub_ps,
        _mm_mul_ps
    );
    kernel!(
        avx_ps,
        "avx",
        f32,
        8,
        __m256,
        _mm256_loadu_ps,
        _mm256_storeu_ps,
        _mm256_set1_ps,
        _mm256_add_ps,
        _mm256_sub_ps,
        _mm256_mul_ps
    );
    kernel!(
        avx512_ps,
        "avx512f",
        f32,
        16,
        __m512,
        _mm512_loadu_ps,
        _mm512_storeu_ps,
        _mm512_set1_ps,
        _mm512_add_ps,
        _mm512_sub_ps,
        _mm512_mul_ps
    );
    kernel!(
        sse_pd,
        "sse2",
        f64,
        2,
        __m128d,
        _mm_loadu_pd,
        _mm_storeu_pd,
        _mm_set1_pd,
        _mm_add_pd,
        _mm_sub_pd,
        _mm_mul_pd
    );
    kernel!(
        avx_pd,
        "avx",
        f64,
        4,
        __m256d,
        _mm256_loadu_pd,
        _mm256_storeu_pd,
        _mm256_set1_pd,
        _mm256_add_pd,
        _mm256_sub_pd,
        _mm256_mul_pd
    );
    kernel!(
        avx512_pd,
        "avx512f",
        f64,
        8,
        __m512d,
        _mm512_loadu_pd,
        _mm512_storeu_pd,
        _mm512_set1_pd,
        _mm512_add_pd,
        _mm512_sub_pd,
        _mm512_mul_pd
    );
}

/// One mat4 fits an SSE 4×4 shuffle. No unrelated points or wider lanes needed.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn shader_columns(matrix: &crate::Mat4) -> [[f32; 4]; 4] {
    use core::arch::x86_64::{_MM_TRANSPOSE4_PS, _mm_loadu_ps, _mm_storeu_ps};
    // SAFETY: SSE is baseline on x86-64. Unaligned loads and stores operate
    // on exactly four floats from each row and each distinct output column.
    unsafe {
        let [mut a, mut b, mut c, mut d] = matrix.0.each_ref().map(|r| _mm_loadu_ps(r.0.as_ptr()));
        _MM_TRANSPOSE4_PS(&mut a, &mut b, &mut c, &mut d);
        [a, b, c, d].map(|v| {
            let mut row = [0.; 4];
            _mm_storeu_ps(row.as_mut_ptr(), v);
            row
        })
    }
}

// SSE2 is part of the x86-64 baseline. The 4x4 transpose produces four
// complete output records without an intermediate population.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) fn transpose4(Vector(cols): Columns<'_, f32, 4>, out: &mut [[f32; 4]]) -> usize {
    use core::arch::x86_64::*;
    let cols = cols.map(|col| col.as_chunks::<4>().0);
    let groups = out.as_chunks_mut::<4>().0;
    for (i, dst) in groups.iter_mut().enumerate() {
        // SAFETY: every load and store uses one complete array of four
        // f32s. The output is exclusively borrowed and unaligned stores work.
        unsafe {
            let [mut a, mut b, mut c, mut d] = cols.map(|axis| _mm_loadu_ps(axis[i].as_ptr()));
            _MM_TRANSPOSE4_PS(&mut a, &mut b, &mut c, &mut d);
            for (row, reg) in dst.iter_mut().zip([a, b, c, d]) {
                _mm_storeu_ps(row.as_mut_ptr(), reg);
            }
        }
    }
    groups.len() * 4
}

pub(crate) fn sphere_hits(
    points: Columns<'_, f32, 3>,
    radii: &[f32],
    center: Vector<f32, 3>,
    radius: f32,
) -> (usize, usize) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if radii.len() >= 8
        && std::is_x86_feature_detected!("avx")
        && std::is_x86_feature_detected!("popcnt")
    {
        // SAFETY: both target features were detected above.
        return unsafe { sphere_hits_avx(points, radii, center, radius) };
    }
    let _ = (points, radii, center, radius);
    (0, 0)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx,popcnt")]
fn sphere_hits_avx(
    Vector(cols): Columns<'_, f32, 3>,
    radii: &[f32],
    center: Vector<f32, 3>,
    radius: f32,
) -> (usize, usize) {
    use core::arch::x86_64::*;
    let [x, y, z] = cols.map(|c| c.as_chunks::<8>().0);
    let [cx, cy, cz] = center.0.map(|v| _mm256_set1_ps(v));
    let cr = _mm256_set1_ps(radius);
    let blocks = radii.as_chunks::<8>().0;
    // SAFETY: each array contains eight initialized floats. No alignment required.
    let load = |a: &[f32; 8]| unsafe { _mm256_loadu_ps(a.as_ptr()) };
    let square = |v| _mm256_mul_ps(v, v);
    let mut hits = 0;
    for (i, rs) in blocks.iter().enumerate() {
        let dx = square(_mm256_sub_ps(load(&x[i]), cx));
        let dy = square(_mm256_sub_ps(load(&y[i]), cy));
        let dz = square(_mm256_sub_ps(load(&z[i]), cz));
        let d2 = _mm256_add_ps(_mm256_add_ps(dx, dy), dz);
        let r2 = square(_mm256_add_ps(load(rs), cr));
        let mask = _mm256_cmp_ps::<_CMP_LE_OQ>(d2, r2);
        hits += _mm256_movemask_ps(mask).count_ones() as usize;
    }
    (blocks.len() * 8, hits)
}
