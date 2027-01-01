//! Shared by the SoA and isolated Bevy table benchmarks.
use cornerstone_math::Backend;
use std::time::Instant;

pub const SAMPLES: usize = 9;

#[derive(Clone, Copy)]
pub struct Case {
    pub label: &'static str,
    /// None exercises the ordinary API with automatic dispatch.
    pub cap: Option<Backend>,
}

pub fn cases() -> Vec<Case> {
    // The runner builds the two compiler controls separately. Only the
    // ordinary Rust loop is meaningful for these builds.
    let only = match std::env::var("CORNERSTONE_CONTROL").as_deref() {
        Ok("native") => Some("native"),
        Ok("unvectorized") => Some("unvectorized"),
        Err(std::env::VarError::NotPresent) => None,
        _ => panic!("unknown control build"),
    };
    if let Some(label) = only {
        return vec![Case {
            label,
            cap: Some(Backend::Scalar),
        }];
    }
    let mut cases = vec![];
    for (label, cap) in [
        ("portable", Backend::Scalar),
        ("sse2", Backend::Sse2),
        ("avx", Backend::Avx),
        ("avx512", Backend::Avx512),
    ] {
        if cap.is_available() {
            cases.push(Case {
                label,
                cap: Some(cap),
            });
        }
    }
    cases.push(Case {
        label: "auto",
        cap: None,
    });
    cases
}

pub fn time(points: usize, mut run: impl FnMut()) -> f64 {
    run();
    let repeats = (196_608 / points).clamp(1, 8192);
    let start = Instant::now();
    for _ in 0..repeats {
        run();
    }
    start.elapsed().as_secs_f64() * 1e9 / (repeats * points) as f64
}

/// Rotate order between samples. Report the median for each operation.
pub fn compare(
    dtype: &str,
    points: usize,
    rows: usize,
    tables: usize,
    cases: &[Case],
    mut sample: impl FnMut(Case) -> [f64; 3],
) {
    let mut times = vec![[[0.; SAMPLES]; 3]; cases.len()];
    for s in 0..SAMPLES {
        for i in 0..cases.len() {
            let j = (s + i) % cases.len();
            for (t, v) in times[j].iter_mut().zip(sample(cases[j])) {
                t[s] = v;
            }
        }
    }
    for (case, measurements) in cases.iter().zip(times) {
        let [a, b, c] = measurements.map(|mut values| {
            values.sort_by(f64::total_cmp);
            values[SAMPLES / 2]
        });
        println!(
            "{dtype},{points},{rows},{tables},{},{a:.5},{b:.5},{c:.5}",
            case.label
        );
    }
}

pub const HEADER: &str =
    "type,points,rows_per_table,tables,path,affine_ns,integration_ns,distance_ns";
