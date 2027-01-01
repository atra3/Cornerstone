use std::time::Instant;

// Use the same number of iterations for all worlds. Only perform even numbers
// of passes, so changes that alternate on and off always end where they began.
fn elapsed(f: &mut dyn FnMut(), iters: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    start.elapsed().as_secs_f64() * 1e9
}

pub fn race(n: usize, name: &str, units: usize, cases: &mut [&mut dyn FnMut()]) {
    const SAMPLES: usize = 12;
    let mut samples: Vec<_> = (0..cases.len())
        .map(|_| Vec::with_capacity(SAMPLES))
        .collect();
    let mut iters = 2;
    loop {
        let mut total = 0.;
        for f in &mut *cases {
            total += elapsed(f, iters);
        }
        if total >= 300_000. * cases.len() as f64 {
            let scale = (4_000_000. * cases.len() as f64 / total).ceil() as usize;
            iters *= scale.max(1);
            break;
        }
        iters *= 2;
    }
    for sample in 0..SAMPLES {
        for k in 0..cases.len() {
            let i = (k + sample) % cases.len();
            samples[i].push(elapsed(cases[i], iters) / (iters * units) as f64);
        }
    }
    print!("{n},{name}");
    for mut series in samples {
        series.sort_by(f64::total_cmp);
        print!(
            ",{:.3}",
            (series[SAMPLES / 2 - 1] + series[SAMPLES / 2]) * 0.5
        );
    }
    println!();
}
