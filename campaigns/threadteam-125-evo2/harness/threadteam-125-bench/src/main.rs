//! Paired shared-vs-exclusive benchmark harness for tensor4all/threadteam-rs#125
//! (verification step 4 of #123).
//!
//! Measures one token kind (`--mode shared` or `--mode exclusive`) on the 1/2/8-slot
//! suite (`inline_loop`, `multi_phase_fork`, `team_handoff`), with correctness verification
//! before timing, 250 ms time-based priming, and per-row in-cell host/MHz/governor/boost/nproc
//! telemetry.

use std::fs;
use std::hint::black_box;
use std::io::Write;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use threadteam::{Pool, Team};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Shared,
    Exclusive,
}

impl Mode {
    fn as_str(self) -> &'static str {
        match self {
            Mode::Shared => "shared",
            Mode::Exclusive => "exclusive",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    InlineLoop,
    MultiPhaseFork,
    TeamHandoff,
}

impl Case {
    const ALL: [Case; 3] = [Case::InlineLoop, Case::MultiPhaseFork, Case::TeamHandoff];

    fn as_str(self) -> &'static str {
        match self {
            Case::InlineLoop => "inline_loop",
            Case::MultiPhaseFork => "multi_phase_fork",
            Case::TeamHandoff => "team_handoff",
        }
    }
}

struct Args {
    mode: Mode,
    slots: usize,
    pass_label: String,
    reps: usize,
    prime_ms: u64,
    target_sample_ms: u64,
    pinned_cpus: String,
    csv_path: Option<String>,
    verify_only: bool,
    commit: String,
    job_id: String,
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = std::env::args().collect();
    let mut mode: Option<Mode> = None;
    let mut slots: usize = 1;
    let mut pass_label = String::from("run0");
    let mut reps: usize = 9;
    let mut prime_ms: u64 = 250;
    let mut target_sample_ms: u64 = 2;
    let mut pinned_cpus = String::new();
    let mut csv_path: Option<String> = None;
    let mut verify_only = false;
    let mut commit = String::from("unknown");
    let mut job_id = String::from("unknown");

    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "--mode" => {
                let v = argv.get(i + 1).ok_or("--mode needs a value")?;
                mode = Some(match v.as_str() {
                    "shared" => Mode::Shared,
                    "exclusive" => Mode::Exclusive,
                    other => return Err(format!("unknown --mode {other:?}")),
                });
                i += 2;
            }
            "--slots" => {
                let v = argv.get(i + 1).ok_or("--slots needs a value")?;
                slots = v.parse().map_err(|_| format!("bad --slots {v:?}"))?;
                i += 2;
            }
            "--pass-label" => {
                pass_label = argv.get(i + 1).ok_or("--pass-label needs a value")?.clone();
                i += 2;
            }
            "--reps" => {
                let v = argv.get(i + 1).ok_or("--reps needs a value")?;
                reps = v.parse().map_err(|_| format!("bad --reps {v:?}"))?;
                i += 2;
            }
            "--prime-ms" => {
                let v = argv.get(i + 1).ok_or("--prime-ms needs a value")?;
                prime_ms = v.parse().map_err(|_| format!("bad --prime-ms {v:?}"))?;
                i += 2;
            }
            "--target-sample-ms" => {
                let v = argv.get(i + 1).ok_or("--target-sample-ms needs a value")?;
                target_sample_ms = v
                    .parse()
                    .map_err(|_| format!("bad --target-sample-ms {v:?}"))?;
                i += 2;
            }
            "--pinned-cpus" => {
                pinned_cpus = argv
                    .get(i + 1)
                    .ok_or("--pinned-cpus needs a value")?
                    .clone();
                i += 2;
            }
            "--csv" => {
                csv_path = Some(argv.get(i + 1).ok_or("--csv needs a value")?.clone());
                i += 2;
            }
            "--verify-only" => {
                verify_only = true;
                i += 1;
            }
            "--commit" => {
                commit = argv.get(i + 1).ok_or("--commit needs a value")?.clone();
                i += 2;
            }
            "--job-id" => {
                job_id = argv.get(i + 1).ok_or("--job-id needs a value")?.clone();
                i += 2;
            }
            other => return Err(format!("unknown arg {other:?}")),
        }
    }
    let mode = mode.ok_or("--mode shared|exclusive is required")?;
    if slots == 0 {
        return Err("--slots must be >= 1".into());
    }
    if reps < 1 {
        return Err("--reps must be >= 1".into());
    }
    Ok(Args {
        mode,
        slots,
        pass_label,
        reps,
        prime_ms,
        target_sample_ms,
        pinned_cpus,
        csv_path,
        verify_only,
        commit,
        job_id,
    })
}

fn read_trimmed(path: &str) -> String {
    fs::read_to_string(path)
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| String::from("unknown"))
}

fn read_hostname() -> String {
    read_trimmed("/etc/hostname")
}

fn read_mean_cur_mhz(slots: usize) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for cpu in 0..slots {
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq");
        if let Ok(s) = fs::read_to_string(&path) {
            if let Ok(khz) = s.trim().parse::<f64>() {
                sum += khz / 1000.0;
                count += 1;
            }
        }
    }
    if count > 0 {
        sum / count as f64
    } else {
        f64::NAN
    }
}

fn read_max_mhz() -> f64 {
    fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(|khz| khz / 1000.0)
        .unwrap_or(f64::NAN)
}

fn read_governor() -> String {
    read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
}

fn read_boost() -> String {
    read_trimmed("/sys/devices/system/cpu/cpufreq/boost")
}

fn read_nproc() -> usize {
    if let Ok(v) = std::env::var("CELL_NPROC") {
        if let Ok(n) = v.trim().parse::<usize>() {
            return n;
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        f64::NAN
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn build_team(slots: usize) -> Team {
    Pool::builder()
        .threads(slots)
        .idle_spin(Duration::from_millis(200))
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .expect("build threadteam pool")
        .into_team(slots)
        .expect("reserve threadteam team")
}

fn verify_case(team: &mut Team, mode: Mode, slots: usize, case: Case) -> Result<(), String> {
    let hits = AtomicUsize::new(0);
    let mut run_once = |exec: &mut threadteam::Exec<'_>| match case {
        Case::InlineLoop => {
            let pay = exec.may_pay(Duration::from_nanos(1), 1);
            let w = exec.width_for(Duration::from_nanos(1), 1);
            if pay || w.get() != 1 {
                panic!("unexpected inline pricing: pay={pay} w={w}");
            }
            exec.reborrow().fork(1, |i, _| {
                hits.fetch_add(i + 1, Ordering::Relaxed);
            });
        }
        Case::MultiPhaseFork => {
            for _ in 0..4 {
                exec.reborrow().fork(slots, |i, _| {
                    hits.fetch_add(i + 1, Ordering::Relaxed);
                });
            }
        }
        Case::TeamHandoff => {
            exec.reborrow()
                .team(|mut t| {
                    t.reborrow().run(|i, _| {
                        hits.fetch_add(i + 1, Ordering::Relaxed);
                    });
                })
                .expect("team handoff");
        }
    };

    match mode {
        Mode::Shared => {
            let mut exec = team.exec(slots);
            run_once(&mut exec);
        }
        Mode::Exclusive => {
            let mut exec = team.exec_mut(slots);
            run_once(&mut exec);
        }
    }

    let expected = match case {
        Case::InlineLoop => 1,
        Case::MultiPhaseFork => 4 * (slots * (slots + 1) / 2),
        Case::TeamHandoff => slots * (slots + 1) / 2,
    };
    let got = hits.load(Ordering::Relaxed);
    if got != expected {
        return Err(format!(
            "verify mismatch for {} slots={} case={}: expected {} got {}",
            mode.as_str(),
            slots,
            case.as_str(),
            expected,
            got
        ));
    }
    Ok(())
}

#[inline(always)]
fn run_one_op(team: &mut Team, mode: Mode, slots: usize, case: Case) {
    match mode {
        Mode::Shared => {
            let mut exec = team.exec(slots);
            match case {
                Case::InlineLoop => {
                    let _ = black_box(exec.may_pay(Duration::from_nanos(1), 1));
                    let _ = black_box(exec.width_for(Duration::from_nanos(1), 1));
                    exec.reborrow().fork(1, |i, _| {
                        black_box(i);
                    });
                }
                Case::MultiPhaseFork => {
                    for _ in 0..4 {
                        exec.reborrow().fork(slots, |i, _| {
                            black_box(i);
                        });
                    }
                }
                Case::TeamHandoff => {
                    exec.team(|mut t| {
                        t.reborrow().run(|i, _| {
                            black_box(i);
                        });
                    })
                    .expect("team handoff");
                }
            }
        }
        Mode::Exclusive => {
            let mut exec = team.exec_mut(slots);
            match case {
                Case::InlineLoop => {
                    let _ = black_box(exec.may_pay(Duration::from_nanos(1), 1));
                    let _ = black_box(exec.width_for(Duration::from_nanos(1), 1));
                    exec.reborrow().fork(1, |i, _| {
                        black_box(i);
                    });
                }
                Case::MultiPhaseFork => {
                    for _ in 0..4 {
                        exec.reborrow().fork(slots, |i, _| {
                            black_box(i);
                        });
                    }
                }
                Case::TeamHandoff => {
                    exec.team(|mut t| {
                        t.reborrow().run(|i, _| {
                            black_box(i);
                        });
                    })
                    .expect("team handoff");
                }
            }
        }
    }
}

fn time_case(
    team: &mut Team,
    mode: Mode,
    slots: usize,
    case: Case,
    reps: usize,
    prime_ms: u64,
    target_sample_ms: u64,
) -> (Vec<f64>, u64) {
    // One untimed call first so workers are awake and pool state is warm.
    run_one_op(team, mode, slots, case);

    // Time-based priming.
    let prime_dur = Duration::from_millis(prime_ms);
    let start = Instant::now();
    let mut prime_calls: u64 = 0;
    while start.elapsed() < prime_dur {
        for _ in 0..64 {
            run_one_op(team, mode, slots, case);
        }
        prime_calls += 64;
    }
    let elapsed_ns = start.elapsed().as_nanos().max(1);
    let single_ns = (elapsed_ns / prime_calls.max(1) as u128).max(1);
    let target_ns = (target_sample_ms as u128) * 1_000_000;
    let inner_iters = ((target_ns + single_ns - 1) / single_ns).clamp(10, 500_000) as u64;

    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        for _ in 0..inner_iters {
            run_one_op(team, mode, slots, case);
        }
        let dt = t0.elapsed().as_nanos() as f64;
        samples.push(dt / inner_iters as f64);
    }
    (samples, inner_iters)
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("threadteam-125-bench: {e}");
            return ExitCode::from(2);
        }
    };

    let host = read_hostname();
    let nproc = read_nproc();
    let max_mhz = read_max_mhz();
    let mut team = build_team(args.slots);

    for case in Case::ALL {
        if let Err(e) = verify_case(&mut team, args.mode, args.slots, case) {
            eprintln!("VERIFY FAILED: {e}");
            return ExitCode::from(1);
        }
    }
    if args.verify_only {
        println!(
            "verify ok: host={} mode={} slots={} nproc={} governor={} boost={}",
            host,
            args.mode.as_str(),
            args.slots,
            nproc,
            read_governor(),
            read_boost()
        );
        return ExitCode::SUCCESS;
    }

    let mut csv_file = args.csv_path.as_ref().map(|p| {
        let need_header = !std::path::Path::new(p).exists()
            || fs::metadata(p).map(|m| m.len() == 0).unwrap_or(true);
        let mut f = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .expect("open csv");
        if need_header {
            writeln!(
                f,
                "threadteam_commit,slurm_job_id,pass_label,mode,slots,case,host,nproc,pinned_cpus,governor,boost,cpu_max_mhz,mhz_before,mhz_after,inner_iters,median_ns,min_ns,max_ns,samples_ns"
            )
            .expect("write header");
        }
        f
    });

    for case in Case::ALL {
        let gov = read_governor();
        let boost = read_boost();
        let mhz_before = read_mean_cur_mhz(args.slots);
        let (samples, inner_iters) = time_case(
            &mut team,
            args.mode,
            args.slots,
            case,
            args.reps,
            args.prime_ms,
            args.target_sample_ms,
        );
        let mhz_after = read_mean_cur_mhz(args.slots);
        let med = median(samples.clone());
        let min_v = samples.iter().copied().fold(f64::INFINITY, f64::min);
        let max_v = samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let samples_str = format!(
            "[{}]",
            samples
                .iter()
                .map(|v| format!("{v:.3}"))
                .collect::<Vec<_>>()
                .join(",")
        );

        println!(
            "pass={} mode={} slots={} case={} median_ns={:.3} min={:.3} max={:.3} mhz={:.1}->{:.1} gov={} boost={} nproc={} iters={}",
            args.pass_label,
            args.mode.as_str(),
            args.slots,
            case.as_str(),
            med,
            min_v,
            max_v,
            mhz_before,
            mhz_after,
            gov,
            boost,
            nproc,
            inner_iters
        );

        if let Some(ref mut f) = csv_file {
            writeln!(
                f,
                "{},{},{},{},{},{},{},{},{},{},{},{:.1},{:.1},{:.1},{},{:.3},{:.3},{:.3},\"{}\"",
                args.commit,
                args.job_id,
                args.pass_label,
                args.mode.as_str(),
                args.slots,
                case.as_str(),
                host,
                nproc,
                args.pinned_cpus,
                gov,
                boost,
                max_mhz,
                mhz_before,
                mhz_after,
                inner_iters,
                med,
                min_v,
                max_v,
                samples_str
            )
            .expect("write csv row");
        }
    }

    ExitCode::SUCCESS
}
