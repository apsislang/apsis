//! `apsisd`: always-on `@crystallize` distillation daemon.

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::ExitCode::from(apsis_rt::apsisd::run_cli(&args).clamp(0, 255) as u8)
}
