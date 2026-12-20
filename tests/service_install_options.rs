//! Exercise launchd option validation through dry runs only.
use std::{fs, process::Command};

#[test]
fn service_dry_run_validates_the_served_options_before_previewing() {
    let home = std::env::temp_dir().join(format!("ingot-service-options-{}", std::process::id()));
    fs::create_dir(&home).unwrap();
    let run = |options: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_ingot"))
            .args(["service", "install", "--dry-run"])
            .args(options)
            .env("HOME", &home)
            .env_remove("INGOT_MODELS")
            .output()
            .unwrap()
    };
    let invalid = [
        (
            &["--default", "--dry-run"][..],
            "--default requires a value",
        ),
        (
            &["--default", "--port", "8080"][..],
            "--default requires a value",
        ),
        (&["--port", "70000"][..], "invalid value for --port"),
        (&["--context", "eight"][..], "invalid value for --context"),
        (&["--keep-alive", "forever"][..], "invalid --keep-alive"),
        (
            &["--port", "8080", "--port", "8081"][..],
            "--port given more than once",
        ),
    ];
    let failures = invalid.map(|(options, message)| (run(options), message));
    let control = run(&[
        "--port",
        "8081",
        "--context",
        "2048",
        "--keep-alive",
        "10m",
        "--default",
        "local demo",
    ]);
    let library_exists = home.join("Library").exists();
    fs::remove_dir_all(&home).unwrap();

    assert!(control.status.success());
    let preview = String::from_utf8(control.stdout).unwrap();
    assert!(preview.contains("127.0.0.1:8081"));
    for option in [
        "--port",
        "--context",
        "--keep-alive",
        "2048",
        "10m",
        "--default",
        "local demo",
    ] {
        assert!(preview.contains(&format!("<string>{option}</string>")));
    }
    assert!(!library_exists);
    let accepted: Vec<_> = failures
        .iter()
        .filter(|(output, _)| output.status.success())
        .map(|(_, message)| *message)
        .collect();
    assert!(accepted.is_empty(), "accepted {accepted:?}");
    for (output, message) in failures {
        assert!(output.stdout.is_empty());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(message),
            "{:?}",
            output.stderr,
        );
    }
}

#[test]
fn service_dry_run_requires_a_fixed_port() {
    let out = Command::new(env!("CARGO_BIN_EXE_ingot"))
        .args(["service", "install", "--dry-run", "--port", "0"])
        .env_remove("HOME")
        .env_remove("INGOT_MODELS")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--port must be greater than zero"),
        "{stderr}"
    );
}

#[test]
fn service_dry_run_rejects_an_empty_home() {
    let out = Command::new(env!("CARGO_BIN_EXE_ingot"))
        .args(["service", "install", "--dry-run"])
        .env("HOME", "")
        .env_remove("INGOT_MODELS")
        .output()
        .unwrap();
    assert!(!out.status.success(), "accepted an empty HOME");
    assert!(out.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("HOME is not set"), "{stderr}");
}
