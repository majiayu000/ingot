use std::{fs, process::Command};

#[test]
fn service_logs_accepts_attached_line_count() {
    let home = std::env::temp_dir().join(format!("ingot-service-log-lines-{}", std::process::id()));
    fs::create_dir(&home).unwrap();
    let logs = home.join("Library/Logs/ingot");
    fs::create_dir_all(&logs).unwrap();
    fs::write(logs.join("serve.log"), "first\r\nsecond\nthird\n").unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_ingot"))
            .args(["service", "logs"])
            .args(args)
            .env("HOME", &home)
            .output()
            .unwrap()
    };
    let separate = run(&["--lines", "2"]);
    let attached = run(&["--lines=2"]);
    let zero = run(&["--lines=0"]);
    let invalid = run(&["--lines=not-a-count"]);
    fs::remove_dir_all(&home).unwrap();

    assert!(separate.status.success());
    assert_eq!(separate.stdout, b"second\nthird\n");
    assert!(
        attached.status.success(),
        "attached log count was rejected: {:?}",
        String::from_utf8_lossy(&attached.stderr)
    );
    assert_eq!(attached.stdout, separate.stdout);
    assert!(zero.status.success());
    assert!(zero.stdout.is_empty());
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("--lines must be an integer"));
}
