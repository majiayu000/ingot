use std::fs;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::process::{Command, Stdio};

#[test]
fn closed_log_output_reports_an_io_error_without_panicking() {
    let home = std::env::temp_dir().join(format!("ingot-log-output-{}", std::process::id()));
    let logs = home.join("Library/Logs/ingot");
    fs::create_dir_all(&logs).unwrap();
    fs::write(logs.join("serve.log"), "old\r\nlast\n").unwrap();
    let (read_end, write_end) = UnixStream::pair().unwrap();
    drop(read_end);
    let out = Command::new(env!("CARGO_BIN_EXE_ingot"))
        .args(["service", "logs", "--lines=1"])
        .env("HOME", &home)
        .stdout(Stdio::from(OwnedFd::from(write_end)))
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    fs::remove_dir_all(home).unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(stderr.starts_with("ingot: "), "{stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");
}
