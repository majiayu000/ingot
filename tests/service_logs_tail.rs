use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ffi::OsString;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::Command;

thread_local! {
    static MAX_REQUEST: Cell<Option<usize>> = const { Cell::new(None) };
}
struct Counting;
fn observe(size: usize) {
    let _ = MAX_REQUEST.try_with(|cell| {
        if let Some(previous) = cell.get() {
            cell.set(Some(previous.max(size)));
        }
    });
}
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        observe(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
}
#[global_allocator]
static ALLOC: Counting = Counting;

fn fixture(name: &str) -> (PathBuf, PathBuf) {
    let home = std::env::temp_dir().join(format!("ingot-log-tail-{name}-{}", std::process::id()));
    let logs = home.join("Library/Logs/ingot");
    fs::create_dir_all(&logs).unwrap();
    (home, logs.join("serve.log"))
}

#[test]
fn service_log_tail_keeps_only_requested_lines() {
    if std::env::var_os("INGOT_SYNTHETIC_LOG_TAIL").is_none() {
        let (home, path) = fixture("allocation");
        let mut file = BufWriter::new(fs::File::create(path).unwrap());
        for _ in 0..65_536 {
            writeln!(
                file,
                "old synthetic log line abcdefghijklmnopqrstuvwxyz0123456789"
            )
            .unwrap();
        }
        write!(file, "last one\r\nlast two\n").unwrap();
        drop(file);

        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "service_log_tail_keeps_only_requested_lines",
                "--nocapture",
            ])
            .env("INGOT_SYNTHETIC_LOG_TAIL", "1")
            .env("HOME", &home)
            .output()
            .unwrap();
        fs::remove_dir_all(home).unwrap();
        let stdout = String::from_utf8(output.stdout).unwrap();
        print!("{stdout}");
        assert!(stdout.contains("last one\nlast two\n"), "{stdout}");
        assert!(!stdout.contains("old synthetic log line"));
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let args = ["logs", "--lines=2"].map(OsString::from);
    MAX_REQUEST.with(|cell| cell.set(Some(0)));
    ingot::service::main(&args).unwrap();
    let max = MAX_REQUEST.with(|cell| cell.replace(None).unwrap());
    println!("largest allocation request: {max} bytes");
    // A small requested tail of short lines must not allocate storage
    // proportional to the size of the complete log.
    assert!(max <= 65_536, "largest allocation request: {max} bytes");
}

#[test]
fn service_log_tail_preserves_line_semantics_and_errors() {
    let (home, path) = fixture("semantics");
    let run = |count: usize| {
        Command::new(env!("CARGO_BIN_EXE_ingot"))
            .args(["service", "logs", &format!("--lines={count}")])
            .env("HOME", &home)
            .output()
            .unwrap()
    };
    for text in [
        "",
        "\n",
        "\r\n\r\n",
        "a\n\n",
        "a\r\nb\n",
        "a\rb\r",
        "你好\r\n🌲\n\r",
        "a\n\r\n\nlast",
    ] {
        fs::write(&path, text).unwrap();
        for count in [0, 1, 2, 3, 100, usize::MAX] {
            let all: Vec<_> = text.lines().collect();
            let expected = all[all.len().saturating_sub(count)..]
                .iter()
                .map(|l| format!("{l}\n"))
                .collect::<String>();
            let out = run(count);
            assert!(
                out.status.success(),
                "{text:?}, {count}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert_eq!(out.stdout, expected.as_bytes(), "{text:?}, {count}");
            assert!(out.stderr.is_empty());
        }
    }
    for bad in [
        b"\xff\nlast valid\n".as_slice(),
        b"first valid\nlast \xff\n",
        b"first valid\n\xf0\x9f",
    ] {
        fs::write(&path, bad).unwrap();
        for count in [0, 1, 3] {
            let out = run(count);
            assert!(!out.status.success());
            assert!(
                out.stdout.is_empty(),
                "invalid log must not print partial lines"
            );
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                stderr.contains("stream did not contain valid UTF-8"),
                "{stderr}"
            );
            assert!(stderr.contains(&*path.to_string_lossy()), "{stderr}");
        }
    }
    fs::remove_file(&path).unwrap();
    let missing = run(0);
    assert!(!missing.status.success());
    assert!(missing.stdout.is_empty());
    assert!(String::from_utf8_lossy(&missing.stderr).contains(&*path.to_string_lossy()));
    fs::remove_dir_all(home).unwrap();
}
