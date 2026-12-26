use ingot::settings::{load_chats, save_chats};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::process::Command;

const PAYLOAD: usize = 65_531;
thread_local! {
    static LIVE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}
struct Counter;
fn change(size: usize, allocate: bool) {
    if size == PAYLOAD {
        let _ = LIVE.try_with(|cell| {
            if let Some((live, peak)) = cell.get() {
                let live = if allocate { live + 1 } else { live - 1 };
                cell.set(Some((live, peak.max(live))));
            }
        });
    }
}
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            change(l.size(), true);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        change(l.size(), false);
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOC: Counter = Counter;

#[test]
fn chat_save_streams_items_without_retaining_the_full_history() {
    if std::env::var_os("INGOT_CHAT_SAVE_FIXTURE").is_none() {
        let dir = std::env::temp_dir().join(format!("ingot-chat-save-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "chat_save_streams_items_without_retaining_the_full_history",
                "--nocapture",
            ])
            .env("INGOT_CHAT_SAVE_FIXTURE", "1")
            .env("INGOT_SUPPORT", &dir)
            .output()
            .unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        print!("{}", String::from_utf8_lossy(&child.stdout));
        assert!(
            child.status.success(),
            "{}",
            String::from_utf8_lossy(&child.stderr)
        );
        return;
    }
    let payload = "x".repeat(PAYLOAD);
    let text = format!(
        "[{}]",
        (0..32)
            .map(|_| format!("{{\"text\":\"{payload}\"}}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    LIVE.with(|c| c.set(Some((0, 0))));
    save_chats(text.as_bytes()).unwrap();
    let (live, peak) = LIVE.with(|c| c.replace(None).unwrap());
    assert_eq!(live, 0);
    assert_eq!(load_chats().unwrap(), text);
    for bad in [
        b"{\"a\":1}".as_slice(),
        b"[1,]",
        b"[1e999]",
        b"[{}] x",
        b"[\"\\uD800\"]",
        b"[\xff]",
    ] {
        let expected = match serde_json::from_slice::<serde_json::Value>(bad) {
            Ok(_) => "chats must be a JSON array".to_owned(),
            Err(e) => format!("chats must be JSON: {e}"),
        };
        assert_eq!(save_chats(bad).unwrap_err().to_string(), expected);
        assert_eq!(load_chats().unwrap(), text);
    }
    for good in [
        b"[]".as_slice(),
        b" [1, null, true, {\"dup\":1,\"dup\":2}, [0, \"hi\"]] \n",
    ] {
        save_chats(good).unwrap();
        assert_eq!(load_chats().unwrap().as_bytes(), good);
    }
    println!("peak live payload-sized allocations: {peak}");
    assert!(peak <= 1, "peak live payload-sized allocations: {peak}");
}
