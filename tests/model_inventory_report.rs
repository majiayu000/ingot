use ingot::models::{Manifest, list};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

struct Counting;
thread_local! { static COUNT: Cell<Option<(usize, usize)>> = const { Cell::new(None) }; }

fn record(size: usize) {
    let _ = COUNT.try_with(|c| {
        if let Some((calls, bytes)) = c.get() {
            c.set(Some((calls + 1, bytes + size)));
        }
    });
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        unsafe { System.realloc(ptr, layout, size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn synthetic_inventory_preserves_rows_and_sections() {
    let root =
        Scratch(std::env::temp_dir().join(format!("ingot-inventory-{}", std::process::id())));
    fs::create_dir(&root.0).unwrap();
    fs::write(root.0.join("good.gguf"), b"ok").unwrap();
    fs::write(root.0.join("wrong.gguf"), b"x").unwrap();
    let mut manifest = String::new();
    let mut rows = String::new();
    let mut paths = String::new();
    let mut wrong = String::new();
    // Catalog metadata only. These dummy files are never opened as models.
    for i in 0..512 {
        let name = format!("synthetic-{i:04}-{}", "x".repeat(128));
        let (kind, files, status, budget) = match i % 4 {
            0 => (
                "main",
                &["good.gguf"][..],
                "present",
                "4 GiB (SSD expert streaming)",
            ),
            1 => (
                "main",
                &["wrong.gguf"][..],
                "missing",
                "4 GiB (SSD expert streaming)",
            ),
            2 => (
                "main",
                &["good.gguf", "missing.gguf"][..],
                "partial 1/2",
                "4 GiB (SSD expert streaming)",
            ),
            _ => (
                "draft",
                &["good.gguf"][..],
                "present",
                "+0.0 GiB, used by its main model",
            ),
        };
        writeln!(
            manifest,
            "[{name}]\nkind = {kind}\nsummary = fixture\nresident_bytes = 1"
        )
        .unwrap();
        for f in files {
            writeln!(
                manifest,
                "file = org/repo {} {f} 2 {}",
                "a".repeat(40),
                "b".repeat(64)
            )
            .unwrap();
        }
        writeln!(
            rows,
            "{name:<26} {kind:<5} {:>10} {:>10}  {status:<12} {budget}",
            "0.0 GiB", "0.0 GiB"
        )
        .unwrap();
        if status == "present" {
            writeln!(paths, "  {name}: {}", root.0.join("good.gguf").display()).unwrap();
        }
        if i % 4 == 1 {
            writeln!(
                wrong,
                "  {}: 1 bytes, expected 2",
                root.0.join("wrong.gguf").display()
            )
            .unwrap();
        }
    }
    let manifest = Manifest::parse(&manifest).unwrap();
    COUNT.with(|c| c.set(Some((0, 0))));
    let report = list(&manifest, &root.0, "fixture", 8 << 30).unwrap();
    let (calls, bytes) = COUNT.with(|c| c.replace(None).unwrap());
    println!(
        "inventory rows=512 bytes={} calls={calls} requested_bytes={bytes}",
        report.len()
    );
    let expected = format!(
        "Model directory: {}\nMetal working set: 8.0 GiB (fixture recommendedMaxWorkingSetSize)\n\n{: <26} {: <5} {:>10} {:>10}  {: <12} RECOMMENDED BUDGET\n{rows}\nPrimary files:\n{paths}\nFiles with unexpected size (incomplete or another revision):\n{wrong}\nPresence requires matching names and sizes in one directory; `ingot pull NAME` verifies SHA-256.\nRESIDENT excludes Qwen's per_layer_token_embd table, which is read by row through mmap.\nchat, serve and generate use the working set minus 4 GiB when MEMORY_GIB is omitted (QWEN_MEMORY_GIB /\nGLM_MEMORY_GIB for real-weight tests). Below the full value the engine keeps dense\nweights resident and streams routed experts from SSD through fixed slots.\n",
        root.0.display(),
        "NAME",
        "KIND",
        "DOWNLOAD",
        "RESIDENT",
        "STATUS"
    );
    assert_eq!(report, expected);
}

#[test]
fn missing_inventory_omits_empty_sections() {
    let root =
        Scratch(std::env::temp_dir().join(format!("ingot-inventory-empty-{}", std::process::id())));
    fs::create_dir(&root.0).unwrap();
    let manifest = Manifest::parse(&format!(
        "[模型]\nkind = main\nsummary = fixture\nresident_bytes = 1\nfile = org/repo {} missing.gguf 2 {}\n",
        "a".repeat(40), "b".repeat(64)
    )).unwrap();
    let report = list(&manifest, &root.0, "fixture", 8 << 30).unwrap();
    assert!(!report.contains("Primary files:"));
    assert!(!report.contains("Files with unexpected size"));
    assert!(report.contains(&format!(
        "{:<26} {:<5} {:>10} {:>10}  {:<12} 4 GiB (SSD expert streaming)\n\nPresence requires",
        "模型", "main", "0.0 GiB", "0.0 GiB", "missing"
    )));
}
