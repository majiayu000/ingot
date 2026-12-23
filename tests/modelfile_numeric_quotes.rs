use ingot::models::custom::parse_modelfile;
use serde_json::json;

#[test]
fn numeric_parameters_allow_one_balanced_pair_only() {
    for raw in ["0.3\"", "\"0.3", "\"\"0.3\"\""] {
        let text = format!("FROM model\nPARAMETER temperature {raw}\n");
        let error = parse_modelfile(&text)
            .err()
            .expect("malformed numeric quoting");
        assert!(error.to_string().contains("temperature"));
    }
    for raw in ["0.3", "\"0.3\""] {
        let text = format!("FROM model\nPARAMETER temperature {raw}\n");
        assert_eq!(
            parse_modelfile(&text).unwrap().parameters["temperature"],
            json!(0.3)
        );
    }
}

#[test]
fn create_reports_malformed_numeric_values_before_model_name_validation() {
    let fixture = std::env::temp_dir().join(format!(
        "ingot-modelfile-numeric-quotes-{}",
        std::process::id()
    ));
    for (raw, expected) in [
        ("0.3\"", "temperature must be a number"),
        ("\"0.3\"", "invalid model name"),
    ] {
        std::fs::write(
            &fixture,
            format!("FROM model\nPARAMETER temperature {raw}\n"),
        )
        .unwrap();
        // The invalid name ensures neither case can reach a server.
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_ingot"))
            .args(["create", ".invalid", "-f"])
            .arg(&fixture)
            .output()
            .unwrap();
        std::fs::remove_file(&fixture).unwrap();
        assert!(!result.status.success());
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains(expected), "{stderr}");
    }
}

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAllocator;
thread_local! {
    static COUNT: Cell<Option<usize>> = const { Cell::new(None) };
}
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNT.try_with(|count| {
            if let Some(value) = count.get() {
                count.set(Some(value + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn allocations(text: &str) -> (ingot::models::custom::Custom, usize) {
    COUNT.with(|count| count.set(Some(0)));
    let parsed = parse_modelfile(text);
    let count = COUNT.with(|count| count.replace(None)).unwrap();
    (parsed.unwrap(), count)
}

#[test]
fn repeated_numeric_directives_reuse_existing_keys() {
    let base = "FROM example\nPARAMETER temperature 0.5\nPARAMETER seed 7\n";
    let extra = format!(
        "{base}{}",
        "PARAMETER temperature 0.5\nPARAMETER seed 7\n".repeat(128)
    );
    let (expected, baseline) = allocations(base);
    let (actual, repeated) = allocations(&extra);
    assert_eq!(actual, expected);
    eprintln!("baseline allocations: {baseline}; repeated: {repeated}");
    assert_eq!(repeated, baseline, "repeated numeric keys allocated");
    let final_value = parse_modelfile("FROM example\nPARAMETER seed 7\nPARAMETER seed 8\nPARAMETER temperature 0.5\nPARAMETER temperature 0.25\n").unwrap();
    assert_eq!(final_value.parameters["seed"], serde_json::json!(8));
    assert_eq!(
        final_value.parameters["temperature"],
        serde_json::json!(0.25)
    );
}
