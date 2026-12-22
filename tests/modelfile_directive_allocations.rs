use ingot::models::custom::{Custom, parse_modelfile};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAllocator;
const STOP_SIZE: usize = 131071;
thread_local! {
    static COUNT: Cell<Option<usize>> = const { Cell::new(None) };
    static LARGE: Cell<Option<usize>> = const { Cell::new(None) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNT.try_with(|count| {
            if let Some(value) = count.get() {
                count.set(Some(value + 1));
            }
        });
        if layout.size() == STOP_SIZE {
            let _ = LARGE.try_with(|count| {
                if let Some(value) = count.get() {
                    count.set(Some(value + 1));
                }
            });
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn allocations(text: &str) -> (Custom, usize) {
    COUNT.with(|count| count.set(Some(0)));
    let parsed = parse_modelfile(text);
    let count = COUNT.with(|count| count.replace(None)).unwrap();
    (parsed.unwrap(), count)
}

#[test]
fn ignored_directive_names_need_no_temporary_allocation() {
    let plain = "FROM example\n";
    let text = format!("{plain}{}", "LiCeNsE\n".repeat(128));
    let (base, base_allocs) = allocations(plain);
    let (actual, allocs) = allocations(&text);
    assert_eq!(actual, base);
    assert_eq!(allocs - base_allocs, 0, "ignored directive names allocated");
}

#[test]
fn ignored_license_text_does_not_allocate() {
    let plain = "FROM example:latest\nSYSTEM Keep this\nPARAMETER stop END\n";
    let text = format!(
        "FROM example:latest\nLICENSE {}\r\nLiCeNsE \"{}\"\rLICENSE \"\"\"first\nFROM ignored\r\n{}\rclosing\"\"\" \t\nSYSTEM Keep this\nPARAMETER stop END\n",
        "license".repeat(4096),
        "quoted".repeat(4096),
        "terms".repeat(4096),
    );
    let (expected, base_allocs) = allocations(plain);
    let (actual, allocs) = allocations(&text);
    assert_eq!(actual, expected);
    assert_eq!(allocs, base_allocs, "ignored license text allocated");
}

#[test]
fn ignored_license_still_requires_closing_quotes() {
    for (value, message) in [
        ("\"missing", "unterminated quoted value in Modelfile"),
        (
            "\"\"\"missing\nSYSTEM still inside",
            "unterminated \"\"\" in Modelfile",
        ),
    ] {
        let text = format!("FROM example\nLICENSE {value}");
        assert_eq!(parse_modelfile(&text).unwrap_err().to_string(), message);
    }
}

#[test]
fn from_directive_reuses_owned_value() {
    let model = "example".repeat(4096);
    for suffix in ["", ":latest"] {
        let text = format!("FROM {model}{suffix}\n");
        let (actual, allocs) = allocations(&text);
        assert_eq!(actual.base, model);
        assert_eq!(allocs, 1, "FROM allocated an extra copy");
    }
    let text = "FROM \"\"\"first\r\nsecond:latest\"\"\"  \nSYSTEM kept\n";
    let actual = parse_modelfile(text).unwrap();
    assert_eq!(actual.base, "first\nsecond");
    assert_eq!(actual.system, "kept");
    let actual = parse_modelfile("FROM example:Latest\n").unwrap();
    assert_eq!(actual.base, "example:Latest");
}

#[test]
fn stop_directive_reuses_owned_string() {
    let stop = "x".repeat(STOP_SIZE);
    let text = format!("FROM example\nPARAMETER stop \"{stop}\"\n");
    LARGE.with(|count| count.set(Some(0)));
    let parsed = parse_modelfile(&text).unwrap();
    let copies = LARGE.with(|count| count.replace(None)).unwrap();
    assert_eq!(parsed.parameters["stop"], serde_json::json!([stop]));
    eprintln!("large stop allocations: {copies}");
    assert_eq!(copies, 1);

    let parsed = parse_modelfile(
        "FROM example\r\nPARAMETER stop \"\"\"first\rsecond\"\"\" \nPARAMETER stop \"#END\"\n",
    )
    .unwrap();
    assert_eq!(
        parsed.parameters["stop"],
        serde_json::json!(["first\nsecond", "#END"])
    );
}
