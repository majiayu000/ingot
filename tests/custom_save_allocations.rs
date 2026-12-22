use ingot::models::custom::{Custom, load, save};
use serde_json::json;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fs;
const PAYLOAD: usize = 131_071;

struct Counting;
thread_local! { static COUNT: Cell<Option<usize>> = const { Cell::new(None) }; }

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == PAYLOAD {
            let _ = COUNT.try_with(|count| {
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
static ALLOC: Counting = Counting;

#[test]
fn saving_custom_metadata_avoids_copying_system_text() {
    let root = std::env::temp_dir().join(format!("ingot-custom-save-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let custom = Custom {
        name: "synthetic".into(),
        base: "example".into(),
        system: "x".repeat(PAYLOAD),
        parameters: json!({"temperature": 0.3, "stop": ["END"]})
            .as_object()
            .unwrap()
            .clone(),
    };
    let expected = serde_json::to_vec_pretty(&custom.to_json()).unwrap();
    COUNT.with(|c| c.set(Some(0)));
    save(&root, &custom).unwrap();
    let observed = COUNT.with(|c| c.replace(None).unwrap());
    let actual = fs::read(root.join("custom/synthetic.json")).unwrap();
    let loaded = load(&root, "synthetic").unwrap().unwrap();
    fs::remove_dir_all(&root).unwrap();
    assert_eq!(actual, expected);
    assert_eq!(loaded, custom);
    assert_eq!(observed, 0, "saving metadata copied the system text");
}

#[test]
fn loading_saved_metadata_moves_the_decoded_system_text() {
    let root = std::env::temp_dir().join(format!("ingot-custom-load-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let custom = Custom {
        name: "synthetic".into(),
        base: "example".into(),
        system: "x".repeat(PAYLOAD),
        parameters: json!({"temperature": 0.3, "stop": ["END"]})
            .as_object()
            .unwrap()
            .clone(),
    };
    save(&root, &custom).unwrap();
    let bytes = fs::read(root.join("custom/synthetic.json")).unwrap();
    COUNT.with(|c| c.set(Some(0)));
    let decoded: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let parse_alloc = COUNT.with(|c| c.replace(None).unwrap());
    assert_eq!(decoded["system"].as_str().unwrap(), custom.system);
    COUNT.with(|c| c.set(Some(0)));
    let actual = load(&root, "synthetic").unwrap().unwrap();
    let load_alloc = COUNT.with(|c| c.replace(None).unwrap());
    fs::remove_dir_all(&root).unwrap();
    assert_eq!(actual, custom);
    assert_eq!(
        load_alloc, parse_alloc,
        "loading metadata copied decoded system text"
    );
}
