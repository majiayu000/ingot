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
