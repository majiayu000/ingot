use ingot::models::custom::parse_modelfile;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAllocator;
thread_local! { static COUNT: Cell<Option<usize>> = const { Cell::new(None) }; }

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

fn allocations(text: &str) -> (String, usize) {
    COUNT.with(|count| count.set(Some(0)));
    let parsed = parse_modelfile(text);
    let count = COUNT.with(|count| count.replace(None)).unwrap();
    (parsed.unwrap().base, count)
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
