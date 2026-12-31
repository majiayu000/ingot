use ingot::gguf::{Gguf, Value};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fs;

struct Counting;
thread_local! { static COUNT: Cell<Option<usize>> = const { Cell::new(None) }; }

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if matches!(layout.size(), 1 | 2 | 4 | 8) {
            let _ = COUNT.try_with(|count| {
                if let Some(n) = count.get() {
                    count.set(Some(n + 1));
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
fn fixed_width_metadata_scalars_do_not_allocate_temporary_vectors() {
    let path = std::env::temp_dir().join(format!("ingot-gguf-scalar-{}.gguf", std::process::id()));
    let text = |out: &mut Vec<u8>, value: &str| {
        out.extend((value.len() as u64).to_le_bytes());
        out.extend(value.as_bytes());
    };
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes()); // tensors
    bytes.extend(12u64.to_le_bytes()); // metadata
    text(&mut bytes, "general.architecture");
    bytes.extend(8u32.to_le_bytes());
    text(&mut bytes, "fixture");
    let cases: [(u32, Vec<u8>, Value); 11] = [
        (0, vec![250], Value::Integer(250)),
        (1, vec![255], Value::Integer(255)),
        (2, 257u16.to_le_bytes().to_vec(), Value::Integer(257)),
        (
            3,
            u16::MAX.to_le_bytes().to_vec(),
            Value::Integer(u16::MAX.into()),
        ),
        (4, 65537u32.to_le_bytes().to_vec(), Value::Integer(65537)),
        (
            5,
            u32::MAX.to_le_bytes().to_vec(),
            Value::Integer(u32::MAX.into()),
        ),
        (6, 1.25f32.to_le_bytes().to_vec(), Value::Float(1.25)),
        (7, vec![1], Value::Integer(1)),
        (
            10,
            u64::MAX.to_le_bytes().to_vec(),
            Value::Integer(u64::MAX),
        ),
        (11, 42u64.to_le_bytes().to_vec(), Value::Integer(42)),
        (12, 0.125f64.to_le_bytes().to_vec(), Value::Float(0.125)),
    ];
    const N: usize = 4096;
    for (kind, raw, _) in &cases {
        text(&mut bytes, &format!("fixture.values.{kind}"));
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(kind.to_le_bytes());
        bytes.extend((N as u64).to_le_bytes());
        for _ in 0..N {
            bytes.extend(raw);
        }
    }
    fs::write(&path, bytes).unwrap();
    COUNT.with(|c| c.set(Some(0)));
    let model = Gguf::open(&path).unwrap();
    let fixed_alloc = COUNT.with(|c| c.replace(None).unwrap());
    fs::remove_file(path).unwrap();
    assert_eq!(model.architecture, "fixture");
    for (kind, _, expected) in cases {
        assert_eq!(
            model.metadata[&format!("fixture.values.{kind}")],
            Value::Array(vec![expected; N])
        );
    }
    eprintln!("fixed-width allocations: {fixed_alloc}; values: {}", 11 * N);
    assert!(
        fixed_alloc < 32,
        "transient scalar allocations: {fixed_alloc}"
    );
}
