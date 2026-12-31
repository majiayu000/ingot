use ingot::{gguf::Gguf, tokenizer::Tokenizer};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

struct Measure;
thread_local! { static COUNT: Cell<Option<usize>> = const { Cell::new(None) }; }
const LENGTH: usize = 4097;
fn record(size: usize) {
    if size == LENGTH {
        let _ = COUNT.try_with(|n| {
            if let Some(value) = n.get() {
                n.set(Some(value + 1));
            }
        });
    }
}
unsafe impl GlobalAlloc for Measure {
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
static ALLOC: Measure = Measure;

fn fixture() -> Tokenizer {
    fn text(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }
    fn key(out: &mut Vec<u8>, s: &str, ty: u32) {
        text(out, s);
        out.extend(ty.to_le_bytes());
    }
    let mut data = b"GGUF".to_vec();
    data.extend(3u32.to_le_bytes());
    data.extend(0u64.to_le_bytes());
    data.extend(7u64.to_le_bytes());
    for name in ["general.architecture", "tokenizer.ggml.model"] {
        key(&mut data, name, 8);
        text(&mut data, "llama");
    }
    for (name, item_type) in [
        ("tokenizer.ggml.tokens", 8u32),
        ("tokenizer.ggml.token_type", 4),
        ("tokenizer.ggml.scores", 6),
    ] {
        key(&mut data, name, 9);
        data.extend(item_type.to_le_bytes());
        data.extend(5u64.to_le_bytes());
        match item_type {
            8 => {
                for s in ["▁", "a", "é", "<s>", "</s>"] {
                    text(&mut data, s);
                }
            }
            4 => {
                for val in [1u32, 1, 1, 3, 3] {
                    data.extend(val.to_le_bytes());
                }
            }
            _ => {
                for _ in 0..5 {
                    data.extend(0f32.to_le_bytes());
                }
            }
        }
    }
    for (name, id) in [
        ("tokenizer.ggml.bos_token_id", 3u32),
        ("tokenizer.ggml.eos_token_id", 4),
    ] {
        key(&mut data, name, 4);
        data.extend(id.to_le_bytes());
    }
    data.resize(data.len().div_ceil(32) * 32, 0);
    let path =
        std::env::temp_dir().join(format!("ingot-spm-normalize-{}.gguf", std::process::id()));
    std::fs::write(&path, data).unwrap();
    let g = Gguf::open(&path).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    std::fs::remove_file(path).unwrap();
    tok
}

#[test]
fn prefix_normalization_skips_unescaped_intermediate() {
    let tok = fixture();
    // The synthetic vocabulary distinguishes sentencepiece space, ASCII, UTF-8, and special tokens.
    assert_eq!(
        tok.encode("a é  a", true).unwrap(),
        [3, 0, 1, 0, 2, 0, 0, 1]
    );
    assert_eq!(tok.encode("a</s>é", true).unwrap(), [3, 0, 1, 4, 0, 2]);
    let input = "a".repeat(LENGTH - 1);
    COUNT.set(Some(0));
    let ids = tok.encode(&input, true).unwrap();
    let observed = COUNT.replace(None).unwrap();
    assert_eq!(ids.len(), LENGTH + 1);
    assert_eq!(&ids[..2], &[3, 0]);
    assert!(ids[2..].iter().all(|&i| i == 1));
    eprintln!("intermediate unescaped-sized allocations: {observed}");
    assert_eq!(observed, 0);
}
