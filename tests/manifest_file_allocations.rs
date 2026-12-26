use ingot::models::Manifest;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counter;
thread_local! {
    static REQUESTS: Cell<Option<usize>> = const { Cell::new(None) };
}
fn request() {
    let _ = REQUESTS.try_with(|count| {
        if let Some(value) = count.get() {
            count.set(Some(value + 1));
        }
    });
}
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        request();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        request();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        request();
        unsafe { System.realloc(ptr, layout, size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: Counter = Counter;

fn text(count: usize) -> String {
    let mut manifest = String::from("[sample]\nkind = main\nsummary = test\nresident_bytes = 1\n");
    for i in 0..count {
        manifest += &format!(
            "file = org/repo\t{}\u{2003}dir/file-{i:04}.gguf  {} {}\n",
            "a".repeat(40),
            i + 1,
            "b".repeat(64)
        );
    }
    manifest
}

fn parse_allocations(input: &str) -> (Manifest, usize) {
    REQUESTS.with(|count| count.set(Some(0)));
    let parsed = Manifest::parse(input);
    let count = REQUESTS.with(|count| count.replace(None)).unwrap();
    (parsed.unwrap(), count)
}

#[test]
fn manifest_files_do_not_need_per_row_token_vectors() {
    let rows = 512;
    let input = text(rows);
    let (manifest, requests) = parse_allocations(&input);
    let files = &manifest.models[0].files;
    assert_eq!(files.len(), rows);
    for (i, file) in files.iter().enumerate() {
        assert_eq!(file.repo, "org/repo");
        assert_eq!(file.revision, "a".repeat(40));
        assert_eq!(file.path, format!("dir/file-{i:04}.gguf"));
        assert_eq!(file.size, (i + 1) as u64);
        assert_eq!(file.sha256, "b".repeat(64));
    }
    eprintln!("rows={rows} full parse allocation/reallocation requests={requests}");
    // Four retained strings per row, plus modest model/file vec growth and
    // single model metadata. A temporary token Vec per row cannot fit.
    assert!(requests <= rows * 4 + 64);
}

#[test]
fn file_arity_and_validation_diagnostics_stay_precise() {
    let header = "[sample]\nkind = main\nsummary = test\nresident_bytes = 1\n";
    let fields = format!(
        "org/repo {} dir/file.gguf 1 {}",
        "a".repeat(40),
        "b".repeat(64)
    );
    let parse = |value: &str| Manifest::parse(&format!("{header}file = {value}\n"));
    let split: Vec<_> = fields.split_whitespace().collect();
    for n in 0..split.len() {
        assert_eq!(
            parse(&split[..n].join(" ")).unwrap_err().to_string(),
            "model manifest line 5: file needs REPO REVISION PATH SIZE SHA256"
        );
    }
    assert_eq!(
        parse(&format!("{fields}\t\u{2003}extra"))
            .unwrap_err()
            .to_string(),
        "model manifest line 5: file needs REPO REVISION PATH SIZE SHA256"
    );
    assert_eq!(
        parse(&fields.replace("gguf 1 ", "gguf invalid "))
            .unwrap_err()
            .to_string(),
        "model manifest line 5: file size"
    );
    for invalid in [
        fields.replace("gguf 1 ", "gguf 0 "),
        fields.replace("org/repo", "repo"),
        fields.replace(&"b".repeat(64), &"B".repeat(64)),
        fields.replace(&"a".repeat(40), "short"),
    ] {
        assert_eq!(
            parse(&invalid).unwrap_err().to_string(),
            "model manifest line 5: invalid file entry"
        );
    }
    assert_eq!(
        Manifest::parse(&format!(
            "{header}file = {fields}\nfile = {}\n",
            fields.replace("dir/", "another/")
        ))
        .unwrap_err()
        .to_string(),
        "model manifest line 6: duplicate file name in model"
    );
    assert!(parse(&fields.replace(" ", "\t\u{2003}")).is_ok());
}
