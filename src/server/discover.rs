//! Finding models and apps from the Models and Connect pages: Hugging Face
//! search, one repository's files, installed tools and updates.
use crate::models::{self, DEFAULT_ENDPOINT, hf};
use crate::onboarding::Mac;
use crate::openai::ApiError;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

const RELEASES: &str = "https://api.github.com/repos/majiayu000/ingot/releases/latest";
/// Results shown for one search.
const SEARCH_LIMIT: usize = 20;

fn endpoint() -> String {
    std::env::var("HF_ENDPOINT").unwrap_or_else(|_| DEFAULT_ENDPOINT.into())
}

fn remote(e: std::io::Error) -> ApiError {
    ApiError::new(502, e.to_string())
}

fn encode(text: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let unreserved = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
    // UTF-8 is escaped byte by byte. Reserve the final size once instead of
    // allocating a short String for each byte, including unreserved ASCII.
    let capacity = text
        .bytes()
        .map(|b| if unreserved(b) { 1 } else { 3 })
        .sum();
    let mut out = String::with_capacity(capacity);
    for b in text.bytes() {
        if unreserved(b) {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 15) as usize] as char);
        }
    }
    out
}

/// `GET /api/search?q=`: GGUF repositories, most downloaded first.
pub(super) fn search(query: &str) -> Result<Value, ApiError> {
    let url = format!(
        "{}/api/models?search={}&filter=gguf&limit={SEARCH_LIMIT}&sort=downloads\
         &expand%5B%5D=gguf&expand%5B%5D=downloads",
        endpoint().trim_end_matches('/'),
        encode(query)
    );
    let found = hf::get_json(&url).map_err(remote)?;
    let list = found.as_array().map(Vec::as_slice).unwrap_or_default();
    let results: Vec<_> = list
        .iter()
        .map(|model| {
            let architecture = model["gguf"]["architecture"].as_str().unwrap_or("");
            json!({"id": model["id"], "downloads": model["downloads"],
                "architecture": architecture,
                "supported": models::supported_architecture(architecture)})
        })
        .collect();
    Ok(json!({"results": results}))
}

/// The first shard's path for a shard, or the path itself.
fn first_shard(path: &str) -> String {
    match hf::split_parts(path) {
        Some((base, _, count)) => format!("{base}-00001-of-{count}.gguf"),
        _ => path.to_owned(),
    }
}

/// `GET /api/search/files?repo=`: its GGUF models, shards counted as one, with
/// what each needs here. Memory is estimated from the file size, because only
/// listed models have measured numbers.
pub(super) fn files(repo: &str, root: &Path) -> Result<Value, ApiError> {
    let valid = repo.split('/').count() == 2
        && repo
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.'));
    if !valid || repo.contains("..") {
        return Err(ApiError::new(400, "repo must be OWNER/NAME"));
    }
    let url = format!(
        "{}/api/models/{repo}/tree/main?recursive=true",
        endpoint().trim_end_matches('/')
    );
    let tree = hf::get_json(&url).map_err(remote)?;
    let mut sizes: BTreeMap<String, u64> = BTreeMap::new();
    for entry in tree.as_array().into_iter().flatten() {
        let path = entry["path"].as_str().unwrap_or("");
        if path.ends_with(".gguf") && !path.to_ascii_lowercase().contains("mmproj") {
            let size = entry["lfs"]["size"].as_u64().or(entry["size"].as_u64());
            *sizes.entry(first_shard(path)).or_default() += size.unwrap_or(0);
        }
    }
    let mac = Mac::probe(root).map_err(|e| ApiError::new(500, e.to_string()))?;
    let list: Vec<_> = sizes
        .iter()
        .map(|(path, bytes)| {
            let name = format!("{}{repo}/{path}", hf::PREFIX);
            let present = hf::Spec::parse(&name)
                .and_then(Result::ok)
                .is_some_and(|spec| spec.resolve(root).is_ok());
            let memory = *bytes as f64 * 1.15 / (1u64 << 30) as f64;
            let fit = if !present && *bytes > mac.free_bytes {
                "no_disk"
            } else if memory <= mac.cap_gib as f64 {
                "memory"
            } else {
                "too_large"
            };
            json!({"name": name, "file": path, "bytes": bytes, "present": present,
                "fit": fit, "memory_gib": (memory * 10.).round() / 10.})
        })
        .collect();
    Ok(json!({"files": list}))
}

/// `GET /api/apps`: tools `ingot launch` knows and whether they are installed.
pub(super) fn apps() -> Value {
    let home = std::env::var("HOME").unwrap_or_default();
    let mut directories: Vec<String> = std::env::var("PATH")
        .unwrap_or_default()
        .split(':')
        .map(str::to_owned)
        .collect();
    // Apps opened from the Finder have a short PATH.
    for extra in ["/opt/homebrew/bin", "/usr/local/bin"] {
        directories.push(extra.into());
    }
    for extra in [".local/bin", ".bun/bin", ".npm-global/bin", ".cargo/bin"] {
        directories.push(format!("{home}/{extra}"));
    }
    let installed = |name: &str| {
        directories
            .iter()
            .any(|dir| Path::new(dir).join(name).is_file())
    };
    let list: Vec<_> = crate::commands::TOOLS
        .iter()
        .map(|tool| {
            json!({"id": tool.id, "name": tool.name, "installed": installed(tool.binary),
                "launch": tool.launch, "steps": tool.steps})
        })
        .collect();
    json!({"apps": list})
}

/// `GET /api/update`: the latest published release, if any.
pub(super) fn update() -> Result<Value, ApiError> {
    let current = env!("CARGO_PKG_VERSION");
    match hf::get_json(RELEASES) {
        Ok(release) => {
            let tag = release["tag_name"].as_str().unwrap_or("");
            let latest = tag.strip_prefix('v').unwrap_or(tag);
            Ok(json!({"current": current, "latest": latest,
                "available": !latest.is_empty() && latest != current,
                "url": release["html_url"]}))
        }
        // No release is published yet: GitHub answers 404.
        Err(e) if e.to_string().contains("404") => {
            Ok(json!({"current": current, "latest": null, "available": false}))
        }
        Err(e) => Err(remote(e)),
    }
}

/// `POST /api/extract`: text of a PDF sent as the request body.
pub(super) fn extract(body: &[u8]) -> Result<Value, ApiError> {
    let (text, pages) = crate::pdf::extract(body).map_err(|e| ApiError::new(400, e.to_string()))?;
    Ok(json!({"text": text, "pages": pages}))
}

/// `GET /api/settings`, `PUT /api/settings`, `GET /api/chats`, `PUT /api/chats`.
pub(super) fn private(method: &str, path: &str, body: &[u8]) -> Result<Value, ApiError> {
    use crate::settings;
    let failed = |e: std::io::Error| ApiError::new(400, e.to_string());
    let parse = |bytes: &[u8]| -> Result<Value, ApiError> {
        serde_json::from_slice(bytes).map_err(|e| ApiError::new(400, format!("invalid JSON: {e}")))
    };
    match (method, path) {
        ("GET", "/api/settings") => settings::load().map_err(failed),
        ("PUT", "/api/settings") => settings::update(&parse(body)?).map_err(failed),
        ("GET", "/api/chats") => parse(settings::load_chats().map_err(failed)?.as_bytes()),
        _ => {
            settings::save_chats(body).map_err(failed)?;
            Ok(json!({"status": "success"}))
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    struct Counter;
    thread_local! {
        pub(in crate::server) static ALLOCS: Cell<Option<usize>> = const { Cell::new(None) };
    }
    unsafe impl GlobalAlloc for Counter {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let _ = ALLOCS.try_with(|count| {
                if let Some(n) = count.get() {
                    count.set(Some(n + 1));
                }
            });
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
    }
    #[global_allocator]
    static COUNTING_ALLOCATOR: Counter = Counter;

    #[test]
    fn anthropic_large_text_block_arrays_do_not_clone_the_input_tree() {
        let text = "中文🦀abc".repeat(64);
        let blocks: Vec<_> = (0..512)
            .map(|_| json!({"type":"text","text":text,"cache_control":{"type":"ephemeral"}}))
            .collect();
        let input =
            json!({"max_tokens":1,"messages":[{"role":"user","content":blocks}]}).to_string();
        ALLOCS.with(|c| c.set(Some(0)));
        let (out, _) = crate::anthropic::parse_request(input.as_bytes()).unwrap();
        let allocs = ALLOCS.with(|c| c.replace(None).unwrap());
        let crate::openai::Prompt::Chat { messages, .. } = out.prompt else {
            panic!("chat prompt")
        };
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content, text.repeat(512));
        eprintln!("request allocations: {allocs}");
        assert!(allocs < 9000, "request allocations: {allocs}");
    }

    #[test]
    fn disabled_openai_tools_do_not_clone_validated_definitions() {
        let tools: Vec<_> = (0..512).map(|i| json!({"type":"function","function":{"name":format!("tool_{i}"),"description":"普通🦀".repeat(64),"parameters":{"type":"object","properties":{"x":{"type":"string"}}}}})).collect();
        let body = |choice| {
            json!({"messages":[{"role":"user","content":"q"}],"tools":tools,"tool_choice":choice})
                .to_string()
        };
        let auto = body("auto");
        let none = body("none");
        let parse = |text: &str| {
            ALLOCS.with(|c| c.set(Some(0)));
            let request = crate::openai::parse_request(text.as_bytes(), true, "m").unwrap();
            let count = ALLOCS.with(|c| c.replace(None).unwrap());
            (request, count)
        };
        let (enabled, auto_count) = parse(&auto);
        let (disabled, none_count) = parse(&none);
        assert_eq!(enabled.tools, tools);
        assert!(disabled.tools.is_empty());
        eprintln!("enabled {auto_count} disabled {none_count}");
        assert!(
            auto_count >= none_count + 512,
            "disabled definitions still cloned"
        );
    }

    #[test]
    fn search_encoding_uses_no_per_byte_allocations() {
        let query = "qwen-._~ /?é😀&=".repeat(256);
        let expected = "qwen-._~%20%2F%3F%C3%A9%F0%9F%98%80%26%3D".repeat(256);
        ALLOCS.with(|count| count.set(Some(0)));
        let actual = encode(&query);
        let count = ALLOCS.with(|count| count.replace(None)).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(count, 1, "search encoding allocations: {count}");
    }

    #[test]
    fn search_query_decoding_reuses_the_valid_utf8_buffer() {
        let query = "qwen+%C3%A9%F0%9F%98%80%26%3D普通%2F".repeat(256);
        let expected = "qwen é😀&=普通/".repeat(256);
        ALLOCS.with(|count| count.set(Some(0)));
        let actual = super::super::http::decode(&query);
        let count = ALLOCS.with(|count| count.replace(None)).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(count, 1, "query decoding allocations: {count}");
    }

    #[test]
    fn query_decoding_preserves_lossy_and_literal_inputs() {
        for (source, expected) in [
            ("", ""),
            ("ordinary", "ordinary"),
            ("a+b%20c", "a b c"),
            ("%F0%9F%98%80", "😀"),
            ("%FF%FE", "��"),
            ("%E2%82", "�"),
            ("%E2x%82", "�x�"),
            ("%xy%2%", "%xy%2%"),
            ("%中", "%中"),
            ("%00", "\0"),
        ] {
            assert_eq!(super::super::http::decode(source), expected);
        }
    }

    #[test]
    fn shards_are_named_by_the_first_one() {
        assert_eq!(
            first_shard("q/M-Q4-00002-of-00003.gguf"),
            "q/M-Q4-00001-of-00003.gguf"
        );
        assert_eq!(first_shard("M-Q4.gguf"), "M-Q4.gguf");
    }
    #[test]
    fn literal_gguf_names_are_not_discovery_shards() {
        for name in [
            "q/M-version2-of-test.gguf",
            "M-00000-of-00002.gguf",
            "M-00003-of-00002.gguf",
            "M-00001-of-00000.gguf",
            "M-02-of-03.gguf",
        ] {
            assert_eq!(first_shard(name), name);
        }
    }
    #[test]
    fn search_text_is_encoded() {
        assert_eq!(encode("qwen 3&x=1"), "qwen%203%26x%3D1");
    }
}
