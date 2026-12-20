use super::run;

#[test]
fn draft_token_count_is_checked_before_model_lookup() {
    for (count, expected) in [
        ("0", "--draft-tokens must be 1, 2 or 3"),
        ("4", "--draft-tokens must be 1, 2 or 3"),
        ("1", "/dev/null/models"),
        ("2", "/dev/null/models"),
        ("3", "/dev/null/models"),
    ] {
        let out = run(
            &[
                "generate",
                "synthetic-missing-model-xyz",
                "hello",
                "1",
                "--draft-model",
                "./draft.gguf",
                "--draft-tokens",
                count,
            ],
            "",
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{count}");
        assert!(stderr.contains(expected), "{count}: {stderr}");
    }
}

#[test]
fn no_draft_rejects_draft_settings_before_model_lookup() {
    for (flag, value) in [("--draft-tokens", "2"), ("--draft-vocab", "vocab.json")] {
        let out = run(
            &[
                "generate",
                "synthetic-missing-model-xyz",
                "hello",
                "1",
                "--no-draft",
                flag,
                value,
            ],
            "",
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{flag}");
        assert!(
            stderr.contains(&format!("--no-draft conflicts with {flag}")),
            "{stderr}"
        );
        assert!(!stderr.contains("/dev/null/models"), "{stderr}");
    }

    let control = run(
        &[
            "generate",
            "synthetic-missing-model-xyz",
            "hello",
            "1",
            "--no-draft",
        ],
        "",
    );
    let stderr = String::from_utf8_lossy(&control.stderr);
    assert!(stderr.contains("/dev/null/models"), "{stderr}");
}

#[test]
fn empty_shared_paths_are_reported_before_model_lookup() {
    for flag in ["--draft-model", "--draft-vocab", "--mmproj"] {
        let out = run(
            &[
                "generate",
                "synthetic-missing-model-xyz",
                "hello",
                "1",
                flag,
                "",
            ],
            "",
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{flag}");
        assert!(
            stderr.contains(&format!("{flag} requires a non-empty path")),
            "{stderr}"
        );
        assert!(!stderr.contains("/dev/null/models"), "{stderr}");
    }

    let control = run(
        &[
            "generate",
            "synthetic-missing-model-xyz",
            "hello",
            "1",
            "--mmproj",
            "./projector.gguf",
        ],
        "",
    );
    let stderr = String::from_utf8_lossy(&control.stderr);
    assert!(stderr.contains("/dev/null/models"), "{stderr}");
}
