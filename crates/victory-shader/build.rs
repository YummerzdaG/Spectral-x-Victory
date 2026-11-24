//! The translator's build identity, for the shader cache: a hash of its
//! sources, manifests, compiler and features, so a translation is reused
//! across rebuilds of everything else (the idea of t4l03's offline
//! precompilation, fxceless/victory-fork#282), and the names of the
//! environment switches its sources read, whose values the cache key holds.

use std::path::{Path, PathBuf};

const MANIFESTS: [&str; 4] = ["Cargo.toml", "build.rs", "../../Cargo.toml", "../../Cargo.lock"];

fn main() {
    println!("cargo:rerun-if-changed=src");
    for m in MANIFESTS {
        println!("cargo:rerun-if-changed={m}");
    }
    println!("cargo:rerun-if-env-changed=RUSTC");

    let mut files: Vec<PathBuf> = MANIFESTS.iter().map(PathBuf::from).collect();
    walk(Path::new("src"), &mut files);
    // Relative, forward-slash names: the same sources in another checkout
    // give the same identity.
    let mut named: Vec<(String, PathBuf)> = files
        .into_iter()
        .map(|p| (p.to_string_lossy().replace('\\', "/"), p))
        .collect();
    named.sort();

    let mut h = blake3::Hasher::new_derive_key("victory shader translator identity 1");
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let version = std::process::Command::new(rustc)
        .arg("-vV")
        .output()
        .map(|o| o.stdout)
        .unwrap_or_default();
    put(&mut h, "rustc", &version);
    for var in ["TARGET", "PROFILE", "CARGO_CFG_TARGET_FEATURE"] {
        put(&mut h, var, std::env::var(var).unwrap_or_default().as_bytes());
    }
    let mut features: Vec<String> = std::env::vars()
        .map(|(k, _)| k)
        .filter(|k| k.starts_with("CARGO_FEATURE_"))
        .collect();
    features.sort();
    for f in &features {
        put(&mut h, "feature", f.as_bytes());
    }
    let mut switches = std::collections::BTreeSet::new();
    for (name, path) in &named {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("reading {name}: {e}"));
        put(&mut h, name, &bytes);
        if name.ends_with(".rs") {
            switches.extend(env_names(&bytes));
        }
    }
    println!("cargo:rustc-env=VICTORY_SHADER_BUILD_ID={}", h.finalize().to_hex());
    let list: Vec<&str> = switches.iter().map(String::as_str).collect();
    println!("cargo:rustc-env=VICTORY_SHADER_SWITCHES={}", list.join(","));
}

/// Length-prefixed, so no two different inputs hash alike.
fn put(h: &mut blake3::Hasher, name: &str, value: &[u8]) {
    for part in [name.as_bytes(), value] {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("reading {}: {e}", dir.display()));
    for entry in entries {
        let entry = entry.expect("a directory entry");
        let path = entry.path();
        if path.is_dir() {
            walk(&path, out);
        } else {
            out.push(path);
        }
    }
}

/// The `"VICTORY_..."` string literals in a source file.
fn env_names(text: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(text);
    let mut out = Vec::new();
    let mut rest = text.as_ref();
    while let Some(at) = rest.find("\"VICTORY_") {
        let name: String = rest[at + 1..]
            .chars()
            .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_')
            .collect();
        if rest[at + 1 + name.len()..].starts_with('"') && name.len() > "VICTORY_".len() {
            out.push(name);
        }
        rest = &rest[at + 1..];
    }
    out
}
