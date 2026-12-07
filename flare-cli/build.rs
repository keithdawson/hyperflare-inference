use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=FLARE_GIT_HASH");
    println!("cargo:rerun-if-changed=../.git/HEAD");
    let git_hash = std::env::var("FLARE_GIT_HASH")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            Command::new("git")
                .args(["rev-parse", "--short=9", "HEAD"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "nogit".to_owned());
    let base = env!("CARGO_PKG_VERSION");
    let full = if base == "0.0.0" {
        format!("0.6.2-pandora-cpu-moe+{git_hash}")
    } else {
        format!("{base}+{git_hash}")
    };
    println!("cargo:rustc-env=FLARE_VERSION_STR={full}");
}
