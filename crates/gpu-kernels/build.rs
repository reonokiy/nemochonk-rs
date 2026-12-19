use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_hipcc() -> String {
    if let Ok(p) = env::var("HIPCC") {
        if !p.trim().is_empty() {
            return p;
        }
    }
    for cand in [
        "hipcc",
        "/usr/bin/hipcc",
        "/usr/lib/rocm/bin/hipcc",
        "/opt/rocm/bin/hipcc",
    ] {
        if Command::new(cand).arg("--version").output().is_ok() {
            return cand.to_string();
        }
    }
    panic!("hipcc not found in PATH or standard ROCm locations; set HIPCC env var");
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=HIPCC");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let kernels_dir = manifest_dir.join("kernels");

    if let Ok(entries) = std::fs::read_dir(&kernels_dir) {
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| p.is_file())
            .collect();
        paths.sort();
        for p in paths {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }

    let src = kernels_dir.join("kernels.hip");
    let hsaco = out_dir.join("kernels.hsaco");
    let hipcc = find_hipcc();

    let status = Command::new(&hipcc)
        .arg("--genco")
        .arg("-O3")
        .arg("--offload-arch=gfx1201")
        .arg("-std=c++20")
        .arg("-I")
        .arg(&kernels_dir)
        .arg(&src)
        .arg("-o")
        .arg(&hsaco)
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn {hipcc}: {e}"));

    assert!(
        status.success(),
        "hipcc --genco failed with exit status {status} compiling {}",
        src.display()
    );

    for lib_dir in ["/usr/lib/x86_64-linux-gnu", "/opt/rocm/lib", "/usr/lib/rocm/lib"] {
        if Path::new(lib_dir).exists() {
            println!("cargo:rustc-link-search=native={lib_dir}");
        }
    }
    println!("cargo:rustc-link-lib=amdhip64");
}
