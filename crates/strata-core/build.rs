use std::env;
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=ZSTD_LIB_DIR");

    if let Ok(dir) = env::var("ZSTD_LIB_DIR") {
        let p = Path::new(&dir);
        println!("cargo:rustc-link-search=native={}", dir);
        if p.join("libzstd.so").exists() || p.join("libzstd.a").exists() {
            println!("cargo:rustc-link-lib=zstd");
            return;
        }
        if p.join("libzstd.so.1").exists() {
            println!("cargo:rustc-link-lib=dylib:+verbatim=libzstd.so.1");
            return;
        }
    }

    let search_dirs = [
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
        "/usr/local/lib",
        "/lib/x86_64-linux-gnu",
    ];

    for dir in search_dirs {
        let p = Path::new(dir);
        if p.join("libzstd.so").exists() || p.join("libzstd.a").exists() {
            println!("cargo:rustc-link-search=native={}", dir);
            println!("cargo:rustc-link-lib=zstd");
            return;
        }
    }

    for dir in search_dirs {
        let p = Path::new(dir);
        if p.join("libzstd.so.1").exists() {
            println!("cargo:rustc-link-search=native={}", dir);
            println!("cargo:rustc-link-lib=dylib:+verbatim=libzstd.so.1");
            return;
        }
    }

    println!("cargo:rustc-link-lib=zstd");
}
