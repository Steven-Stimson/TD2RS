fn main() {
    println!("cargo:rerun-if-changed=src/npysort_wrapper.cpp");
    println!("cargo:rerun-if-changed=vendor/x86-simd-sort");
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        cc::Build::new()
            .cpp(true)
            .std("c++17")
            .opt_level(3)
            .include("vendor/x86-simd-sort")
            .file("src/npysort_wrapper.cpp")
            // AVX512 is confined to this translation unit. Rust performs a
            // full runtime feature/OS check before entering this function.
            .flag("-mavx512f")
            .flag("-mavx512cd")
            .flag("-mavx512vl")
            .flag("-mavx512bw")
            .flag("-mavx512dq")
            .compile("td2rs_np1264_argsort");
        println!("cargo:rustc-link-lib=stdc++");
    }
}
