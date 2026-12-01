use std::path::{Path, PathBuf};
use std::process::Command;

fn run_pkg_config(args: &[&str]) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let pkg_config = std::env::var("PKG_CONFIG").unwrap_or_else(|_| "pkg-config".to_string());
    let output = Command::new(&pkg_config).args(args).output()?;
    if !output.status.success() {
        return Err(format!(
            "{pkg_config} {:?} failed: {}",
            args,
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    let text = String::from_utf8(output.stdout)?;
    Ok(text.split_whitespace().map(str::to_string).collect())
}

fn compile_h264_ffi(manifest_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let src = manifest_dir.join("src/h264_ffi.c");
    println!("cargo:rerun-if-changed={}", src.display());
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=CC");

    let cflags = run_pkg_config(&["--cflags", "libavcodec", "libswscale", "libavutil"])?;
    let libs = run_pkg_config(&["--libs", "libavcodec", "libswscale", "libavutil"])?;

    let out_dir = PathBuf::from(std::env::var("OUT_DIR")?);
    let obj_path = out_dir.join("h264_ffi.o");
    let lib_path = out_dir.join("libh264_ffi.a");

    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let status = Command::new(&cc)
        .arg("-O2")
        .arg("-fPIC")
        .arg("-Wall")
        .arg("-Wextra")
        .args(&cflags)
        .arg("-c")
        .arg(&src)
        .arg("-o")
        .arg(&obj_path)
        .status()?;
    if !status.success() {
        return Err(format!("{cc} failed compiling {}", src.display()).into());
    }

    let ar = std::env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let status = Command::new(&ar)
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()?;
    if !status.success() {
        return Err(format!("{ar} failed archiving {}", lib_path.display()).into());
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=h264_ffi");
    for token in libs {
        if let Some(dir) = token.strip_prefix("-L") {
            println!("cargo:rustc-link-search=native={dir}");
        } else if let Some(lib) = token.strip_prefix("-l") {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?);
    let proto_root = manifest_dir.join("../../proto");
    // Business boundary: Edge must only compile common.proto and online.proto.
    let protos = [
        proto_root.join("chongming/v1/common.proto"),
        proto_root.join("chongming/v1/online.proto"),
    ];

    for proto in &protos {
        println!("cargo:rerun-if-changed={}", proto.display());
    }

    prost_build::Config::new().compile_protos(&protos, &[&proto_root])?;
    compile_h264_ffi(&manifest_dir)?;
    Ok(())
}
