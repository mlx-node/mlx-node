extern crate napi_build;

fn main() {
    napi_build::setup();
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        // Use DT_RUNPATH so the cdylib searches `/usr/local/cuda/lib64` after
        // `LD_LIBRARY_PATH` without touching `stubs/`.
        println!("cargo:rustc-link-arg-cdylib=-Wl,--enable-new-dtags,-rpath,/usr/local/cuda/lib64");
    }
    emit_build_git_sha();
    build_ggml_kquant_reference();
}

/// Validate and normalize a git commit SHA using a plain ASCII hex scanner
/// (lowercase, 7..=40 hex chars; optionally truncate full 40-char SHAs to 12).
fn sanitize_git_sha(raw: &str, truncate_full: bool) -> Option<String> {
    let trimmed = raw.trim();
    if !(7..=40).contains(&trimmed.len()) || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut lower = trimmed.to_ascii_lowercase();
    if truncate_full && lower.len() == 40 {
        lower.truncate(12);
    }
    Some(lower)
}

fn run_git_stdout(manifest_dir: &std::path::Path, args: &[&str]) -> Option<String> {
    let output = std::process::Command::new("git")
        .args(args)
        .current_dir(manifest_dir)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// Resolve a short git SHA at build time and expose it as `MLX_BUILD_GIT_SHA`.
fn emit_build_git_sha() {
    println!("cargo:rerun-if-env-changed=MLX_BUILD_GIT_SHA");
    println!("cargo:rerun-if-env-changed=GITHUB_SHA");

    let env_sha = std::env::var("MLX_BUILD_GIT_SHA")
        .ok()
        .and_then(|v| sanitize_git_sha(&v, false))
        .or_else(|| {
            std::env::var("GITHUB_SHA")
                .ok()
                .and_then(|v| sanitize_git_sha(&v, true))
        });

    let sha = if let Some(sha) = env_sha {
        sha
    } else {
        let manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("."));

        if let Some(head_rel_or_abs) =
            run_git_stdout(&manifest_dir, &["rev-parse", "--git-path", "HEAD"])
        {
            let head_path = if std::path::Path::new(&head_rel_or_abs).is_absolute() {
                std::path::PathBuf::from(&head_rel_or_abs)
            } else {
                manifest_dir.join(&head_rel_or_abs)
            };
            if head_path.exists() {
                println!("cargo:rerun-if-changed={}", head_path.display());
                if let Ok(head_contents) = std::fs::read_to_string(&head_path)
                    && let Some(ref_name) = head_contents.trim().strip_prefix("ref: ")
                    && let Some(ref_rel_or_abs) =
                        run_git_stdout(&manifest_dir, &["rev-parse", "--git-path", ref_name.trim()])
                {
                    let ref_path = if std::path::Path::new(&ref_rel_or_abs).is_absolute() {
                        std::path::PathBuf::from(&ref_rel_or_abs)
                    } else {
                        manifest_dir.join(&ref_rel_or_abs)
                    };
                    if ref_path.exists() {
                        println!("cargo:rerun-if-changed={}", ref_path.display());
                    } else if let Some(packed_rel_or_abs) =
                        run_git_stdout(&manifest_dir, &["rev-parse", "--git-path", "packed-refs"])
                    {
                        let packed_path = if std::path::Path::new(&packed_rel_or_abs).is_absolute()
                        {
                            std::path::PathBuf::from(&packed_rel_or_abs)
                        } else {
                            manifest_dir.join(&packed_rel_or_abs)
                        };
                        if packed_path.exists() {
                            println!("cargo:rerun-if-changed={}", packed_path.display());
                        }
                    }
                }
            }
        }

        run_git_stdout(&manifest_dir, &["rev-parse", "--short=12", "HEAD"])
            .and_then(|v| sanitize_git_sha(&v, false))
            .unwrap_or_default()
    };

    println!("cargo:rustc-env=MLX_BUILD_GIT_SHA={sha}");
}

/// Compile ggml's own Q4_K / Q5_K / Q6_K decoders, vendored verbatim, as the
/// ground truth for the K-quant parity gate
/// (crates/mlx-core/tests/kquant_ggml_parity.rs).
///
/// `-ffp-contract=off` is load-bearing: `d * sc * q` contracted into an fma
/// would round differently from ggml's own build and quietly move the
/// reference.
///
/// The static library carries three functions no production code path
/// references, so the linker drops it from the cdylib; only the test binaries
/// pull it in.
fn build_ggml_kquant_reference() {
    let dir = "vendor/ggml";
    println!("cargo:rerun-if-changed={dir}/ggml_kquant_ref.c");
    println!("cargo:rerun-if-changed={dir}/ggml_planes_ref.c");
    println!("cargo:rerun-if-changed={dir}/ggml_kquant_ref.h");
    println!("cargo:rerun-if-changed={dir}/ggml_grid_tables.inc");
    let mut build = cc::Build::new();
    let no_contraction = if build.get_compiler().is_like_msvc() {
        build.flag("/utf-8");
        build.flag("/wd4244");
        "/fp:strict"
    } else {
        "-ffp-contract=off"
    };
    build
        .file(format!("{dir}/ggml_kquant_ref.c"))
        .file(format!("{dir}/ggml_planes_ref.c"))
        .include(dir)
        .flag(no_contraction)
        .std("c11")
        .warnings(true)
        .compile("ggml_kquant_ref");
}
