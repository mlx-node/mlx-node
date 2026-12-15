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

include!("build_git_sha.rs");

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

    let explicit_env = std::env::var("MLX_BUILD_GIT_SHA").ok();
    let github_sha = std::env::var("GITHUB_SHA").ok();

    let checkout_head = if explicit_env
        .as_deref()
        .and_then(|v| sanitize_git_sha(v, false))
        .is_some()
    {
        None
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
                    } else {
                        // Packed branch: watch the deepest existing ancestor directory
                        // of the loose ref so creating the loose ref (or a parent
                        // namespace dir like `refs/heads/perf`) invalidates the build
                        // script, alongside `packed-refs`.
                        let mut ancestor = ref_path.parent();
                        while let Some(dir) = ancestor {
                            if dir.exists() {
                                println!("cargo:rerun-if-changed={}", dir.display());
                                break;
                            }
                            ancestor = dir.parent();
                        }
                        if let Some(packed_rel_or_abs) = run_git_stdout(
                            &manifest_dir,
                            &["rev-parse", "--git-path", "packed-refs"],
                        ) {
                            let packed_path =
                                if std::path::Path::new(&packed_rel_or_abs).is_absolute() {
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
        }

        run_git_stdout(&manifest_dir, &["rev-parse", "--short=12", "HEAD"])
    };

    let sha = resolve_git_sha(
        explicit_env.as_deref(),
        checkout_head.as_deref(),
        github_sha.as_deref(),
    )
    .unwrap_or_default();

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
