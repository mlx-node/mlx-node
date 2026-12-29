use std::env;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "build_support/metal_cache.rs"]
mod metal_cache;
use metal_cache::{AirJob, air_is_current, air_stamp};

#[cfg(test)]
#[path = "build_support/prebuilt_tests.rs"]
mod prebuilt_tests;

fn build_file_error(action: &str, path: &Path, error: io::Error) -> io::Error {
    io::Error::new(
        error.kind(),
        format!("Failed to {action} {}: {error}", path.display()),
    )
}

fn read_build_source(path: &Path) -> io::Result<String> {
    std::fs::read_to_string(path)
        .map_err(|error| build_file_error("read build source", path, error))
}

fn metal_toolchain_available() -> bool {
    Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "-v"])
        .output()
        .map(|output| output.status.success())
        .unwrap_or(false)
}

/// macOS deployment-target floor of the Metal build products.
///
/// MLX builds its NAX (gen-17 tensor-core) kernels only at a deployment target
/// of 26.2 or newer (`mlx/backend/metal/kernels/CMakeLists.txt`); below that it
/// defines MLX_METAL_NO_NAX and silently ships without them, so a Metal build
/// below the floor fails (`assert_nax_buildable`). The toolchains' own default
/// is the BUILD HOST, which is never used: a build on macOS 27 emits
/// `air64_v29` shaders ("language version 4.1") that a macOS 26 host refuses
/// to load at runtime while the rest of the app launches fine (measured:
/// default `xcrun metal` = `air64_v29-apple-macosx27.0.0`,
/// `-mmacosx-version-min=26.2` = `air64_v28-apple-macosx26.2.0`).
const MACOS_DEPLOYMENT_TARGET_FLOOR: &str = "26.2";

/// The build host's macOS version as `(major, minor)`, via `sw_vers`.
fn host_macos_version() -> Option<(u64, u64)> {
    // The absolute path survives build environments with a stripped PATH.
    let output = Command::new("/usr/bin/sw_vers")
        .arg("-productVersion")
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut parts = text.trim().split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().and_then(|part| part.parse().ok()).unwrap_or(0);
    Some((major, minor))
}

/// The deployment target of the macOS build products: `MACOSX_DEPLOYMENT_TARGET`
/// when set (rustc and cc honor it for the Rust side too), else the floor —
/// capped at an older build host's own version, so a CPU-only build
/// (`MLX_DISABLE_METAL=1`) there still emits binaries the host can run. A Metal
/// build on such a host then fails in `assert_nax_buildable`.
fn macos_deployment_target() -> String {
    if let Some(target) = env::var("MACOSX_DEPLOYMENT_TARGET")
        .ok()
        .filter(|v| !v.is_empty())
    {
        return target;
    }
    match host_macos_version().map(|(major, minor)| format!("{major}.{minor}")) {
        Some(host) if !version_at_least(&host, MACOS_DEPLOYMENT_TARGET_FLOOR) => host,
        _ => MACOS_DEPLOYMENT_TARGET_FLOOR.to_string(),
    }
}

/// Fails the build unless MLX's own NAX condition holds
/// (`mlx/backend/metal/kernels/CMakeLists.txt`): deployment target >= 26.2,
/// macOS SDK >= 26.2, and Metal language >= 4.0 at that target. When it does
/// not, MLX defines MLX_METAL_NO_NAX and builds a working library without the
/// NAX kernels, which nothing downstream would notice.
fn assert_nax_buildable(deployment_target: &str) {
    if !version_at_least(deployment_target, MACOS_DEPLOYMENT_TARGET_FLOOR) {
        let source = if env::var("MACOSX_DEPLOYMENT_TARGET").is_ok_and(|v| !v.is_empty()) {
            "MACOSX_DEPLOYMENT_TARGET"
        } else {
            "the build host's macOS version (MACOSX_DEPLOYMENT_TARGET is unset)"
        };
        panic!(
            "macOS deployment target {deployment_target} (from {source}) is below mlx-node's \
             floor {MACOS_DEPLOYMENT_TARGET_FLOOR}. MLX builds its NAX kernels only at \
             {MACOS_DEPLOYMENT_TARGET_FLOOR} or newer and would otherwise build without them \
             (MLX_METAL_NO_NAX). Set MACOSX_DEPLOYMENT_TARGET={MACOS_DEPLOYMENT_TARGET_FLOOR} \
             (or newer), or MLX_DISABLE_METAL=1 for a CPU-only build."
        );
    }
    let sdk = command_stdout(Command::new("xcrun").args(["-sdk", "macosx", "--show-sdk-version"]));
    if !sdk
        .as_deref()
        .is_some_and(|v| version_at_least(v, MACOS_DEPLOYMENT_TARGET_FLOOR))
    {
        panic!(
            "macOS SDK {} is below {MACOS_DEPLOYMENT_TARGET_FLOOR}: MLX would build without its \
             NAX kernels (MLX_METAL_NO_NAX). Select an Xcode with the macOS \
             {MACOS_DEPLOYMENT_TARGET_FLOOR} SDK or newer (`xcode-select`, `SDKROOT`).",
            sdk.as_deref().unwrap_or("<unknown>")
        );
    }
    let metal_version = (|| {
        let mut child = Command::new("xcrun")
            .args(["-sdk", "macosx", "metal", "-E", "-x", "metal", "-P", "-"])
            .arg(format!("-mmacosx-version-min={deployment_target}"))
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .ok()?;
        {
            use std::io::Write;
            child.stdin.take()?.write_all(b"__METAL_VERSION__\n").ok()?;
        }
        let output = child.wait_with_output().ok()?;
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .and_then(|line| line.trim().parse::<u32>().ok())
    })();
    if !metal_version.is_some_and(|version| version >= 400) {
        panic!(
            "Metal language version {metal_version:?} at -mmacosx-version-min={deployment_target} \
             is below 4.0: MLX would build without its NAX kernels (MLX_METAL_NO_NAX)."
        );
    }
}

fn command_stdout(cmd: &mut Command) -> Option<String> {
    let output = cmd.output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// Paths listed in a Make-format dependency file (`-MD -MF`), target excluded.
fn depfile_paths(text: &str) -> Vec<PathBuf> {
    let joined = text.replace("\\\n", " ");
    let body = joined.split_once(": ").map_or("", |(_, deps)| deps);
    let mut paths = Vec::new();
    let mut current = String::new();
    let mut chars = body.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek() == Some(&' ') {
            current.push(' ');
            chars.next();
        } else if c.is_whitespace() {
            if !current.is_empty() {
                paths.push(PathBuf::from(std::mem::take(&mut current)));
            }
        } else {
            current.push(c);
        }
    }
    if !current.is_empty() {
        paths.push(PathBuf::from(current));
    }
    paths
}

fn compile_air(job: &AirJob, toolchain: &str) {
    if air_is_current(job, toolchain) {
        return;
    }
    let depfile = job.air.with_extension("air.d");
    let stamp_path = job.air.with_extension("air.stamp");
    let _ = std::fs::remove_file(&stamp_path);
    let status = Command::new("xcrun")
        .args(["-sdk", "macosx", "metal"])
        .args(&job.args)
        .arg("-c")
        .arg(&job.src)
        .arg("-o")
        .arg(&job.air)
        .arg("-MD")
        .arg("-MF")
        .arg(&depfile)
        .status()
        .expect("Failed to execute xcrun metal");
    if !status.success() {
        panic!(
            "Metal compilation failed for {} ({}): exit code {:?}",
            job.src.display(),
            job.args.join(" "),
            status.code()
        );
    }
    // A missing stamp only costs a recompile next time.
    if let Some(stamp) = std::fs::read_to_string(&depfile)
        .ok()
        .and_then(|text| air_stamp(job, toolchain, &depfile_paths(&text)))
    {
        let _ = std::fs::write(&stamp_path, stamp);
    }
}

/// Dotted-version compare (`26.2` vs `26.0.1`), missing parts read as 0.
fn version_at_least(version: &str, floor: &str) -> bool {
    let parse = |v: &str| -> Vec<u64> { v.split('.').map(|p| p.parse().unwrap_or(0)).collect() };
    let (a, b) = (parse(version), parse(floor));
    for i in 0..a.len().max(b.len()) {
        let (x, y) = (
            a.get(i).copied().unwrap_or(0),
            b.get(i).copied().unwrap_or(0),
        );
        if x != y {
            return x > y;
        }
    }
    true
}

/// Build `<out_dir>/paged_attn.metallib`: the paged-attention kernels
/// (`crates/mlx-paged-attn/metal/`) and the prebuilt bridge kernels: K-quant
/// (`src/metal/kquant/`), segmented SDPA (`src/metal/segmented_sdpa/`) and
/// mixed affine `qmv_wide` (`src/metal/affine_mixed/`).
/// `mlx_paged_dispatch.cpp` resolves it at runtime next to the loaded binary
/// (the package build copies it beside `mlx.metallib`).
///
/// The bridge `.air` files use MLX's own kernel flags (`-fno-fast-math`, no
/// `-O`, no `-std`), which keep their bits equal to MLX's prebuilt kernels and
/// to the JIT builds they replace; the paged-attention flags (`-O3
/// -ffast-math`) would change them.
fn compile_paged_attn_metallib(
    manifest_dir: &Path,
    mlx_dir: &Path,
    out_dir: &Path,
    deployment_target: &str,
) -> PathBuf {
    let metal_src_dir = manifest_dir
        .parent()
        .expect("CARGO_MANIFEST_DIR has a parent")
        .join("mlx-paged-attn")
        .join("metal");
    if !metal_src_dir.exists() {
        panic!(
            "expected paged-attn metal sources at {}",
            metal_src_dir.display()
        );
    }

    println!("cargo:rerun-if-changed={}", metal_src_dir.display());
    let walk = walk_metal_dir(&metal_src_dir);
    for path in &walk {
        println!("cargo:rerun-if-changed={}", path.display());
    }

    let min_os = format!("-mmacosx-version-min={deployment_target}");

    let mut jobs = Vec::new();
    for file in [
        "attention/paged_attention.metal",
        "attention/paged_prefill_attention.metal",
        "cache/reshape_and_cache.metal",
    ] {
        let args = vec![
            "-I".to_string(),
            metal_src_dir.display().to_string(),
            "-O3".to_string(),
            "-ffast-math".to_string(),
            min_os.clone(),
        ];
        jobs.push(AirJob {
            src: metal_src_dir.join(file),
            air: out_dir.join(file.replace('/', "_").replace(".metal", ".air")),
            args,
        });
    }
    // Safe math: the int8 store matches the flat quantizer
    // (`mlx_kv_int8_quantize_rows`, MathMode::Safe) bit for bit; fast math
    // rounds some exact .5 quotients the other way.
    jobs.push(AirJob {
        src: metal_src_dir.join("cache/kv_int8_store.metal"),
        air: out_dir.join("cache_kv_int8_store.air"),
        args: vec![
            "-I".to_string(),
            metal_src_dir.display().to_string(),
            "-O3".to_string(),
            "-fno-fast-math".to_string(),
            min_os.clone(),
        ],
    });

    let bridge_dir = manifest_dir.join("src").join("metal");
    let kquant_jobs = |name: &str| -> Vec<AirJob> {
        (0..3)
            .map(|dtype| {
                let args = vec![
                    "-x".to_string(),
                    "metal".to_string(),
                    "-fno-fast-math".to_string(),
                    format!("-DKQUANT_DTYPE={dtype}"),
                    "-I".to_string(),
                    mlx_dir.display().to_string(),
                    min_os.clone(),
                ];
                AirJob {
                    src: bridge_dir.join("kquant").join(format!("{name}.metal")),
                    air: out_dir.join(format!("{name}_{dtype}.air")),
                    args,
                }
            })
            .collect()
    };
    jobs.extend(kquant_jobs("kquant"));
    jobs.extend(kquant_jobs("kquant_nax"));
    jobs.push(AirJob {
        src: bridge_dir.join("splash_moe/moe.metal"),
        air: out_dir.join("splash_moe.air"),
        args: vec![
            "-x".to_string(),
            "metal".to_string(),
            "-fno-fast-math".to_string(),
            "-I".to_string(),
            mlx_dir.display().to_string(),
            min_os.clone(),
        ],
    });
    jobs.push(AirJob {
        src: bridge_dir.join("mixed_projection/mixed_projection.metal"),
        air: out_dir.join("mixed_projection.air"),
        args: vec![
            "-x".to_string(),
            "metal".to_string(),
            "-fno-fast-math".to_string(),
            "-I".to_string(),
            mlx_dir.display().to_string(),
            min_os.clone(),
        ],
    });
    jobs.push(AirJob {
        src: bridge_dir.join("dflash2_attention/draft_attention.metal"),
        air: out_dir.join("dflash2_attention.air"),
        args: vec![
            "-x".to_string(),
            "metal".to_string(),
            "-fno-fast-math".to_string(),
            "-I".to_string(),
            mlx_dir.display().to_string(),
            min_os.clone(),
        ],
    });
    // Cohere Transcribe 2.0 bidirectional Steel & Steel-NAX FlashAttention (head_dim = 160).
    for (file, air_name) in [
        (
            "cohere_asr/cohere_asr_sdpa_d160.metal",
            "cohere_asr_sdpa_d160.air",
        ),
        (
            "cohere_asr/cohere_asr_sdpa_d160_nax.metal",
            "cohere_asr_sdpa_d160_nax.air",
        ),
    ] {
        jobs.push(AirJob {
            src: bridge_dir.join(file),
            air: out_dir.join(air_name),
            args: vec![
                "-x".to_string(),
                "metal".to_string(),
                "-fno-fast-math".to_string(),
                "-I".to_string(),
                mlx_dir.display().to_string(),
                min_os.clone(),
            ],
        });
    }
    // bfloat16-only M = 8 tensor-op kernels: one compile, no KQUANT_DTYPE.
    jobs.push(AirJob {
        src: bridge_dir.join("kquant").join("kquant_m8_nax.metal"),
        air: out_dir.join("kquant_m8_nax.air"),
        args: vec![
            "-x".to_string(),
            "metal".to_string(),
            "-O3".to_string(),
            "-fno-fast-math".to_string(),
            "-I".to_string(),
            mlx_dir.display().to_string(),
            min_os.clone(),
        ],
    });
    // Standalone Metal 4 Tiled64 prefill GEMM kernels (zero MLX headers):
    // plain BF16 stores (-O3), BF16 residual/SwiGLU/bias/GELU epilogues (-O3
    // with per-helper fp pragmas), and INT8-activation quantizer + GEMM (-O3).
    jobs.push(AirJob {
        src: bridge_dir.join("kquant").join("kquant_prefill_nax.metal"),
        air: out_dir.join("kquant_prefill_nax.air"),
        args: vec![
            "-x".to_string(),
            "metal".to_string(),
            "-std=metal4.0".to_string(),
            "-O3".to_string(),
            min_os.clone(),
        ],
    });
    jobs.push(AirJob {
        src: bridge_dir.join("kquant").join("kquant_prefill_nax.metal"),
        air: out_dir.join("kquant_prefill_nax_ep.air"),
        args: vec![
            "-x".to_string(),
            "metal".to_string(),
            "-std=metal4.0".to_string(),
            "-O3".to_string(),
            "-DKQUANT_PREFILL_EPILOGUES=1".to_string(),
            min_os.clone(),
        ],
    });
    jobs.push(AirJob {
        src: bridge_dir
            .join("kquant")
            .join("kquant_prefill_int8_nax.metal"),
        air: out_dir.join("kquant_prefill_int8_nax.air"),
        args: vec![
            "-x".to_string(),
            "metal".to_string(),
            "-std=metal4.0".to_string(),
            "-O3".to_string(),
            min_os.clone(),
        ],
    });
    jobs.push(AirJob {
        src: bridge_dir.join("kquant").join("kquant_matrix_nax.metal"),
        air: out_dir.join("kquant_matrix_nax.air"),
        args: vec![
            "-x".to_string(),
            "metal".to_string(),
            "-std=metal4.0".to_string(),
            "-O3".to_string(),
            min_os.clone(),
        ],
    });
    // Sparse QSA compares against `-INFINITY` for online softmax & empty split
    // masks, so it must disable fast-math (`-fno-fast-math`) to preserve IEEE
    // infinity semantics.
    jobs.push(AirJob {
        src: bridge_dir.join("qwen4/qwen4_sparse_qsa.metal"),
        air: out_dir.join("qwen4_qwen4_sparse_qsa.air"),
        args: vec![
            "-x".to_string(),
            "metal".to_string(),
            "-std=metal4.0".to_string(),
            "-O3".to_string(),
            "-fno-fast-math".to_string(),
            min_os.clone(),
        ],
    });
    jobs.push(AirJob {
        src: bridge_dir.join("nemochonk/nemochonk_moe.metal"),
        air: out_dir.join("nemochonk_nemochonk_moe.air"),
        args: vec![
            "-x".to_string(),
            "metal".to_string(),
            "-std=metal4.0".to_string(),
            "-O3".to_string(),
            "-fno-fast-math".to_string(),
            min_os.clone(),
        ],
    });
    for file in [
        "qwen4/qwen4_dense_int8_nax.metal",
        "qwen4/qwen4_tiled64_linear.metal",
        "qwen4/qwen4_moe_prefill.metal",
        "qwen_image/qwen_image_nax.metal",
        "qwen_image/qwen_image_sdpa_nax.metal",
        "qwen_image/qwen_image_vae_nax.metal",
        "nemochonk/nemochonk_moe_prefill.metal",
    ] {
        jobs.push(AirJob {
            src: bridge_dir.join(file),
            air: out_dir.join(file.replace('/', "_").replace(".metal", ".air")),
            args: vec![
                "-x".to_string(),
                "metal".to_string(),
                "-std=metal4.0".to_string(),
                "-O3".to_string(),
                min_os.clone(),
            ],
        });
    }
    // Universal non-NAX simdgroup_matrix Q8_0 GEMM for Qwen-Image-2.1 (M1-M5):
    // compiled with `-O3` for peak throughput while `qwen_image_ops.metal` stays
    // `-fno-fast-math` for bit-exact norm/RoPE/quantize.
    jobs.push(AirJob {
        src: bridge_dir.join("qwen_image/qwen_image_q8_simd.metal"),
        air: out_dir.join("qwen_image_qwen_image_q8_simd.air"),
        args: vec![
            "-x".to_string(),
            "metal".to_string(),
            "-O3".to_string(),
            min_os.clone(),
        ],
    });
    // Self-contained sources (no MLX headers), with the same flags. The
    // tensor-op verify kernel includes MetalPerformancePrimitives from the
    // SDK; `assert_nax_buildable` has already checked the deployment target.
    for file in [
        "segmented_sdpa/sdpa_segmented.metal",
        "segmented_sdpa/sdpa_segmented_nax.metal",
        "affine_mixed/affine_qmv_wide_mixed.metal",
        "gguf_repack/gguf_repack.metal",
        "sampling/dflash2_rows.metal",
        "inkling2/inkling2_ops.metal",
        "inkling2/inkling2_moe.metal",
        "qwen4/qwen4_dense_nax.metal",
        "qwen4/qwen4_moe.metal",
        "qwen4/gdn_verify_batch.metal",
        "qwen4/paged_qsa_attention.metal",
        "qwen4/paged_indexer.metal",
        "qwen4/qwen4_decode_ops.metal",
        "qwen4/qwen4_lm_head.metal",
        "qwen4/qwen4_ple.metal",
        "qwen4/qwen4_gdn_prefill.metal",
        "cohere_asr/cohere_asr_ops.metal",
        "cohere_asr/cohere_asr_decode.metal",
        "qwen_image/qwen_image_ops.metal",
        "nemochonk/nemochonk_wide_residual.metal",
        "nemochonk/nemochonk_gdp.metal",
        "nemochonk/nemochonk_dsa.metal",
        "nemochonk/nemochonk_quant_lm_head.metal",
    ] {
        let mut args = vec!["-x".to_string(), "metal".to_string()];
        if file.starts_with("qwen4/") || file == "sampling/dflash2_rows.metal" {
            args.push("-O3".to_string());
        }
        args.push("-fno-fast-math".to_string());
        args.push(min_os.clone());
        jobs.push(AirJob {
            src: bridge_dir.join(file),
            air: out_dir.join(file.replace('/', "_").replace(".metal", ".air")),
            args,
        });
    }
    // Splash's GGUF decode kernels on its MDGG0001 planes: jobs and flags from splash_gguf/metal_flags.txt.
    let (splash_jobs, test_jobs) =
        splash_gguf_jobs(&bridge_dir.join("splash_gguf"), mlx_dir, out_dir, &min_os);
    jobs.extend(splash_jobs);

    let toolchain = [
        command_stdout(Command::new("xcrun").args(["-sdk", "macosx", "metal", "--version"])),
        command_stdout(Command::new("xcrun").args(["-sdk", "macosx", "--show-sdk-path"])),
        command_stdout(Command::new("xcrun").args(["-sdk", "macosx", "--show-sdk-version"])),
    ]
    .map(|part| part.unwrap_or_default())
    .join(" | ")
    .replace('\n', " ");
    std::thread::scope(|scope| {
        for job in jobs.iter().chain(&test_jobs) {
            let toolchain = &toolchain;
            scope.spawn(move || compile_air(job, toolchain));
        }
    });

    let metallib_path = out_dir.join("paged_attn.metallib");
    link_metallib(&jobs, &metallib_path);
    // Test binaries load it through mlx_sys::GGUF_PLANES_TEST_METALLIB; the package build never copies it.
    link_metallib(&test_jobs, &out_dir.join("gguf_planes_test.metallib"));

    metallib_path
}

fn link_metallib(jobs: &[AirJob], path: &Path) {
    let mut link_cmd = Command::new("xcrun");
    link_cmd.args(["-sdk", "macosx", "metallib"]);
    for job in jobs {
        link_cmd.arg(&job.air);
    }
    link_cmd.arg("-o").arg(path);
    let status = link_cmd.status().expect("Failed to execute xcrun metallib");
    if !status.success() {
        panic!(
            "{} linking failed: exit code {:?}",
            path.display(),
            status.code()
        );
    }
}

/// The `.air` jobs of `splash_gguf/metal_flags.txt`: those of the shipped
/// `paged_attn.metallib`, then those of the test-only `gguf_planes_test.metallib`.
fn splash_gguf_jobs(
    splash_gguf: &Path,
    mlx_dir: &Path,
    out_dir: &Path,
    min_os: &str,
) -> (Vec<AirJob>, Vec<AirJob>) {
    let flags_path = splash_gguf.join("metal_flags.txt");
    println!("cargo:rerun-if-changed={}", flags_path.display());
    let text = read_build_source(&flags_path).unwrap_or_else(|error| panic!("{error}"));
    let (mut shipped, mut test) = (Vec::new(), Vec::new());
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut words = line.split_whitespace();
        let (Some(library), Some(air), Some(src)) = (words.next(), words.next(), words.next())
        else {
            panic!(
                "{}: `{line}` needs <library> <air> <source>",
                flags_path.display()
            );
        };
        let mut args = vec!["-x".to_string(), "metal".to_string()];
        for word in words {
            match word {
                "@splash" => args.extend(["-I".to_string(), splash_gguf.display().to_string()]),
                "@mlx" => args.extend(["-I".to_string(), mlx_dir.display().to_string()]),
                flag => args.push(flag.to_string()),
            }
        }
        args.push(min_os.to_string());
        let job = AirJob {
            src: splash_gguf.join(src),
            air: out_dir.join(air),
            args,
        };
        match library {
            "paged_attn" => shipped.push(job),
            "gguf_planes_test" => test.push(job),
            other => panic!("{}: unknown library `{other}`", flags_path.display()),
        }
    }
    if shipped.is_empty() || test.is_empty() {
        panic!(
            "{} names no paged_attn or no gguf_planes_test job",
            flags_path.display()
        );
    }
    (shipped, test)
}

/// Walk ancestors of `start` looking for a directory whose final name
/// equals `name`. Returns the matching ancestor's path, or `None`.
fn find_ancestor_with_name(start: &Path, name: &str) -> Option<PathBuf> {
    for ancestor in start.ancestors() {
        if ancestor
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .as_deref()
            == Some(name)
        {
            return Some(ancestor.to_path_buf());
        }
    }
    None
}

fn walk_metal_dir(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                out.extend(walk_metal_dir(&p));
            } else if let Some(ext) = p.extension()
                && (ext == "metal" || ext == "h")
            {
                out.push(p);
            }
        }
    }
    out
}

fn add_link_search(path: &Path) {
    if path.exists() {
        println!("cargo:rustc-link-search=native={}", path.display());
    }
}

fn resolve_build_tool(env_key: &str, candidates: &[&str]) -> String {
    if let Ok(value) = env::var(env_key)
        && !value.is_empty()
    {
        return value;
    }

    let path_dirs = env::var_os("PATH")
        .map(|path| env::split_paths(&path).collect::<Vec<_>>())
        .unwrap_or_default();

    for candidate in candidates {
        let candidate_path = Path::new(candidate);
        if candidate_path.is_absolute() && candidate_path.exists() {
            return candidate.to_string();
        }
        for dir in &path_dirs {
            let path = dir.join(candidate);
            if path.exists() {
                return path.to_string_lossy().to_string();
            }
        }
    }

    candidates
        .first()
        .expect("resolve_build_tool requires at least one candidate")
        .to_string()
}

fn xcrun_find(tool: &str) -> Option<String> {
    let output = Command::new("xcrun").args(["--find", tool]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8(output.stdout).ok()?;
    let path = path.trim();
    (!path.is_empty()).then(|| path.to_string())
}

/// `CXX`, else the Xcode toolchain's clang++, else whatever `clang++` is on PATH.
fn macos_cxx_compiler() -> String {
    let default = xcrun_find("clang++").unwrap_or_else(|| "clang++".to_string());
    resolve_build_tool("CXX", &[default.as_str(), "/usr/bin/clang++", "clang++"])
}

/// Rust links with -nodefaultlibs. Clang 21's availability checks use
/// __isPlatformVersionAtLeast from compiler-rt, which the C++ driver
/// normally supplies automatically. Carry that runtime explicitly so
/// native tests and addons targeting older macOS versions both link.
/// Needed whether libmlx.a was built here or downloaded: the symbol is
/// referenced from MLX's own objects.
fn link_clang_runtime(cxx_compiler: &str) {
    if let Ok(runtime) = Command::new(cxx_compiler)
        .arg("-print-file-name=libclang_rt.osx.a")
        .output()
        && runtime.status.success()
    {
        let path = PathBuf::from(String::from_utf8_lossy(&runtime.stdout).trim());
        if path.is_absolute()
            && path.is_file()
            && let Some(parent) = path.parent()
        {
            println!("cargo:rustc-link-search=native={}", parent.display());
            println!("cargo:rustc-link-lib=static=clang_rt.osx");
        }
    }
}

// =============================================================================
// Prebuilt MLX
// =============================================================================
//
// The MLX cmake build (static lib + headers + mlx.metallib) takes
// ~10 minutes per cargo profile and changes only when the submodule pin
// moves. `mlx-prebuilt.json` pins a GitHub Release holding that build output
// for the current pin; when the checked-out submodule matches the pin, the
// artifact is downloaded once per machine (into a cache shared across
// profiles) instead of rebuilt. Only MLX itself is prebuilt: the bridge
// (`libmlx_ffi.a`), its preambles and `paged_attn.metallib` change often,
// build in seconds, and stay source-built. docs/mlx-fork.md "Prebuilt MLX".

const PREBUILT_PIN_FILE: &str = "mlx-prebuilt.json";
const PREBUILT_MARKER: &str = ".release-tag";

/// Where the MLX static library, headers and `mlx.metallib` come from.
enum MlxSource {
    /// `cmake::Config::build()` of the submodule. `export`: also write the
    /// prebuilt artifact set there (`MLX_PREBUILT_EXPORT`).
    Source {
        reason: String,
        export: Option<PathBuf>,
    },
    /// An unpacked artifact: the target's MLX library, `include/`, and (on
    /// Metal targets) `lib/mlx.metallib`.
    Prebuilt { dir: PathBuf, label: String },
}

/// The part of `mlx-prebuilt.json` this build needs. Parsed by string
/// search (the file is flat and its values are plain hex/paths) so the
/// build script does not pull in a JSON crate.
struct PrebuiltPin {
    repo: String,
    mlx_commit: String,
    release_tag: String,
    asset_file: Option<String>,
    asset_sha256: Option<String>,
}

/// The string value of the first `"key": "value"` at or after `from`.
fn json_string_after(text: &str, key: &str, from: usize) -> Option<String> {
    let needle = format!("\"{key}\"");
    let key_at = from + text.get(from..)?.find(&needle)?;
    let rest = text[key_at + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn parse_prebuilt_pin(text: &str, triple: &str) -> Option<PrebuiltPin> {
    let repo = json_string_after(text, "repo", 0)?;
    let mlx_commit = json_string_after(text, "mlx_commit", 0)?;
    let mut release_tag = json_string_after(text, "release_tag", 0)?;
    let mut asset_file = None;
    let mut asset_sha256 = None;
    if let Some(assets_at) = text.find("\"assets\"")
        && let Some(triple_at) = text[assets_at..]
            .find(&format!("\"{triple}\""))
            .map(|at| assets_at + at)
    {
        // The asset object ends at its closing brace; keys past it belong
        // to the next triple.
        let object_end = text[triple_at..]
            .find('}')
            .map_or(text.len(), |at| triple_at + at);
        let object = &text[..object_end];
        asset_file = json_string_after(object, "file", triple_at);
        asset_sha256 = json_string_after(object, "sha256", triple_at);
        // Different backends can have different build keys and therefore
        // different immutable releases. The root tag remains the default.
        if let Some(asset_tag) = json_string_after(object, "release_tag", triple_at) {
            release_tag = asset_tag;
        }
    }
    Some(PrebuiltPin {
        repo,
        mlx_commit,
        release_tag,
        asset_file,
        asset_sha256,
    })
}

fn env_non_empty(key: &str) -> Option<String> {
    env::var(key).ok().filter(|v| !v.is_empty())
}

/// Root of the download/unpack cache. Shared across cargo profiles on
/// purpose: one download per machine. `packages/core/metallib-select.ts`
/// (`resolvePrebuiltMetallibPath`) mirrors this rule and must stay in step.
fn prebuilt_cache_root(manifest_dir: &Path) -> PathBuf {
    if let Some(dir) = env_non_empty("MLX_PREBUILT_CACHE_DIR") {
        return PathBuf::from(dir);
    }
    for key in ["CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR"] {
        if let Some(dir) = env_non_empty(key) {
            return PathBuf::from(dir).join("mlx-prebuilt");
        }
    }
    manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("CARGO_MANIFEST_DIR is <repo>/crates/mlx-sys")
        .join("target")
        .join("mlx-prebuilt")
}

/// `mlx-prebuilt-<mlx sha12>-<build key8>`. The release is keyed by every
/// input that shapes the artifact: the submodule commit and the build key
/// (`prebuilt_build_key`). Changing a portable cmake define or a file under
/// `cmake/` without moving the submodule therefore names a NEW release, and a
/// pin that still names the old one falls back to the source build instead of
/// linking an artifact built from other inputs.
fn release_tag_for(commit: &str, build_key: &str) -> String {
    format!(
        "mlx-prebuilt-{}-{}",
        &commit[..commit.len().min(12)],
        &build_key[..build_key.len().min(8)]
    )
}

/// The cmake defines that are the same on every machine for a given target
/// (no compiler paths, no SDK root, no OUT_DIR). `build_mlx_from_source`
/// starts from this list, and `prebuilt_build_key` hashes it, so the two
/// cannot drift apart.
fn portable_cmake_defines(
    build_metal: bool,
    target_os: &str,
    target_arch: &str,
    deployment_target: Option<&str>,
) -> Vec<(String, String)> {
    let mut defines: Vec<(String, String)> = Vec::new();
    let mut define = |key: &str, value: &str| defines.push((key.to_string(), value.to_string()));
    // A stale macOS CMakeCache.txt may still name the deleted
    // metal-residency/overlay.cmake. Keep the existing empty define so the
    // macOS prebuilt build key stays unchanged.
    if target_os == "macos" {
        define("CMAKE_PROJECT_INCLUDE", "");
    }
    define("MLX_BUILD_TESTS", "OFF");
    define("MLX_BUILD_EXAMPLES", "OFF");
    define("MLX_BUILD_BENCHMARKS", "OFF");
    define("MLX_BUILD_PYTHON_BINDINGS", "OFF");
    define("BUILD_SHARED_LIBS", "OFF");
    define("MLX_BUILD_METAL", if build_metal { "ON" } else { "OFF" });
    // `CMAKE_OSX_ARCHITECTURES` is an Apple-only knob; setting it on Linux
    // confuses the GCC/CUDA toolchain. Only emit it on macOS.
    if target_os == "macos" {
        // napi-rs invokes Cargo with an explicit Darwin target even when that
        // target is the native Apple-silicon host. Some CMake launches then
        // retain an x86_64 host processor while honoring the arm64 compiler
        // flags, and upstream MLX rejects the configure before it can inspect
        // CMAKE_OSX_ARCHITECTURES. Pin both views of the target architecture.
        let arch = if target_arch == "aarch64" {
            "arm64"
        } else {
            "x86_64"
        };
        define("CMAKE_SYSTEM_NAME", "Darwin");
        define("CMAKE_SYSTEM_PROCESSOR", arch);
        define("CMAKE_OSX_ARCHITECTURES", arch);
        // A -D define overrides a stale CMAKE_OSX_DEPLOYMENT_TARGET already
        // recorded in CMakeCache.txt (e.g. a CI-restored cargo cache), which
        // the environment variable alone cannot.
        if let Some(deployment_target) = deployment_target {
            define("CMAKE_OSX_DEPLOYMENT_TARGET", deployment_target);
        }
    } else if matches!(target_os, "linux" | "windows") {
        // The MLX submodule's CMake auto-detects the GPU
        // architecture, but on a GPU-less / headless configure host the
        // detection query is empty and FATALs. Pass the arch explicitly for
        // determinism (`121a` is what MLX auto-detected on the GB10 host;
        // override via MLX_CUDA_ARCHITECTURES). Release build type so the
        // benchmark numbers are not skewed by an unoptimized default.
        //
        // `switch-exhaustiveness.cmake` is deliberately not applied here: it
        // rewrites the composed flags with `-Wno-everything`, which only
        // clang understands, and nvcc drives host compilation through GCC.
        // A `switch` over QuantizationMode that misses an enumerator is
        // therefore a build error on macOS only. CUDA sources are compiled
        // nowhere else in CI, so any such switch has to be walked by hand.
        let cuda_archs = env::var("MLX_CUDA_ARCHITECTURES").unwrap_or_else(|_| "121a".into());
        define("MLX_BUILD_CUDA", "ON");
        define("MLX_BUILD_METAL", "OFF");
        define("MLX_BUILD_CPU", "ON");
        define("MLX_CUDA_ARCHITECTURES", &cuda_archs);
        define("CMAKE_BUILD_TYPE", "Release");
        if target_os == "windows" {
            define("CMAKE_CUDA_RUNTIME_LIBRARY", "Shared");
            define("CMAKE_CUDA_ARCHITECTURES", &cuda_archs);
            // Delay-loaded CUDA/cuDNN DLLs ship beside the addon, not at the
            // toolkit's absolute build-machine paths.
            define("MLX_CUDA_BIN_DIR", ".");
            define("MLX_CUDNN_BIN_DIR", ".");
            // MLX #5003 only sets CMAKE_INSTALL_BINDIR="." when Python bindings
            // are ON, otherwise installing openblas.dll into bin/. Pin it back
            // to the install root so export_prebuilt and windows-runtime-select.ts
            // keep finding <dst>/openblas.dll.
            define("CMAKE_INSTALL_BINDIR", ".");
            // CUTLASS 4.4 fails to parse with MSVC's strict mode in C++20.
            // https://github.com/NVIDIA/cutlass/issues/3065
            define("CMAKE_CUDA_FLAGS", "-Xcompiler=/permissive,/EHsc");
        } else if target_os == "linux" {
            define("CMAKE_CUDA_RUNTIME_LIBRARY", "Shared");
            define("CMAKE_CUDA_ARCHITECTURES", &cuda_archs);
            define("CMAKE_INSTALL_LIBDIR", "lib");
            // If system `libnccl-dev` is installed, `find_package(NCCL)`
            // auto-compiles `nccl.cpp` into static `libmlx.a`, causing
            // unresolved `nccl*` symbols when `build.rs` does not link `nccl`.
            define("CMAKE_DISABLE_FIND_PACKAGE_NCCL", "ON");
        }
    }
    defines
}

/// Revision of the artifact-shaping logic that is NOT captured by the
/// portable defines or `cmake/`: the macOS toolchain selection and
/// `-isysroot` flags in `build_mlx_from_source`, and the export layout in
/// `export_prebuilt`. Those use host-specific paths, so they cannot be
/// hashed into the key directly. BUMP THIS when changing any of them, or
/// the workflow computes the existing immutable tag and keeps the old asset.
const PREBUILT_BUILD_KEY_REVISION: u32 = 2;

/// sha256 over the portable cmake defines, every file under
/// `crates/mlx-sys/cmake/`, and `PREBUILT_BUILD_KEY_REVISION`. Together with
/// the submodule commit this is everything that decides the artifact's bytes,
/// up to the toolchain.
///
/// `cmake/` text files are hashed with CRLF normalized to LF so Windows
/// checkouts with `core.autocrlf=true` compute the same key as LF checkouts
/// (moving Windows from `e0cab3ee` to `5db20dc6` without affecting macOS
/// `3d951e0b`).
fn prebuilt_build_key(manifest_dir: &Path, defines: &[(String, String)]) -> io::Result<String> {
    let mut canonical = format!("revision={PREBUILT_BUILD_KEY_REVISION}\n");
    for (key, value) in defines {
        canonical.push_str(&format!("-D{key}={value}\n"));
    }
    // Recursive, like the workflow's `cmake/**` trigger: a new include under
    // a subdirectory must move the key, or the publisher keeps the old asset.
    let mut files = Vec::new();
    walk_files(&manifest_dir.join("cmake"), &mut files)?;
    let mut rel_files: Vec<(String, PathBuf)> = files
        .into_iter()
        .map(|file| {
            let rel = file
                .strip_prefix(manifest_dir)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            (rel, file)
        })
        .collect();
    rel_files.sort_by(|a, b| a.0.cmp(&b.0));
    for (rel, file) in rel_files {
        canonical.push_str(&format!("{rel}={}\n", sha256_text_file_lf(&file)?));
    }
    sha256_bytes(canonical.as_bytes())
}

fn sha256_bytes(bytes: &[u8]) -> io::Result<String> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = env::temp_dir().join(format!(
        "mlx-prebuilt-sha256-{}-{seq}.tmp",
        std::process::id()
    ));
    std::fs::write(&tmp, bytes)?;
    let key = sha256_file(&tmp);
    let _ = std::fs::remove_file(&tmp);
    key
}

fn sha256_text_file_lf(path: &Path) -> io::Result<String> {
    let bytes = std::fs::read(path)?;
    if bytes.windows(2).any(|w| w == b"\r\n") {
        let mut normalized = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'\r' && bytes.get(i + 1) == Some(&b'\n') {
                normalized.push(b'\n');
                i += 2;
            } else {
                normalized.push(bytes[i]);
                i += 1;
            }
        }
        sha256_bytes(&normalized)
    } else {
        sha256_file(path)
    }
}

fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            walk_files(&path, out)?;
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

/// `(HEAD sha, dirty)` of the submodule checkout, or the git error.
fn submodule_state(mlx_dir: &Path) -> Result<(String, bool), String> {
    let head = command_stdout(
        Command::new("git")
            .args(["-C"])
            .arg(mlx_dir)
            .args(["rev-parse", "HEAD"]),
    )
    .ok_or_else(|| "git rev-parse HEAD failed (not a git checkout?)".to_string())?;
    let status = command_stdout(Command::new("git").args(["-C"]).arg(mlx_dir).args([
        "status",
        "--porcelain",
        "--untracked-files=no",
    ]))
    .ok_or_else(|| "git status failed".to_string())?;
    Ok((head, !status.is_empty()))
}

fn windows_powershell_output(
    args: &[&str],
    env_pair: Option<(&str, &Path)>,
) -> io::Result<std::process::Output> {
    let run = |program: &str| {
        let mut cmd = Command::new(program);
        cmd.args(args);
        if let Some((key, value)) = env_pair {
            cmd.env(key, value);
        }
        cmd.output()
    };
    match run("pwsh") {
        Err(error) if error.kind() == io::ErrorKind::NotFound => run("powershell"),
        other => other,
    }
}

fn tar_command() -> PathBuf {
    if cfg!(target_os = "windows")
        && let Some(system_root) = env_non_empty("SystemRoot").or_else(|| env_non_empty("WINDIR"))
    {
        let system_tar = PathBuf::from(system_root).join("System32").join("tar.exe");
        if system_tar.is_file() {
            return system_tar;
        }
    }
    PathBuf::from("tar")
}

fn sha256_file(path: &Path) -> io::Result<String> {
    // The host tools avoid a hashing build-dependency: `shasum` ships with
    // macOS, `sha256sum` with coreutils on Linux, and Get-FileHash with Windows.
    let output = if cfg!(target_os = "macos") {
        Command::new("shasum")
            .args(["-a", "256"])
            .arg(path)
            .output()
    } else if cfg!(target_os = "windows") {
        windows_powershell_output(
            &[
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "(Get-FileHash -Algorithm SHA256 -LiteralPath $env:MLX_PREBUILT_HASH_PATH).Hash",
            ],
            Some(("MLX_PREBUILT_HASH_PATH", path)),
        )
    } else {
        Command::new("sha256sum").arg(path).output()
    }?;
    if !output.status.success() {
        return Err(io::Error::other(format!(
            "sha256 of {} failed: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .next()
        .map(str::to_ascii_lowercase)
        .ok_or_else(|| io::Error::other("empty sha256 output"))
}

fn marker_content(release_tag: &str, sha256: &str) -> String {
    format!("{release_tag}\nsha256:{sha256}\n")
}

const LINUX_CUDA_INCLUDE_DIRS: &[&str] = &["cccl", "cute", "cutlass"];

fn is_linux_triple(triple: &str) -> bool {
    triple.contains("-linux-")
}

fn prebuilt_mlx_library(triple: &str) -> &'static str {
    if triple.ends_with("-pc-windows-msvc") {
        "mlx.lib"
    } else {
        "libmlx.a"
    }
}

fn windows_prebuilt_layout_complete(dir: &Path) -> bool {
    dir.join("lib").join("openblas.lib").is_file()
        && dir.join("openblas.dll").is_file()
        && ["fmt", "cccl", "cute", "cutlass"]
            .into_iter()
            .all(|subdir| dir.join("include").join(subdir).is_dir())
}

/// The files every consumer path reads; a cache dir missing one of them is
/// treated as absent rather than discovered at link time.
fn prebuilt_layout_complete(dir: &Path, triple: &str) -> bool {
    let windows = triple.ends_with("-pc-windows-msvc");
    let linux = is_linux_triple(triple);
    let include_dir = dir.join("include");
    let target_files = if windows {
        windows_prebuilt_layout_complete(dir)
    } else if linux {
        include_dir.join("fmt").is_dir()
            && LINUX_CUDA_INCLUDE_DIRS
                .iter()
                .all(|subdir| include_dir.join(subdir).is_dir())
    } else {
        dir.join("lib").join("mlx.metallib").is_file()
    };
    dir.join("lib").join(prebuilt_mlx_library(triple)).is_file()
        && include_dir.join("mlx").is_dir()
        && target_files
}

/// A complete unpack of the pinned artifact: marker (tag + digest) matches
/// and the layout is there. The marker is written last, so a partial
/// unpack never passes.
fn prebuilt_unpack_is_current(dir: &Path, triple: &str, release_tag: &str, sha256: &str) -> bool {
    std::fs::read_to_string(dir.join(PREBUILT_MARKER))
        .is_ok_and(|text| text.trim() == marker_content(release_tag, sha256).trim())
        && prebuilt_layout_complete(dir, triple)
}

fn curl_download(url: &str, dest: &Path, token: Option<&str>) -> Result<(), String> {
    let mut cmd = Command::new("curl");
    // `-L` follows the redirect to objects.githubusercontent.com; curl drops
    // the Authorization header across hosts by default, which is wanted.
    cmd.args(["-fsSL", "--retry", "3", "-o"]).arg(dest);
    if let Some(token) = token {
        cmd.arg("-H").arg(format!("Authorization: Bearer {token}"));
    }
    let output = cmd
        .arg(url)
        .output()
        .map_err(|e| format!("cannot run curl: {e}"))?;
    if output.status.success() {
        Ok(())
    } else {
        Err(format!(
            "curl exit {:?}: {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr).trim()
        ))
    }
}

/// Download, verify and unpack the pinned artifact into `unpack_dir`.
/// `Err` = the download itself failed (the caller falls back to source);
/// a digest mismatch panics instead: the pin or the asset is wrong and a
/// silent rebuild would hide that.
fn fetch_prebuilt(
    pin: &PrebuiltPin,
    asset_file: &str,
    sha256: &str,
    unpack_dir: &Path,
    triple: &str,
) -> Result<(), String> {
    let parent = unpack_dir
        .parent()
        .expect("unpack dir is <cache>/<tag>/<triple>");
    std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    let url = format!(
        "https://github.com/{}/releases/download/{}/{}",
        pin.repo, pin.release_tag, asset_file
    );
    let archive = parent.join(format!(".{asset_file}.part-{}", std::process::id()));
    let _ = std::fs::remove_file(&archive);
    // A token only avoids rate limiting on CI (public release assets need
    // none); if GitHub rejects the token form, the anonymous form still
    // has to be tried before giving up on the download.
    let token = env_non_empty("GITHUB_TOKEN").or_else(|| env_non_empty("GH_TOKEN"));
    let result = match token.as_deref() {
        Some(token) => curl_download(&url, &archive, Some(token))
            .or_else(|_| curl_download(&url, &archive, None)),
        None => curl_download(&url, &archive, None),
    };
    if let Err(error) = result {
        let _ = std::fs::remove_file(&archive);
        return Err(format!("download of {url} failed: {error}"));
    }

    let actual = sha256_file(&archive).map_err(|e| e.to_string())?;
    if actual != sha256.to_ascii_lowercase() {
        let _ = std::fs::remove_file(&archive);
        panic!(
            "mlx-sys: sha256 mismatch for {url}: pinned {sha256}, downloaded {actual}. The asset was \
             replaced or the pin in {PREBUILT_PIN_FILE} is wrong; refusing to use it. Set \
             MLX_PREBUILT=0 to build MLX from source meanwhile."
        );
    }

    let tmp = parent.join(format!(".unpack-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
    let status = Command::new(tar_command())
        .arg("-xzf")
        .arg(&archive)
        .arg("-C")
        .arg(&tmp)
        .status()
        .map_err(|e| format!("cannot run tar: {e}"))?;
    let _ = std::fs::remove_file(&archive);
    if !status.success() {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(format!("tar -xzf of {asset_file} failed: {status}"));
    }
    if !prebuilt_layout_complete(&tmp, triple) {
        let _ = std::fs::remove_dir_all(&tmp);
        let expected = if triple.ends_with("-pc-windows-msvc") {
            "openblas.dll, lib/mlx.lib, lib/openblas.lib, include/mlx, include/fmt, include/{cccl,cute,cutlass}"
        } else if is_linux_triple(triple) {
            "lib/libmlx.a, include/mlx, include/fmt, include/cccl, include/cute, include/cutlass"
        } else {
            "lib/libmlx.a, lib/mlx.metallib, include/mlx"
        };
        panic!(
            "mlx-sys: {url} does not have the prebuilt layout ({expected}); the release asset is \
             malformed."
        );
    }
    // Another cargo (other target dir, same cache) may have finished first.
    if prebuilt_unpack_is_current(unpack_dir, triple, &pin.release_tag, sha256) {
        let _ = std::fs::remove_dir_all(&tmp);
        return Ok(());
    }
    // Move a stale unpack aside with a rename instead of deleting it in
    // place, so a concurrent reader never sees a half-removed dir and the
    // final rename cannot fail on "directory not empty".
    let stale = parent.join(format!(".stale-{}", std::process::id()));
    if unpack_dir.exists() {
        std::fs::rename(unpack_dir, &stale).map_err(|e| {
            format!(
                "rename {} -> {}: {e}",
                unpack_dir.display(),
                stale.display()
            )
        })?;
    }
    std::fs::rename(&tmp, unpack_dir)
        .map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), unpack_dir.display()))?;
    let _ = std::fs::remove_dir_all(&stale);
    std::fs::write(
        unpack_dir.join(PREBUILT_MARKER),
        marker_content(&pin.release_tag, sha256),
    )
    .map_err(|e| format!("write marker: {e}"))?;
    Ok(())
}

/// A field of an unpacked artifact's `manifest.json`.
fn prebuilt_manifest_field(dir: &Path, key: &str) -> Option<String> {
    let text = std::fs::read_to_string(dir.join("manifest.json")).ok()?;
    json_string_after(&text, key, 0)
}

fn prebuilt_manifest_deployment_target(dir: &Path) -> Option<String> {
    prebuilt_manifest_field(dir, "deployment_target")
}

/// Decide between the prebuilt artifact and the source build. Every knob
/// is a `rerun-if-env-changed` so flipping one re-runs this script.
fn resolve_mlx_source(
    manifest_dir: &Path,
    mlx_dir: &Path,
    triple: &str,
    build_metal: bool,
    deployment_target: Option<&str>,
) -> MlxSource {
    for key in [
        "MLX_PREBUILT",
        "MLX_PREBUILT_DIR",
        "MLX_PREBUILT_EXPORT",
        "MLX_PREBUILT_PROBE",
        "MLX_PREBUILT_CACHE_DIR",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    println!("cargo:rerun-if-changed={PREBUILT_PIN_FILE}");
    let source = |reason: &str| MlxSource::Source {
        reason: reason.to_string(),
        export: None,
    };

    if let Some(dir) = env_non_empty("MLX_PREBUILT_EXPORT") {
        return MlxSource::Source {
            reason: "MLX_PREBUILT_EXPORT is set".to_string(),
            export: Some(PathBuf::from(dir)),
        };
    }
    // The kill switch beats a stale MLX_PREBUILT_DIR left in the environment.
    if env::var("MLX_PREBUILT").is_ok_and(|v| v == "0") {
        return source("MLX_PREBUILT=0");
    }
    if let Some(dir) = env_non_empty("MLX_PREBUILT_DIR") {
        let dir = PathBuf::from(dir);
        let mlx_library = prebuilt_mlx_library(triple);
        if !dir.join("lib").join(mlx_library).is_file() || !dir.join("include").join("mlx").is_dir()
        {
            panic!(
                "mlx-sys: MLX_PREBUILT_DIR={} has no lib/{mlx_library} or include/mlx; expected an \
                 unpacked prebuilt MLX artifact (lib/, include/, manifest.json).",
                dir.display()
            );
        }
        if triple.ends_with("-pc-windows-msvc") && !windows_prebuilt_layout_complete(&dir) {
            panic!(
                "mlx-sys: MLX_PREBUILT_DIR={} is missing required Windows CUDA prebuilt files \
                 (openblas.dll, lib/openblas.lib, include/fmt, include/{{cccl,cute,cutlass}}); \
                 expected a complete Windows CUDA prebuilt MLX artifact.",
                dir.display()
            );
        }
        if is_linux_triple(triple) {
            let include_dir = dir.join("include");
            let missing: Vec<&str> = ["fmt", "cccl", "cute", "cutlass"]
                .into_iter()
                .filter(|subdir| !include_dir.join(subdir).is_dir())
                .collect();
            if !missing.is_empty() {
                panic!(
                    "mlx-sys: MLX_PREBUILT_DIR={} is missing include/{{{}}}; expected a complete \
                     Linux CUDA prebuilt MLX artifact (lib/libmlx.a, include/mlx, include/fmt, \
                     include/cccl, include/cute, include/cutlass).",
                    dir.display(),
                    missing.join(", "),
                );
            }
        }
        if build_metal && let Some(arch) = triple.strip_suffix("-apple-darwin") {
            // Direct fork commits extend CommandEncoder's layout and API. An
            // explicit directory must not bypass their ABI identity.
            let (head, dirty) = submodule_state(mlx_dir).unwrap_or_else(|error| {
                panic!("mlx-sys: cannot validate explicit Metal prebuilt: {error}")
            });
            assert!(
                !dirty,
                "mlx-sys: cannot validate MLX_PREBUILT_DIR against a modified MLX submodule; \
                 use MLX_PREBUILT=0 to build the current source"
            );
            let defines = portable_cmake_defines(true, "macos", arch, deployment_target);
            let key = prebuilt_build_key(manifest_dir, &defines).unwrap_or_else(|error| {
                panic!("mlx-sys: cannot validate explicit Metal prebuilt build inputs: {error}")
            });
            for (field, wanted) in [
                ("mlx_commit", head.as_str()),
                ("triple", triple),
                ("build_key", key.as_str()),
            ] {
                let recorded = prebuilt_manifest_field(&dir, field);
                assert!(
                    recorded.as_deref() == Some(wanted),
                    "mlx-sys: MLX_PREBUILT_DIR={} records {field} {:?}, expected {wanted}; \
                     its Metal encoder ABI cannot be verified against this checkout. \
                     Use MLX_PREBUILT=0 or export a matching artifact with MLX_PREBUILT_EXPORT",
                    dir.display(),
                    recorded,
                );
            }
        }
        if let (Some(recorded), Some(wanted)) =
            (prebuilt_manifest_deployment_target(&dir), deployment_target)
            && recorded != wanted
        {
            println!(
                "cargo:warning=mlx-sys: MLX_PREBUILT_DIR was built for macOS deployment target \
                 {recorded}, this build targets {wanted}"
            );
        }
        let label = prebuilt_manifest_field(&dir, "release_tag")
            .unwrap_or_else(|| "<no manifest.json>".to_string());
        return MlxSource::Prebuilt {
            label: format!("{label} (MLX_PREBUILT_DIR)"),
            dir,
        };
    }
    let (prebuilt_os, prebuilt_arch) = match triple {
        "aarch64-apple-darwin" if build_metal => {
            if deployment_target.is_none() {
                return source("no macOS deployment target");
            }
            ("macos", "aarch64")
        }
        "aarch64-pc-windows-msvc" if !build_metal => ("windows", "aarch64"),
        "aarch64-unknown-linux-gnu" if !build_metal => ("linux", "aarch64"),
        _ => {
            return source(&format!(
                "no prebuilt MLX for {triple} (Metal {})",
                if build_metal { "on" } else { "off" }
            ));
        }
    };

    let pin_path = manifest_dir.join(PREBUILT_PIN_FILE);
    let pin_text = match std::fs::read_to_string(&pin_path) {
        Ok(text) => text,
        Err(error) => return source(&format!("cannot read {PREBUILT_PIN_FILE}: {error}")),
    };
    let Some(pin) = parse_prebuilt_pin(&pin_text, triple) else {
        return source(&format!(
            "{PREBUILT_PIN_FILE} is missing repo/mlx_commit/release_tag"
        ));
    };
    let (Some(asset_file), Some(sha256)) = (
        pin.asset_file.clone(),
        pin.asset_sha256.clone().filter(|v| !v.is_empty()),
    ) else {
        // Never download without a digest to check it against.
        return source(&format!(
            "no trusted sha256 pinned for {triple} in {PREBUILT_PIN_FILE}"
        ));
    };
    let head = match submodule_state(mlx_dir) {
        Err(error) => return source(&format!("mlx submodule: {error}")),
        Ok((_, true)) => return source("mlx submodule has local modifications"),
        Ok((head, false)) if head != pin.mlx_commit => {
            return source(&format!(
                "mlx submodule is at {} but {PREBUILT_PIN_FILE} pins {}; push the gitlink bump so \
                 the `MLX Prebuilt` workflow publishes its release, then update the pin \
                 (docs/mlx-fork.md, \"Prebuilt MLX\")",
                &head[..12],
                &pin.mlx_commit[..12.min(pin.mlx_commit.len())]
            ));
        }
        Ok((head, false)) => head,
    };
    // The tag encodes the cmake build inputs too: a pin left pointing at a
    // release built with other defines (or another `cmake/` include) is
    // refused rather than linked.
    let defines =
        portable_cmake_defines(build_metal, prebuilt_os, prebuilt_arch, deployment_target);
    let build_key = match prebuilt_build_key(manifest_dir, &defines) {
        Ok(key) => key,
        Err(error) => return source(&format!("cannot compute the prebuilt build key: {error}")),
    };
    let expected_tag = release_tag_for(&head, &build_key);
    if pin.release_tag != expected_tag {
        return source(&format!(
            "{PREBUILT_PIN_FILE} pins release {} but this checkout's MLX build inputs name {}; the \
             cmake defines or crates/mlx-sys/cmake/ changed since that release was built, so a \
             push of build.rs publishes the new one and the pin needs updating",
            pin.release_tag, expected_tag
        ));
    }

    let unpack_dir = prebuilt_cache_root(manifest_dir)
        .join(&pin.release_tag)
        .join(triple);
    if !prebuilt_unpack_is_current(&unpack_dir, triple, &pin.release_tag, &sha256)
        && let Err(error) = fetch_prebuilt(&pin, &asset_file, &sha256, &unpack_dir, triple)
    {
        return source(&error);
    }
    // The archive's own manifest must agree with the pin; the digest only
    // proves the bytes are the release's, not that the release is the
    // right one.
    for (field, want) in [
        ("mlx_commit", head.as_str()),
        ("triple", triple),
        ("release_tag", expected_tag.as_str()),
    ] {
        match prebuilt_manifest_field(&unpack_dir, field) {
            Some(ref have) if have == want => {}
            have => {
                return source(&format!(
                    "prebuilt {} records {field} {} but this build needs {want}; the asset does not \
                     match the pin",
                    pin.release_tag,
                    have.as_deref().unwrap_or("<missing>")
                ));
            }
        }
    }
    if prebuilt_os == "macos" {
        let deployment_target = deployment_target.expect("macOS prebuilt has a deployment target");
        match prebuilt_manifest_deployment_target(&unpack_dir) {
            Some(recorded) if recorded == deployment_target => {}
            recorded => {
                return source(&format!(
                    "prebuilt {} was built for macOS deployment target {}, this build targets \
                     {deployment_target}",
                    pin.release_tag,
                    recorded.as_deref().unwrap_or("<unknown>")
                ));
            }
        }
    }
    MlxSource::Prebuilt {
        label: pin.release_tag,
        dir: unpack_dir,
    }
}

fn copy_dir_recursive(from: &Path, to: &Path) -> io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_recursive(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}

fn json_escape(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Write the prebuilt artifact set from a finished cmake install tree
/// (`MLX_PREBUILT_EXPORT`). No `build/` tree, bridge library or
/// `paged_attn.metallib`: those stay source-built on the consumer.
#[allow(clippy::too_many_arguments)]
fn export_prebuilt(
    dst: &Path,
    export_dir: &Path,
    mlx_commit: &str,
    release_tag: &str,
    build_key: &str,
    triple: &str,
    deployment_target: &str,
    metal_path_sentinel: &str,
    cmake_defines: &[(String, String)],
) -> io::Result<()> {
    let _ = std::fs::remove_dir_all(export_dir);
    let lib_dir = export_dir.join("lib");
    std::fs::create_dir_all(&lib_dir)?;
    let windows = triple.ends_with("-pc-windows-msvc");
    let linux = is_linux_triple(triple);
    let libraries: Vec<(&str, bool)> = if windows {
        vec![("mlx.lib", true), ("openblas.lib", true)]
    } else if linux {
        vec![("libmlx.a", true)]
    } else {
        vec![
            ("libmlx.a", true),
            ("libjaccl.a", false),
            ("mlx.metallib", true),
        ]
    };
    for (name, required) in libraries {
        let from = dst.join("lib").join(name);
        if from.is_file() {
            std::fs::copy(&from, lib_dir.join(name))?;
        } else if required {
            return Err(io::Error::other(format!(
                "export: {} is missing from the cmake install tree",
                from.display()
            )));
        }
    }
    if windows {
        let openblas_dll = dst.join("openblas.dll");
        if openblas_dll.is_file() {
            std::fs::copy(&openblas_dll, export_dir.join("openblas.dll"))?;
        } else {
            return Err(io::Error::other(format!(
                "export: {} is missing from the cmake install tree",
                openblas_dll.display()
            )));
        }
    }
    copy_dir_recursive(&dst.join("include"), &export_dir.join("include"))?;
    if windows || linux {
        // CUDA's public headers include fmt, which CMake keeps in its build
        // tree rather than installing. The consumer still builds the bridge.
        copy_dir_recursive(
            &dst.join("build/_deps/fmt-src/include/fmt"),
            &export_dir.join("include/fmt"),
        )?;
    }
    if linux {
        let exported_include = export_dir.join("include");
        for subdir in LINUX_CUDA_INCLUDE_DIRS {
            let path = exported_include.join(subdir);
            if !path.is_dir() {
                return Err(io::Error::other(format!(
                    "export: {} is missing from the exported Linux CUDA include tree",
                    path.display()
                )));
            }
        }
    }
    if !prebuilt_layout_complete(export_dir, triple) {
        let expected = if windows {
            "openblas.dll, lib/mlx.lib, lib/openblas.lib, include/mlx, include/fmt, include/{cccl,cute,cutlass}"
        } else if linux {
            "lib/libmlx.a, include/mlx, include/fmt, include/cccl, include/cute, include/cutlass"
        } else {
            "lib/libmlx.a, lib/mlx.metallib, include/mlx"
        };
        return Err(io::Error::other(format!(
            "export: {} is incomplete (expected {expected})",
            export_dir.display()
        )));
    }
    let built_at = if cfg!(target_os = "windows") {
        windows_powershell_output(
            &[
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "(Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')",
            ],
            None,
        )
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
    } else {
        command_stdout(Command::new("date").args(["-u", "+%Y-%m-%dT%H:%M:%SZ"]))
    }
    .unwrap_or_default();
    let defines = cmake_defines
        .iter()
        .map(|(k, v)| format!("    \"-D{}={}\"", json_escape(k), json_escape(v)))
        .collect::<Vec<_>>()
        .join(",\n");
    let manifest = format!(
        "{{\n  \"mlx_commit\": \"{mlx_commit}\",\n  \"release_tag\": \"{release_tag}\",\n  \
         \"build_key\": \"{build_key}\",\n  \"triple\": \"{triple}\",\n  \
         \"deployment_target\": \"{deployment_target}\",\n  \"metal_path_sentinel\": \"{}\",\n  \
         \"built_at\": \"{built_at}\",\n  \"cmake_defines\": [\n{defines}\n  ]\n}}\n",
        json_escape(metal_path_sentinel)
    );
    std::fs::write(export_dir.join("manifest.json"), manifest)?;
    Ok(())
}

/// Directories next to test binaries where a metallib must sit for the
/// colocated runtime lookups (MLX's `load_colocated_library` and
/// `paged_attn_metallib_path`): `target/<profile>/`, `target/<profile>/deps/`
/// and, for the `target/<triple>/<profile>` layout, the sibling `deps/`.
/// Cargo >= 1.100 has no `deps/` and runs tests from
/// `<profile>/build/<pkg>/<hash>/out/`, which no build script can reach; those
/// binaries find the metallibs through the baked OUT_DIR paths instead.
fn test_binary_sinks(out_dir: &Path) -> Vec<PathBuf> {
    let Some(profile_dir) =
        find_ancestor_with_name(out_dir, "build").and_then(|p| p.parent().map(Path::to_path_buf))
    else {
        return Vec::new();
    };
    let mut sinks = vec![profile_dir.clone(), profile_dir.join("deps")];
    if let Some(parent) = profile_dir.parent()
        && parent.file_name().is_some_and(|n| n != "target")
    {
        sinks.push(parent.join("deps"));
    }
    sinks.into_iter().filter(|sink| sink.exists()).collect()
}

/// Best effort, like the original paged_attn copy: a sink that cannot be
/// written only costs the colocated lookup in that one layout.
fn copy_to_sinks(file: &Path, sinks: &[PathBuf]) {
    let name = file.file_name().expect("metallib has a file name");
    for sink in sinks {
        let _ = std::fs::copy(file, sink.join(name));
    }
}

fn remove_existing_path(path: &Path) -> io::Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                #[cfg(windows)]
                {
                    std::fs::remove_file(path).or_else(|_| std::fs::remove_dir(path))
                }
                #[cfg(not(windows))]
                {
                    std::fs::remove_file(path)
                }
            } else if meta.is_dir() {
                std::fs::remove_dir_all(path)
            } else {
                std::fs::remove_file(path)
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

fn copy_linux_cuda_include_subdirs(src_include: &Path, dst: &Path) -> io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for subdir in LINUX_CUDA_INCLUDE_DIRS {
        copy_dir_recursive(&src_include.join(subdir), &dst.join(subdir))?;
    }
    Ok(())
}

fn stage_cuda_include_dir(src_include: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        if let Ok(meta) = std::fs::symlink_metadata(dst) {
            if meta.file_type().is_symlink() {
                if std::fs::read_link(dst).ok().as_deref() == Some(src_include) {
                    return Ok(());
                }
            } else if std::fs::canonicalize(dst).ok().as_deref() == Some(src_include) {
                return Ok(());
            }
        }
        remove_existing_path(dst)?;
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if std::os::unix::fs::symlink(src_include, dst).is_ok() {
            return Ok(());
        }
        copy_linux_cuda_include_subdirs(src_include, dst)
    }
    #[cfg(not(unix))]
    {
        if std::fs::canonicalize(dst).ok().as_deref() == Some(src_include) {
            return Ok(());
        }
        remove_existing_path(dst)?;
        copy_linux_cuda_include_subdirs(src_include, dst)
    }
}

fn stage_cuda_include_subdir(src_subdir: &Path, dst_subdir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        if let Ok(meta) = std::fs::symlink_metadata(dst_subdir) {
            if meta.file_type().is_symlink() {
                if std::fs::read_link(dst_subdir).ok().as_deref() == Some(src_subdir) {
                    return Ok(());
                }
            } else if let (Ok(dst_canon), Ok(src_canon)) = (
                std::fs::canonicalize(dst_subdir),
                std::fs::canonicalize(src_subdir),
            ) && dst_canon == src_canon
            {
                return Ok(());
            }
        }
        remove_existing_path(dst_subdir)?;
        if std::os::unix::fs::symlink(src_subdir, dst_subdir).is_ok() {
            return Ok(());
        }
        copy_dir_recursive(src_subdir, dst_subdir)
    }
    #[cfg(not(unix))]
    {
        if let (Ok(dst_canon), Ok(src_canon)) = (
            std::fs::canonicalize(dst_subdir),
            std::fs::canonicalize(src_subdir),
        ) && dst_canon == src_canon
        {
            return Ok(());
        }
        remove_existing_path(dst_subdir)?;
        copy_dir_recursive(src_subdir, dst_subdir)
    }
}

fn is_legacy_mlx_include_symlink(profile_include: &Path) -> bool {
    let Ok(target) = std::fs::read_link(profile_include) else {
        return false;
    };
    let resolved = if target.is_absolute() {
        target.clone()
    } else {
        profile_include
            .parent()
            .map_or_else(|| target.clone(), |parent| parent.join(&target))
    };
    if resolved.exists() {
        LINUX_CUDA_INCLUDE_DIRS
            .iter()
            .all(|subdir| resolved.join(subdir).is_dir())
    } else {
        let s = target.to_string_lossy();
        s.contains("mlx-cmake") || s.contains("mlx-prebuilt")
    }
}

fn stage_profile_cuda_include_entries(
    src_include: &Path,
    profile_include: &Path,
) -> io::Result<()> {
    if let Ok(meta) = std::fs::symlink_metadata(profile_include)
        && meta.file_type().is_symlink()
    {
        if is_legacy_mlx_include_symlink(profile_include) {
            remove_existing_path(profile_include)?;
        } else {
            return Err(io::Error::other(format!(
                "preserving existing non-MLX symlink at {}",
                profile_include.display()
            )));
        }
    }
    std::fs::create_dir_all(profile_include)?;
    for subdir in LINUX_CUDA_INCLUDE_DIRS {
        stage_cuda_include_subdir(&src_include.join(subdir), &profile_include.join(subdir))?;
    }
    Ok(())
}

/// Stage Linux CUDA NVRTC header trees (`cccl`, `cute`, `cutlass`) from
/// `mlx_root/include` into:
/// - `out_dir/cuda-include` so `packages/core/build.ts` has one authoritative
///   path for both source builds and prebuilt cache builds;
/// - best-effort `target/<profile>/include/{cccl,cute,cutlass}` (preserving
///   any unrelated sibling entries in `target/<profile>/include`) so
///   `cargo test` binaries in `target/<profile>/deps/` find
///   `include/{cccl,cute,cutlass}` via `parent_path()/include` and binaries in
///   `target/<profile>/` find it via `current_binary_dir()/include`.
fn stage_linux_cuda_includes(mlx_root: &Path, out_dir: &Path) -> io::Result<()> {
    let src_include = mlx_root.join("include");
    for subdir in LINUX_CUDA_INCLUDE_DIRS {
        let path = src_include.join(subdir);
        if !path.is_dir() {
            return Err(io::Error::other(format!(
                "mlx-sys: Linux CUDA NVRTC headers missing: {} does not exist",
                path.display()
            )));
        }
    }
    let src_include = std::fs::canonicalize(&src_include).unwrap_or(src_include);
    stage_cuda_include_dir(&src_include, &out_dir.join("cuda-include"))?;
    if let Some(profile_dir) =
        find_ancestor_with_name(out_dir, "build").and_then(|p| p.parent().map(Path::to_path_buf))
    {
        let profile_include = profile_dir.join("include");
        if let Err(err) = stage_profile_cuda_include_entries(&src_include, &profile_include) {
            println!(
                "cargo:warning=mlx-sys: failed to stage Linux CUDA test headers in {}: {err}",
                profile_include.display()
            );
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=mlx");
    // `cmake/` feeds the prebuilt build key (`prebuilt_build_key`) in every
    // mode, not only the source build's configure, so an edit there must
    // re-run this script or a restored target keeps a prebuilt whose key no
    // longer matches.
    println!("cargo:rerun-if-changed=cmake");
    println!("cargo:rerun-if-changed=build_support");
    // The deployment-target floor participates in both the CMake configure
    // and the paged-attn metallib compile; changing it must re-run this
    // script or the caches keep the old floor.
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    // This changes the CMake backend set, bridge translation-unit set, and
    // exported C ABI. Re-run even when Cargo otherwise considers the inputs
    // unchanged so toggling CPU-only mode cannot reuse Metal artifacts.
    println!("cargo:rerun-if-env-changed=MLX_DISABLE_METAL");
    // Cargo recursively watches directories, including added/removed bridge
    // files and shader includes nested under metal/common or a model family.
    let src_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("src");
    println!("cargo:rerun-if-changed={}", src_dir.display());

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let mlx_dir = manifest_dir.join("mlx");

    if !mlx_dir.join("CMakeLists.txt").exists() {
        panic!("expected mlx/CMakeLists.txt relative to crate");
    }

    // Read the target OS/arch up front: they decide whether we build the
    // Metal backend at all. On macOS we build Metal (unless explicitly
    // disabled). On Linux and Windows we build the CUDA backend.
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").expect("CARGO_CFG_TARGET_ARCH is not set");
    let target_os = env::var("CARGO_CFG_TARGET_OS").expect("CARGO_CFG_TARGET_OS is not set");
    let is_macos = target_os == "macos";
    let build_cuda = matches!(target_os.as_str(), "linux" | "windows");
    if build_cuda {
        println!("cargo:rerun-if-env-changed=MLX_CUDA_ARCHITECTURES");
    }
    if target_os == "linux" && build_cuda {
        for key in ["CUDA_PATH", "CUDA_HOME", "CUDNN_PATH"] {
            println!("cargo:rerun-if-env-changed={key}");
        }
    }

    let metal_disabled = env::var_os("MLX_DISABLE_METAL").is_some();
    // Metal is built only on macOS and only when not explicitly disabled.
    // On Linux this is always false → no xcrun/metallib, CUDA backend instead.
    let build_metal = is_macos && !metal_disabled;

    if build_metal && !metal_toolchain_available() {
        panic!(
            "Metal toolchain not found. Install it with `xcodebuild -downloadComponent MetalToolchain` or set MLX_DISABLE_METAL=1 to force a CPU-only build."
        );
    }

    // Compile the paged-attention `.metallib` BEFORE we run the cmake
    // build for MLX. Both products land in `OUT_DIR`. Skipped when Metal
    // is not built (Metal disabled, or non-macOS host) — the C++ side guards
    // the dispatch with `target_os = "macos"` and the runtime
    // `paged_attn_metallib_path` lookup will throw if the metallib is
    // not findable.
    let out_dir_path = PathBuf::from(env::var("OUT_DIR").unwrap());
    // Resolved once: it probes the host (`sw_vers`).
    let deployment_target = is_macos.then(macos_deployment_target);
    let paged_metallib_path = if build_metal {
        let deployment_target = deployment_target
            .as_deref()
            .expect("a Metal build targets macOS");
        assert_nax_buildable(deployment_target);
        Some(compile_paged_attn_metallib(
            &manifest_dir,
            &mlx_dir,
            &out_dir_path,
            deployment_target,
        ))
    } else {
        None
    };

    let triple = format!(
        "{target_arch}-{}",
        match target_os.as_str() {
            "macos" => "apple-darwin".to_string(),
            "linux" => format!(
                "unknown-linux-{}",
                env::var("CARGO_CFG_TARGET_ENV").unwrap_or_else(|_| "gnu".into())
            ),
            "windows" => format!(
                "pc-windows-{}",
                env::var("CARGO_CFG_TARGET_ENV").unwrap_or_else(|_| "msvc".into())
            ),
            other => format!("unknown-{other}"),
        }
    );
    let mlx_source = resolve_mlx_source(
        &manifest_dir,
        &mlx_dir,
        &triple,
        build_metal,
        deployment_target.as_deref(),
    );

    // `mlx_root` holds `lib/` (libmlx.a, mlx.metallib) and `include/`:
    // the cmake install tree (OUT_DIR/mlx-cmake) or the unpacked prebuilt dir.
    // `lib_dirs` are the link-search dirs; in source mode also the dirs
    // that receive a `paged_attn.metallib` copy.
    let (mlx_root, lib_dirs, prebuilt) = match mlx_source {
        MlxSource::Source { reason, export } => {
            println!("cargo:warning=mlx-sys: building MLX from source ({reason})");
            let export = export.map(|dir| {
                // The artifact's tag follows the commit actually built, not
                // the (possibly not yet updated) pin.
                let commit = match submodule_state(&mlx_dir) {
                    Ok((head, dirty)) => {
                        if dirty {
                            println!(
                                "cargo:warning=mlx-sys: exporting a prebuilt from a submodule with \
                                 local modifications"
                            );
                        }
                        head
                    }
                    Err(error) => panic!(
                        "mlx-sys: MLX_PREBUILT_EXPORT needs the submodule commit, but {error}"
                    ),
                };
                let portable = portable_cmake_defines(
                    build_metal,
                    &target_os,
                    &target_arch,
                    deployment_target.as_deref(),
                );
                let build_key = prebuilt_build_key(&manifest_dir, &portable)
                    .unwrap_or_else(|error| panic!("mlx-sys: prebuilt build key: {error}"));
                let tag = release_tag_for(&commit, &build_key);
                // Probe: the release workflow asks for the tag BEFORE paying
                // for the cmake build, so it can skip a run whose release
                // already exists. mlx-sys is an rlib, so stopping here with
                // no link directives still lets `cargo build -p mlx-sys`
                // succeed; MLX_PREBUILT_PROBE is rerun-if-env-changed, so
                // the next real build re-runs this script.
                if let Some(probe) = env_non_empty("MLX_PREBUILT_PROBE") {
                    let json = format!(
                        "{{\n  \"mlx_commit\": \"{commit}\",\n  \"build_key\": \"{build_key}\",\n  \"release_tag\": \"{tag}\"\n}}\n"
                    );
                    std::fs::write(&probe, json)
                        .unwrap_or_else(|error| panic!("mlx-sys: write {probe}: {error}"));
                    println!("cargo:warning=mlx-sys: MLX_PREBUILT_PROBE wrote {tag} to {probe}; not building");
                    std::process::exit(0);
                }
                (dir, commit, build_key, tag)
            });
            let (dst, defines, sentinel) = build_mlx_from_source(
                &manifest_dir,
                &mlx_dir,
                &out_dir_path,
                build_metal,
                &target_os,
                &target_arch,
                deployment_target.as_deref(),
                // The sentinel is a Metal load path; a CPU/CUDA export has
                // no metallib to name with it.
                export
                    .as_ref()
                    .filter(|_| build_metal)
                    .map(|(_, _, _, tag)| tag.clone()),
            );
            if let Some((export_dir, commit, build_key, tag)) = export {
                export_prebuilt(
                    &dst,
                    &export_dir,
                    &commit,
                    &tag,
                    &build_key,
                    &triple,
                    deployment_target.as_deref().unwrap_or(""),
                    sentinel.as_deref().unwrap_or(""),
                    &defines,
                )?;
                println!(
                    "cargo:warning=mlx-sys: exported prebuilt MLX {tag} to {}",
                    export_dir.display()
                );
            }
            let lib_candidates = [
                dst.join("lib"),
                dst.join("build").join("lib"),
                dst.join("build").join("Release"),
                dst.join("build").join("mlx"),
                dst.join("build").join("mlx").join("lib"),
            ];
            let lib_dirs: Vec<PathBuf> = lib_candidates
                .into_iter()
                .filter(|candidate| candidate.exists())
                .collect();
            if lib_dirs.is_empty() {
                panic!(
                    "unable to locate MLX build artifacts under {}; expected lib directories to exist",
                    dst.display()
                );
            }
            (dst, lib_dirs, false)
        }
        MlxSource::Prebuilt { dir, label } => {
            println!(
                "cargo:warning=mlx-sys: using prebuilt MLX {label} from {}",
                dir.display()
            );
            // A wiped cache re-runs this script (and re-downloads) instead
            // of failing at link time.
            println!(
                "cargo:rerun-if-changed={}",
                dir.join("lib")
                    .join(prebuilt_mlx_library(&triple))
                    .display()
            );
            if target_os == "windows" {
                println!(
                    "cargo:rerun-if-changed={}",
                    dir.join("openblas.dll").display()
                );
            }
            (dir.clone(), vec![dir.join("lib")], true)
        }
    };
    if target_os == "windows" {
        let abs_mlx_root = std::path::absolute(&mlx_root)
            .map_err(|error| build_file_error("resolve absolute MLX root", &mlx_root, error))?;
        let runtime_root_path = out_dir_path.join("mlx-runtime-root.txt");
        std::fs::write(&runtime_root_path, format!("{}\n", abs_mlx_root.display())).map_err(
            |error| build_file_error("write Windows MLX runtime root", &runtime_root_path, error),
        )?;
    }
    for lib_dir in &lib_dirs {
        add_link_search(lib_dir);
    }
    if target_os == "linux" && build_cuda {
        stage_linux_cuda_includes(&mlx_root, &out_dir_path)?;
    }

    // Co-locate `paged_attn.metallib` with `mlx.metallib`. Both must
    // ship next to the loaded binary at runtime (see
    // `packages/core/build.ts::copyMetallibs`, which ships the bound
    // build's `mlx.metallib` and `paged_attn.metallib` into the addon
    // directory) and next to cargo test binaries (`test_binary_sinks`),
    // so `cargo test` works without manual env var setup.
    //
    // Source mode: `paged_attn.metallib` goes into every lib dir of the
    // install tree (`out/mlx-cmake/lib` next to `mlx.metallib`). Prebuilt mode: the
    // prebuilt dir is shared across profiles, so nothing profile-specific
    // is written there; instead `OUT_DIR/lib` gets `paged_attn.metallib`
    // plus a hard link (copy if the cache is on another volume) of the
    // prebuilt `mlx.metallib`, so the bound install directory holds both
    // metallibs and build.ts never has to re-derive the cache location
    // from the environment (a relative MLX_PREBUILT_CACHE_DIR or
    // CARGO_TARGET_DIR resolves differently under cargo and under yarn).
    //
    // `mlx.metallib` is copied next to the test binaries in BOTH modes.
    // MLX loads a colocated `mlx.metallib` before the path baked into
    // libmlx.a, so once any build has put one there, every later build in
    // the same target dir runs against it: a source build after a prebuilt
    // one (or after a submodule bump) would otherwise pair fresh kernels
    // with a stale library and fail with "Unable to load kernel". Keeping
    // the copy in step with the linked libmlx closes that.
    if let Some(paged_metallib) = paged_metallib_path.as_ref() {
        let paged_dests: Vec<PathBuf> = if prebuilt {
            let lib = out_dir_path.join("lib");
            std::fs::create_dir_all(&lib)
                .map_err(|error| build_file_error("create", &lib, error))?;
            let src = mlx_root.join("lib").join("mlx.metallib");
            let dst = lib.join("mlx.metallib");
            let _ = std::fs::remove_file(&dst);
            if std::fs::hard_link(&src, &dst).is_err() {
                std::fs::copy(&src, &dst).map_err(|error| build_file_error("copy", &dst, error))?;
            }
            vec![lib]
        } else {
            lib_dirs.clone()
        };
        for dir in &paged_dests {
            let dst_path = dir.join("paged_attn.metallib");
            if let Err(e) = std::fs::copy(paged_metallib, &dst_path) {
                panic!(
                    "Failed to copy paged_attn.metallib to {}: {e}",
                    dst_path.display()
                );
            }
        }
        let sinks = test_binary_sinks(&out_dir_path);
        copy_to_sinks(paged_metallib, &sinks);
        copy_to_sinks(&mlx_root.join("lib").join("mlx.metallib"), &sinks);
    }

    println!("cargo:rustc-link-lib=static=mlx");

    if is_macos {
        link_clang_runtime(&macos_cxx_compiler());
        if build_metal {
            println!("cargo:rustc-link-lib=framework=Metal");
            println!("cargo:rustc-link-lib=framework=QuartzCore");
            // GPU core count for the K-quant split rule (mlx_kquant_metal.cpp).
            println!("cargo:rustc-link-lib=framework=IOKit");
        }
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=c++");
    } else if target_os == "linux" {
        if build_cuda {
            // CUDA runtime + math libs are PRIVATE deps of the static libmlx —
            // they are not re-exported through the .a, so we must re-declare them
            // for the final link of the .node addon. Search both the CUDA lib dir
            // and the stubs dir (libcuda.so lives only in stubs at build time;
            // the real driver is found at runtime via LD_LIBRARY_PATH).
            let cuda_path = env_non_empty("CUDA_PATH")
                .or_else(|| env_non_empty("CUDA_HOME"))
                .unwrap_or_else(|| "/usr/local/cuda".into());
            println!("cargo:rustc-link-search=native={cuda_path}/lib64");
            println!("cargo:rustc-link-search=native={cuda_path}/lib64/stubs");
            if let Some(cudnn_path) = env_non_empty("CUDNN_PATH") {
                let cudnn = PathBuf::from(cudnn_path);
                for subdir in ["lib64", "lib"] {
                    let dir = cudnn.join(subdir);
                    if dir.is_dir() {
                        println!("cargo:rustc-link-search=native={}", dir.display());
                    }
                }
            }
            for l in [
                "cudart",
                "cublas",
                "cublasLt",
                "cufft",
                "cusolver",
                "nvrtc",
                "cuda",
                "cudnn",
                "cudnn_graph",
                "cudnn_engines_runtime_compiled",
            ] {
                println!("cargo:rustc-link-lib=dylib={l}");
            }
        }
        // MLX keeps its CPU backend on even for a CUDA build (some ops have no
        // CUDA path), so its CBLAS/LAPACK symbols (e.g. `cblas_dgemm`) are
        // PRIVATE deps of static libmlx that must be re-declared for both CUDA
        // and CPU-only Linux builds.
        for l in ["lapack", "blas", "stdc++", "dl", "pthread"] {
            println!("cargo:rustc-link-lib=dylib={l}");
        }
    } else if target_os == "windows" {
        let blas = if target_arch == "aarch64" {
            "openblas"
        } else {
            "libopenblas"
        };
        println!("cargo:rustc-link-lib=dylib={blas}");
        println!("cargo:rustc-link-lib=dylib=Psapi");
        println!("cargo:rustc-link-lib=dylib=Advapi32");
        if build_cuda {
            let (cuda, cudnn) = windows_cuda_roots();
            let arch = if target_arch == "aarch64" {
                "arm64"
            } else {
                "x64"
            };
            for dir in [
                cuda.join("lib").join(arch),
                windows_cudnn_lib_dir(&cudnn, arch),
            ] {
                println!("cargo:rustc-link-search=native={}", dir.display());
            }
            for lib in [
                "cudart",
                "cublasLt",
                "cufft",
                "cusolver",
                "nvrtc",
                "cuda",
                "cudnn",
                "cudnn_graph",
                "cudnn_engines_runtime_compiled",
                "dxgi",
            ] {
                println!("cargo:rustc-link-lib=dylib={lib}");
            }
        }
    }

    let include_source = mlx_dir.join("mlx");
    let include_generated = mlx_root.join("include");

    let mut bridge = cc::Build::new();
    bridge
        .cpp(true)
        .warnings(false)
        .define("MLX_STATIC", None)
        .include(&mlx_dir);
    if target_os != "windows" {
        bridge.include(&include_source);
    }

    if build_metal || build_cuda {
        bridge.define("MLX_NODE_GPU_ENABLED", None);
    }
    if build_cuda {
        let cuda = if target_os == "windows" {
            windows_cuda_roots().0
        } else {
            env_non_empty("CUDA_PATH")
                .or_else(|| env_non_empty("CUDA_HOME"))
                .map_or_else(|| PathBuf::from("/usr/local/cuda"), PathBuf::from)
        };
        bridge
            .define("MLX_NODE_CUDA_ENABLED", None)
            .include(cuda.join("include"))
            .include(cuda.join("include/cccl"));
        if target_os == "linux" {
            // Bake `<OUT_DIR>/cuda-include` into source-built `libmlx_ffi.a`
            // (never prebuilt `libmlx.a`, leaving `build_key` unchanged) so
            // `packages/core/linux-cuda-include.ts` can bind NVRTC header
            // packaging authoritatively to this exact `mlx-sys` build, immune
            // to `CARGO_BUILD_BUILD_DIR` and stale `target/` dirs.
            bridge.define(
                "MLX_NODE_CUDA_INCLUDE_DIR",
                format!("\"{}\"", out_dir_path.join("cuda-include").display()).as_str(),
            );
        }
        if !prebuilt {
            bridge.include(mlx_root.join("build/_deps/fmt-src/include"));
        }
    }
    if target_os == "windows" {
        println!("cargo:rerun-if-env-changed=INCLUDE");
        bridge
            .define("NOMINMAX", None)
            .define("WIN32_LEAN_AND_MEAN", None)
            .define(
                "_SILENCE_CXX20_OLD_SHARED_PTR_ATOMIC_SUPPORT_DEPRECATION_WARNING",
                None,
            )
            .flag("/bigobj")
            .flag("/utf-8")
            .flag("/EHsc")
            .flag("/Zc:__cplusplus")
            .flag("/wd4244");
        if let Some(unit_hash) = cargo_build_unit_hash(&out_dir_path) {
            bridge.define(
                "MLX_NODE_WINDOWS_BUILD_UNIT",
                format!("unit_{unit_hash}").as_str(),
            );
        }
    }

    // `__APPLE__` alone does not mean this build contains MLX's Metal backend:
    // `MLX_DISABLE_METAL=1` is a supported CPU-only macOS configuration.  Keep
    // bridge translation units from including/calling Metal-only APIs unless
    // the CMake build above actually enabled them.
    if build_metal {
        bridge.define("MLX_NODE_METAL_ENABLED", None);
        // The build-tree origin of paged_attn.metallib, as MLX bakes its
        // METAL_PATH: a last-resort runtime lookup, and the string
        // `packages/core/metallib-select.ts` reads to bind the addon to this
        // mlx-sys build (with prebuilt MLX the METAL_PATH no longer names it).
        let paged_origin = paged_metallib_path
            .as_ref()
            .expect("a Metal build compiles paged_attn.metallib");
        bridge.define(
            "MLX_NODE_PAGED_ATTN_METALLIB",
            format!("\"{}\"", paged_origin.display()).as_str(),
        );
        if prebuilt {
            // mlx_metallib_fallback.h: the prebuilt METAL_PATH names the
            // producer's machine, so a binary with no colocated mlx.metallib
            // needs this build's copy.
            bridge.define(
                "MLX_NODE_MLX_METALLIB",
                format!(
                    "\"{}\"",
                    out_dir_path.join("lib").join("mlx.metallib").display()
                )
                .as_str(),
            );
        }
        build_bridge_preambles(&mut bridge, &mlx_dir, &src_dir, &out_dir_path)?;
    }

    // MLX itself is built with `CMAKE_CXX_STANDARD 20`; its public headers use
    // C++20-only constructs (e.g. `std::atomic<int>::notify_all()` in
    // scheduler.h and defaulted `operator==` in device.h / stream.h). Build
    // the C++ bridge in C++20 on every platform so it matches MLX's headers
    // and resolves the same overloads MLX compiled against.
    bridge.std("c++20");
    if is_macos {
        bridge.compiler("clang++");
    }
    if target_os == "windows" {
        let cc_target = env::var("TARGET").unwrap_or_else(|_| triple.clone());
        if windows_clang_cl_works(&bridge, &cc_target, &out_dir_path) {
            bridge.prefer_clang_cl_over_msvc(true);
        }
    }
    // GCC on aarch64 emits C++17 ABI-change notes (-Wpsabi) for
    // `std::pair<float, float>` in MLX's `primitives.h`; `-w` does not
    // silence notes, so mirror MLX's own CMake `-Wno-psabi` for GNU.
    if bridge.get_compiler().is_like_gnu() {
        bridge.flag("-Wno-psabi");
    }

    if include_generated.exists() {
        bridge.include(&include_generated);
        // metal-cpp installs to `<install>/include/metal_cpp/Metal/Metal.hpp`.
        // mlx_paged_dispatch.cpp needs it because the public
        // `mlx::core::metal::Device` API exposes `MTL::*` types from
        // `<Metal/Metal.hpp>`. The CMake build links MLX against
        // metal_cpp transitively but the cc-rs C++ bridge must be told
        // explicitly. Only present / needed on macOS — the CUDA build has
        // no metal_cpp and excludes the TUs that consume it.
        if is_macos {
            let metal_cpp_include = include_generated.join("metal_cpp");
            if metal_cpp_include.exists() {
                bridge.include(&metal_cpp_include);
            }
        }
    }
    // Add src/ as include path for metal/{common,<family>}/*.metal.inc and
    // cuda/*.cu.inc includes, plus common/, metal/, and cuda/ for mlx_*.h.
    bridge.include(&src_dir);
    bridge.include(src_dir.join("common"));
    bridge.include(src_dir.join("metal"));
    bridge.include(src_dir.join("cuda"));
    // The host side of Splash's GGUF planes ABI (metal/abi/*.h, mlx_gguf_planes.cpp).
    bridge.include(src_dir.join("metal").join("splash_gguf"));

    // Translation units that depend on Metal *by header* (raw `MTL::` types
    // or `#include mlx/backend/metal/device.h`). These do not compile on a
    // non-Metal host. They are excluded from every non-Metal build (including
    // `MLX_DISABLE_METAL=1` on macOS); the symbols
    // their `eval_gpu` consumers need (`paged_kv_write` / `paged_attention` /
    // `paged_attention_varlen`) are provided as runtime-throwing stubs in
    // `common/mlx_paged_stubs.cpp`, and the Rust callers fall back to the
    // eager path via the `mlx_metal_is_available()` gates.
    const METAL_ONLY_TUS: &[&str] = &[
        "mlx_paged_dispatch.cpp",  // raw MTL:: types
        "mlx_paged_ops.cpp",       // #include mlx/backend/metal/device.h
        "mlx_paged_ops_tests.cpp", // #include mlx/backend/metal/device.h
        "mlx_paged_profile.cpp",   // __APPLE__-guarded body + Metal include
    ];

    // Collect all .cpp files under src/{common,metal,cuda} in deterministic order.
    let mut bridge_files = Vec::new();
    for subdir in ["common", "metal", "cuda"] {
        walk_files(&src_dir.join(subdir), &mut bridge_files)?;
    }
    bridge_files.retain(|path| path.extension().is_some_and(|ext| ext == "cpp"));
    bridge_files.sort();
    for path in bridge_files {
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if !build_metal && METAL_ONLY_TUS.contains(&file_name) {
            continue;
        }
        if build_metal && file_name == "mlx_paged_stubs.cpp" {
            continue;
        }
        bridge.file(&path);
    }
    bridge.compile("mlx_ffi");

    println!("cargo:rustc-link-lib=static=mlx_ffi");
    Ok(())
}

/// Configure and run the MLX cmake build. Returns the install tree, the
/// `-D` defines passed (recorded in an exported manifest) and,
/// with `export_release_tag`, the METAL_PATH string baked into libmlx.a.
#[allow(clippy::too_many_arguments)]
fn build_mlx_from_source(
    manifest_dir: &Path,
    mlx_dir: &Path,
    out_dir: &Path,
    build_metal: bool,
    target_os: &str,
    target_arch: &str,
    deployment_target: Option<&str>,
    export_release_tag: Option<String>,
) -> (PathBuf, Vec<(String, String)>, Option<String>) {
    let mut cfg = cmake::Config::new(mlx_dir);
    let cmake_out = out_dir.join("mlx-cmake");
    let cache = cmake_out.join("CMakeCache.txt");
    if let Ok(text) = std::fs::read_to_string(cache) {
        let cached_source = text
            .lines()
            .find_map(|line| line.strip_prefix("CMAKE_HOME_DIRECTORY:INTERNAL="));
        if cached_source.is_some_and(|source| {
            std::fs::canonicalize(source).ok() != std::fs::canonicalize(mlx_dir).ok()
        }) {
            // A cache configured for the removed generated tree cannot be
            // reconfigured for the direct checkout. Preserve later direct caches.
            std::fs::remove_dir_all(&cmake_out)
                .expect("Failed to clear stale MLX CMake build directory");
        }
    }
    cfg.out_dir(cmake_out);
    let mut defines =
        portable_cmake_defines(build_metal, target_os, target_arch, deployment_target);
    let mut define = |key: &str, value: &str| defines.push((key.to_string(), value.to_string()));

    // MLX bakes `${MLX_METAL_PATH}/mlx.metallib` into libmlx.a as the
    // last-resort load path (`device.cpp` `default_mtllib_path`) AND
    // writes/installs the built metallib from that directory
    // (`kernels/CMakeLists.txt`), so it must be a real, writable dir on the
    // producer. For an exported artifact it is a dir under OUT_DIR whose
    // tail `mlx-prebuilt/<release_tag>/kernels/mlx.metallib` the consumer
    // (`metallib-select.ts`) recognizes and resolves to its own unpacked
    // copy. Ordinary builds keep MLX's default (`<build>/.../kernels/`).
    let sentinel = export_release_tag.map(|tag| {
        let kernels = out_dir.join("mlx-prebuilt").join(tag).join("kernels");
        std::fs::create_dir_all(&kernels)
            .unwrap_or_else(|e| panic!("create {}: {e}", kernels.display()));
        define(
            "MLX_METAL_PATH",
            kernels.to_str().expect("OUT_DIR is UTF-8"),
        );
        format!("{}/mlx.metallib", kernels.display())
    });

    // Machine-specific defines (tool paths, SDK) follow; they are deliberately
    // not part of `portable_cmake_defines` and so not of the build key.
    if target_os == "macos" {
        let default_c_compiler = xcrun_find("clang").unwrap_or_else(|| "clang".to_string());
        let default_ar = xcrun_find("ar").unwrap_or_else(|| "/usr/bin/ar".to_string());
        let default_ranlib = xcrun_find("ranlib").unwrap_or_else(|| "/usr/bin/ranlib".to_string());
        let c_compiler = resolve_build_tool(
            "CC",
            &[default_c_compiler.as_str(), "/usr/bin/clang", "clang"],
        );
        let cxx_compiler = macos_cxx_compiler();
        let ar = resolve_build_tool("AR", &[default_ar.as_str(), "/usr/bin/ar", "ar"]);
        let ranlib = resolve_build_tool(
            "RANLIB",
            &[default_ranlib.as_str(), "/usr/bin/ranlib", "ranlib"],
        );
        let sdk_path = Command::new("xcrun")
            .args(["--sdk", "macosx", "--show-sdk-path"])
            .output()
            .expect("Failed to get SDK path")
            .stdout
            .to_vec();
        let sdk_path = String::from_utf8(sdk_path).expect("Failed to convert SDK path to string");
        let sdk_path = sdk_path.trim();
        define("CMAKE_C_COMPILER", &c_compiler);
        define("CMAKE_CXX_COMPILER", &cxx_compiler);
        define("CMAKE_AR", &ar);
        define("CMAKE_RANLIB", &ranlib);
        define("CMAKE_C_COMPILER_AR", &ar);
        define("CMAKE_CXX_COMPILER_AR", &ar);
        define("CMAKE_C_COMPILER_RANLIB", &ranlib);
        define("CMAKE_CXX_COMPILER_RANLIB", &ranlib);
        cfg.cflag(format!("-isysroot {sdk_path}"))
            .cxxflag(format!("-isysroot {sdk_path}"));

        // `-Werror=switch` cannot be reached with `.cxxflag(...)`: the `cmake`
        // crate composes `CMAKE_CXX_FLAGS` as our flags followed by the ones
        // `cc` produces, and `cc` ends that list with `-w`, which clang honors
        // over every `-W`/`-Werror=` flag no matter where it sits on the
        // command line. The include below runs inside MLX's configure step,
        // where it can rewrite the composed string instead of appending to it.
        // Clang-only, hence macOS-only: `-Wno-everything` is not a GCC flag.
        let switch_diagnostic = manifest_dir
            .join("cmake")
            .join("switch-exhaustiveness.cmake");
        println!("cargo:rerun-if-changed={}", switch_diagnostic.display());
        define(
            "CMAKE_PROJECT_TOP_LEVEL_INCLUDES",
            switch_diagnostic
                .to_str()
                .expect("switch-exhaustiveness.cmake path is not valid UTF-8"),
        );
    }

    // Defines are applied together: `define` above only records them, so
    // the same list can be written into an exported artifact's manifest.
    if target_os == "windows" {
        let (cuda, cudnn) = windows_cuda_roots();
        let arch = if target_arch == "aarch64" {
            "arm64"
        } else {
            "x64"
        };
        // Rust's `cmake` crate seeds `CMAKE_CXX_FLAGS` from `cc::Build` without
        // `/EHsc`, leaving MLX C++ translation units (e.g. `jit_module.cpp`)
        // with no C++ exception unwind tables. Without `/EHsc`, throwing inside
        // `get_jit_module` skips `std::unique_lock::~unique_lock()` and
        // permanently deadlocks its `std::shared_mutex`.
        cfg.cxxflag("/EHsc")
            .define("CUDAToolkit_ROOT", &cuda)
            .define("CUDNN_INCLUDE_PATH", cudnn.join("include"))
            .define("CUDNN_LIBRARY_PATH", windows_cudnn_lib_dir(&cudnn, arch));
    }
    for (key, value) in &defines {
        cfg.define(key, value);
    }
    if target_os == "linux" {
        // An empty -D value names the working directory during project().
        // Remove a stale macOS-only include from reused Linux caches instead.
        cfg.configure_arg("-UCMAKE_PROJECT_INCLUDE");
        if let Some(cuda) = env_non_empty("CUDA_PATH").or_else(|| env_non_empty("CUDA_HOME")) {
            cfg.define("CUDAToolkit_ROOT", cuda);
        }
        if let Some(cudnn) = env_non_empty("CUDNN_PATH") {
            let cudnn = PathBuf::from(cudnn);
            let lib64 = cudnn.join("lib64");
            let cudnn_lib = if lib64.is_dir() {
                lib64
            } else {
                cudnn.join("lib")
            };
            cfg.define("CUDNN_INCLUDE_PATH", cudnn.join("include"))
                .define("CUDNN_LIBRARY_PATH", cudnn_lib);
        }
    }
    let dst = cfg.build();
    (dst, defines, sentinel)
}

fn expected_windows_coff_machine(target: &str) -> Option<u16> {
    match target.split('-').next()? {
        "aarch64" => Some(0xAA64),
        "x86_64" => Some(0x8664),
        "i686" | "i586" => Some(0x014C),
        _ => None,
    }
}

fn coff_object_machine(bytes: &[u8]) -> Option<u16> {
    if bytes.len() < 8 {
        return None;
    }
    let w0 = u16::from_le_bytes([bytes[0], bytes[1]]);
    let w1 = u16::from_le_bytes([bytes[2], bytes[3]]);
    let w2 = u16::from_le_bytes([bytes[4], bytes[5]]);
    let w3 = u16::from_le_bytes([bytes[6], bytes[7]]);
    // BigObj (`ANON_OBJECT_HEADER_BIGOBJ`): Sig1=0x0000, Sig2=0xFFFF, Version>=2, Machine at +6.
    if w0 == 0x0000 && w1 == 0xFFFF && w2 >= 2 {
        Some(w3)
    } else {
        Some(w0)
    }
}

fn windows_has_custom_cxx_env(target: &str) -> bool {
    let target_u = target.replace(['-', '.'], "_");
    let vars = [
        "CXX".to_string(),
        "HOST_CXX".to_string(),
        "TARGET_CXX".to_string(),
        format!("CXX_{target}"),
        format!("CXX_{target_u}"),
        "CXXFLAGS".to_string(),
        "HOST_CXXFLAGS".to_string(),
        "TARGET_CXXFLAGS".to_string(),
        format!("CXXFLAGS_{target}"),
        format!("CXXFLAGS_{target_u}"),
        "CL".to_string(),
        "_CL_".to_string(),
        "CC_PREFER_CLANG_CL_OVER_MSVC".to_string(),
        "CRATE_CC_NO_DEFAULTS".to_string(),
    ];
    let mut has_custom = false;
    for key in &vars {
        println!("cargo:rerun-if-env-changed={key}");
        if env_non_empty(key).is_some() {
            has_custom = true;
        }
    }
    has_custom
}

fn windows_clang_cl_works(bridge: &cc::Build, target: &str, out_dir: &Path) -> bool {
    // `find_msvc_tools::find_tool("clang-cl.exe")` returns an empty env list
    // (unlike `cl.exe`), so only opt into `clang-cl` when the caller already
    // populated `INCLUDE` (e.g. `VsDevCmd.bat` / VS Developer Prompt) and did
    // not pass custom MSVC compiler/flag env vars (`CXX*`, `CXXFLAGS*`, `CL`,
    // `_CL_`, `CC_PREFER_CLANG_CL_OVER_MSVC`, `CRATE_CC_NO_DEFAULTS`) that
    // `clang-cl` might reject, drop `--target` on, or silently ignore.
    let Some(expected_machine) = expected_windows_coff_machine(target) else {
        return false;
    };
    if !cfg!(windows) || !target.contains("-msvc") || env_non_empty("INCLUDE").is_none() {
        return false;
    }
    if windows_has_custom_cxx_env(target) {
        return false;
    }
    // Check availability before invoking `try_get_compiler` so missing
    // `clang-cl.exe` skips spawning family detection cleanly.
    let has_clang_cl = cc::windows_registry::find_tool(target, "clang-cl.exe").is_some()
        || env::var_os("PATH").is_some_and(|path| {
            env::split_paths(&path).any(|dir| dir.join("clang-cl.exe").is_file())
        });
    if !has_clang_cl {
        return false;
    }
    // Clone the configured `cc::Build` so the probe runs the exact compiler,
    // target triple, default flags, and builder flags that
    // `bridge.compile("mlx_ffi")` uses, rejecting incompatible STL/Clang pairs
    // (e.g. VS 17.14+ STL1000) or wrong-arch object output and falling back to
    // `cl.exe`.
    let mut probe = bridge.clone();
    probe.cargo_warnings(false).prefer_clang_cl_over_msvc(true);
    let Ok(compiler) = probe.try_get_compiler() else {
        return false;
    };
    if !compiler.is_like_clang_cl() {
        return false;
    }
    let probe_path = out_dir.join("clang_cl_probe.cpp");
    let probe_obj = out_dir.join("clang_cl_probe.obj");
    if std::fs::write(
        &probe_path,
        "#include <atomic>\n#include <vector>\nint mlx_sys_clang_cl_probe() { return 0; }\n",
    )
    .is_err()
    {
        return false;
    }
    let mut fo_arg = std::ffi::OsString::from("/Fo");
    fo_arg.push(&probe_obj);
    let compiled = compiler
        .to_command()
        .args(["/nologo", "/c", "/TP"])
        .arg(&fo_arg)
        .arg("--")
        .arg(&probe_path)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    let ok = compiled
        && std::fs::read(&probe_obj)
            .ok()
            .and_then(|bytes| coff_object_machine(&bytes))
            == Some(expected_machine);
    let _ = std::fs::remove_file(&probe_path);
    let _ = std::fs::remove_file(&probe_obj);
    ok
}

fn windows_cuda_roots() -> (PathBuf, PathBuf) {
    for key in ["CUDA_PATH", "CUDA_HOME", "CUDNN_PATH"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let cuda = env_non_empty("CUDA_PATH")
        .or_else(|| env_non_empty("CUDA_HOME"))
        .expect("set CUDA_PATH to the native Windows CUDA Toolkit directory");
    let cudnn =
        env_non_empty("CUDNN_PATH").expect("set CUDNN_PATH to the native Windows cuDNN directory");
    (cuda.into(), cudnn.into())
}

fn windows_cudnn_lib_dir(cudnn: &Path, arch: &str) -> PathBuf {
    let lib = cudnn.join("lib");
    let arch_lib = lib.join(arch);
    if arch_lib.is_dir() { arch_lib } else { lib }
}

fn is_lower_hex(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Extract the Cargo build-script unit hash from `OUT_DIR`:
/// `<build>/mlx-sys-<hex>/out` (pre-Cargo 1.100) or
/// `<build>/mlx-sys/<hex>/out` (Cargo 1.100+).
fn cargo_build_unit_hash(out_dir: &Path) -> Option<String> {
    if out_dir.file_name()?.to_str()? != "out" {
        return None;
    }
    let unit_dir = out_dir.parent()?;
    let unit_name = unit_dir.file_name()?.to_str()?;
    if let Some(hex) = unit_name.strip_prefix("mlx-sys-") {
        return is_lower_hex(hex).then(|| hex.to_string());
    }
    if is_lower_hex(unit_name)
        && unit_dir
            .parent()
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            == Some("mlx-sys")
    {
        return Some(unit_name.to_string());
    }
    None
}

/// MLX kernel headers as source text for the JIT-built bridge kernels.
/// The precompiled-metallib build does not export them, so private copies
/// are generated from the linked sources so they cannot drift.
fn build_bridge_preambles(
    bridge: &mut cc::Build,
    mlx_dir: &Path,
    src_dir: &Path,
    out_dir: &Path,
) -> io::Result<()> {
    let preambles = out_dir.join("quantized-preambles");
    let script = mlx_dir.join("mlx/backend/metal/make_compiled_preamble.sh");
    for (source_name, name) in [
        ("utils", "utils"),
        ("steel/gemm/gemm", "gemm"),
        ("quantized_utils", "quantized_utils"),
        ("steel/gemm/nax", "nax"),
        ("steel/attn/kernels/steel_attention", "steel_attention"),
    ] {
        let status = Command::new("bash")
            .arg(&script)
            .arg(&preambles)
            .arg("clang")
            .arg(mlx_dir)
            .arg(source_name)
            .status()
            .map_err(|error| build_file_error("run preamble generator", &script, error))?;
        if !status.success() {
            return Err(io::Error::other(format!(
                "Quantized {name} Metal preamble failed: {status}"
            )));
        }
        let path = preambles.join(format!("{name}.cpp"));
        let source = read_build_source(&path)?.replace(
            "namespace mlx::core::metal",
            "namespace mlx::core::quantized_preamble",
        );
        std::fs::write(&path, source)
            .map_err(|error| build_file_error("write private quantized preamble", &path, error))?;
        bridge.file(path);
        println!(
            "cargo:rerun-if-changed={}",
            mlx_dir
                .join(format!("mlx/backend/metal/kernels/{source_name}.h"))
                .display()
        );
    }
    // The K-quant headers as source text, for the custom kernels that
    // reuse their decoders (the K-quant ops themselves run from the
    // prebuilt paged_attn.metallib). Project includes are inlined in place
    // so each preamble stays self-contained, in the generator's format.
    // kquant_mode.h, the grid tables and kquant_grid.h (in that order:
    // the grid decode needs the mode traits and the tables before it).
    let inlined_body = |name: &str| -> io::Result<String> {
        let header = src_dir.join(format!("metal/kquant/{name}.h"));
        Ok(read_build_source(&header)?
            .lines()
            .filter(|line| {
                let trimmed = line.trim_start();
                !trimmed.starts_with("#pragma once")
                    && !(trimmed.starts_with("#include \"") && trimmed.ends_with(".h\""))
            })
            .map(|line| format!("{line}\n"))
            .collect())
    };
    let mode_body = format!(
        "{}{}{}",
        inlined_body("kquant_mode")?,
        inlined_body("kquant_grid_tables")?,
        inlined_body("kquant_grid")?
    );
    let split_body = inlined_body("kquant_split_reduce")?;
    let sg8_body = inlined_body("kquant_sg8")?;
    for name in ["kquant", "kquant_nax"] {
        let header = src_dir.join(format!("metal/kquant/{name}.h"));
        let body: String = read_build_source(&header)?
            .lines()
            .filter(|line| !line.trim_start().starts_with("#pragma once"))
            .map(|line| {
                let trimmed = line.trim_start();
                if trimmed == "#include \"kquant_mode.h\"" {
                    mode_body.clone()
                } else if trimmed == "#include \"kquant_split_reduce.h\"" {
                    split_body.clone()
                } else if trimmed == "#include \"kquant_sg8.h\"" {
                    sg8_body.clone()
                } else if trimmed.starts_with("#include \"") && trimmed.ends_with(".h\"") {
                    String::new()
                } else {
                    format!("{line}\n")
                }
            })
            .collect();
        if body.contains(")preamble\"") {
            return Err(io::Error::other(format!(
                "{} contains the preamble delimiter",
                header.display()
            )));
        }
        let path = preambles.join(format!("{name}.cpp"));
        let source = format!(
            "namespace mlx::core::quantized_preamble {{\n\nconst char* {name}() {{\n  \
             return R\"preamble(\n#line 1 \"metal/kquant/{name}.h\"\n{body}\n)preamble\";\n}}\n\n}} \
             // namespace mlx::core::quantized_preamble\n"
        );
        std::fs::write(&path, source)
            .map_err(|error| build_file_error("write K-quant preamble", &path, error))?;
        bridge.file(path);
    }
    Ok(())
}
