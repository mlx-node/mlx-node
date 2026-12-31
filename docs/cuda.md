# CUDA preview

mlx-node runs on NVIDIA CUDA as an **inference-only preview**. Apple Silicon with Metal stays the main target.

This page says what ships, what works, what does not, and how to build from source. Where a statement has no recorded run on a device, it says "not verified".

## Status

| Platform                                  | GPU target | CUDA      | How you get it                         | Status                  |
| ----------------------------------------- | ---------- | --------- | -------------------------------------- | ----------------------- |
| Linux arm64 (glibc), NVIDIA DGX Spark     | `sm_121a`  | CUDA 13   | Prebuilt npm binary, or a source build | Preview, inference only |
| Windows 11 ARM64, NVIDIA RTX Spark        | `sm_121a`  | CUDA 13.4 | Prebuilt npm binary, or a source build | Preview, inference only |
| x86_64 Linux or Windows, any other target | none       | none      | Not built                              | Not supported           |

The native targets are `aarch64-apple-darwin`, `aarch64-unknown-linux-gnu` and `aarch64-pc-windows-msvc`. There is no x86_64 build.

## Prebuilt binaries on npm

`@mlx-node/core` picks a platform package through its optional dependencies. Two of them are CUDA builds:

| Package                           | For                         |
| --------------------------------- | --------------------------- |
| `@mlx-node/core-linux-arm64-gnu`  | Linux arm64, glibc, CUDA 13 |
| `@mlx-node/core-win32-arm64-msvc` | Windows ARM64, CUDA 13.4    |

Install the CLI or a library package as on a Mac:

```bash
npm install --global @mlx-node/cli
```

The binaries do not bundle the NVIDIA runtime. The machine needs the following.

**Linux arm64**

- The NVIDIA driver and the CUDA 13.x runtime libraries: `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`, `libcufft.so.12`, `libcusolver.so.12` and `libnvrtc.so.13` with its builtins.
- The CUDA 13.x toolkit headers at `/usr/local/cuda/include`, or `CUDA_HOME` or `CUDA_PATH` set to the toolkit root. The kernels are compiled at run time with NVRTC, which needs these headers. The CCCL, CuTe and CUTLASS headers are bundled in the package.
- cuDNN 9 (`libcudnn9-cuda-13`).
- BLAS and LAPACK (`libblas3`, `liblapack3`).

**Windows ARM64**

- Windows 11 ARM64 with an NVIDIA driver.
- The CUDA 13.4 or newer runtime DLLs on `PATH`, plus the CUDA toolkit headers (`CUDA_PATH` or `CUDA_HOME`) for NVRTC.
- The cuDNN 9 runtime DLLs on `PATH`.
- `openblas.dll` and the CCCL, CuTe and CUTLASS headers are bundled in the package.

The exact file lists are in the package READMEs: [linux-arm64-gnu](../packages/core/npm/linux-arm64-gnu/README.md) and [win32-arm64-msvc](../packages/core/npm/win32-arm64-msvc/README.md).

> Not verified: a full `npm install --global @mlx-node/cli` and first chat on a DGX Spark or an RTX Spark machine. The packages are published and CI builds both, but the repo has no recorded run of the install from npm. If it fails for you, please open an issue.

## What works

mlx-node has its own CUDA kernels. They live in `crates/mlx-sys/src/cuda/` and cover K-quant GGUF weights, paged attention, the Qwen3.5 GDN layers, DFlash2 drafts, Hy4.1-flash, Inkling-2 and Qwen3.8-Flash-Next.

| Feature                                                   | Windows ARM64 (RTX Spark)                                | Linux arm64 (DGX Spark)                       |
| --------------------------------------------------------- | -------------------------------------------------------- | --------------------------------------------- |
| Inference from SafeTensors and GGUF                       | Yes                                                      | Yes                                           |
| K-quant GGUF kernels (`q2k` to `q6k`, `iq4nl`, `iq4xs`)   | Yes                                                      | Yes                                           |
| Paged KV cache                                            | Enabled. Verified on device (see below)                  | Compiled in. **Not verified on a device**     |
| Many chats on one model (continuous batching)             | Enabled. Verified up to `c=4` multi-subagent runs        | Follows the paged cache. **Not verified**     |
| Disk prefix cache that survives a restart                 | Enabled. Verified on device                              | **Not verified**                              |
| Memory budget from the device                             | Enabled. Verified on device                              | **Not verified**                              |
| Speculative decoding: dense Qwen3.5-family DFlash2 drafts | Enabled in code                                          | Enabled in code. **Not verified on a device** |
| Speculative decoding: Hy4-flash MTP, Inkling-2 drafts     | Developed and verified on an RTX Spark (including `c=4`) | Same code. **No recorded device run**         |

The paged KV cache, batching, the memory budget and the disk prefix cache on CUDA are enabled for these families: Qwen3, LFM2, Nemotron 3.5 Lightning, Gemma 4, Muse-Glimmer, Qwen3.5 and Inkling-2-Mini. Whether the Qwen3.5 MoE models use the paged cache on CUDA is not verified.

Recorded device runs on Windows ARM64 RTX Spark (`sm_121a`, CUDA 13.4):

- [Pull request #434](https://github.com/mlx-node/mlx-node/pull/434): Inkling-2-Mini UD-Q4_K_XL with the paged cache and 4 lanes (2 concurrent HTTP streams batched for 5 of 67 decode steps; SSD reload restored 2,784 of 2,803 prompt tokens with 682 ms TTFT).
- `c=4` multi-subagent paged + speculative runs verified on RTX Spark (`sm_121a`, CUDA 13.4) for Hy4.1-flash (`SPARK-4Bit-Fast`), Qwen4 35B-A3B (`NVFP4-MXFP8` + DFlash2), NemoChonk Nano 95B-A7B (inline MTP), and Inkling-2-Mini (`Original` + DFlash2). None of these `c=4` runs has been re-verified on Linux arm64 (DGX Spark).

## What does not work yet

- **Training.** It has not been tested on CUDA. Whether it fails or only lacks testing is not verified.
- **DFlash2 drafts for Qwen3.5 MoE.** Metal only.
- **The shared paged KV cache for Qwen3.8-Flash-Next on CUDA.** Deferred in pull request #434; it runs on its own CUDA path (Hy4.1-flash runs its own CUDA paged path).
- **Lower-bit IQ grid GGUF formats.** They need the CPU or Metal. The CUDA K-quant kernels refuse them.
- **A CPU-only build.** It has no paged cache, no fused GDN and no DFlash2.

## Models

Tested on DGX Spark (`sm_121`, CUDA 13.0): Qwen3.6 27B dense and Qwen3.6 35B-A3B MoE. That test predates the custom kernels.

Models with CUDA runs verified on Windows ARM64 RTX Spark (`sm_121a`, CUDA 13.4):

- Inkling-2-Mini ([#410](https://github.com/mlx-node/mlx-node/pull/410), [#434](https://github.com/mlx-node/mlx-node/pull/434); `c=4` multi-subagent paged + DFlash2 verified on `Original`).
- Hy4.1-flash ([#414](https://github.com/mlx-node/mlx-node/pull/414); `c=4` multi-subagent paged + MTP verified on `SPARK-4Bit-Fast`).
- Qwen4 35B-A3B (`c=4` multi-subagent paged + DFlash2 verified on `NVFP4-MXFP8`).
- NemoChonk Nano 95B-A7B (`c=4` multi-subagent paged + inline MTP verified).

> Not verified: re-running those `c=4` workloads on Linux arm64 (DGX Spark), or a full matrix of every other family enabled in code. Device runs are recorded only for the models named in this section.

The first-run model picker (`mlx agent`) offers the same models as on a Mac, with these differences:

| Model              | Builds on CUDA                                                                                 | Offered when                                             |
| ------------------ | ---------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| Qwen3.8-27B        | UD-Q4_K_XL (18.6 GB), UD-Q4_K_M (17.5 GB). The same as on macOS                                | Always                                                   |
| Inkling-2-Mini     | UD-Q4_K_XL (18.7 GB), UD-Q4_K_M (17.7 GB), Original NVFP4 + MXFP8 (20.2 GB). The same as macOS | Always                                                   |
| Qwen3.8-Flash-Next | UD-Q4_K_XL (112.2 GB). The same as on macOS                                                    | 96 GiB of RAM or more                                    |
| Hy4.1-flash        | SPARK-4Bit-Fast (160.7 GB) and SPARK-4Bit (163.6 GB). These two builds are CUDA only           | 96 GiB of RAM or more and a CUDA GPU with 96 GiB or more |

Only Hy4.1-flash has builds that are specific to CUDA. On macOS it uses the Q4_K_M build (169.4 GB).

A GGUF load reads the file directly and repacks K-quant weights into MLX layout in memory. Only a small folder with the config and tokenizer is cached. No second copy of the weights is written to disk.

<!-- Maintainers: the earlier README said the NVIDIA quantization recipes in cuda-poc-benchmark.md apply to SafeTensors inputs only. No source was found for it, so it is not stated here. -->

## Build from source on Linux

You need:

- An aarch64 glibc host.
- CUDA 13.0 with `nvcc` on `PATH`.
- cuDNN 9, BLAS and LAPACK development packages.
- CMake 3.25 or newer, Ninja and g++.
- Node.js 22.19 or newer and Rust 1.89 or newer.

```bash
git clone --recurse-submodules https://github.com/mlx-node/mlx-node.git
cd mlx-node
yarn install --immutable
yarn build
```

`yarn build` builds the native addon and the TypeScript packages. The build targets `sm_121a` by default. Set `MLX_CUDA_ARCHITECTURES` to change it.

Then run the quickstart from the checkout. `yarn mlx` is the CLI of the checkout:

```bash
yarn mlx download model --model Qwen/Qwen3-0.6B
yarn mlx serve --port 8080
```

The example chat script is a second way to try a build. It reads the model from `.cache/models/<name>` in the current folder, so download to that folder first:

```bash
yarn mlx download model --model Qwen/Qwen3-0.6B --output .cache/models/qwen3-0.6b
yarn oxnode examples/lm.ts qwen3-0.6b
```

> Not verified: these two runs on a DGX Spark. The quickstart commands were run on a Mac. The example script with this model was not run for this page.

## Build from source on Windows ARM64

Use an ARM64 Visual Studio developer shell with MSVC and the Windows SDK. Install ARM64 Node.js and Rust, CMake, Ninja, the Windows ARM64 CUDA Toolkit 13.4, and the matching Windows ARM64 cuDNN 9 SDK. Set `CUDA_PATH` and `CUDNN_PATH` to the toolkit roots that contain `include`, `lib/arm64` and `bin/arm64`.

<!-- Maintainers: the earlier README asked for CMake 4.4 or newer on Windows. No version check for 4.4 was found in the build or in CI (MLX itself asks for 3.25), so no version is stated here. -->

```powershell
$env:CMAKE_GENERATOR = 'Ninja'
$env:Path = "$env:CUDA_PATH\bin;$env:CUDA_PATH\bin\arm64;$env:CUDNN_PATH\bin\arm64;$env:Path"
git submodule update --init --recursive
yarn install --immutable
yarn build
```

Prepare the runtime include tree so NVRTC can find the CUDA, CCCL and CUTLASS headers. Launch Node or Portato from the same shell:

```powershell
$runtime = New-Item -ItemType Directory -Force .cache/cuda-runtime
$include = Join-Path $runtime.FullName include
Copy-Item -LiteralPath "$env:CUDA_PATH\include" -Destination $runtime.FullName -Recurse -Force
Copy-Item -LiteralPath "$env:CUDA_PATH\include\cccl\cuda","$env:CUDA_PATH\include\cccl\nv" -Destination $include -Recurse -Force
Copy-Item -LiteralPath packages/core/include/cute,packages/core/include/cutlass -Destination $include -Recurse -Force
$env:CUDA_HOME = $runtime.FullName.Replace('\', '/')
$env:MLX_CUDA_USE_CUDNN_SDPA = '0'
yarn workspace @mlx-node/desktop start
```

`MLX_CUDA_USE_CUDNN_SDPA=0` selects MLX's own CUDA attention and not the cuDNN one.

<!-- Maintainers: the earlier README said the cuDNN attention path can crash at process shutdown on this Windows setup. The flag is set in every Windows path in the repo, but the crash was not reproduced, so the reason is not stated here. -->

The Windows build targets RTX Spark (`sm_121a`) by default. Qwen3-0.6B in BF16 SafeTensors is a small smoke test for a new build.

### Local iterative development and Rust tests on Windows ARM64

- Set `MLX_PREBUILT=0` when your local Visual Studio BuildTools MSVC version differs from the CI-prebuilt `mlx.lib` (avoids `LNK2019` symbol mismatches).
- Set `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16` for faster incremental release linking.
- Run `git checkout -- packages/core/index.cjs` after local `@mlx-node/core` builds if the generated binding file shows a diff.
- Prefer `cargo test --release --target aarch64-pc-windows-msvc` when running Rust tests locally so Cargo reuses the cached release `mlx-cmake` build.
- Add `packages/core/npm/win32-arm64-msvc` (for `openblas.dll`) plus the CUDA and cuDNN `bin` directories to `PATH` before invoking Rust test binaries directly.

<!-- Maintainers: the earlier README said K-quant large-prefill and DFlash2 verify projections use temporary dense weights that are released at turn cleanup. Not checked against the current code, so it is not stated here. -->

## Portato on CUDA machines

The [latest release](https://github.com/mlx-node/mlx-node/releases/latest) has preview builds of Portato, the desktop app, for both machines. The macOS build on the same page is the main one. These two are previews for inference only. Pick the file for your system on the release page.

**Windows ARM64 (RTX Spark).** Download the setup program and run it. It installs for the current user and bundles the CUDA, cuDNN and OpenBLAS libraries. You need an NVIDIA driver of version R615 or newer. It does not update itself: run the new setup program to update. You do not need the CUDA toolkit: the first time the app starts, it writes the CUDA headers that NVRTC carries to `%USERPROFILE%\.cache\mlx-node\nvrtc-headers` (about 20 MB, one folder per NVRTC build). Uninstalling keeps that folder; delete it by hand to free the space.

**Linux arm64 (DGX Spark, DGX OS based on Ubuntu 24.04).** Download the `.deb` file and install it:

```bash
sudo apt install ./Portato-<version>-linux-arm64.deb
```

Replace `<version>` with the version in the name of the file you downloaded.

It installs to `/opt/Portato` with a `portato` command. CUDA is not bundled: the app uses the CUDA 13 and cuDNN 9 libraries of the system, which DGX OS ships. `ldconfig -p | grep -E 'libcudart.so.13|libcudnn.so.9'` shows both when the loader can find them. The app tells you when a new version is out and opens the release page; you install the new `.deb` over the old one. `sudo apt remove portato` removes the app and keeps models and settings.

How each build updates is in the [Portato readme](../packages/desktop/README.md#updates).

## Benchmarks

No CUDA speed is published here. The numbers in [cuda-poc-benchmark.md](cuda-poc-benchmark.md) were measured before the custom CUDA kernels and the CUDA paged cache existed, so they do not describe the current build.

## See also

- [CLI reference](cli.md)
- [Model notes](models.md)
- [Convert and quantize](convert-quantize.md)
- [Architecture](architecture.md)
