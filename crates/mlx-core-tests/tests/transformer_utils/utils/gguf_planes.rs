use std::collections::BTreeMap;

use mlx_core::utils::gguf::{GgufFile, GgufTensorType};
use mlx_core::utils::gguf_planes::{
    FMT_IQ4XS, FMT_Q4K, FMT_Q5K, FMT_Q6K, FMT_Q8_0, Kernel, PAIRS, PlanesDevice, PlanesLoad,
    PlanesPlan, PlanesTensor, ROUTE_SOURCES, ROUTE_VERSION, Role, Walk, fixture_header,
    plan_for_load, plan_planes, tiled_splits,
};
use sha2::{Digest, Sha256};

const GIB: u64 = 1 << 30;

fn copy(h: &GgufFile) -> GgufFile {
    GgufFile {
        version: h.version,
        tensor_count: h.tensor_count,
        metadata: h.metadata.clone(),
        tensors: h.tensors.clone(),
        alignment: h.alignment,
        data_offset: h.data_offset,
    }
}

fn app_machine() -> PlanesDevice {
    PlanesDevice {
        planes: true,
        cores: 40,
        working_set_bytes: 107 * GIB,
        max_memory_bytes: None,
    }
}

fn counts(plan: &PlanesPlan) -> BTreeMap<(Role, Kernel, u32, u32), u32> {
    let mut out = BTreeMap::new();
    for t in &plan.tensors {
        *out.entry((t.role, t.kernel, t.format, t.splits))
            .or_insert(0) += 1;
    }
    out
}

/// The 27B header on a 40-core M5 Max, Splash's splits: 39 merged
/// gate|up (Q5_K 18, Q4_K 3, Q6_K 2 in one pass; IQ4_XS 16 on `_a` over
/// both halves), 12 split pairs (IQ4_XS gates with a Q5_K or Q3_K up left
/// out: blk.0, 7, 14, 22, 48, 49; Q4_K / IQ4_XS pairs left out), 59 down
/// (Q6_K left out), 34 GDN out (Q6_K and Q8_0 left out), 8 attention o
/// (Q6_K left out); none from blk.64: 164 tensors, 9,885,491,200 bytes.
#[test]
fn plan_of_the_27b_header() {
    let header = fixture_header();
    let plan = plan_planes(&header, &app_machine());
    for line in plan.tensors.iter().map(PlanesTensor::line) {
        println!("PLANLINE {line}");
    }
    for (what, why) in &plan.left_out {
        println!("LEFTOUT {what}: {why}");
    }
    let c = counts(&plan);
    for (key, n) in &c {
        println!("PLANCOUNT {key:?} {n}");
    }
    let n = |role: Role, kernel: Kernel, fmt: u32, splits: u32| {
        c.get(&(role, kernel, fmt, splits)).copied().unwrap_or(0)
    };
    assert_eq!(n(Role::GateUp, Kernel::GateUp, FMT_Q5K, 1), 18);
    assert_eq!(n(Role::GateUp, Kernel::GateUp, FMT_Q4K, 1), 3);
    assert_eq!(n(Role::GateUp, Kernel::GateUp, FMT_Q6K, 1), 2);
    assert_eq!(n(Role::GateUp, Kernel::Plain, FMT_IQ4XS, 1), 16);
    let role_total = |role: Role| plan.tensors.iter().filter(|t| t.role == role).count();
    assert_eq!(role_total(Role::Gate), 12);
    assert_eq!(role_total(Role::Up), 12);
    assert_eq!(role_total(Role::Down), 59);
    assert_eq!(role_total(Role::Out), 34);
    assert_eq!(role_total(Role::O), 8);
    assert_eq!(plan.tensors.len(), 164);
    for pair in plan.tensors.windows(2) {
        if pair[0].role == Role::Gate {
            assert_eq!(pair[1].role, Role::Up, "{}", pair[0].key);
            let formats = (pair[0].format, pair[1].format);
            assert!(PAIRS.contains(&formats), "{} {formats:?}", pair[0].key);
            assert!(
                !matches!(formats, (FMT_Q4K, FMT_IQ4XS) | (FMT_IQ4XS, FMT_Q4K)),
                "{} pair {formats:?} stays on Tiled64",
                pair[0].key
            );
        }
    }
    let pairs_out = plan
        .left_out
        .iter()
        .filter(|(what, _)| what.ends_with(".ffn_gate|up"))
        .count();
    println!("PAIRSOUT {pairs_out}");
    assert!(
        pairs_out >= 12,
        "6 IQ4_XS gate layers and 6 Q4_K / IQ4_XS pairs"
    );
    for layer in [0u32, 7, 14, 22, 48, 49] {
        assert!(
            plan.tensors
                .iter()
                .all(|t| t.layer != layer || !matches!(t.role, Role::Gate | Role::Up)),
            "blk.{layer} gate|up stays on Tiled64"
        );
        assert!(
            plan.left_out
                .iter()
                .any(|(what, _)| *what == format!("blk.{layer}.ffn_gate|up")),
            "blk.{layer} gate|up is named left out"
        );
    }
    for t in &plan.tensors {
        assert!(t.layer < 64 && !t.key.starts_with("blk.64."), "{}", t.key);
        assert!(t.walk && t.tile == 8, "{}", t.key);
        let want = match t.role {
            Role::Down | Role::Out | Role::O => 4,
            _ => 1,
        };
        assert_eq!(t.splits, want, "{} splits", t.key);
        assert_eq!(t.kernel == Kernel::GateUp, t.one_pass, "{} pass", t.key);
    }
    assert!(
        plan.left_out
            .iter()
            .any(|(what, _)| what == "blk.0.ssm_out.planes"),
        "the Q8_0 out of blk.0 stays off"
    );
    assert!(
        plan.tensors.iter().all(|t| t.format != FMT_Q8_0),
        "no Q8_0 tensor"
    );
    println!("PLANBYTES {}", plan.bytes());
    println!("PLANID {}", plan.identity());
    println!("PLANDESC {}", plan.describe());
    assert_eq!(plan.bytes(), 9_885_491_200);
}

/// Same header and device, same plan and identity; another format of
/// one planned tensor, a device that changes a split, or another route
/// version, another identity; nothing planned, no identity.
#[test]
fn identity_is_a_hash_of_the_plan() {
    let header = fixture_header();
    let a = plan_planes(&header, &app_machine());
    let b = plan_planes(&header, &app_machine());
    assert_eq!(a, b);
    assert_eq!(a.identity(), b.identity());
    assert!(a.identity().starts_with("planes-route:"));
    let mut other = copy(&header);
    let down = other
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.3.ffn_down.weight")
        .unwrap();
    assert_eq!(down.tensor_type, GgufTensorType::Q5K);
    down.tensor_type = GgufTensorType::IQ4XS;
    let c = plan_planes(&other, &app_machine());
    assert_eq!(c.tensors.len(), a.tensors.len());
    assert_ne!(
        c.identity(),
        a.identity(),
        "a swapped format keeps the count"
    );
    let more = plan_planes(
        &header,
        &PlanesDevice {
            cores: 80,
            ..app_machine()
        },
    );
    println!("PLANDESC cores=80 {}", more.describe());
    if more
        .tensors
        .iter()
        .map(|t| t.splits)
        .ne(a.tensors.iter().map(|t| t.splits))
    {
        assert_ne!(more.identity(), a.identity(), "another split");
    }
    assert_ne!(
        a.identity_at(ROUTE_VERSION + 1),
        a.identity(),
        "a route version bump with the same plan lines"
    );
    let none = plan_planes(
        &header,
        &PlanesDevice {
            planes: false,
            ..app_machine()
        },
    );
    assert!(none.tensors.is_empty());
    assert_eq!(none.identity(), "");
}

/// A machine whose ledger budget cannot hold weights, planes and one lane
/// at 262,144 tokens plans nothing: a 36 GiB working set (48 GB M5 Pro
/// class) and 24 GiB; 48 and 64 GiB plan. A configured memory cap below
/// the floor plans nothing on the app machine; one above it plans.
#[test]
fn small_machine_plans_nothing() {
    let header = fixture_header();
    for (gib, planned) in [(24u64, false), (36, false), (48, true), (64, true)] {
        let plan = plan_planes(
            &header,
            &PlanesDevice {
                working_set_bytes: gib * GIB,
                ..app_machine()
            },
        );
        println!("SMALL working_set={gib}GiB {}", plan.describe());
        assert_eq!(!plan.tensors.is_empty(), planned, "{gib} GiB");
        if !planned {
            assert_eq!(plan.identity(), "");
            assert!(plan.left_out[0].0.contains("floor"));
        }
    }
    let full = plan_planes(&header, &app_machine());
    for (gib, planned) in [(32u64, false), (40, false), (48, true), (200, true)] {
        let plan = plan_planes(
            &header,
            &PlanesDevice {
                max_memory_bytes: Some(gib * GIB),
                ..app_machine()
            },
        );
        println!(
            "CAP working_set=107GiB max_memory={gib}GiB {}",
            plan.describe()
        );
        if planned {
            assert_eq!(plan, full, "a cap above the floor keeps the plan");
        } else {
            assert!(plan.tensors.is_empty(), "{gib} GiB cap");
            assert!(plan.left_out[0].0.contains("floor"));
        }
    }
}

/// Other shapes or another architecture plan nothing: a 4096-wide
/// header, a 48-block trunk, a gemma4 header.
#[test]
fn other_shapes_plan_nothing() {
    use mlx_core::utils::gguf::GgufMetaValue;
    let header = fixture_header();
    let mut narrow = copy(&header);
    narrow.metadata.insert(
        "qwen35.embedding_length".into(),
        GgufMetaValue::Uint64(4096),
    );
    let mut short = copy(&header);
    short
        .metadata
        .insert("qwen35.block_count".into(), GgufMetaValue::Uint64(49));
    let mut other = copy(&header);
    other.metadata.insert(
        "general.architecture".into(),
        GgufMetaValue::String("gemma4".into()),
    );
    for (what, h) in [("narrow", narrow), ("short", short), ("gemma4", other)] {
        let plan = plan_planes(&h, &app_machine());
        println!("OTHER {what} {}", plan.describe());
        assert!(plan.tensors.is_empty(), "{what}");
    }
    let mut odd = copy(&header);
    let t = odd
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.3.ffn_down.weight")
        .unwrap();
    t.dims = vec![17408, 4096];
    let plan = plan_planes(&odd, &app_machine());
    assert!(
        plan.tensors
            .iter()
            .all(|t| t.key != "blk.3.ffn_down.planes"),
        "a tensor of another shape stays off"
    );
}

fn app_load(walk: Walk) -> PlanesLoad {
    PlanesLoad {
        draft: true,
        clef: false,
        files: 1,
        walk,
    }
}

/// The load's conditions, each alone: no DFlash2 draft, a CLEF model, a
/// split GGUF, a device of 20 or 32 cores, a 40 GiB memory cap: each
/// plans nothing and names why. The app load plans the full plan.
#[test]
fn a_load_plans_only_under_every_condition() {
    let header = fixture_header();
    let full = plan_planes(&header, &app_machine());
    let app = plan_for_load(&header, &app_machine(), &app_load(Walk::Spread));
    assert_eq!(app.tensors, full.tensors);
    let cases: [(&str, PlanesDevice, PlanesLoad); 6] = [
        (
            "no draft",
            app_machine(),
            PlanesLoad {
                draft: false,
                ..app_load(Walk::Product)
            },
        ),
        (
            "clef",
            app_machine(),
            PlanesLoad {
                clef: true,
                ..app_load(Walk::Product)
            },
        ),
        (
            "split",
            app_machine(),
            PlanesLoad {
                files: 2,
                ..app_load(Walk::Product)
            },
        ),
        (
            "cores 20",
            PlanesDevice {
                cores: 20,
                ..app_machine()
            },
            app_load(Walk::Product),
        ),
        (
            "cores 32",
            PlanesDevice {
                cores: 32,
                ..app_machine()
            },
            app_load(Walk::Product),
        ),
        (
            "cap 40 GiB",
            PlanesDevice {
                max_memory_bytes: Some(40 * GIB),
                ..app_machine()
            },
            app_load(Walk::Product),
        ),
    ];
    for (what, device, load) in cases {
        let plan = plan_for_load(&header, &device, &load);
        println!("CONDITION {what}: {}", plan.describe());
        assert!(plan.tensors.is_empty(), "{what} plans nothing");
        assert_eq!(plan.store_identity(), None, "{what}");
        assert_eq!(plan.left_out.len(), 1, "{what} names one reason");
    }
}

/// A GGUF whose tensor data alignment is not a multiple of 4 bytes
/// plans nothing on either walk: the planes writer reads its bands from
/// 4-byte offsets. At alignment 4 the spread walk plans the full plan.
#[test]
fn an_alignment_off_four_bytes_plans_nothing() {
    let mut header = fixture_header();
    header.alignment = 2;
    for load in [PlanesLoad::of_load(true, false, 1), app_load(Walk::Spread)] {
        let plan = plan_for_load(&header, &app_machine(), &load);
        assert!(plan.tensors.is_empty(), "{:?}: alignment 2", load.walk);
        assert_eq!(plan.left_out.len(), 1, "{:?}: one reason", load.walk);
    }
    header.alignment = 4;
    let plan = plan_for_load(&header, &app_machine(), &app_load(Walk::Spread));
    assert_eq!(plan.tensors.len(), 164, "alignment 4");
}

/// A load plans on the product walk in both activations modes: the walk
/// is off on every tensor and the plan adds nothing to the store
/// identity; the 27B app load keeps 164 tensors. The spread walk (tests
/// only) keeps the law's walk and
/// adds the planes id of the plan.
/// Mutation walk-spread (a load takes the spread walk) → red.
#[cfg(target_os = "macos")]
#[test]
fn a_load_takes_the_product_walk_and_adds_no_identity_part() {
    let header = fixture_header();
    let load = PlanesLoad::of_load(true, false, 1);
    assert_eq!(load.walk, Walk::Product, "the load's walk");
    let product = plan_for_load(&header, &app_machine(), &load);
    let spread = plan_for_load(&header, &app_machine(), &app_load(Walk::Spread));
    assert_eq!(product.tensors.len(), 164);
    assert!(product.tensors.iter().all(|t| !t.walk));
    assert!(spread.tensors.iter().all(|t| t.walk));
    assert_eq!(product.store_identity(), None);
    let id = spread
        .store_identity()
        .expect("the spread walk names its planes");
    assert_eq!(id, spread.identity());
    assert!(id.starts_with("planes-route:"));
    println!("PLANID spread {id}");
    println!("PLANDESC product {}", product.describe());
}

/// A planned tensor whose source the import does not read in whole
/// 64-row bands leaves the plan with its reason; a merged gate|up leaves
/// when either half is not banded.
#[cfg(target_os = "macos")]
#[test]
fn a_tensor_not_read_in_bands_leaves_the_plan() {
    let header = fixture_header();
    let plan = plan_for_load(&header, &app_machine(), &app_load(Walk::Product));
    let merged = plan
        .tensors
        .iter()
        .find(|t| t.role == Role::GateUp)
        .expect("a merged gate|up")
        .clone();
    let up_source = merged.sources[1].0.clone();
    let down = "blk.3.ffn_down.weight";
    let kept = plan
        .clone()
        .keep_banded(|name| name != up_source && name != down);
    assert_eq!(kept.tensors.len(), plan.tensors.len() - 2);
    assert!(kept.tensors.iter().all(|t| t.key != merged.key));
    assert!(
        kept.tensors
            .iter()
            .all(|t| t.key != "blk.3.ffn_down.planes")
    );
    for key in [merged.key.as_str(), "blk.3.ffn_down.planes"] {
        assert!(
            kept.left_out
                .iter()
                .any(|(what, why)| what == key && *why == "not read in 64-row bands"),
            "{key} is named"
        );
    }
    assert_eq!(kept.walk, plan.walk);
}

/// The product walk keeps a tensor only at the Tiled64 route's K splits
/// for its shape on the device: a tensor planned at other splits leaves
/// with its reason. On 40 cores the plan of record stays whole; on 48,
/// 64 and 80 cores every kept tensor splits as Tiled64 does.
/// Mutation split-check-off → red.
#[cfg(target_os = "macos")]
#[test]
fn the_product_walk_keeps_only_the_tiled64_splits() {
    let header = fixture_header();
    let plan = plan_for_load(&header, &app_machine(), &app_load(Walk::Product));
    let mut odd = plan.clone();
    let down = odd
        .tensors
        .iter_mut()
        .find(|t| t.role == Role::Down)
        .expect("a planned down");
    let key = down.key.clone();
    down.splits = 2;
    let kept = odd.keep_tiled_splits(40);
    assert!(
        kept.tensors.iter().all(|t| t.key != key)
            && kept.left_out.iter().any(|(what, why)| {
                *what == key && *why == "K splits differ from the Tiled64 route's"
            }),
        "a tensor whose K splits differ from the Tiled64 route's leaves the plan"
    );
    assert_eq!(kept.tensors.len(), plan.tensors.len() - 1);
    assert_eq!(plan.tensors.len(), 164, "40 cores keep the plan of record");
    for cores in [40u32, 48, 64, 80] {
        let device = PlanesDevice {
            cores,
            ..app_machine()
        };
        let product = plan_for_load(&header, &device, &app_load(Walk::Product));
        let spread = plan_for_load(&header, &device, &app_load(Walk::Spread));
        for t in &product.tensors {
            assert_eq!(
                Some(t.splits),
                tiled_splits(t.rows, t.k, cores),
                "{} on {cores} cores",
                t.key
            );
        }
        let differ: Vec<&str> = product
            .left_out
            .iter()
            .filter(|(_, why)| {
                matches!(
                    *why,
                    "K splits differ from the Tiled64 route's"
                        | "its gate|up partner left the plan"
                )
            })
            .map(|(what, _)| what.as_str())
            .collect();
        println!(
            "SPLITPIN cores={cores} spread={} product={} left={} first={:?}",
            spread.tensors.len(),
            product.tensors.len(),
            differ.len(),
            differ.first()
        );
        println!("SPLITPIN cores={cores} {}", product.describe());
        assert_eq!(
            product.tensors.len() + differ.len(),
            spread.tensors.len(),
            "{cores} cores: every spread tensor is kept or named"
        );
    }
}

/// A gate or up that leaves the plan takes its pair partner with it (one
/// half of a pair never runs): an up whose source is not banded drops
/// the layer's gate too, named.
/// Mutation pair-split → red.
#[cfg(target_os = "macos")]
#[test]
fn a_gate_up_pair_leaves_the_plan_together() {
    let plan = plan_for_load(&fixture_header(), &app_machine(), &app_load(Walk::Product));
    let up = plan
        .tensors
        .iter()
        .find(|t| t.role == Role::Up)
        .expect("a planned up")
        .clone();
    let gate = plan
        .tensors
        .iter()
        .find(|t| t.role == Role::Gate && t.layer == up.layer)
        .expect("its gate")
        .clone();
    let kept = plan.clone().keep_banded(|name| name != up.sources[0].0);
    assert!(
        kept.tensors.iter().all(|t| t.key != gate.key),
        "a gate/up pair leaves the plan together"
    );
    assert!(kept.tensors.iter().all(|t| t.key != up.key));
    assert_eq!(kept.tensors.len(), plan.tensors.len() - 2);
    assert!(
        kept.left_out
            .iter()
            .any(|(what, why)| *what == gate.key && *why == "its gate|up partner left the plan"),
        "the partner is named"
    );
}

/// The pinned files as `(canonical hash key, path relative to
/// `crates/mlx-sys/src`)`, in byte order of the key; hidden files are not
/// part of the sources. Keeping the pre-move canonical keys for
/// `mlx_gguf_planes.{h,cpp}` preserves `ROUTE_VERSION` (stored disk states)
/// across the directory move while still hashing every byte of both files.
fn route_source_files(sys_src: &std::path::Path) -> Vec<(String, String)> {
    fn walk(dir: &std::path::Path, rel: &str, out: &mut Vec<(String, String)>) {
        for entry in std::fs::read_dir(dir).expect("read the planes sources") {
            let entry = entry.expect("a directory entry");
            let name = entry.file_name().into_string().expect("a UTF-8 file name");
            if name.starts_with('.') {
                continue;
            }
            let rel = format!("{rel}/{name}");
            if entry.file_type().expect("a file type").is_dir() {
                walk(&entry.path(), &rel, out);
            } else {
                out.push((rel.clone(), rel));
            }
        }
    }
    let mut files = vec![
        (
            "mlx_gguf_planes.h".to_string(),
            "metal/mlx_gguf_planes.h".to_string(),
        ),
        (
            "mlx_gguf_planes.cpp".to_string(),
            "metal/mlx_gguf_planes.cpp".to_string(),
        ),
    ];
    walk(
        &sys_src.join("metal/splash_gguf"),
        "metal/splash_gguf",
        &mut files,
    );
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

/// sha256 over every pinned file: its path, a NUL, its length (u64 LE)
/// and its bytes; `flip` = (file index, byte) inverts that byte's low bit.
fn route_sources_hash(flip: Option<(usize, usize)>) -> String {
    let sys_src = mlx_core_tests::mlx_core_dir()
        .parent()
        .unwrap()
        .join("mlx-sys/src");
    let mut h = Sha256::new();
    for (i, (key, rel)) in route_source_files(&sys_src).iter().enumerate() {
        let mut bytes = std::fs::read(sys_src.join(rel)).expect("read a planes source");
        if let Some((file, at)) = flip
            && file == i
        {
            let at = at.min(bytes.len() - 1);
            bytes[at] ^= 1;
        }
        h.update(key.as_bytes());
        h.update([0u8]);
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(&bytes);
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn route_pin(hash: &str) -> std::result::Result<(), String> {
    let pinned = ROUTE_SOURCES[ROUTE_SOURCES.len() - 1];
    if hash == pinned {
        Ok(())
    } else {
        Err(format!(
            "the planes route sources hash to {hash}, pinned {pinned} (version {ROUTE_VERSION}): \
             append the new hash to ROUTE_SOURCES"
        ))
    }
}

#[test]
fn route_version_pins_the_planes_sources() {
    let sys_src = mlx_core_tests::mlx_core_dir()
        .parent()
        .unwrap()
        .join("mlx-sys/src");
    let files = route_source_files(&sys_src);
    assert!(
        files
            .iter()
            .any(|(_, rel)| rel == "metal/splash_gguf/metal_flags.txt")
    );
    let hash = route_sources_hash(None);
    println!(
        "ROUTEPIN files={} version={ROUTE_VERSION} hash={hash}",
        files.len()
    );
    if let Err(e) = route_pin(&hash) {
        panic!("{e}");
    }
}

/// One byte changed in the first, a middle and the last pinned file
/// fails the pin.
#[test]
fn a_changed_planes_source_byte_fails_the_route_pin() {
    let sys_src = mlx_core_tests::mlx_core_dir()
        .parent()
        .unwrap()
        .join("mlx-sys/src");
    let last = route_source_files(&sys_src).len() - 1;
    for flip in [(0, 0), (last / 2, 4096), (last, usize::MAX)] {
        let hash = route_sources_hash(Some(flip));
        assert!(
            route_pin(&hash).is_err(),
            "a flipped byte {flip:?} kept the pin"
        );
        println!("ROW mutation source_flip file={} red=1", flip.0);
    }
}
