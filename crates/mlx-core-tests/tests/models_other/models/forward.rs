use std::sync::Arc;

use mlx_core::array::MxArray;
use mlx_core::engine::progress::{TurnProgress, install_turn_progress};
use mlx_core::models::forward::{
    ChunkBarrier, capped_paged_prefill_chunk_rows, capped_paged_prefill_chunk_rows_with_step,
    chunked_prefill, chunked_prefill_ranges, chunked_prefill_slices,
    supports_secondary_gpu_streams,
};
use mlx_core::stream::{DeviceType, Stream};
use napi::bindgen_prelude::Result;

fn chunk_output() -> Result<MxArray> {
    MxArray::from_uint32(&[0], &[1])
}

/// `prefill_done` as seen when each chunk's forward starts, for a
/// 10-token prefill in chunks of 4.
fn ranges_done_per_chunk(barrier: ChunkBarrier) -> Vec<Option<u32>> {
    let progress = Arc::new(TurnProgress::new());
    let _installed = install_turn_progress(Some(Arc::clone(&progress)));
    progress.begin_prefill(10, 0);
    let mut seen = Vec::new();
    chunked_prefill_ranges(
        &mut (),
        10,
        4,
        true,
        |_| None,
        |_, _, _, _| {
            seen.push(progress.snapshot().prefill_done);
            chunk_output()
        },
        |_| Ok(barrier),
    )
    .expect("prefill");
    seen
}

fn slices_done_per_chunk(barrier: ChunkBarrier) -> Vec<Option<u32>> {
    let progress = Arc::new(TurnProgress::new());
    let _installed = install_turn_progress(Some(Arc::clone(&progress)));
    progress.begin_prefill(10, 0);
    let prompt = MxArray::from_uint32(&[0; 10], &[1, 10]).expect("prompt");
    let mut seen = Vec::new();
    chunked_prefill_slices(
        &mut (),
        &prompt,
        &[(0, 4), (4, 8), (8, 10)],
        Stream::default(DeviceType::Cpu),
        |_| None,
        |_, _| {
            seen.push(progress.snapshot().prefill_done);
            chunk_output()
        },
        |_| Ok(barrier),
    )
    .expect("prefill");
    seen
}

#[test]
fn finished_chunk_barriers_advance_prefill_progress() {
    let expected = vec![Some(0), Some(4), Some(8)];
    assert_eq!(ranges_done_per_chunk(ChunkBarrier::Finished), expected);
    assert_eq!(slices_done_per_chunk(ChunkBarrier::Finished), expected);
}

#[test]
fn submitted_chunk_barriers_never_count_as_prefilled() {
    let expected = vec![Some(0), Some(0), Some(0)];
    assert_eq!(ranges_done_per_chunk(ChunkBarrier::Submitted), expected);
    assert_eq!(slices_done_per_chunk(ChunkBarrier::Submitted), expected);
}

/// The paged prefill chunk is the step unless the env asks for less, like
/// Splash `ExecutionLimits::prefillTokenBudget`. Mutations: a `0` arm for
/// unset → red; the env value without `.min(step)` → red (8,192).
#[test]
fn paged_prefill_chunk_is_capped_at_the_step() {
    assert_eq!(capped_paged_prefill_chunk_rows(0), 2048);
    assert_eq!(capped_paged_prefill_chunk_rows(8192), 2048);
    assert_eq!(capped_paged_prefill_chunk_rows(2048), 2048);
    assert_eq!(capped_paged_prefill_chunk_rows(1024), 1024);
    assert_eq!(capped_paged_prefill_chunk_rows_with_step(0, 4096), 4096);
    assert_eq!(capped_paged_prefill_chunk_rows_with_step(8192, 4096), 4096);
    assert_eq!(capped_paged_prefill_chunk_rows_with_step(4096, 4096), 4096);
    assert_eq!(capped_paged_prefill_chunk_rows_with_step(2048, 4096), 2048);
}

#[test]
fn chunked_prefill_and_slices_bind_and_restore_generation_stream() {
    let stream_id = |s: Stream| (s.inner.index, s.inner.device_type);
    let generation_stream = Stream::generation();
    let before = Stream::default(generation_stream.device());
    if supports_secondary_gpu_streams() {
        assert_ne!(
            stream_id(before),
            stream_id(generation_stream),
            "expected a distinct generation stream on secondary-stream backends"
        );
    }

    let prompt = MxArray::from_uint32(&[0; 10], &[1, 10]).expect("prompt");

    let mut seen_prefill = Vec::new();
    chunked_prefill(
        &mut (),
        &prompt,
        generation_stream,
        4,
        true,
        |_| None,
        |_, chunk, _| {
            assert!(chunk.shape_at(1).expect("chunk len") > 0);
            seen_prefill.push(stream_id(Stream::default(generation_stream.device())));
            chunk_output()
        },
        |_| {
            assert_eq!(
                stream_id(Stream::default(generation_stream.device())),
                stream_id(before),
                "between_chunks must observe the restored default stream"
            );
            Ok(ChunkBarrier::Finished)
        },
    )
    .expect("chunked_prefill");
    assert_eq!(seen_prefill.len(), 3);
    for seen in seen_prefill {
        assert_eq!(seen, stream_id(generation_stream));
    }
    assert_eq!(
        stream_id(Stream::default(generation_stream.device())),
        stream_id(before),
        "chunked_prefill must restore the previous default stream"
    );

    let mut seen_slices = Vec::new();
    chunked_prefill_slices(
        &mut (),
        &prompt,
        &[(0, 4), (4, 8), (8, 10)],
        generation_stream,
        |_| None,
        |_, chunk| {
            assert!(chunk.shape_at(1).expect("chunk len") > 0);
            seen_slices.push(stream_id(Stream::default(generation_stream.device())));
            chunk_output()
        },
        |_| {
            assert_eq!(
                stream_id(Stream::default(generation_stream.device())),
                stream_id(before),
                "between_chunks must observe the restored default stream"
            );
            Ok(ChunkBarrier::Finished)
        },
    )
    .expect("chunked_prefill_slices");
    assert_eq!(seen_slices.len(), 3);
    for seen in seen_slices {
        assert_eq!(seen, stream_id(generation_stream));
    }
    assert_eq!(
        stream_id(Stream::default(generation_stream.device())),
        stream_id(before),
        "chunked_prefill_slices must restore the previous default stream"
    );
}
