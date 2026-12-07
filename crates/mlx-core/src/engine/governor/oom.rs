//! A GPU command that exhausted Metal memory (Splash `metal_out_of_memory`).
//!
//! MLX keeps a command buffer's error in its completion handler and throws
//! it at the next encoder or synchronize, so the error reaches whatever ran
//! next, not the command that failed.

/// MLX's texts for an allocation or a command that ran out of Metal memory:
/// `allocator.cpp`'s two `malloc` refusals and `device.cpp`'s command-buffer
/// failure with `MTLCommandBufferErrorOutOfMemory`'s description.
pub fn is_gpu_out_of_memory(text: &str) -> bool {
    text.contains("[malloc] Unable to allocate")
        || text.contains("[metal::malloc] Resource limit")
        || (text.contains("[METAL] Command buffer execution failed")
            && (text.contains("Insufficient Memory") || text.contains("OutOfMemory")))
}

/// The error every request the reset fails ends with. "out of memory" is
/// absent: the TS layer reads that phrase as a load refusal.
pub fn metal_out_of_memory(detail: &str) -> String {
    format!(
        "metal_out_of_memory: a GPU command exhausted Metal memory ({detail}); the request was \
         not at fault; retry"
    )
}
