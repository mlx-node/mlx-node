mod tests {
    use mlx_core::engine::governor::oom::*;

    /// Mutation O2 (any command-buffer failure matches) → red (the invalid
    /// resource failure is read as memory).
    #[test]
    fn gpu_oom_text_is_recognized() {
        for text in [
            "[malloc] Unable to allocate 1073741824 bytes.",
            "[metal::malloc] Resource limit (499000) exceeded.",
            "[METAL] Command buffer execution failed: Insufficient Memory \
             (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory).",
        ] {
            assert!(is_gpu_out_of_memory(text), "{text}");
        }
        assert!(!is_gpu_out_of_memory(
            "[METAL] Command buffer execution failed: Invalid Resource \
             (00000009:kIOGPUCommandBufferCallbackErrorInvalidResource)."
        ));
        assert!(metal_out_of_memory("x").starts_with("metal_out_of_memory: "));
        assert!(!metal_out_of_memory("x").contains("out of memory"));
    }
}
