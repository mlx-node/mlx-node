#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
#![allow(non_camel_case_types)]

#[repr(C)]
#[derive(Debug)]
pub struct mlx_array {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug)]
pub struct mlx_rng_state {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug)]
pub struct mlx_cuda_vmm_plane {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug)]
pub struct mlx_qwen3_fused_plan {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug)]
pub struct mlx_qwen3_tts_predictor_plan {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug)]
pub struct mlx_cohere_asr_encoder_plan {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug)]
pub struct mlx_cohere_asr_decoder_plan {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct mlx_stream {
    pub index: i32,
    pub device_type: i32, // 0 = CPU, 1 = GPU
}

unsafe extern "C-unwind" {
    pub fn mlx_seed(seed: u64);
    /// Snapshot the current thread's default MLX PRNG key (`KeySequence::default_()`).
    /// Shallow refcount copy with zero GPU work and zero synchronization.
    pub fn mlx_rng_state_save() -> *mut mlx_rng_state;
    /// Restore the current thread's default MLX PRNG key from a snapshot.
    pub fn mlx_rng_state_restore(state: *mut mlx_rng_state);
    /// Free a snapshot allocated by [`mlx_rng_state_save`].
    pub fn mlx_rng_state_delete(state: *mut mlx_rng_state);
    pub fn mlx_array_from_int32(data: *const i32, shape: *const i64, ndim: usize)
    -> *mut mlx_array;
    pub fn mlx_array_from_int64(data: *const i64, shape: *const i64, ndim: usize)
    -> *mut mlx_array;
    pub fn mlx_array_from_uint32(
        data: *const u32,
        shape: *const i64,
        ndim: usize,
    ) -> *mut mlx_array;
    pub fn mlx_array_pack_u32_views(
        data: *const u32,
        total_words: usize,
        word_offsets: *const usize,
        shapes_flat: *const i64,
        ndims: *const usize,
        dtypes: *const i32,
        num_views: usize,
        out_views: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_array_from_uint8(data: *const u8, shape: *const i64, ndim: usize) -> *mut mlx_array;
    pub fn mlx_array_from_bool(data: *const bool, shape: *const i64, ndim: usize)
    -> *mut mlx_array;
    pub fn mlx_array_from_int8(data: *const i8, shape: *const i64, ndim: usize) -> *mut mlx_array;
    pub fn mlx_array_from_float32(
        data: *const f32,
        shape: *const i64,
        ndim: usize,
    ) -> *mut mlx_array;
    pub fn mlx_array_from_bfloat16(
        data: *const u16,
        shape: *const i64,
        ndim: usize,
    ) -> *mut mlx_array;
    pub fn mlx_array_from_float16(
        data: *const u16,
        shape: *const i64,
        ndim: usize,
    ) -> *mut mlx_array;
    pub fn mlx_array_from_u16_cuda_async(
        data: *const u16,
        shape: *const i64,
        ndim: usize,
        is_f16: bool,
    ) -> *mut mlx_array;
    pub fn mlx_from_fp8(handle: *mut mlx_array, target_dtype: i32) -> *mut mlx_array;
    pub fn mlx_to_fp8(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_scalar_float(value: f64) -> *mut mlx_array;
    pub fn mlx_array_scalar_int(value: i32) -> *mut mlx_array;
    pub fn mlx_array_zeros(shape: *const i64, ndim: usize, dtype: i32) -> *mut mlx_array;
    pub fn mlx_array_ones(shape: *const i64, ndim: usize, dtype: i32) -> *mut mlx_array;
    pub fn mlx_array_full(
        shape: *const i64,
        ndim: usize,
        value_handle: *mut mlx_array,
        dtype: i32,
        has_dtype: bool,
    ) -> *mut mlx_array;
    pub fn mlx_array_reshape(
        handle: *mut mlx_array,
        shape: *const i64,
        ndim: usize,
    ) -> *mut mlx_array;
    pub fn mlx_array_astype(handle: *mut mlx_array, dtype: i32) -> *mut mlx_array;
    pub fn mlx_array_view(handle: *mut mlx_array, dtype: i32) -> *mut mlx_array;
    pub fn mlx_array_hadamard_transform(input: *mut mlx_array, scale: f32) -> *mut mlx_array;
    pub fn mlx_array_copy(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_deep_copy(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_log_softmax(handle: *mut mlx_array, axis: i32) -> *mut mlx_array;
    pub fn mlx_array_logsumexp(
        handle: *mut mlx_array,
        axes: *const i32,
        axes_len: usize,
        keepdims: bool,
    ) -> *mut mlx_array;
    pub fn mlx_array_softmax(handle: *mut mlx_array, axis: i32) -> *mut mlx_array;
    pub fn mlx_array_softmax_precise(handle: *mut mlx_array, axis: i32) -> *mut mlx_array;
    pub fn mlx_array_sigmoid(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_exp(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_log(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_sum(
        handle: *mut mlx_array,
        axes: *const i32,
        axes_len: usize,
        keepdims: bool,
    ) -> *mut mlx_array;
    pub fn mlx_array_mean(
        handle: *mut mlx_array,
        axes: *const i32,
        axes_len: usize,
        keepdims: bool,
    ) -> *mut mlx_array;
    pub fn mlx_array_stack(handles: *const *mut mlx_array, len: usize, axis: i32)
    -> *mut mlx_array;
    pub fn mlx_array_clip(handle: *mut mlx_array, lo: f64, hi: f64) -> *mut mlx_array;
    pub fn mlx_array_minimum(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_maximum(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_add(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_sub(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_mul(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_div(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_add_scalar(handle: *mut mlx_array, value: f64) -> *mut mlx_array;
    pub fn mlx_array_mul_scalar(handle: *mut mlx_array, value: f64) -> *mut mlx_array;
    pub fn mlx_array_sub_scalar(handle: *mut mlx_array, value: f64) -> *mut mlx_array;
    pub fn mlx_array_div_scalar(handle: *mut mlx_array, value: f64) -> *mut mlx_array;
    pub fn mlx_array_matmul(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_addmm(
        c: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        alpha: f32,
        beta: f32,
    ) -> *mut mlx_array;

    // Shape-independent activation fusion; projection formats remain independent.
    pub fn mlx_swiglu_compiled(gate: *mut mlx_array, up: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_swiglu_from_stacked(gate_up: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_swiglu_clamped_compiled(
        gate: *mut mlx_array,
        up: *mut mlx_array,
        limit: f32,
    ) -> *mut mlx_array;
    pub fn mlx_rope_precise_compiled(
        x: *mut mlx_array,
        pos: *mut mlx_array,
        inv_freq: *mut mlx_array,
    ) -> *mut mlx_array;
    pub fn mlx_sigmoid_mul_compiled(gate: *mut mlx_array, value: *mut mlx_array) -> *mut mlx_array;

    // Fused SwiGLU MLP forward: output = down(silu(gate(x)) * up(x))
    // Weights are [out_features, in_features], transposed internally
    pub fn mlx_swiglu_mlp_forward(
        x: *mut mlx_array,
        w_gate: *mut mlx_array,
        w_up: *mut mlx_array,
        w_down: *mut mlx_array,
    ) -> *mut mlx_array;

    // E39: SwiGLU MLP with pre-stacked + pre-transposed weights
    //   w_gate_up_t: [hidden, 2*intermediate]
    //   w_down_t:    [intermediate, hidden]
    pub fn mlx_swiglu_mlp_forward_stacked(
        x: *mut mlx_array,
        w_gate_up_t: *mut mlx_array,
        w_down_t: *mut mlx_array,
    ) -> *mut mlx_array;

    // Fused Transformer Block forward (without KV cache)
    pub fn mlx_fused_transformer_block_forward(
        x: *mut mlx_array,
        input_norm_w: *mut mlx_array,
        post_attn_norm_w: *mut mlx_array,
        w_q: *mut mlx_array,
        w_k: *mut mlx_array,
        w_v: *mut mlx_array,
        w_o: *mut mlx_array,
        q_norm_w: *mut mlx_array,
        k_norm_w: *mut mlx_array,
        w_gate: *mut mlx_array,
        w_up: *mut mlx_array,
        w_down: *mut mlx_array,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        attn_scale: f32,
        rope_base: f32,
        rope_dims: i32,
        norm_eps: f32,
        qk_norm_eps: f32,
        use_causal: bool,
        rope_offset: i32,
    ) -> *mut mlx_array;

    // Fused Q/K/V projection with RoPE for cached attention
    pub fn mlx_fused_attention_qkv(
        x: *mut mlx_array,
        w_q: *mut mlx_array,
        w_k: *mut mlx_array,
        w_v: *mut mlx_array,
        q_norm_w: *mut mlx_array, // Can be null
        k_norm_w: *mut mlx_array, // Can be null
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        rope_base: f32,
        rope_dims: i32,
        qk_norm_eps: f32,
        rope_offset: i32,
        q_out: *mut *mut mlx_array,
        k_out: *mut *mut mlx_array,
        v_out: *mut *mut mlx_array,
    );

    /// Fused Q/K/V projection with one RoPE offset per batch row.
    /// `rope_offsets` must be an int32 array with shape `[batch]`.
    pub fn mlx_fused_attention_qkv_with_offsets(
        x: *mut mlx_array,
        w_q: *mut mlx_array,
        w_k: *mut mlx_array,
        w_v: *mut mlx_array,
        q_norm_w: *mut mlx_array,
        k_norm_w: *mut mlx_array,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        rope_base: f32,
        rope_dims: i32,
        qk_norm_eps: f32,
        rope_offsets: *mut mlx_array,
        q_out: *mut *mut mlx_array,
        k_out: *mut *mut mlx_array,
        v_out: *mut *mut mlx_array,
    );

    // Fused SDPA + output projection for cached attention
    pub fn mlx_fused_attention_output(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        w_o: *mut mlx_array,
        n_heads: i32,
        head_dim: i32,
        attn_scale: f32,
        use_causal: bool,
        eval_attention: bool,
    ) -> *mut mlx_array;

    pub fn mlx_array_transpose(
        handle: *mut mlx_array,
        axes: *const i32,
        axes_len: usize,
    ) -> *mut mlx_array;
    pub fn mlx_array_take(
        handle: *mut mlx_array,
        indices: *mut mlx_array,
        axis: i32,
    ) -> *mut mlx_array;
    pub fn mlx_array_take_along_axis(
        handle: *mut mlx_array,
        indices: *mut mlx_array,
        axis: i32,
    ) -> *mut mlx_array;
    pub fn mlx_array_put_along_axis(
        handle: *mut mlx_array,
        indices: *mut mlx_array,
        values: *mut mlx_array,
        axis: i32,
    ) -> *mut mlx_array;
    pub fn mlx_array_arange(start: f64, stop: f64, step: f64, dtype: i32) -> *mut mlx_array;
    pub fn mlx_array_linspace(
        start: f64,
        stop: f64,
        num: i32,
        dtype: i32,
        has_dtype: bool,
    ) -> *mut mlx_array;
    pub fn mlx_array_eye(n: i32, m: i32, k: i32, dtype: i32, has_dtype: bool) -> *mut mlx_array;
    pub fn mlx_array_slice(
        handle: *mut mlx_array,
        starts: *const i64,
        stops: *const i64,
        ndim: usize,
    ) -> *mut mlx_array;
    // Optimized slice assignment functions - no shape allocation
    pub fn mlx_array_slice_assign_axis_inplace(
        src_handle: *mut mlx_array,
        update_handle: *mut mlx_array,
        axis: usize,
        start: i64,
        end: i64,
    ) -> bool;
    // Optimized slice along a single axis - no shape allocation
    pub fn mlx_array_slice_axis(
        src_handle: *mut mlx_array,
        axis: usize,
        start: i64,
        end: i64,
    ) -> *mut mlx_array;
    pub fn mlx_array_concatenate(
        handles: *const *mut mlx_array,
        len: usize,
        axis: i32,
    ) -> *mut mlx_array;
    pub fn mlx_array_sort(handle: *mut mlx_array, axis: i32, has_axis: bool) -> *mut mlx_array;
    pub fn mlx_array_argsort(handle: *mut mlx_array, axis: i32, has_axis: bool) -> *mut mlx_array;
    pub fn mlx_array_partition(
        handle: *mut mlx_array,
        kth: i32,
        axis: i32,
        has_axis: bool,
    ) -> *mut mlx_array;
    pub fn mlx_array_argpartition(
        handle: *mut mlx_array,
        kth: i32,
        axis: i32,
        has_axis: bool,
    ) -> *mut mlx_array;
    pub fn mlx_array_eval(handle: *mut mlx_array);
    /// Read readiness without evaluating or scheduling the array.
    pub fn mlx_array_is_available(handle: *mut mlx_array) -> bool;
    pub fn mlx_async_eval(handles: *mut *mut mlx_array, count: usize);
    pub fn mlx_async_eval_with_error(
        handles: *mut *mut mlx_array,
        count: usize,
        error_out: *mut std::ffi::c_char,
        error_capacity: usize,
    ) -> bool;
    pub fn mlx_eval(handles: *mut *mut mlx_array, count: usize) -> bool;
    pub fn mlx_eval_with_error(
        handles: *mut *mut mlx_array,
        count: usize,
        error_out: *mut std::ffi::c_char,
        error_capacity: usize,
    ) -> bool;
    pub fn mlx_array_size(handle: *mut mlx_array) -> usize;
    pub fn mlx_array_ndim(handle: *mut mlx_array) -> usize;
    pub fn mlx_array_shape(handle: *mut mlx_array, out: *mut i64);
    pub fn mlx_array_shape_at(handle: *mut mlx_array, axis: usize) -> i64;
    pub fn mlx_array_item_at_int32(handle: *mut mlx_array, index: usize, out: *mut i32) -> bool;
    pub fn mlx_array_item_at_uint32(handle: *mut mlx_array, index: usize, out: *mut u32) -> bool;
    pub fn mlx_array_item_at_float32(handle: *mut mlx_array, index: usize, out: *mut f32) -> bool;
    /// Copies (NUL-terminated, truncated to `capacity`) and clears the text of
    /// the native exception the last `mlx_array_item_at_*` or
    /// `mlx_synchronize` on this thread caught; returns its full length, 0
    /// when none.
    pub fn mlx_take_native_error(out: *mut std::ffi::c_char, capacity: usize) -> usize;
    /// TEST-ONLY: the next eval, read or synchronize entry on this thread
    /// throws `text` once; null or empty disarms.
    pub fn mlx_test_fail_next_native_call(text: *const std::ffi::c_char);
    /// Lazy device categorical draw with an explicit key; -1 means no valid mass.
    pub fn mlx_array_sample_probabilities_uniforms_for_test(
        handle: *mut mlx_array,
        uniforms: *mut mlx_array,
    ) -> *mut mlx_array;
    pub fn mlx_array_sample_probabilities(handle: *mut mlx_array, seed: u64) -> *mut mlx_array;
    /// Batched lazy device categorical draw over `[M, V]` float32 probability
    /// rows using `[M, 2]` uint32 explicit keys; returns int32 `[M]` (`-1` = no valid mass).
    pub fn mlx_array_sample_probabilities_batch(
        probs: *mut mlx_array,
        keys: *mut mlx_array,
    ) -> *mut mlx_array;
    /// Lazy keyed draw from a [1, V] logits row (temperature, top-k, softmax,
    /// then the draw above); int32 [1, 1], -1 means no valid mass.
    pub fn mlx_array_sample_logits(
        handle: *mut mlx_array,
        temperature: f32,
        top_k: i32,
        seed: u64,
    ) -> *mut mlx_array;
    /// Compile-safe keyed draw from a [1, V] logits row taking an explicit `[2]`
    /// uint32 MLX key tensor, supporting greedy argmax (no F32 upcast) and
    /// in-threadgroup top-p nucleus filtering on Metal.
    pub fn mlx_array_sample_logits_with_key(
        handle: *mut mlx_array,
        key: *mut mlx_array,
        temperature: f32,
        top_k: i32,
        top_p: f32,
    ) -> *mut mlx_array;
    /// Single-dispatch talker sampler: control-code masking + repetition penalty
    /// + greedy / temperature + top_k + top_p + Threefry2x32 Gumbel-max draw.
    pub fn mlx_array_sample_talker_logits(
        logits: *mut mlx_array,
        key: *mut mlx_array,
        history: *mut mlx_array,
        eos_id: i32,
        valid_vocab: i32,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        rep_penalty: f32,
    ) -> *mut mlx_array;
    /// Single-dispatch Fish S2-Pro sampler with optional inline RAS fallback on
    /// Metal (`V <= 4100`). Returns `false` on non-Metal or contract miss so
    /// callers fall back to the pure-MLX implementation.
    pub fn mlx_sample_fish_logits(
        logits: *mut mlx_array,
        u_normal: f32,
        temperature: f32,
        top_p: f32,
        top_k: i32,
        ras_window: *mut mlx_array,
        use_ras: bool,
        u_high: f32,
        high_temp: f32,
        high_top_p: f32,
        eos_index: i32,
        out_token: *mut *mut mlx_array,
    ) -> bool;
    /// macOS shared-memory draft sampling; both functions validate rank/dtype
    /// and wait for completion before reading. No pointer escapes the call.
    pub fn mlx_array_positive_probability_mass(handle: *mut mlx_array, out: *mut f64) -> bool;
    pub fn mlx_array_probability_index(
        handle: *mut mlx_array,
        threshold: f64,
        out: *mut i32,
    ) -> bool;
    pub fn mlx_array_dtype(handle: *mut mlx_array) -> i32;
    pub fn mlx_array_to_float32(handle: *mut mlx_array, out: *mut f32, len: usize) -> bool;
    pub fn mlx_array_to_int32(handle: *mut mlx_array, out: *mut i32, len: usize) -> bool;
    pub fn mlx_array_to_uint32(handle: *mut mlx_array, out: *mut u32, len: usize) -> bool;
    pub fn mlx_array_to_uint8(handle: *mut mlx_array, out: *mut u8, len: usize) -> bool;
    pub fn mlx_array_to_int8(handle: *mut mlx_array, out: *mut i8, len: usize) -> bool;
    pub fn mlx_array_to_uint16(handle: *mut mlx_array, out: *mut u16, len: usize) -> bool;
    /// Read a raw byte range straight from a safetensors file into `out`,
    /// bypassing MLX (no array constructed). `file_offset` is the absolute byte
    /// offset of the tensor data within the file; `out_len` is the tensor byte
    /// length. The read is chunked internally. Returns false on any I/O error,
    /// short read, or out-of-range request.
    pub fn mlx_safetensor_read_raw(
        file_path: *const std::os::raw::c_char,
        file_offset: u64,
        out: *mut u8,
        out_len: usize,
    ) -> bool;
    pub fn mlx_array_delete(arr: *mut mlx_array);

    /// `std::chrono::steady_clock` seconds — the clock of the
    /// `MLX_METAL_COMMAND_TRACE` `encodeStartCpu`/`submitCpu` stamps.
    pub fn mlx_steady_clock_now_s() -> f64;
    /// False when the native call threw; its text waits in
    /// `mlx_take_native_error`.
    pub fn mlx_synchronize() -> bool;
    pub fn mlx_clear_cache();
    pub fn mlx_trim_cache(target_bytes: u64, out_freed_bytes: *mut u64) -> i32;
    pub fn mlx_clear_streams();
    pub fn mlx_compile_clear_cache() -> bool;
    pub fn mlx_stop_gradient(a: *mut mlx_array) -> *mut mlx_array;

    // Random number generation
    pub fn mlx_array_random_uniform(
        shape: *const i64,
        ndim: usize,
        low: f32,
        high: f32,
        dtype: i32,
    ) -> *mut mlx_array;
    pub fn mlx_array_random_normal(
        shape: *const i64,
        ndim: usize,
        mean: f32,
        std: f32,
        dtype: i32,
    ) -> *mut mlx_array;
    pub fn mlx_array_random_normal_seeded(
        shape: *const i64,
        ndim: usize,
        mean: f32,
        std: f32,
        dtype: i32,
        seed: u64,
    ) -> *mut mlx_array;
    pub fn mlx_array_randint(shape: *const i64, ndim: usize, low: i32, high: i32)
    -> *mut mlx_array;
    pub fn mlx_array_categorical(handle: *mut mlx_array, axis: i32) -> *mut mlx_array;
    pub fn mlx_array_categorical_uniforms_for_test(
        handle: *mut mlx_array,
        uniforms: *mut mlx_array,
        axis: i32,
    ) -> *mut mlx_array;

    // Gradient computation (callback-based - this is the MLX-native approach)
    pub fn mlx_in_grad_tracing() -> bool;
    pub fn mlx_value_and_gradients(
        loss_fn: LossFunctionPtr,
        context: *mut std::os::raw::c_void,
        input_handles: *const *mut mlx_array,
        input_count: usize,
        loss_handle: *mut *mut mlx_array,
        grad_handles: *mut *mut mlx_array,
    ) -> usize;

    // Gradient checkpointing
    pub fn mlx_checkpoint_apply(
        layer_fn: LayerFunctionPtr,
        context: *mut std::os::raw::c_void,
        input_handles: *const *mut mlx_array,
        input_count: usize,
        output_handles: *mut *mut mlx_array,
        max_outputs: usize,
    ) -> usize;

    // Comparison operations
    pub fn mlx_array_equal(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_not_equal(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_less(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_less_equal(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_greater(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_greater_equal(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;

    // Logical operations
    pub fn mlx_array_logical_and(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_logical_or(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_logical_not(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_where(
        condition: *mut mlx_array,
        x: *mut mlx_array,
        y: *mut mlx_array,
    ) -> *mut mlx_array;

    // Advanced reduction operations
    pub fn mlx_array_argmax(handle: *mut mlx_array, axis: i32, keepdims: bool) -> *mut mlx_array;
    pub fn mlx_array_argmin(handle: *mut mlx_array, axis: i32, keepdims: bool) -> *mut mlx_array;
    pub fn mlx_array_max(
        handle: *mut mlx_array,
        axes: *const i32,
        axes_len: usize,
        keepdims: bool,
    ) -> *mut mlx_array;
    pub fn mlx_array_min(
        handle: *mut mlx_array,
        axes: *const i32,
        axes_len: usize,
        keepdims: bool,
    ) -> *mut mlx_array;
    pub fn mlx_array_prod(
        handle: *mut mlx_array,
        axes: *const i32,
        axes_len: usize,
        keepdims: bool,
    ) -> *mut mlx_array;
    pub fn mlx_array_var(
        handle: *mut mlx_array,
        axes: *const i32,
        axes_len: usize,
        keepdims: bool,
        ddof: i32,
    ) -> *mut mlx_array;
    pub fn mlx_array_std(
        handle: *mut mlx_array,
        axes: *const i32,
        axes_len: usize,
        keepdims: bool,
        ddof: i32,
    ) -> *mut mlx_array;
    pub fn mlx_array_cumsum(handle: *mut mlx_array, axis: i32) -> *mut mlx_array;
    pub fn mlx_array_cumprod(handle: *mut mlx_array, axis: i32) -> *mut mlx_array;

    // Array manipulation operations
    pub fn mlx_array_pad(
        handle: *mut mlx_array,
        pad_width: *const i32,
        ndim: usize,
        constant_value: f32,
    ) -> *mut mlx_array;
    pub fn mlx_array_roll(handle: *mut mlx_array, shift: i32, axis: i32) -> *mut mlx_array;
    pub fn mlx_array_split_multi(
        handle: *mut mlx_array,
        indices_or_sections: i32,
        axis: i32,
        out_handles: *mut u64,
        max_outputs: usize,
    ) -> usize;
    /// Unequal split: `indices` are the N-1 cut points on `axis`, producing
    /// N sections through a single Split primitive (one GPU dispatch).
    pub fn mlx_array_split_indices(
        handle: *mut mlx_array,
        indices: *const i64,
        indices_len: usize,
        axis: i32,
        out_handles: *mut u64,
        max_outputs: usize,
    ) -> usize;
    pub fn mlx_array_tile(
        handle: *mut mlx_array,
        reps: *const i32,
        reps_len: usize,
    ) -> *mut mlx_array;
    pub fn mlx_array_repeat(handle: *mut mlx_array, repeats: i32, axis: i32) -> *mut mlx_array;
    pub fn mlx_array_squeeze(
        handle: *mut mlx_array,
        axes: *const i32,
        axes_len: usize,
    ) -> *mut mlx_array;
    pub fn mlx_array_expand_dims(handle: *mut mlx_array, axis: i32) -> *mut mlx_array;
    pub fn mlx_array_broadcast_to(
        handle: *mut mlx_array,
        shape: *const i64,
        ndim: usize,
    ) -> *mut mlx_array;

    // Additional math operations
    pub fn mlx_array_abs(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_negative(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_sign(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_sqrt(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_square(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_power(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_sin(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_cos(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_tanh(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_erf(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_floor(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_ceil(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_round(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_floor_divide(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_remainder(lhs: *mut mlx_array, rhs: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_reciprocal(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_log10(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_log2(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_log1p(handle: *mut mlx_array) -> *mut mlx_array;

    // NaN/Inf checking operations (GPU-native)
    pub fn mlx_array_isnan(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_isinf(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_isfinite(handle: *mut mlx_array) -> *mut mlx_array;

    // Create scalar with specific dtype (no AsType node)
    pub fn mlx_array_scalar_float_dtype(value: f64, dtype: i32) -> *mut mlx_array;

    // Compiled GELU approximate (fused kernel, matches Python nn.gelu_approx)
    pub fn mlx_gelu_approx(handle: *mut mlx_array) -> *mut mlx_array;
    // Compiled GELU exact: x * (1 + erf(x / sqrt(2))) * 0.5 (fused kernel)
    pub fn mlx_gelu_exact(handle: *mut mlx_array) -> *mut mlx_array;
    // Compiled bias + GELU exact in x's native floating dtype (zero F32 upcast)
    pub fn mlx_bias_gelu_exact(x: *mut mlx_array, bias: *mut mlx_array) -> *mut mlx_array;
    // Power spectrum |rfft(x, axis)|^2 = re^2 + im^2 as float32 [..., n_fft/2 + 1]
    pub fn mlx_fft_rfft_power(handle: *mut mlx_array, axis: i32) -> *mut mlx_array;
    // Bounds-checked strided view of an array
    pub fn mlx_array_as_strided(
        handle: *mut mlx_array,
        shape: *const i64,
        ndim: usize,
        strides: *const i64,
        offset: usize,
    ) -> *mut mlx_array;
    // Compiled GeGLU: gelu_approx(gate) * up (fused kernel)
    pub fn mlx_geglu(gate: *mut mlx_array, up: *mut mlx_array) -> *mut mlx_array;
    // Compiled logit softcap: tanh(x / softcap) * softcap (fused kernel)
    pub fn mlx_logit_softcap(x: *mut mlx_array, softcap: *mut mlx_array) -> *mut mlx_array;
    // Compiled log10 mel spectrogram clamp/norm + [T, M] -> [M, T] contiguous transpose
    pub fn mlx_mel_log_norm_transpose(
        mel: *mut mlx_array,
        floor_val: f32,
        offset: f32,
        inv_scale: f32,
    ) -> *mut mlx_array;

    // Fast operations (mlx::fast namespace)
    pub fn mlx_fast_rope(
        handle: *mut mlx_array,
        dims: i32,
        traditional: bool,
        base: f32,
        scale: f32,
        offset: i32,
    ) -> *mut mlx_array;
    /// fast::rope with array offset and optional precomputed freqs.
    /// When freqs is non-null, base is ignored (pass 0.0).
    /// freqs must be 1-D with shape [dims/2].
    pub fn mlx_fast_rope_with_freqs(
        handle: *mut mlx_array,
        dims: i32,
        traditional: bool,
        base: f32,
        scale: f32,
        offset: *mut mlx_array,
        freqs: *mut mlx_array,
    ) -> *mut mlx_array;
    /// Fused BF16 attention gate and SG8 packing. 1 = built, 0 = unsupported,
    /// -1 = construction error; all outputs are null on 0/-1.
    pub fn mlx_attention_sg8_prepare(
        gate: *mut mlx_array,
        attention: *mut mlx_array,
        values: *mut *mut mlx_array,
        packed: *mut *mut mlx_array,
        sums: *mut *mut mlx_array,
    ) -> i32;

    /// Source-style D128/M8 draft attention. 1 = built, 0 = unsupported,
    /// -1 = invalid argument/construction error; output is null on 0/-1.
    pub fn mlx_dflash2_attention(
        queries: *mut mlx_array,
        keys: *mut mlx_array,
        values: *mut mlx_array,
        mask: *mut mlx_array,
        scale: f32,
        output: *mut *mut mlx_array,
    ) -> i32;
    /// Per-loaded-model policy variant; hardware/shape/dtype guards match
    /// mlx_dflash2_attention, and disabled returns 0 with a null output.
    pub fn mlx_dflash2_attention_with_policy(
        queries: *mut mlx_array,
        keys: *mut mlx_array,
        values: *mut mlx_array,
        mask: *mut mlx_array,
        scale: f32,
        enabled: bool,
        output: *mut *mut mlx_array,
    ) -> i32;
    /// Batched multi-lane (`num_lanes in 1..=8`) DFlash2 tensor-op attention;
    /// returns token-major `[N, 8, HQ, 128]` BF16 directly on status 1, 0 when
    /// unsupported, -1 on error.
    pub fn mlx_dflash2_attention_batched_with_policy(
        queries: *mut mlx_array,
        keys: *const *mut mlx_array,
        values: *const *mut mlx_array,
        masks: *const *mut mlx_array,
        num_lanes: i32,
        scale: f32,
        enabled: bool,
        output: *mut *mut mlx_array,
    ) -> i32;
    pub fn mlx_fast_scaled_dot_product_attention(
        queries: *mut mlx_array,
        keys: *mut mlx_array,
        values: *mut mlx_array,
        scale: f32,
        mask_mode: *const std::os::raw::c_char,
        mask: *mut mlx_array,
        has_mask: bool,
    ) -> *mut mlx_array;
    /// Scaled dot-product attention with native MLX sliding window (`window_size > 0`
    /// or `-1` for no window).
    pub fn mlx_fast_scaled_dot_product_attention_windowed(
        queries: *mut mlx_array,
        keys: *mut mlx_array,
        values: *mut mlx_array,
        scale: f32,
        window_size: i32,
        mask_mode: *const std::os::raw::c_char,
        mask: *mut mlx_array,
        has_mask: bool,
    ) -> *mut mlx_array;
    pub fn mlx_fast_rms_norm(
        x: *mut mlx_array,
        weight: *mut mlx_array, // nullable
        eps: f32,
    ) -> *mut mlx_array;
    pub fn mlx_fast_layer_norm(
        x: *mut mlx_array,
        weight: *mut mlx_array, // nullable
        bias: *mut mlx_array,   // nullable
        eps: f32,
    ) -> *mut mlx_array;
    pub fn mlx_compiled_sample_full(
        logits: *mut mlx_array,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        sampler_mode: i32,
    ) -> *mut mlx_array;

    /// Return the normalized probability distribution the compiled sampler
    /// (`mlx_compiled_sample_full`) draws from, using the SAME filter chain and
    /// `sampler_mode`. Output is `softmax(filtered_logits * inv_temp)` over the
    /// last axis (filtered-out tokens are exactly 0). Stochastic MTP acceptance
    /// consumes this as the proposal density `q` (draft logits) and target
    /// density `p` (verify logits) so accept/reject + residual resampling match
    /// the draw distribution by construction. At temperature == 0 it returns a
    /// one-hot argmax distribution (callers must not rely on it at T=0 — the
    /// accept path takes its argmax-only shortcut and ignores q/p).
    pub fn mlx_compiled_sampling_distribution(
        logits: *mut mlx_array,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        sampler_mode: i32,
    ) -> *mut mlx_array;

    /// Compiled sampling using mlx::core::compile for the categorical step
    /// This matches mlx-lm's @partial(mx.compile, ...) approach
    pub fn mlx_compiled_sample_and_logprobs(
        logits: *mut mlx_array,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        sampler_mode: i32,
        out_token: *mut *mut mlx_array,
        out_logprobs: *mut *mut mlx_array,
    );

    // Stream operations
    pub fn mlx_default_stream(device_type: i32) -> mlx_stream;
    pub fn mlx_new_stream(device_type: i32) -> mlx_stream;
    pub fn mlx_set_default_stream(stream: mlx_stream);
    pub fn mlx_stream_synchronize(stream: mlx_stream);
    pub fn mlx_default_device() -> i32;
    pub fn mlx_set_default_device(device_type: i32);

    // Metal operations (for memory management).
    //
    // Fallible-FFI contract: every memory accessor below returns `i32`
    // (0 = success, -1 = caught C++ exception) and writes its measurement
    // through a caller-supplied out-pointer. This replaces the prior
    // "ambiguous sentinel `0`" contract: a real measurement of zero bytes
    // is now distinguishable from a caught exception. See
    // `crates/mlx-sys/src/mlx_stream.cpp` and `mlx_paged_profile.cpp`
    // for the C++-side rationale (lazy `metal::allocator()` construction
    // throws on no-Metal hosts; without the catch-all the unwind crosses
    // the FFI boundary and aborts the process). Pass null `out_*` to
    // ignore the value.
    pub fn mlx_metal_is_available() -> bool;
    pub fn mlx_cuda_is_available() -> bool;
    pub fn mlx_cuda_set_use_graphs(enable: bool) -> bool;
    pub fn mlx_cuda_get_use_graphs() -> bool;
    pub fn mlx_cuda_compute_capability(out_major: *mut i32, out_minor: *mut i32) -> bool;
    pub fn mlx_cuda_sm_count() -> i32;
    pub fn mlx_device_static_memory_info(out_total: *mut u64, out_is_unified: *mut bool) -> i32;
    pub fn mlx_gpu_device_name(out_buf: *mut std::ffi::c_char, buf_len: usize) -> i32;
    pub fn mlx_version() -> *const std::ffi::c_char;
    pub fn mlx_device_free_memory(out_free: *mut u64) -> i32;
    pub fn mlx_metal_is_nax_available() -> bool;
    /// Compiles and checks portable BF16/FP16 D256 attention pipelines.
    /// Auto-enabled without NAX; MLX_PORTABLE_D256_SDPA=1 forces for validation.
    pub fn mlx_metal_portable_d256_sdpa_available() -> bool;
    /// Probe whether MLX's NAX D=256 full-SDPA route exists for the
    /// effective input dtype. Returns 0 on success and writes a conservative
    /// result to `out_available`; returns -1 on invalid output or a caught C++
    /// exception. Non-Metal builds return success with `false`.
    pub fn mlx_metal_d256_full_sdpa_available(
        effective_dtype_is_float32: bool,
        out_available: *mut bool,
    ) -> i32;
    /// Mirror of MLX's D=256 Metal routing (inference, GPU stream) in
    /// `metal/mlx_stream_metal.cpp`; re-check it on every MLX bump.
    /// `batch_heads` is `batch * num_query_heads` (gates upstream #4893's
    /// half-precision `512 <= qL < 1024` fused path when `batch_heads >= 8`).
    /// Uses the same 0/-1 fallible-output contract as the capability probe.
    pub fn mlx_metal_d256_full_sdpa_would_use(
        effective_dtype_is_float32: bool,
        batch_heads: i64,
        query_head_dim: i32,
        value_head_dim: i32,
        query_length: i32,
        key_length: i32,
        do_causal: bool,
        has_array_mask: bool,
        out_would_use: *mut bool,
    ) -> i32;
    pub fn mlx_set_wired_limit(limit: u64, out_old_limit: *mut u64) -> i32;
    pub fn mlx_get_peak_memory(out_value: *mut u64) -> i32;
    pub fn mlx_get_active_memory(out_value: *mut u64) -> i32;
    pub fn mlx_get_cache_memory(out_value: *mut u64) -> i32;
    pub fn mlx_reset_peak_memory() -> i32;
    pub fn mlx_set_memory_limit(limit: u64, out_old_limit: *mut u64) -> i32;
    pub fn mlx_get_memory_limit(out_value: *mut u64) -> i32;
    pub fn mlx_set_cache_limit(limit: u64, out_old_limit: *mut u64) -> i32;
    pub fn mlx_set_thread_tf32(mode: i32);
    pub fn mlx_get_thread_tf32() -> i32;
    pub fn mlx_enable_tf32() -> bool;
    pub fn mlx_array_nbytes(handle: *mut mlx_array) -> usize;

    // Total physical system memory in bytes (Apple Silicon: unified memory
    // shared with the GPU). On macOS this matches `device_info()["memory_size"]`
    // and is sourced from `sysctlbyname("hw.memsize")` so it works
    // regardless of Metal availability. Returns 0 on success (with value
    // written to `out_value`), -1 if sysctl fails / non-macOS host. The
    // Rust profile.rs auto-sizer surfaces ProfileError on -1.
    pub fn mlx_total_system_memory(out_value: *mut u64) -> i32;

    // GPU-visible working-set bound (`MTLDevice
    // recommendedMaxWorkingSetSize`). Returns 0 on success (writes value
    // through `out_value`); returns -1 if Metal unavailable, device_info
    // is missing the entry, or an exception is caught.
    pub fn mlx_max_recommended_working_set_size(out_value: *mut u64) -> i32;

    // Wrap an existing MTL::Buffer (`void*` MTLBuffer pointer — the same
    // shape `mlx_array_get_metal_buffer` returns) as an MLX `array` view.
    // Zero-copy: the returned array retains the underlying MTL::Buffer and
    // releases that retain when the array is dropped, so the view survives the
    // original Rust buffer holder.
    //
    // - `metal_buffer_ptr`: MTL::Buffer* as `void*`
    // - `dims`/`ndim`: view shape (caller validates element-count vs
    //   buffer length)
    // - `dtype_code`: BridgeDType (FLOAT16/BFLOAT16/UINT8/etc.)
    // Returns null on unsupported platforms / null buffer / invalid args.
    pub fn mlx_array_from_metal_buffer_view(
        metal_buffer_ptr: *mut std::ffi::c_void,
        dims: *const i64,
        ndim: usize,
        dtype_code: i32,
    ) -> *mut mlx_array;

    // Same as `mlx_array_from_metal_buffer_view`, plus an optional
    // final-release callback (`release_cb(release_ctx)`).
    //
    // Unconditional ownership contract: when `release_cb` is `Some(f)`, C++
    // takes ownership of `release_ctx` immediately and guarantees calling
    // `f(release_ctx)` exactly once — either immediately before returning null
    // on any failure/unsupported build, or in the returned array's final
    // `allocator::Data` deleter strictly after `MTL::Buffer::release()`.
    // Callers must NOT also reclaim `release_ctx` when this returns null.
    pub fn mlx_array_from_metal_buffer_view_with_deleter(
        metal_buffer_ptr: *mut std::ffi::c_void,
        dims: *const i64,
        ndim: usize,
        dtype_code: i32,
        release_cb: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
        release_ctx: *mut std::ffi::c_void,
    ) -> *mut mlx_array;

    /// Segmented attention over INT8 K/V rows with one fp32 scale per
    /// (token, head): `*_k` / `*_v` int8 `[B, Hkv, n, 256]`, `*_ks` / `*_vs`
    /// float32 `[B, Hkv, n]` (token stride 1). Never falls back to the
    /// dequantizing concat (a compiled trace over it would bake the prefix
    /// length): null (message on stderr) when no segmented launch serves
    /// the block.
    pub fn mlx_segmented_sdpa_int8_forward(
        q: *mut mlx_array,
        prefix_k: *mut mlx_array,
        prefix_v: *mut mlx_array,
        prefix_ks: *mut mlx_array,
        prefix_vs: *mut mlx_array,
        new_k: *mut mlx_array,
        new_v: *mut mlx_array,
        new_ks: *mut mlx_array,
        new_vs: *mut mlx_array,
        scale: f32,
        causal: bool,
    ) -> *mut mlx_array;

    /// Per-row symmetric int8 KV quantization: BF16 `[B, H, N, 256]` ->
    /// int8 rows (`out_q`) + fp32 scales `[B, H, N]` (`out_s`), scale =
    /// max|x| / 127, q = clamp(rint(x * 127 / max), -127, 127). 0 on
    /// success, -1 (message on stderr) on error.
    pub fn mlx_kv_int8_quantize_rows(
        x: *mut mlx_array,
        out_q: *mut *mut mlx_array,
        out_s: *mut *mut mlx_array,
    ) -> i32;

    /// TEST-ONLY: the quantizer built from MLX ops (same arithmetic).
    pub fn mlx_kv_int8_quantize_rows_reference(
        x: *mut mlx_array,
        out_q: *mut *mut mlx_array,
        out_s: *mut *mut mlx_array,
    ) -> i32;

    /// int8 rows `[B, H, N, 256]` x fp32 scales `[B, H, N]` -> BF16 rows.
    /// Null (message on stderr) on error.
    pub fn mlx_kv_int8_dequantize_rows(q: *mut mlx_array, s: *mut mlx_array) -> *mut mlx_array;

    /// Per-32 symmetric INT8 + BF16 scale quantization for cached FP32 GDN states.
    pub fn mlx_state_codec_quantize_f32(
        x: *mut mlx_array,
        out_codes: *mut *mut mlx_array,
        out_scales: *mut *mut mlx_array,
    ) -> i32;
    pub fn mlx_state_codec_quantize_f32_reference(
        x: *mut mlx_array,
        out_codes: *mut *mut mlx_array,
        out_scales: *mut *mut mlx_array,
    ) -> i32;
    pub fn mlx_state_codec_dequantize_f32(
        codes: *mut mlx_array,
        scales: *mut mlx_array,
    ) -> *mut mlx_array;

    /// Fused Q/K RMSNorm + partial RoPE in one dispatch, bit-identical to
    /// `fast::rms_norm` then `fast::rope(traditional = false)` on the
    /// `[B, H, T, D]` transpose. `q` `[B, T, HQ, D]`, `k` `[B, T, HK, D]`
    /// (any strides, contiguous last axis), `wq` / `wk` `[D]`, `offsets`
    /// int32 `[B]`. Outputs `[B, HQ, T, D]` and `[B, HK, T, D]`. Returns
    /// false (message on stderr) without Metal or on a contract violation.
    pub fn mlx_qk_norm_rope(
        q: *mut mlx_array,
        k: *mut mlx_array,
        wq: *mut mlx_array,
        wk: *mut mlx_array,
        offsets: *mut mlx_array,
        eps: f32,
        base: f32,
        scale: f32,
        rope_dims: i32,
        out_q: *mut *mut mlx_array,
        out_k: *mut *mut mlx_array,
    ) -> bool;

    /// Extended fused Q/K optional RMSNorm + partial RoPE supporting both
    /// non-traditional (`traditional = false`) and traditional interleaved
    /// (`traditional = true`) pairing, and optional RMSNorm bypass
    /// (`apply_norm = false`, allowing null `wq` / `wk`).
    pub fn mlx_qk_norm_rope_ext(
        q: *mut mlx_array,
        k: *mut mlx_array,
        wq: *mut mlx_array,
        wk: *mut mlx_array,
        offsets: *mut mlx_array,
        eps: f32,
        base: f32,
        scale: f32,
        rope_dims: i32,
        traditional: bool,
        apply_norm: bool,
        out_q: *mut *mut mlx_array,
        out_k: *mut *mut mlx_array,
    ) -> bool;

    /// Standalone fused CUDA QK-Norm + non-traditional partial RoPE matching
    /// `mlx_qk_norm_rope` semantics (`q` `[B, T, HQ, D]`, `k` `[B, T, HK, D]`,
    /// plain RMSNorm weights `[D]`, `offsets` int32 `[B]` or scalar for `B == 1`).
    pub fn mlx_qk_norm_rope_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        q_weight: *mut mlx_array,
        k_weight: *mut mlx_array,
        offsets: *mut mlx_array,
        eps: f32,
        rope_base: f32,
        rope_scale: f32,
        rope_dims: i32,
        out_q: *mut *mut mlx_array,
        out_k: *mut *mut mlx_array,
    ) -> bool;

    /// Standalone fused CUDA QK-Norm + non-traditional partial RoPE with explicit
    /// per-token `positions` (`int32[B, T]`) and optional FP32 `PreciseF32` norm.
    pub fn mlx_qk_norm_rope_positions_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        q_norm_w: *mut mlx_array,
        k_norm_w: *mut mlx_array,
        positions: *mut mlx_array,
        eps: f32,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        precise_f32: bool,
        out_q: *mut *mut mlx_array,
        out_k: *mut *mut mlx_array,
    ) -> bool;

    // Strict test entry: null on unsupported segmented dispatch; no concat
    // fallback. Always the vector routes (bit-identical to MLX's vector
    // SDPA), whatever the calibrated crossover says.
    pub fn mlx_segmented_sdpa_test_forward(
        q: *mut mlx_array,
        prefix_k: *mut mlx_array,
        prefix_v: *mut mlx_array,
        new_k: *mut mlx_array,
        new_v: *mut mlx_array,
        scale: f32,
        causal: bool,
    ) -> *mut mlx_array;

    // Strict test entry for the simdgroup-matrix tile route of a causal
    // verify block: null (message on stderr) when this device or block
    // cannot take it.
    pub fn mlx_segmented_sdpa_test_forward_tile(
        q: *mut mlx_array,
        prefix_k: *mut mlx_array,
        prefix_v: *mut mlx_array,
        new_k: *mut mlx_array,
        new_v: *mut mlx_array,
        scale: f32,
    ) -> *mut mlx_array;

    /// TEST-ONLY: the tile dispatch this device plans for a causal block:
    /// `out[0..5]` = tile keys, stage-1 threads, threadgroup bytes,
    /// partitions, the tile pipeline's maxTotalThreadsPerThreadgroup.
    /// 1 supported, 0 unsupported, -1 without Metal / on error.
    pub fn mlx_segmented_sdpa_test_tile_plan(
        q_heads: i32,
        kv_heads: i32,
        rows: i32,
        total_length: i32,
        out: *mut u32,
    ) -> i32;

    // Strict test entry for the tensor-op (NAX) route of a causal verify
    // block: null (message on stderr) when this device, block or Q layout
    // cannot take it.
    pub fn mlx_segmented_sdpa_test_forward_nax(
        q: *mut mlx_array,
        prefix_k: *mut mlx_array,
        prefix_v: *mut mlx_array,
        new_k: *mut mlx_array,
        new_v: *mut mlx_array,
        scale: f32,
    ) -> *mut mlx_array;

    /// TEST-ONLY: the tensor-op dispatch this device plans for a causal
    /// block: `out[0..6]` = M, tile keys, stage-1 threads, threadgroup
    /// bytes, partitions, the pipeline's maxTotalThreadsPerThreadgroup.
    /// 1 supported, 0 unsupported (no NAX included), -1 without Metal / on
    /// error.
    pub fn mlx_segmented_sdpa_test_nax_plan(
        q_heads: i32,
        kv_heads: i32,
        rows: i32,
        total_length: i32,
        out: *mut u32,
    ) -> i32;

    /// TEST-ONLY, platform independent: the NAX partition policy with an
    /// explicit experiment toggle and the usual MLX_SDPA_BLOCKS override.
    pub fn mlx_segmented_sdpa_test_nax_partition_count(
        total_length: i32,
        tile_n: i32,
        blocks_override: i32,
        keys512: bool,
    ) -> i32;

    /// TEST-ONLY: arbitrary split counts require512-key policy and a bounded reducer.
    pub fn mlx_segmented_sdpa_test_nax_exact_partition_count(
        total_length: i32,
        tile_n: i32,
        blocks_override: i32,
        keys512: bool,
        exact_splits: bool,
        bounded_reducer: bool,
    ) -> i32;

    /// TEST-ONLY, platform independent: the tensor-op planner over
    /// synthetic pipeline limits; `out[0..5]` = M, tile keys, stage-1
    /// threads, threadgroup bytes, partitions for `total_length` keys under
    /// `blocks_override` (MLX_SDPA_BLOCKS, 0 = policy).
    pub fn mlx_segmented_sdpa_test_verify_nax_plan(
        rows: i32,
        gqa_factor: i32,
        total_length: i32,
        blocks_override: i32,
        stage1_width: usize,
        stage1_max_threads: usize,
        stage1_static_memory: usize,
        device_max_memory: usize,
        stage2_width: usize,
        stage2_max_threads: usize,
        stage2_static_memory: usize,
        out: *mut u32,
    ) -> i32;

    /// TEST-ONLY, platform independent: the tile planner over synthetic
    /// pipeline limits; `out` as `mlx_segmented_sdpa_test_tile_plan`, with
    /// the partition count for `total_length` keys under `blocks_override`
    /// (MLX_SDPA_BLOCKS, 0 = policy).
    pub fn mlx_segmented_sdpa_test_verify_tile_plan(
        rows: i32,
        gqa_factor: i32,
        total_length: i32,
        blocks_override: i32,
        stage1_width: usize,
        stage1_max_threads: usize,
        stage1_static_memory: usize,
        device_max_memory: usize,
        stage2_width: usize,
        stage2_max_threads: usize,
        stage2_static_memory: usize,
        out: *mut u32,
    ) -> i32;

    // Widest query chunk both segmented launches support for `gqa_factor`:
    // 0 when segmented SDPA is not supported here (the caller takes
    // concatenated SDPA), -1 when its prebuilt kernels are missing from
    // paged_attn.metallib (a packaging error the caller must surface; message
    // on stderr). The forward entry points return null for that error instead
    // of falling back.
    pub fn mlx_segmented_sdpa_max_query_length(gqa_factor: i32) -> i32;

    pub fn mlx_segmented_sdpa_test_plan(
        query_length: i32,
        gqa_factor: i32,
        two_pass: bool,
        partitions: i32,
        stage1_width: usize,
        stage1_max_threads: usize,
        stage1_static_memory: usize,
        device_max_memory: usize,
        stage2_width: usize,
        stage2_max_threads: usize,
        stage2_static_memory: usize,
        out_stage1_threads: *mut u32,
        out_stage2_threads: *mut u32,
    ) -> i32;

    pub fn mlx_segmented_sdpa_test_verify_route(
        rows: i32,
        max_query_length: i32,
        head_two_pass: bool,
        head_partitions: i32,
        tail_two_pass: bool,
        tail_partitions: i32,
        unified_supported: bool,
    ) -> i32;

    pub fn mlx_segmented_sdpa_test_verify_plan(
        rows: i32,
        gqa_factor: i32,
        partitions: i32,
        stage1_width: usize,
        stage1_max_threads: usize,
        stage1_static_memory: usize,
        device_max_memory: usize,
        stage2_width: usize,
        stage2_max_threads: usize,
        stage2_static_memory: usize,
        out_stage1_threads: *mut u32,
    ) -> i32;

    pub fn mlx_segmented_sdpa_test_device_verify_route(
        q_heads: i32,
        kv_heads: i32,
        rows: i32,
        prefix_n: i32,
        out_device_class: *mut std::ffi::c_char,
    ) -> i32;

    /// TEST-ONLY: raw Metal limits of the one-call verify kernel and MLX's
    /// reduction kernel, read without the launch planner: `out[0..7]` =
    /// verify {thread execution width, max threads per threadgroup, static
    /// threadgroup memory}, reduction {same three}, device max threadgroup
    /// memory. -1 without Metal or on error.
    pub fn mlx_segmented_sdpa_test_verify_pipeline_limits(
        gqa: i32,
        rows: i32,
        partitions: i32,
        out: *mut u64,
    ) -> i32;

    /// TEST-ONLY: the key count (prefix + new rows) from which the production
    /// segmented entry takes a block kernel: the crossover this process
    /// calibrated (measured now if not yet). -1 without Metal or on error.
    pub fn mlx_segmented_sdpa_test_block_min_keys() -> i32;

    /// TEST-ONLY: the crossover calibration record (measured now if not
    /// yet): per point `keys`, `vector_seconds`, `block_seconds` (up to
    /// `capacity`), the calibration's wall time, its samples' GPU time, the
    /// block kernel timed
    /// (0 none, 1 tile, 2 tensor-op) and the selected crossover. Returns the
    /// point count (0 when the measurement failed), -1 without Metal or on
    /// error.
    pub fn mlx_segmented_sdpa_test_block_calibration(
        keys: *mut i32,
        vector_seconds: *mut f64,
        block_seconds: *mut f64,
        capacity: usize,
        out_elapsed_ms: *mut f64,
        out_gpu_ms: *mut f64,
        out_block_kernel: *mut i32,
        out_result: *mut i32,
    ) -> i32;

    /// TEST-ONLY, platform independent: the crossover selection over
    /// per-point seconds (`select_segmented_block_min_keys`); -1 on null
    /// input.
    pub fn mlx_segmented_sdpa_test_select_block_min_keys(
        keys: *const i32,
        vector_seconds: *const f64,
        block_seconds: *const f64,
        count: usize,
    ) -> i32;

    /// TEST-ONLY, platform independent: FNV-1a 64 digests of the segmented
    /// planners and vector-SDPA policy over a fixed sweep for one device
    /// class, written to `out_digests[0..6]`; returns the number of inputs.
    pub fn mlx_segmented_sdpa_test_plan_digests(
        device_class: std::ffi::c_char,
        blocks_override: i32,
        out_digests: *mut u64,
    ) -> i64;

    // Fused forward step - single FFI call for entire forward pass
    // This reduces FFI overhead from ~300 calls to 1 call per token
    // Uses array offsets for batched generation with proper per-sequence RoPE positions.
    pub fn mlx_qwen3_forward_step(
        // Input
        input_ids: *mut mlx_array, // [batch, seq_len]
        // Model weights
        embedding_weight: *mut mlx_array,          // [vocab, hidden]
        layer_weights: *const *mut mlx_array,      // [num_layers * 11]
        layer_quant_scales: *const *mut mlx_array, // [num_layers * 7] or null
        layer_quant_biases: *const *mut mlx_array, // [num_layers * 7] or null
        embedding_quant_scales: *mut mlx_array,
        embedding_quant_biases: *mut mlx_array,
        quant_group_size: i32,
        quant_bits: i32,
        quant_mode: *const std::ffi::c_char,
        num_layers: i32,
        final_norm_weight: *mut mlx_array, // [hidden]
        lm_head_weight: *mut mlx_array,    // null if tied
        tie_word_embeddings: bool,
        // Model config
        hidden_size: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        rope_theta: f32,
        norm_eps: f32,
        // KV cache inputs (null for prefill without cache)
        kv_keys_in: *const *mut mlx_array,   // [num_layers] or null
        kv_values_in: *const *mut mlx_array, // [num_layers] or null
        cache_idx_in: i32,                   // Shared cache write position
        // Array offsets for batched generation
        rope_offsets: *mut mlx_array, // [batch] - per-sequence RoPE offsets
        left_padding: *mut mlx_array, // [batch] left padding; null = no row padded, one-token step unmasked
        // Outputs
        out_logits: *mut *mut mlx_array,    // [batch, seq_len, vocab]
        out_kv_keys: *mut *mut mlx_array,   // [num_layers]
        out_kv_values: *mut *mut mlx_array, // [num_layers]
        out_cache_idx: *mut i32,            // Updated write position
    );

    /// Create an opaque fused Qwen3 decode plan (pre-stacks QKV and Gate+Up,
    /// pre-transposes dense weights, caches eps scalar).
    pub fn mlx_qwen3_fused_plan_create(
        embedding_weight: *mut mlx_array,
        embedding_quant_scales: *mut mlx_array,
        embedding_quant_biases: *mut mlx_array,
        layer_weights: *const *mut mlx_array,
        layer_quant_scales: *const *mut mlx_array,
        layer_quant_biases: *const *mut mlx_array,
        quant_group_size: i32,
        quant_bits: i32,
        quant_mode: *const std::ffi::c_char,
        num_layers: i32,
        final_norm_weight: *mut mlx_array,
        lm_head_weight: *mut mlx_array,
        lm_head_quant_scales: *mut mlx_array,
        lm_head_quant_biases: *mut mlx_array,
        tie_word_embeddings: bool,
        hidden_size: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        intermediate_size: i32,
        rope_theta: f32,
        norm_eps: f32,
    ) -> *mut mlx_qwen3_fused_plan;

    /// Destroy an opaque fused Qwen3 decode plan.
    pub fn mlx_qwen3_fused_plan_destroy(plan: *mut mlx_qwen3_fused_plan);

    /// Fused [optional bias] + scaled delta + residual add + RMSNorm.
    pub fn mlx_fused_add_scaled_bias_rmsnorm(
        x: *mut mlx_array,
        delta: *mut mlx_array,
        bias_opt: *mut mlx_array,
        w: *mut mlx_array,
        eps_f32: f32,
        res_scale: f32,
        out_h: *mut *mut mlx_array,
        out_normed: *mut *mut mlx_array,
    ) -> bool;

    /// Fused [optional bias] + stacked SwiGLU (`is_swiglu=true`) or PyTorch GLU (`is_swiglu=false`).
    pub fn mlx_stacked_gate_bias(
        stacked: *mut mlx_array,
        bias_opt: *mut mlx_array,
        is_swiglu: bool,
    ) -> *mut mlx_array;

    /// AOT Metal bidirectional Steel / Steel-NAX FlashAttention for head_dim=160.
    pub fn mlx_cohere_asr_sdpa_d160_metal(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        scale: f32,
        emit_btd_output: bool,
        force_non_nax: bool,
    ) -> *mut mlx_array;

    /// AOT Metal 0-barrier per-head QK RMSNorm + non-traditional RoPE.
    pub fn mlx_cohere_asr_qk_norm_rope_metal(
        q: *mut mlx_array,
        k: *mut mlx_array,
        wq: *mut mlx_array,
        wk: *mut mlx_array,
        offsets: *mut mlx_array,
        eps: f32,
        base: f32,
        scale: f32,
        rope_dims: i32,
        out_q: *mut *mut mlx_array,
        out_k: *mut *mut mlx_array,
    ) -> bool;

    /// AOT Metal fused GLU + K=9 pad=4 depthwise Conv1d + dw_bias + SiLU.
    pub fn mlx_cohere_asr_glu_dwconv1d_bias_silu_metal(
        pw1_out: *mut mlx_array,
        pw1_bias_opt: *mut mlx_array,
        dw_weight_kc: *mut mlx_array,
        dw_bias: *mut mlx_array,
    ) -> *mut mlx_array;

    /// AOT Metal standalone K=9 pad=4 depthwise Conv1d + dw_bias + SiLU.
    pub fn mlx_cohere_asr_dwconv1d_bias_silu_metal(
        x: *mut mlx_array,
        dw_weight_kc: *mut mlx_array,
        dw_bias: *mut mlx_array,
    ) -> *mut mlx_array;

    /// AOT Metal vectorized T4 silu(x + bias).
    pub fn mlx_cohere_asr_bias_silu_metal(
        x: *mut mlx_array,
        bias: *mut mlx_array,
    ) -> *mut mlx_array;

    /// AOT Metal fused conv6 silu(x + bias) + NHWC->NCHW flatten.
    pub fn mlx_cohere_asr_bias_silu_nchw_flat_metal(
        x: *mut mlx_array,
        bias: *mut mlx_array,
    ) -> *mut mlx_array;

    /// AOT Metal 0-barrier fused QK RMSNorm + non-traditional RoPE + in-place KV cache store.
    pub fn mlx_cohere_asr_qk_norm_rope_kv_store_metal(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        wq: *mut mlx_array,
        wk: *mut mlx_array,
        k_cache_in: *mut mlx_array,
        v_cache_in: *mut mlx_array,
        offsets: *mut mlx_array,
        cache_offset: i32,
        eps: f32,
        base: f32,
        scale: f32,
        rope_dims: i32,
        out_q: *mut *mut mlx_array,
        out_k_cache: *mut *mut mlx_array,
        out_v_cache: *mut *mut mlx_array,
    ) -> bool;

    /// AOT Metal 0-barrier fused per-head RMSNorm + [B,T,H*D] -> contiguous [B,H,T,D].
    pub fn mlx_cohere_asr_head_rmsnorm_bhtd_metal(
        x: *mut mlx_array,
        w: *mut mlx_array,
        num_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> *mut mlx_array;

    /// AOT Metal pure-SIMD BF16 M=1 GEMV (0-budget weight).
    pub fn mlx_cohere_asr_bf16_linear_m1_metal(
        x: *mut mlx_array,
        w_nk: *mut mlx_array,
    ) -> *mut mlx_array;

    /// AOT Metal SRAM producer-consumer fused residual add + RMSNorm + BF16 M=1 GEMV.
    pub fn mlx_cohere_asr_bf16_add_rmsnorm_linear_m1_metal(
        h_in: *mut mlx_array,
        delta: *mut mlx_array,
        norm_w: *mut mlx_array,
        w_nk: *mut mlx_array,
        eps: f32,
        out_h: *mut *mut mlx_array,
        out_y: *mut *mut mlx_array,
    ) -> bool;

    /// AOT Metal SRAM producer-consumer fused Layer-0 embed + RMSNorm + BF16 M=1 GEMV.
    pub fn mlx_cohere_asr_bf16_embed_rmsnorm_linear_m1_metal(
        tok_id: *mut mlx_array,
        emb_w: *mut mlx_array,
        norm_w: *mut mlx_array,
        w_nk: *mut mlx_array,
        eps: f32,
        out_h0: *mut *mut mlx_array,
        out_y: *mut *mut mlx_array,
    ) -> bool;

    /// AOT Metal triple-fused residual add + RMSNorm + stacked gate/up BF16 M=1 GEMV + SwiGLU.
    pub fn mlx_cohere_asr_bf16_add_rmsnorm_gate_up_swiglu_m1_metal(
        h_in: *mut mlx_array,
        delta: *mut mlx_array,
        norm_w: *mut mlx_array,
        w_gate_up_nk: *mut mlx_array,
        eps: f32,
        out_h: *mut *mut mlx_array,
        out_act: *mut *mut mlx_array,
    ) -> bool;

    /// AOT Metal fused final add_rmsnorm + tied lm_head + 2-stage deterministic argmax (M=1).
    pub fn mlx_cohere_asr_bf16_add_rmsnorm_lm_head_argmax_m1_metal(
        h_in: *mut mlx_array,
        delta: *mut mlx_array,
        norm_w: *mut mlx_array,
        emb_w: *mut mlx_array,
        eps: f32,
    ) -> *mut mlx_array;

    /// AOT Metal standalone 2-stage parallel deterministic argmax along last axis.
    pub fn mlx_cohere_asr_argmax_2stage_metal(x: *mut mlx_array) -> *mut mlx_array;

    /// AOT Metal fused M=1 D=128 BF16 SDPA (+ optional per-head Q RMSNorm, 0-budget KV).
    pub fn mlx_cohere_asr_sdpa_m1_bf16_metal(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        k_len: i32,
        scale: f32,
        q_norm_w_opt: *mut mlx_array,
        norm_eps: f32,
    ) -> *mut mlx_array;

    /// AOT Metal fused deterministic SplitMix64 Box-Muller dither + pre-emphasis + symmetric zero-pad.
    pub fn mlx_cohere_asr_dither_preemph_pad_f32(
        pcm: *mut mlx_array,
        pad: i32,
        dither: f32,
        preemph: f32,
    ) -> *mut mlx_array;

    /// Create an opaque fused Cohere-ASR v2 FastConformer encoder + cross-KV plan.
    pub fn mlx_cohere_asr_encoder_plan_create(
        subsampler_weights: *const *mut mlx_array,
        subsampler_linear_scales: *mut mlx_array,
        subsampler_linear_biases: *mut mlx_array,
        layer_weights: *const *mut mlx_array,
        layer_quant_scales: *const *mut mlx_array,
        layer_quant_biases: *const *mut mlx_array,
        out_norm_weight: *mut mlx_array,
        bridge_weight: *mut mlx_array,
        bridge_scales: *mut mlx_array,
        bridge_biases: *mut mlx_array,
        cross_kv_weights: *const *mut mlx_array,
        cross_kv_scales: *const *mut mlx_array,
        cross_kv_biases: *const *mut mlx_array,
        num_layers: i32,
        num_dec_layers: i32,
        hidden_size: i32,
        num_heads: i32,
        head_dim: i32,
        intermediate_size: i32,
        conv_kernel_size: i32,
        subsampling_channels: i32,
        rope_theta: f32,
        norm_eps: f32,
        ff_residual_scale: f32,
        word_timestamp_layer: i32,
        word_boundary_layer: i32,
        dec_num_heads: i32,
        dec_head_dim: i32,
        quant_group_size: i32,
        quant_bits: i32,
        quant_mode: *const std::ffi::c_char,
    ) -> *mut mlx_cohere_asr_encoder_plan;

    /// Destroy an opaque fused Cohere-ASR v2 encoder plan.
    pub fn mlx_cohere_asr_encoder_plan_destroy(plan: *mut mlx_cohere_asr_encoder_plan);

    /// Execute the entire Cohere-ASR v2 encoder + bridge + cross-KV precompute in 1 FFI call.
    pub fn mlx_cohere_asr_encoder_plan_forward(
        plan: *const mlx_cohere_asr_encoder_plan,
        mel: *mut mlx_array,
        want_timestamp_tap: bool,
        want_boundary_tap: bool,
        out_cross_k: *mut *mut mlx_array,
        out_cross_v: *mut *mut mlx_array,
        out_tap_timestamp: *mut *mut mlx_array,
        out_tap_boundary: *mut *mut mlx_array,
    ) -> bool;

    /// Create an opaque fused Cohere-ASR v2 cross-attention decoder plan.
    pub fn mlx_cohere_asr_decoder_plan_create(
        embedding_weight: *mut mlx_array,
        embedding_quant_scales: *mut mlx_array,
        embedding_quant_biases: *mut mlx_array,
        layer_weights: *const *mut mlx_array,
        layer_quant_scales: *const *mut mlx_array,
        layer_quant_biases: *const *mut mlx_array,
        final_norm_weight: *mut mlx_array,
        num_layers: i32,
        hidden_size: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        intermediate_size: i32,
        vocab_size: i32,
        rope_theta: f32,
        norm_eps: f32,
        quant_group_size: i32,
        quant_bits: i32,
        quant_mode: *const std::ffi::c_char,
    ) -> *mut mlx_cohere_asr_decoder_plan;

    /// Destroy an opaque fused Cohere-ASR v2 decoder plan.
    pub fn mlx_cohere_asr_decoder_plan_destroy(plan: *mut mlx_cohere_asr_decoder_plan);

    /// Execute one fused Cohere-ASR v2 decoder prefill/decode step in 1 FFI call.
    pub fn mlx_cohere_asr_decoder_plan_step(
        plan: *const mlx_cohere_asr_decoder_plan,
        input_ids: *mut mlx_array,
        self_kv_keys_in: *const *mut mlx_array,
        self_kv_values_in: *const *mut mlx_array,
        cross_k_in: *const *mut mlx_array,
        cross_v_in: *const *mut mlx_array,
        cache_idx_in: i32,
        rope_offsets: *mut mlx_array,
        kv_buffers_exclusive: bool,
        min_kv_capacity: i32,
        return_argmax: bool,
        out_result: *mut *mut mlx_array,
        out_kv_keys: *mut *mut mlx_array,
        out_kv_values: *mut *mut mlx_array,
        out_cache_idx: *mut i32,
    ) -> bool;

    /// Execute `num_steps` fused Cohere-ASR v2 greedy decode steps in 1 FFI call.
    pub fn mlx_cohere_asr_decoder_plan_decode_steps(
        plan: *const mlx_cohere_asr_decoder_plan,
        start_token: *mut mlx_array,
        num_steps: i32,
        self_kv_keys_in: *const *mut mlx_array,
        self_kv_values_in: *const *mut mlx_array,
        cross_k_in: *const *mut mlx_array,
        cross_v_in: *const *mut mlx_array,
        cache_idx_in: i32,
        kv_buffers_exclusive: bool,
        min_kv_capacity: i32,
        out_tokens: *mut *mut mlx_array,
        out_kv_keys: *mut *mut mlx_array,
        out_kv_values: *mut *mut mlx_array,
        out_cache_idx: *mut i32,
    ) -> bool;

    /// Execute one fused Qwen3 decode/prefill step using the prebuilt plan.
    pub fn mlx_qwen3_fused_decode_step(
        plan: *const mlx_qwen3_fused_plan,
        input_ids: *mut mlx_array,
        input_embeds: *mut mlx_array,
        kv_keys_in: *const *mut mlx_array,
        kv_values_in: *const *mut mlx_array,
        cache_idx_in: i32,
        rope_offsets: *mut mlx_array,
        left_padding: *mut mlx_array,
        last_token_only: bool,
        kv_buffers_exclusive: bool,
        min_kv_capacity: i32,
        out_hidden: *mut *mut mlx_array,
        out_logits: *mut *mut mlx_array,
        out_kv_keys: *mut *mut mlx_array,
        out_kv_values: *mut *mut mlx_array,
        out_cache_idx: *mut i32,
    ) -> bool;

    /// Create an opaque fused Qwen3-TTS CodePredictor plan.
    pub fn mlx_qwen3_tts_predictor_plan_create(
        layer_weights: *const *mut mlx_array,
        layer_quant_scales: *const *mut mlx_array,
        layer_quant_biases: *const *mut mlx_array,
        quant_group_size: i32,
        quant_bits: i32,
        quant_mode: *const std::ffi::c_char,
        num_layers: i32,
        final_norm_weight: *mut mlx_array,
        hidden_size: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        intermediate_size: i32,
        rope_theta: f32,
        norm_eps: f32,
        num_code_groups: i32,
        vocab_size: i32,
        lm_head_weights: *const *mut mlx_array,
        lm_head_biases: *const *mut mlx_array,
        lm_head_quant_scales: *const *mut mlx_array,
        lm_head_quant_biases: *const *mut mlx_array,
        proj_weight: *mut mlx_array,
        proj_bias: *mut mlx_array,
        proj_quant_scales: *mut mlx_array,
        proj_quant_biases: *mut mlx_array,
        codec_embedding: *mut mlx_array,
        residual_embeddings: *const *mut mlx_array,
        projected_codec_embedding: *mut mlx_array,
        projected_residual_embeddings: *const *mut mlx_array,
        projected_codec_input_dtype: i32,
    ) -> *mut mlx_qwen3_tts_predictor_plan;

    /// Destroy an opaque fused Qwen3-TTS CodePredictor plan.
    pub fn mlx_qwen3_tts_predictor_plan_destroy(plan: *mut mlx_qwen3_tts_predictor_plan);

    /// Execute all autoregressive Qwen3-TTS CodePredictor steps in one FFI call
    /// using in-place KV row stores (zero Concatenate copies).
    pub fn mlx_qwen3_tts_code_predictor_step(
        plan: *const mlx_qwen3_tts_predictor_plan,
        hidden: *mut mlx_array,
        tok0: *mut mlx_array,
        keys: *mut mlx_array,
        kv_keys_in: *const *mut mlx_array,
        kv_values_in: *const *mut mlx_array,
        kv_buffers_exclusive: bool,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        out_all_codes: *mut *mut mlx_array,
        out_summed_embed: *mut *mut mlx_array,
        out_kv_keys: *mut *mut mlx_array,
        out_kv_values: *mut *mut mlx_array,
    ) -> bool;

}

#[cfg(windows)]
unsafe extern "C" {
    /// Registers the addon, NVRTC, and cuDNN runtime directories with
    /// `AddDllDirectory` so dynamic bare-name DLL loads
    /// (`nvrtc-builtins64_*.dll`, `nvJitLink_130_0.dll`, `cudnn_*64_9.dll`)
    /// succeed under hosts that restrict search order with
    /// `SetDefaultDllDirectories` (`cuda/mlx_nvrtc_headers_cuda.cpp`).
    /// False with the reason in `error_out` (NUL-terminated UTF-8, truncated
    /// to `error_capacity`).
    pub fn mlx_windows_register_runtime_dll_dirs(
        error_out: *mut std::ffi::c_char,
        error_capacity: usize,
    ) -> bool;

    /// Installs NVRTC's bundled CUDA headers under `root` (UTF-16, `root_len`
    /// units) and sets `CUDA_HOME` for MLX's JIT
    /// (`cuda/mlx_nvrtc_headers_cuda.cpp`). False with the reason in
    /// `error_out` (NUL-terminated UTF-8, truncated to `error_capacity`).
    pub fn mlx_nvrtc_install_bundled_headers(
        root: *const u16,
        root_len: usize,
        error_out: *mut std::ffi::c_char,
        error_capacity: usize,
    ) -> bool;
}

// ============================================================================
// Metal Buffer Extraction FFI
// ============================================================================
//
// These functions extract Metal buffer pointers from MLX arrays for use
// with external Metal kernel dispatch (e.g., Rust metal crate).
//
// IMPORTANT: Only valid when Metal backend is available (macOS with GPU).
// On CPU-only builds or non-macOS platforms, buffer pointers are NOT MTLBuffer*.
//
// Note: mlx_metal_is_available() is already declared earlier in this file.

unsafe extern "C-unwind" {
    /// Get the raw Metal buffer pointer from an MLX array
    /// Returns the MTLBuffer* as a void* for FFI compatibility
    /// Returns nullptr if:
    ///   - handle is null
    ///   - Metal/GPU is not available (buffer would not be MTLBuffer*)
    ///   - array has no data
    pub fn mlx_array_get_metal_buffer(handle: *mut mlx_array) -> *mut std::ffi::c_void;

    /// Get the byte offset into the Metal buffer for this array
    /// This is needed for sliced/strided arrays that share a buffer
    /// Note: Returns bytes (MLX's offset() is already in bytes)
    pub fn mlx_array_get_buffer_offset(handle: *mut mlx_array) -> usize;

    /// Get the data size of the array in number of ELEMENTS (not bytes)
    /// To get bytes, multiply by itemsize from mlx_array_get_itemsize()
    pub fn mlx_array_get_data_size(handle: *mut mlx_array) -> usize;

    /// Get the backing allocator buffer size in bytes for an already-available
    /// array, or 0 if unavailable / null / empty. Never triggers evaluation.
    pub fn mlx_array_get_buffer_size(handle: *mut mlx_array) -> usize;

    /// Get the item size in bytes for the array's dtype
    pub fn mlx_array_get_itemsize(handle: *mut mlx_array) -> usize;

    /// Synchronize - ensure all MLX operations are complete
    /// Call this before dispatching external Metal kernels
    pub fn mlx_metal_synchronize();

}

// ================================================================================
// Paged ops test helpers (defined in `mlx_paged_ops.cpp`)
//
// These exist solely so the unit tests in
// `crates/mlx-paged-attn/tests/paged_ops_smoke.rs` can exercise the
// C++ `PagedKVWrite` / `PagedAttention` primitives' `is_equivalent`
// and `vjp` semantics without standing up a separate C++ test runner.
// ================================================================================

unsafe extern "C-unwind" {
    /// Emit the MLX C++ `paged_attention(...)` Custom primitive and return the
    /// lazy on-device output array. Returns null for bridge/factory validation
    /// errors so callers can fall back to a conservative attention path. GPU
    /// dispatch errors still occur later when MLX evaluates the returned array.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_paged_attention_forward(
        q: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        block_table: *mut mlx_array,
        seq_lens: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        scale: f32,
        softcap: f32,
        sliding_window: i32,
        block_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
        kv_dtype: u8,
    ) -> *mut mlx_array;

    /// Per-call grouped partition count, captured in the lazy primitive.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_paged_attention_forward_with_plan(
        q: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        block_table: *mut mlx_array,
        seq_lens: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        scale: f32,
        softcap: f32,
        sliding_window: i32,
        block_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
        kv_dtype: u8,
        route_hint: u8,
        grouped_stripes: u32,
        score_scales: *mut mlx_array,
    ) -> *mut mlx_array;

    /// Emit the MLX C++ `paged_attention_varlen(...)` Custom primitive and
    /// return its lazy on-device output. `q` is flat over all query tokens;
    /// `cu_seqlens_q` maps those rows to the compact per-sequence rows in
    /// `block_table` and `seq_lens`. Returns null for bridge/factory validation
    /// errors; GPU dispatch errors surface when MLX evaluates the output.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_paged_attention_varlen_forward(
        q: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        block_table: *mut mlx_array,
        seq_lens: *mut mlx_array,
        cu_seqlens_q: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        scale: f32,
        softcap: f32,
        sliding_window: i32,
        block_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
        kv_dtype: u8,
        score_scales: *mut mlx_array,
    ) -> *mut mlx_array;

    /// The decode kernels' INT8 query codes by the paged tile's quantizer:
    /// `q` `[rows, num_q_heads, 128 | 256]` bf16 at `positions` `[rows]`
    /// int32 (each row's KV index). Rows at or past `from` write their codes
    /// as bf16 integers and the tile's score scale (1/sqrt(D) literal x the
    /// row scale) per query head; rows below copy `q` and `scale`. Writes the
    /// lazy codes `[rows, num_q_heads, head_size]` and score scales `[rows,
    /// num_q_heads]` f32; false on a validation error. `score_scales` of
    /// `mlx_paged_attention_forward_with_plan` /
    /// `mlx_paged_attention_varlen_forward` (INT8 pages, nullable) take them.
    pub fn mlx_paged_query_codes_forward(
        q: *mut mlx_array,
        positions: *mut mlx_array,
        from: u32,
        scale: f32,
        out_codes: *mut *mut mlx_array,
        out_score_scales: *mut *mut mlx_array,
    ) -> bool;

    /// In-place prefill / verify attention of one sequence's chunk over the
    /// block-paged pool, its rows already stored (Splash
    /// `PagedAttention::addPrefill`). `q` `[rows, num_q_heads, head_size]`;
    /// `block_table` int32 with at least ceil((committed + rows) /
    /// block_size) entries; `workspace` f32 of at least the launch's
    /// partials and statistics (`mlx_paged_attn::prefill_plan`). `max_splits`
    /// is 32 for a prefill chunk (rows <= 2048) and 128 for a verify block
    /// (rows <= 8). `int8_queries` (INT8 pages only) takes the q8q split,
    /// which scores INT8 query codes against the INT8 keys. Writes the lazy
    /// `[rows, num_q_heads, head_size]` bf16 attention and the workspace
    /// (same buffer, ordered after this launch) to the out pointers; false
    /// on a validation error.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_paged_prefill_attention_forward(
        q: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        block_table: *mut mlx_array,
        workspace: *mut mlx_array,
        committed_tokens: i32,
        splits: i32,
        max_splits: i32,
        block_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
        kv_dtype: u8,
        int8_queries: bool,
        scale: f32,
        out_attention: *mut *mut mlx_array,
        out_workspace: *mut *mut mlx_array,
    ) -> bool;

    /// Sliding-window variant of `mlx_paged_prefill_attention_forward`
    /// (`sliding_window == 0` is full causal attention; `> 0` masks keys older
    /// than `q_pos + 1 - sliding_window` and skips evicted pages/blocks).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_paged_prefill_attention_forward_with_window(
        q: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        block_table: *mut mlx_array,
        workspace: *mut mlx_array,
        committed_tokens: i32,
        splits: i32,
        max_splits: i32,
        block_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
        sliding_window: i32,
        kv_dtype: u8,
        int8_queries: bool,
        scale: f32,
        out_attention: *mut *mut mlx_array,
        out_workspace: *mut *mut mlx_array,
    ) -> bool;

    /// True when every in-place prefill attention pipeline this GPU runs
    /// builds (the q8q entries only on Apple10 and later).
    pub fn mlx_paged_prefill_mpp_builds() -> bool;

    /// True when the active GPU paged-prefill backend supports `sliding_window > 0`
    /// (on Metal, verifies `paged_prefill_attention_swa_abi_v1` in `paged_attn.metallib`).
    pub fn mlx_paged_prefill_swa_supported() -> bool;

    /// True when the active GPU backend supports batched multi-lane VerifyTree
    /// paged prefill attention (`mlx_paged_prefill_attention_multi_lane`).
    pub fn mlx_muse_verify_batch_supported() -> bool;

    /// Batched multi-lane paged prefill / VerifyTree attention (up to 8 lanes,
    /// D=128, BF16 or INT8 vLLM pools, optional fused gate and per-lane tree masks).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_paged_prefill_attention_multi_lane(
        q_staged: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        workspace: *mut mlx_array,
        gate: *mut mlx_array,
        num_lanes: i32,
        block_tables: *const *mut mlx_array,
        tree_rows: *const *mut mlx_array,
        committed_tokens: *const i32,
        rows: *const i32,
        q_row_offsets: *const i32,
        splits: *const i32,
        int8_queries: *const u8,
        block_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
        sliding_window: i32,
        kv_dtype: u8,
        scale: f32,
        out_attention: *mut *mut mlx_array,
        out_workspace: *mut *mut mlx_array,
    ) -> bool;

    /// Arm a thread-local CUDA gate scope for the next
    /// `mlx_paged_prefill_attention_forward` call(s) covering `total_rows`.
    /// Returns false on non-CUDA builds or validation failure.
    pub fn mlx_paged_prefill_gate_scope_arm_cuda(
        gate: *mut mlx_array,
        base_committed: i32,
        total_rows: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
    ) -> bool;

    /// Disarm the thread-local CUDA gate scope and return the number of rows
    /// fused into `mlx_paged_prefill_attention_forward`.
    pub fn mlx_paged_prefill_gate_scope_disarm_cuda() -> i32;

    /// Single-launch fused CUDA QK-Norm + partial NeoX RoPE + paged KV write
    /// for D=256 (`kv_mode`: 0=INT8-KTM, 1=BF16-vLLM, 2=BF16-VT, 3=INT8-vLLM,
    /// 4=INT8-VT). Accepts strided `[1, T, H, 256]` views from merged Q/gate
    /// and K/V projections with zero copy. Returns false on non-CUDA builds or
    /// validation failure.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_paged_qk_norm_rope_kv_write_cuda(
        q_raw: *mut mlx_array,
        k_raw: *mut mlx_array,
        v_raw: *mut mlx_array,
        wq: *mut mlx_array,
        wk: *mut mlx_array,
        slot_mapping: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
        block_size: i32,
        rope_dims: i32,
        rope_offset: i32,
        eps: f32,
        rope_base: f32,
        rope_scale: f32,
        kv_mode: u32,
        precise_f32: bool,
        out_q: *mut *mut mlx_array,
        out_k_pool: *mut *mut mlx_array,
        out_v_pool: *mut *mut mlx_array,
        out_k_scale: *mut *mut mlx_array,
        out_v_scale: *mut *mut mlx_array,
    ) -> bool;

    /// Inkling-2-Mini relative-bias + natural-log LSE varlen paged attention
    /// (INT8 32-token KTM and BF16 vLLM pools, head_size=128), with optional
    /// on-the-fly `rel_bias_w [rel_extent, 16]` and optional fused `gate`/`sink`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_paged_attention_forward(
        q: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        block_table: *mut mlx_array,
        seq_lens: *mut mlx_array,
        cu_seqlens_q: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        rel_bias: *mut mlx_array,
        rel_bias_w: *mut mlx_array,
        gate: *mut mlx_array,
        sink: *mut mlx_array,
        scale: f32,
        sliding_window: i32,
        rel_extent: i32,
        block_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
        kv_dtype: u8,
        score_scales: *mut mlx_array,
        tree_rows: *mut mlx_array,
        live_blocks: i32,
        out_attention: *mut *mut mlx_array,
        out_lse: *mut *mut mlx_array,
    ) -> bool;

    /// Inkling-2-Mini in-place MPP paged prefill / verify (G=3, D=128, INT8
    /// 32-token KTM q8/q8q + BF16 vLLM, with portable non-MPP fallback),
    /// optional on-the-fly `rel_bias_w [rel_extent, 16]` and optional fused `gate`/`sink`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_paged_prefill_attention_forward(
        q: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        block_table: *mut mlx_array,
        workspace: *mut mlx_array,
        rel_bias: *mut mlx_array,
        rel_bias_w: *mut mlx_array,
        gate: *mut mlx_array,
        sink: *mut mlx_array,
        committed_tokens: i32,
        splits: i32,
        max_splits: i32,
        block_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
        sliding_window: i32,
        rel_extent: i32,
        kv_dtype: u8,
        int8_queries: bool,
        scale: f32,
        tree_rows: *mut mlx_array,
        live_blocks: i32,
        out_attention: *mut *mut mlx_array,
        out_lse: *mut *mut mlx_array,
        out_workspace: *mut *mut mlx_array,
    ) -> bool;

    /// True when the G=3, D=128 Inkling2 MPP paged prefill pipelines build on this GPU.
    pub fn mlx_inkling2_paged_prefill_mpp_supported() -> bool;

    /// Internal Inkling-2-Mini varlen paged attention entry allowing trusted scheduler
    /// callers to pass `block_table_validated = true` after host-side bounds checking
    /// against `k_pool.shape(0)` (avoids CUDA D2H syncs on `>= 16 KiB` block tables while
    /// preserving default bounds checks on public `mlx_inkling2_paged_attention_forward`).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_paged_attention_forward_validated(
        q: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        block_table: *mut mlx_array,
        seq_lens: *mut mlx_array,
        cu_seqlens_q: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        rel_bias: *mut mlx_array,
        rel_bias_w: *mut mlx_array,
        gate: *mut mlx_array,
        sink: *mut mlx_array,
        scale: f32,
        sliding_window: i32,
        rel_extent: i32,
        block_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
        kv_dtype: u8,
        score_scales: *mut mlx_array,
        tree_rows: *mut mlx_array,
        live_blocks: i32,
        block_table_validated: bool,
        out_attention: *mut *mut mlx_array,
        out_lse: *mut *mut mlx_array,
    ) -> bool;

    /// Internal Inkling-2-Mini paged prefill/verify entry allowing trusted scheduler
    /// callers to pass `block_table_validated = true` after host-side bounds checking
    /// against `k_pool.shape(0)` (avoids CUDA D2H syncs on `>= 16 KiB` block tables while
    /// preserving default bounds checks on public `mlx_inkling2_paged_prefill_attention_forward`).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_paged_prefill_attention_forward_validated(
        q: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        block_table: *mut mlx_array,
        workspace: *mut mlx_array,
        rel_bias: *mut mlx_array,
        rel_bias_w: *mut mlx_array,
        gate: *mut mlx_array,
        sink: *mut mlx_array,
        committed_tokens: i32,
        splits: i32,
        max_splits: i32,
        block_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
        sliding_window: i32,
        rel_extent: i32,
        kv_dtype: u8,
        int8_queries: bool,
        scale: f32,
        tree_rows: *mut mlx_array,
        live_blocks: i32,
        block_table_validated: bool,
        out_attention: *mut *mut mlx_array,
        out_lse: *mut *mut mlx_array,
        out_workspace: *mut *mut mlx_array,
    ) -> bool;

    /// Pre-compile long-context (`splits > 1` TC + reduce, V2 `seq_len > 512` scalar + reduce)
    /// Inkling-2-Mini CUDA attention NVRTC modules at load time (no-op on non-CUDA builds).
    pub fn mlx_inkling2_cuda_precompile_long_ctx(use_int8_kv: bool);

    /// Fused Inkling2 gate + sink epilogue: `Y = O * sigmoid(gate) * sigmoid(lse - sink)`.
    pub fn mlx_inkling2_gate_sink(
        o: *mut mlx_array,
        gate: *mut mlx_array,
        lse: *mut mlx_array,
        sink: *mut mlx_array,
    ) -> *mut mlx_array;

    /// Fused Inkling2 SiTU activation with optional per-expert `outer_scale[expert_indices]`.
    pub fn mlx_inkling2_situ(
        gate_up: *mut mlx_array,
        outer_scale: *mut mlx_array,
        expert_indices: *mut mlx_array,
        gate_softcap: f32,
        up_softcap: f32,
        interleaved: bool,
    ) -> *mut mlx_array;

    /// Fused Inkling2 FP32 no-FMA loop blend + sublayer RMSNorm.
    pub fn mlx_inkling2_loop_blend_rms_norm(
        dest: *mut mlx_array,
        msg: *mut mlx_array,
        gain_raw: *mut mlx_array,
        forget_raw: *mut mlx_array,
        norm_weight: *mut mlx_array,
        eps: f32,
        output_f32: bool,
    ) -> *mut mlx_array;

    /// Fused Inkling2 causal k=4 ShortConv (static or dynamic global) returning `(y, history_out)`.
    pub fn mlx_inkling2_sconv_k4(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        history_in: *mut mlx_array,
        dyn_taps: *mut mlx_array,
        tree_rows: *mut mlx_array,
        out_y: *mut *mut mlx_array,
        out_history: *mut *mut mlx_array,
    ) -> bool;

    /// Fused Inkling2 strided Q & R L2-clip + optional global tau -> `(Q [T,H,D], R [T,H,d_rel] F32)`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_qr_clip(
        q_in: *mut mlx_array,
        r_in: *mut mlx_array,
        q_clip: *mut mlx_array,
        rel_clip: *mut mlx_array,
        tau: *mut mlx_array,
        num_heads: u32,
        head_dim: u32,
        d_rel: u32,
        qk_thresh: f32,
        rel_thresh: f32,
        eps: f32,
        output_f32: bool,
        r_round_bf16: bool,
        out_q: *mut *mut mlx_array,
        out_r: *mut *mut mlx_array,
    ) -> bool;

    /// Fused Inkling2 single/ragged static/dynamic k=4 K+V ShortConv + K L2-clip + V RMSNorm.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_sconv_k4_kv_prep(
        k_in: *mut mlx_array,
        v_in: *mut mlx_array,
        k_weight: *mut mlx_array,
        v_weight: *mut mlx_array,
        dyn_k: *mut mlx_array,
        dyn_v: *mut mlx_array,
        cu_seqlens: *mut mlx_array,
        k_hists: *const *mut mlx_array,
        v_hists: *const *mut mlx_array,
        num_seqs: u32,
        packed_hist: bool,
        num_kv_heads: u32,
        head_dim: u32,
        qk_thresh: f32,
        v_eps: f32,
        l2_eps: f32,
        tree_rows: *mut mlx_array,
        out_k: *mut *mut mlx_array,
        out_v: *mut *mut mlx_array,
        out_k_hist: *mut *mut mlx_array,
        out_v_hist: *mut *mut mlx_array,
    ) -> bool;

    /// Fused Inkling2 single/ragged static/dynamic k=4 K+V ShortConv + K L2-clip +
    /// V RMSNorm + in-place PagedKVWrite (INT8-KTM & BF16), zero intermediate KV DRAM!
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_sconv_k4_kv_prep_paged(
        k_in: *mut mlx_array,
        v_in: *mut mlx_array,
        k_weight: *mut mlx_array,
        v_weight: *mut mlx_array,
        dyn_k: *mut mlx_array,
        dyn_v: *mut mlx_array,
        cu_seqlens: *mut mlx_array,
        k_hists: *const *mut mlx_array,
        v_hists: *const *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        slot_mapping: *mut mlx_array,
        num_seqs: u32,
        packed_hist: bool,
        num_kv_heads: u32,
        head_dim: u32,
        block_size: u32,
        kv_mode: u32,
        qk_thresh: f32,
        v_eps: f32,
        l2_eps: f32,
        tree_rows: *mut mlx_array,
        out_k_pool: *mut *mut mlx_array,
        out_v_pool: *mut *mut mlx_array,
        out_k_scale: *mut *mut mlx_array,
        out_v_scale: *mut *mut mlx_array,
        out_k_hist: *mut *mut mlx_array,
        out_v_hist: *mut *mut mlx_array,
    ) -> bool;

    /// 40-core parallel fusion: `inkling2_qr_clip` + `inkling2_sconv_k4_kv_prep_paged` in ONE
    /// Metal dispatch & ONE MLX graph op (grid `(num_q_heads + 2*num_kv_heads, T, 1) x 32`).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_qr_clip_sconv_k4_kv_prep_paged(
        q_in: *mut mlx_array,
        r_in: *mut mlx_array,
        q_clip: *mut mlx_array,
        rel_clip: *mut mlx_array,
        tau: *mut mlx_array,
        k_in: *mut mlx_array,
        v_in: *mut mlx_array,
        k_weight: *mut mlx_array,
        v_weight: *mut mlx_array,
        dyn_k: *mut mlx_array,
        dyn_v: *mut mlx_array,
        cu_seqlens: *mut mlx_array,
        k_hists: *const *mut mlx_array,
        v_hists: *const *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        slot_mapping: *mut mlx_array,
        num_seqs: u32,
        packed_hist: bool,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        d_rel: u32,
        block_size: u32,
        kv_mode: u32,
        qk_thresh: f32,
        rel_thresh: f32,
        v_eps: f32,
        l2_eps: f32,
        r_round_bf16: bool,
        tree_rows: *mut mlx_array,
        out_q: *mut *mut mlx_array,
        out_r: *mut *mut mlx_array,
        out_k_pool: *mut *mut mlx_array,
        out_v_pool: *mut *mut mlx_array,
        out_k_scale: *mut *mut mlx_array,
        out_v_scale: *mut *mut mlx_array,
        out_k_hist: *mut *mut mlx_array,
        out_v_hist: *mut *mut mlx_array,
    ) -> bool;

    /// In-place paged KV slot compaction for speculative tree path commit
    /// (`src_slots[i] -> dst_slots[i]` in ascending order, all 3 KV modes).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_paged_kv_path_commit(
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        src_slots: *mut mlx_array,
        dst_slots: *mut mlx_array,
        num_kv_heads: u32,
        head_dim: u32,
        block_size: u32,
        kv_mode: u32,
        out_k_pool: *mut *mut mlx_array,
        out_v_pool: *mut *mut mlx_array,
        out_k_scale: *mut *mut mlx_array,
        out_v_scale: *mut *mut mlx_array,
    ) -> bool;

    /// Batched in-place KV path compaction across `num_layers` pools in one
    /// Metal primitive (`kv_mode` 0..=4; up to 14 unscaled or 7 scaled layers
    /// per chunk, zero inter-chunk barriers).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_paged_kv_path_commit_batch(
        k_pools: *const *mut mlx_array,
        v_pools: *const *mut mlx_array,
        k_scales: *const *mut mlx_array,
        v_scales: *const *mut mlx_array,
        num_layers: usize,
        src_slots: *mut mlx_array,
        dst_slots: *mut mlx_array,
        num_kv_heads: u32,
        head_dim: u32,
        block_size: u32,
        kv_mode: u32,
        out_k_pools: *mut *mut mlx_array,
        out_v_pools: *mut *mut mlx_array,
        out_k_scales: *mut *mut mlx_array,
        out_v_scales: *mut *mut mlx_array,
    ) -> bool;

    /// Fused Inkling2 Block AttnRes over `1..=8` sources (+ optional addend & sublayer RMSNorm).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_block_attn_res(
        sources: *const *mut mlx_array,
        num_sources: u32,
        addend: *mut mlx_array,
        queries: *mut mlx_array,
        norm_weight: *mut mlx_array,
        attn_res_eps: f32,
        norm_eps: f32,
        squeeze_q1: bool,
        output_f32: bool,
    ) -> *mut mlx_array;

    /// Fused Inkling2 `[rms_norm(dest), rms_norm(msg)] -> [S, T, 2*D]` FP32/BF16 (S=1 or S=3).
    pub fn mlx_inkling2_pair_rms_norm(
        dest: *mut mlx_array,
        msg: *mut mlx_array,
        eps: f32,
        output_f32: bool,
    ) -> *mut mlx_array;

    /// Coalesced exact-FP32 MoE router projection `x [T, D] @ w^T [D, E] -> logits [T, E]` FP32.
    pub fn mlx_inkling2_moe_router_proj(
        x: *mut mlx_array,
        weight: *mut mlx_array,
    ) -> *mut mlx_array;

    /// Fused pair RMSNorm + exact-FP32 LoopController down projection (`[S, T, 2*D] @ [S, 2*D, R] -> [S, T, R]` FP32).
    pub fn mlx_inkling2_loop_ctrl_down(
        dest: *mut mlx_array,
        msg: *mut mlx_array,
        down_w: *mut mlx_array,
        eps: f32,
    ) -> *mut mlx_array;

    /// Fused exact-FP32 LoopController up projection + no-FMA blend + sublayer RMSNorm -> `[S, T, D]` BF16/FP32.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_loop_ctrl_up_blend_norm(
        h: *mut mlx_array,
        gain_forget_w: *mut mlx_array,
        dest: *mut mlx_array,
        msg: *mut mlx_array,
        norm_weight: *mut mlx_array,
        eps: f32,
        output_f32: bool,
    ) -> *mut mlx_array;

    /// End-to-end fused LoopController (`down + fused atomic up_blend_norm`) in 1 MLX primitive
    /// with persistent per-stream scratch and slice-free `msg_stream_offset` indexing into
    /// batched cross-pass message banks. When `split_outputs == true` (`S == 3`), writes 3 direct
    /// `[T, D]` outputs `(out_0, out_1, out_2)` with zero slice/squeeze view nodes; when `false`,
    /// writes 1 output into `out_0`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_loop_ctrl_fused(
        dest: *mut mlx_array,
        msg: *mut mlx_array,
        down_w: *mut mlx_array,
        gain_forget_w: *mut mlx_array,
        norm_weight: *mut mlx_array,
        attn_res_eps: f32,
        norm_eps: f32,
        output_f32: bool,
        split_outputs: bool,
        msg_stream_offset: u32,
        out_0: *mut *mut mlx_array,
        out_1: *mut *mut mlx_array,
        out_2: *mut *mut mlx_array,
    ) -> bool;

    /// Fused `o_proj` (Sym-Q8_0 when `scales != null`, else BF16), static k=4 ragged ShortConv,
    /// optional FP32 residual epilogue, and optional pre-conv tape output in 1 MLX primitive.
    ///
    /// Accepts `y` as either 2D `[T, K]` or 3D `[T, H, D]` BF16 (zero reshape op needed!).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_oproj_sconv_k4_ragged(
        y: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        conv_weight: *mut mlx_array,
        cu_seqlens: *mut mlx_array,
        res_a: *mut mlx_array,
        hists: *const *mut mlx_array,
        num_seqs: u32,
        packed_hist: bool,
        tree_rows: *mut mlx_array,
        out_y: *mut *mut mlx_array,
        out_history: *mut *mut mlx_array,
        out_tape: *mut *mut mlx_array,
    ) -> bool;

    /// Fused `o_proj` (Sym-Q8_0 when `scales != null`, else BF16), static k=4 ragged ShortConv,
    /// optional FP32 residual epilogue, Q=1 MLP Block AttnRes (+ optional FFN RMSNorm) over
    /// `[frozen_sources..., y_out]`, and optional pre-conv tape output in 1 MLX primitive.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_oproj_sconv_k4_ragged_attn_res(
        y: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        conv_weight: *mut mlx_array,
        cu_seqlens: *mut mlx_array,
        res_a: *mut mlx_array,
        hists: *const *mut mlx_array,
        num_seqs: u32,
        packed_hist: bool,
        tree_rows: *mut mlx_array,
        frozen_sources: *const *mut mlx_array,
        num_frozen: u32,
        query: *mut mlx_array,
        norm_weight: *mut mlx_array,
        attn_res_eps: f32,
        norm_eps: f32,
        attn_res_output_f32: bool,
        out_y: *mut *mut mlx_array,
        out_history: *mut *mut mlx_array,
        out_attn_res: *mut *mut mlx_array,
        out_tape: *mut *mut mlx_array,
    ) -> bool;

    /// Batched k=4 ShortConv rollback tape commit on Metal (1 MLX primitive for up to `128`
    /// streams, chunked into <= 8-stream concurrent dispatches): reads strided `rows_in[s]`
    /// (`[T, C]` BF16) and `hists_in[s]` (`[3, C]` BF16) and writes contiguous `[3, C]` BF16
    /// outputs into `hists_out[s]`.
    pub fn mlx_inkling2_commit_short_conv_tapes(
        hists_in: *const *mut mlx_array,
        rows_in: *const *mut mlx_array,
        n_streams: usize,
        accepted_nodes: *mut mlx_array,
        contiguous_keep: i32,
        hists_out: *mut *mut mlx_array,
    ) -> bool;

    /// Fused Inkling2 multi-sequence ragged k=4 ShortConv + optional FP32 residual epilogue.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_sconv_k4_ragged(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        dyn_taps: *mut mlx_array,
        cu_seqlens: *mut mlx_array,
        res_a: *mut mlx_array,
        res_b: *mut mlx_array,
        hists: *const *mut mlx_array,
        num_seqs: u32,
        packed_hist: bool,
        tree_rows: *mut mlx_array,
        out_y: *mut *mut mlx_array,
        out_history: *mut *mut mlx_array,
    ) -> bool;

    /// Fused Inkling2 MoE router: sigmoid + bias + exact top-K + norm + optional down_scale -> `(int32, f32)`.
    pub fn mlx_inkling2_moe_route(
        logits: *mut mlx_array,
        bias: *mut mlx_array,
        down_scale: *mut mlx_array,
        top_k: u32,
        route_scale: f32,
        out_indices: *mut *mut mlx_array,
        out_weights: *mut *mut mlx_array,
    ) -> bool;

    /// Fused Inkling2 MoE combine with optional `inv_order` unsort -> `[T, D]`.
    pub fn mlx_inkling2_moe_combine(
        down_out: *mut mlx_array,
        weights: *mut mlx_array,
        inv_order: *mut mlx_array,
        output_f32: bool,
    ) -> *mut mlx_array;

    /// Fused Inkling2 vocab slice + optional bias + `cap * tanh(x / cap)` -> `[T, out_cols]` FP32.
    pub fn mlx_inkling2_lm_head_softcap(
        logits: *mut mlx_array,
        bias: *mut mlx_array,
        out_cols: u32,
        softcap: f32,
        bias_round_bf16: bool,
    ) -> *mut mlx_array;

    /// Fused Inkling2 vocab slice + optional bias + `cap * tanh(x / cap)` + 2-stage GPU argmax -> `[T]` Int32.
    pub fn mlx_inkling2_lm_head_softcap_argmax(
        logits: *mut mlx_array,
        bias: *mut mlx_array,
        out_cols: u32,
        softcap: f32,
        bias_round_bf16: bool,
    ) -> *mut mlx_array;

    /// Fused Inkling2 DSpark Markov RNN gate (optional `ctx` add + BF16-rounded gate) -> `(next_state, latent)`.
    pub fn mlx_inkling2_markov_gate(
        raw: *mut mlx_array,
        ctx: *mut mlx_array,
        state: *mut mlx_array,
        out_next_state: *mut *mut mlx_array,
        out_latent: *mut *mut mlx_array,
    ) -> bool;

    /// Fused Inkling2 Q8_0 (group_size=32) folded Markov head + `fold_bias` + `base_logits` + softcap -> `[B, out_cols]` FP32.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_markov_fold_softcap(
        latent: *mut mlx_array,
        fold_w: *mut mlx_array,
        fold_scales: *mut mlx_array,
        fold_biases: *mut mlx_array,
        fold_bias: *mut mlx_array,
        base_logits: *mut mlx_array,
        out_cols: u32,
        softcap: f32,
    ) -> *mut mlx_array;

    /// Fused Inkling2 Q8_0 (group_size=32) folded Markov head + `fold_bias` + `base_logits` + softcap + 2-stage GPU argmax -> `[B]` Int32.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_markov_fold_softcap_argmax(
        latent: *mut mlx_array,
        fold_w: *mut mlx_array,
        fold_scales: *mut mlx_array,
        fold_biases: *mut mlx_array,
        fold_bias: *mut mlx_array,
        base_logits: *mut mlx_array,
        out_cols: u32,
        softcap: f32,
    ) -> *mut mlx_array;

    /// Coalesced single-pass BF16 linear `x [M, K] @ w [N, K]^T -> [M, N] BF16` (`1 <= M <= 32`, `K % 4 == 0`, 0-ULP batch-size invariant).
    pub fn mlx_inkling2_bf16_linear(x: *mut mlx_array, w: *mut mlx_array) -> *mut mlx_array;

    /// Fused single-pass BF16 `lm_head` + softcap + 2-stage GPU argmax -> `[M]` Int32 (`1 <= M <= 32`, `K % 4 == 0`, 0-ULP batch-size invariant).
    pub fn mlx_inkling2_bf16_lm_head_softcap_argmax(
        x: *mut mlx_array,
        w: *mut mlx_array,
        out_cols: u32,
        softcap: f32,
    ) -> *mut mlx_array;

    /// Fused single-pass Symmetric Q8_0 (F16 scales, zero biases) `lm_head` + softcap + 2-stage GPU argmax -> `[M]` Int32 (`1 <= M <= 32`, `K % 32 == 0`).
    pub fn mlx_inkling2_lm_head_q8_softcap_argmax(
        x: *mut mlx_array,
        w_q8: *mut mlx_array,
        scales_f16: *mut mlx_array,
        out_cols: u32,
        softcap: f32,
    ) -> *mut mlx_array;

    /// Single-pass Symmetric Q8_0 (F16 scales, zero biases) `lm_head` -> `[M, out_cols]` BF16 (or FP32+softcap when `output_f32`).
    pub fn mlx_inkling2_lm_head_q8_bf16(
        x: *mut mlx_array,
        w_q8: *mut mlx_array,
        scales_f16: *mut mlx_array,
        out_cols: u32,
        softcap: f32,
        output_f32: bool,
    ) -> *mut mlx_array;

    /// Single-pass Symmetric Q8_0 (F16 scales, zero biases) dense linear (`1 <= M <= 32`, `K % 32 == 0`) -> `[M, N]` BF16/F32.
    pub fn mlx_inkling2_q8_sym_matmul_bf16(
        x: *mut mlx_array,
        w_q8: *mut mlx_array,
        scales_f16: *mut mlx_array,
        output_f32: bool,
    ) -> *mut mlx_array;

    /// Single-pass Symmetric Q8_0 dense linear + fused exact-BF16 tail projection (`w_aux [N_aux, K]`) -> `(out [M, N], out_aux [M, N_aux])`.
    pub fn mlx_inkling2_q8_sym_matmul_bf16_with_aux(
        x: *mut mlx_array,
        w_q8: *mut mlx_array,
        scales_f16: *mut mlx_array,
        w_aux_bf16: *mut mlx_array,
        output_f32: bool,
        out_main: *mut *mut mlx_array,
        out_aux: *mut *mut mlx_array,
    ) -> bool;

    /// Check whether Inkling2 grouped/fused NVFP4/Q8_0 MoE Metal kernels are available for `rows`.
    pub fn mlx_inkling2_grouped_moe_available(rows: u32) -> bool;

    /// Grouped/fused Inkling2 MoE with independent `gu_quant_mode` (0=NVFP4, 1=Q8_0, 2=MXFP8, 3=Q5_K)
    /// and `dn_quant_mode` (0=NVFP4, 1=Q8_0, 2=MXFP8).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_grouped_moe(
        x: *mut mlx_array,
        top_k_indices: *mut mlx_array,
        gamma: *mut mlx_array,
        gu_w: *mut mlx_array,
        gu_s: *mut mlx_array,
        gu_aux: *mut mlx_array,
        dn_w: *mut mlx_array,
        dn_s: *mut mlx_array,
        dn_aux: *mut mlx_array,
        gu_quant_mode: u32,
        dn_quant_mode: u32,
        interleaved_gate_up: bool,
        gate_softcap: f32,
        up_softcap: f32,
        round_bf16_before_situ: bool,
    ) -> *mut mlx_array;

    /// End-to-end fused `T <= 32` Inkling2 MoE:
    /// `route+group -> direct-gather gate_up+SiTU -> down -> combine+post_conv+residual (+ optional tape)`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_grouped_moe_fused(
        x: *mut mlx_array,
        router_logits: *mut mlx_array,
        router_bias: *mut mlx_array,
        down_outer_scale: *mut mlx_array,
        gu_w: *mut mlx_array,
        gu_s: *mut mlx_array,
        gu_aux: *mut mlx_array,
        dn_w: *mut mlx_array,
        dn_s: *mut mlx_array,
        dn_aux: *mut mlx_array,
        post_conv_w: *mut mlx_array,
        residual: *mut mlx_array,
        cu_seqlens_host: *const i32,
        cu_seqlens_len: u32,
        hists: *const *mut mlx_array,
        num_hists: u32,
        num_seqs: u32,
        packed_hist: bool,
        top_k: u32,
        route_scale: f32,
        gu_quant_mode: u32,
        dn_quant_mode: u32,
        interleaved_gate_up: bool,
        gate_softcap: f32,
        up_softcap: f32,
        round_bf16_before_situ: bool,
        emit_tape: bool,
        router_input_is_weight: bool,
        tree_rows: *mut mlx_array,
        out_y: *mut *mut mlx_array,
        out_history: *mut *mut mlx_array,
        out_tape: *mut *mut mlx_array,
    ) -> bool;

    /// Resolved `MLX_INKLING2_ATTN_RES_VEC4_MAX_T` threshold used by `mlx_inkling2_block_attn_res`.
    pub fn mlx_inkling2_attn_res_vec4_max_t() -> u32;
    /// Resolved `MLX_INKLING2_MOE_MODE` (`0` = default, `1` = off, `2` = grouped_only).
    pub fn mlx_inkling2_moe_mode() -> u32;
    /// Resolved `MLX_INKLING2_MOE_MAX_ROWS` threshold used by `mlx_inkling2_grouped_moe_available`.
    pub fn mlx_inkling2_moe_max_rows() -> u32;
    /// Resolved `MLX_INKLING2_MOE_COL_CUTOFF` override (`-1` = default, else explicit override).
    pub fn mlx_inkling2_moe_col_cutoff_override() -> i32;

    /// Reset/read the in-place prefill attention launch probe (counted at
    /// every dispatch). `kind` 0 counts prefill launches, 1 verify launches,
    /// 2 calls of `mlx_paged_prefill_mpp_builds` (never reset), 3 launches
    /// of a q8q (INT8-query) split, 4 launches of a keys-token-major entry.
    pub fn mlx_paged_prefill_test_probe_reset();
    pub fn mlx_paged_prefill_test_probe_count(kind: i32) -> u64;
    pub fn mlx_paged_prefill_test_last_splits() -> u32;
    pub fn mlx_paged_prefill_test_last_max_splits() -> u32;

    /// Reset/read the paged decode read probe (counted at every dispatch).
    /// `kind` 0 counts calls over a vLLM page; launches over the
    /// keys-token-major page: 1 striped, 2 generic, 3 v1.
    pub fn mlx_paged_decode_test_probe_reset();
    pub fn mlx_paged_decode_test_probe_count(kind: i32) -> u64;

    /// Emit the MLX C++ `paged_kv_write(...)` Custom primitive and return the
    /// lazy outputs aliasing `k_pool`, `v_pool`, `k_scale`, `v_scale` (an
    /// Int8 write stores its scales in place). Every out pointer must be
    /// non-null. Returns false for bridge/factory validation errors.
    /// `values_token_major`: the pools are token-major pages (K and V
    /// `[num_blocks, num_kv_heads, block_size, head_size]`).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_paged_kv_write_forward(
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        new_k: *mut mlx_array,
        new_v: *mut mlx_array,
        slot_mapping: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        block_size: i32,
        num_kv_heads: i32,
        head_size: i32,
        kv_dtype: u8,
        values_token_major: bool,
        out_k_pool: *mut *mut mlx_array,
        out_v_pool: *mut *mut mlx_array,
        out_k_scale: *mut *mut mlx_array,
        out_v_scale: *mut *mut mlx_array,
    ) -> bool;

    /// Compare two `PagedKVWrite` primitives via `is_equivalent`.
    /// Returns `true` iff both are equivalent (same scalar state).
    pub fn mlx_paged_kv_write_is_equivalent(
        block_size_lhs: i32,
        num_kv_heads_lhs: i32,
        head_size_lhs: i32,
        x_pack_lhs: i32,
        kv_dtype_lhs: u8,
        block_size_rhs: i32,
        num_kv_heads_rhs: i32,
        head_size_rhs: i32,
        x_pack_rhs: i32,
        kv_dtype_rhs: u8,
    ) -> bool;

    /// Returns 1 iff `PagedKVWrite::vjp` throws `std::runtime_error`,
    /// 0 otherwise. The test asserts on the value `1`.
    pub fn mlx_paged_kv_write_vjp_throws() -> i32;

    /// Returns 1 iff `PagedAttention::vjp` throws `std::runtime_error`,
    /// 0 otherwise.
    pub fn mlx_paged_attention_vjp_throws() -> i32;

    /// Compile identity regression for per-call attention partition plans.
    pub fn mlx_paged_attention_plan_identity_test() -> i32;

    /// Compare two `PagedAttention` primitives via `is_equivalent`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_paged_attention_is_equivalent(
        scale_lhs: f32,
        softcap_lhs: f32,
        block_size_lhs: i32,
        num_q_heads_lhs: i32,
        num_kv_heads_lhs: i32,
        head_size_lhs: i32,
        sliding_window_lhs: i32,
        kv_dtype_lhs: u8,
        scale_rhs: f32,
        softcap_rhs: f32,
        block_size_rhs: i32,
        num_q_heads_rhs: i32,
        num_kv_heads_rhs: i32,
        head_size_rhs: i32,
        sliding_window_rhs: i32,
        kv_dtype_rhs: u8,
    ) -> bool;

    /// Verify `PagedAttention::output_shapes` reports
    /// `{q_num_tokens, num_q_heads, head_size}` from the primitive's
    /// scalar state (NOT from q's trailing dims). Writes the resulting
    /// shape (3 elements) to `out_shape` and returns the number of
    /// dimensions on the returned shape.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_paged_attention_test_output_shapes(
        q_num_tokens: i32,
        q_dim1_actual: i32,
        q_dim2_actual: i32,
        scale: f32,
        softcap: f32,
        block_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
        sliding_window: i32,
        kv_dtype_raw: u8,
        out_shape: *mut i32,
    ) -> i32;

    /// Returns 1 iff `paged_attention(...)` (the public factory)
    /// throws `std::invalid_argument` when called with
    /// `sliding_window=512`, 0 otherwise.
    pub fn mlx_paged_attention_factory_rejects_sliding_window() -> i32;

    /// Returns 1 iff `paged_attention(...)` throws when q's trailing
    /// dims disagree with the primitive's scalar state.
    pub fn mlx_paged_attention_factory_rejects_q_shape_mismatch() -> i32;

    /// Returns 1 iff `paged_kv_write(...)` throws when the K-pool's
    /// interior dims disagree with the primitive's scalar state.
    pub fn mlx_paged_kv_write_factory_rejects_pool_shape_mismatch() -> i32;

    // =============================================================================
    // Negative-validation FFI declarations.
    //
    // Each helper constructs `paged_attention` / `paged_kv_write` factory
    // inputs that are well-formed EXCEPT for one specific dim or dtype,
    // calls the factory, and returns 1 iff `std::invalid_argument` was
    // thrown. The Rust unit tests assert the value `1`.
    // =============================================================================

    /// q rank != 3 must be rejected.
    pub fn mlx_paged_attention_factory_rejects_q_rank_not_3() -> i32;

    /// block_table.shape(0) != q.shape(0) must be rejected.
    pub fn mlx_paged_attention_factory_rejects_block_table_batch_mismatch() -> i32;

    /// block_table dtype != int32 must be rejected.
    pub fn mlx_paged_attention_factory_rejects_block_table_dtype() -> i32;

    /// seq_lens.shape(0) != q.shape(0) must be rejected.
    pub fn mlx_paged_attention_factory_rejects_seq_lens_batch_mismatch() -> i32;

    /// k_pool.shape(2) != head_size / x_pack must be rejected.
    pub fn mlx_paged_attention_factory_rejects_k_pool_inner_dim() -> i32;

    /// k_pool.shape(4) != x_pack must be rejected.
    pub fn mlx_paged_attention_factory_rejects_k_pool_x_pack() -> i32;

    /// v_pool.shape(2) != head_size must be rejected.
    pub fn mlx_paged_attention_factory_rejects_v_pool_head_dim() -> i32;

    /// k_pool.shape(0) != v_pool.shape(0) must be rejected (num_blocks mismatch).
    pub fn mlx_paged_attention_factory_rejects_num_blocks_mismatch() -> i32;

    /// slot_mapping rank != 1 must be rejected.
    pub fn mlx_paged_kv_write_factory_rejects_slot_mapping_rank() -> i32;

    /// slot_mapping dtype != int64 must be rejected.
    pub fn mlx_paged_kv_write_factory_rejects_slot_mapping_dtype() -> i32;

    /// slot_mapping length != new_k.shape(0) must be rejected.
    pub fn mlx_paged_kv_write_factory_rejects_slot_mapping_length() -> i32;

    /// slot_mapping with a max value >= num_blocks * block_size must be
    /// rejected (safety check; eval-based bounds verification).
    pub fn mlx_paged_kv_write_factory_rejects_slot_mapping_out_of_range() -> i32;

    /// Returns 1 iff the available single-slot factory path accepts the last
    /// in-range slot and the negative skip sentinel, while rejecting the first
    /// out-of-range slot with the runtime marker.
    pub fn mlx_paged_kv_write_factory_single_slot_bounds_contract() -> i32;

    /// Assert the factory-side slot_mapping bounds guard's
    /// `std::invalid_argument` message contains the `[runtime]` marker
    /// (matching the eval_gpu-side guard for the same data-dependent
    /// property). Return-code contract (see C++ helper): 1 = passes
    /// (threw + marker present), 0 = no throw, -1 = wrong exception class
    /// / setup error, -2 = threw but `[runtime]` marker missing.
    pub fn mlx_paged_kv_write_factory_slot_mapping_out_of_range_runtime_marker() -> i32;

    // =============================================================================
    // dtype-mismatch FFI declarations.
    //
    // Each helper constructs `paged_attention` / `paged_kv_write` factory
    // inputs that are well-formed EXCEPT for one specific dtype slot
    // (q, k_pool, v_pool, new_k, or new_v) that disagrees with the
    // dtype implied by `kv_dtype`. The factory MUST reject by throwing
    // `std::invalid_argument`. Returns 1 on rejection, 0 otherwise.
    // =============================================================================

    /// k_pool dtype != bfloat16 must be rejected for kv_dtype=Bf16.
    pub fn mlx_paged_kv_write_factory_rejects_k_pool_dtype_bf16() -> i32;

    /// v_pool dtype != bfloat16 must be rejected for kv_dtype=Bf16.
    pub fn mlx_paged_kv_write_factory_rejects_v_pool_dtype_bf16() -> i32;

    /// new_k dtype != bfloat16 must be rejected for kv_dtype=Bf16.
    pub fn mlx_paged_kv_write_factory_rejects_new_k_dtype_bf16() -> i32;

    /// new_v dtype != bfloat16 must be rejected for kv_dtype=Bf16.
    pub fn mlx_paged_kv_write_factory_rejects_new_v_dtype_bf16() -> i32;

    /// The retired kv_dtype code 2 must be refused.
    pub fn mlx_paged_kv_dtype_refuses_retired_code() -> i32;

    /// q dtype != bfloat16 must be rejected for kv_dtype=Bf16.
    pub fn mlx_paged_attention_factory_rejects_q_dtype_bf16() -> i32;

    /// k_pool dtype != bfloat16 must be rejected for kv_dtype=Bf16.
    pub fn mlx_paged_attention_factory_rejects_k_pool_dtype_bf16() -> i32;

    // =============================================================================
    // GQA head-group divisibility.
    //
    // The Metal kernel computes `num_queries_per_kv = num_heads /
    // num_kv_heads` and then `kv_head_idx = head_idx /
    // num_queries_per_kv`. A num_kv_heads of 0, num_q_heads <
    // num_kv_heads, or non-divisible grouping triggers division by
    // zero or out-of-pool K/V reads. The factory must reject all three.
    // Each helper returns 1 iff `std::invalid_argument` was thrown.
    // =============================================================================

    /// num_kv_heads = 0 must be rejected.
    pub fn mlx_paged_attention_factory_rejects_zero_kv_heads() -> i32;

    /// num_q_heads (2) < num_kv_heads (4) must be rejected (kernel
    /// would divide by zero on `kv_head_idx = head_idx /
    /// num_queries_per_kv` because `num_queries_per_kv = 0`).
    pub fn mlx_paged_attention_factory_rejects_q_heads_less_than_kv_heads() -> i32;

    /// num_q_heads (6) not divisible by num_kv_heads (4) must be
    /// rejected (later heads would compute kv_head_idx outside the
    /// KV-head pool dimension).
    pub fn mlx_paged_attention_factory_rejects_indivisible_grouping() -> i32;

    /// block_size = 0 must be rejected. Without this check the pool
    /// shape equality accepts a zero-sized pool block dim when
    /// block_size=0, and `eval_gpu`'s bounds check then divides the
    /// sequence length by zero in host code.
    pub fn mlx_paged_attention_factory_rejects_zero_block_size() -> i32;

    /// head_size = 0 must be rejected. The Metal kernel uses head_size
    /// as a grid extent and indexing stride; a zero-sized inner dim
    /// would set up a degenerate Metal launch. Mirrors
    /// `paged_kv_write`'s identical check for symmetry.
    pub fn mlx_paged_attention_factory_rejects_zero_head_size() -> i32;

    /// Compile a `paged_kv_write`-emitting function, call it once with a
    /// valid slot_mapping (cache miss, factory check passes), then call
    /// it again with an out-of-range slot_mapping. The cache HIT bypasses
    /// the factory; `PagedKVWrite::eval_gpu`'s own bounds check MUST
    /// throw `std::invalid_argument` on the second eval.
    ///
    /// Return codes:
    ///   1   — second-call eval threw `std::invalid_argument` (fix
    ///         working).
    ///   0   — second-call eval did NOT throw (regression).
    ///  -1   — internal/setup error.
    ///  -3   — Metal not available; eval-based verification skipped.
    pub fn mlx_paged_kv_write_compile_cached_oob_throws() -> i32;

    // =============================================================================
    // PagedAttention::eval_gpu must runtime-bounds-check `seq_lens` and
    // `block_table` contents.
    //
    // Each helper builds REAL data-backed arrays with exactly one bad
    // input value, calls `paged_attention(...)`, and evals the result.
    // Returns 1 if eval throws `std::invalid_argument`, 0 if no throw,
    // -1 on setup error, -3 if Metal is unavailable.
    // =============================================================================

    /// seq_lens with a negative entry must be rejected by eval_gpu.
    pub fn mlx_paged_attention_eval_gpu_rejects_negative_seq_len() -> i32;

    /// seq_lens larger than `max_blocks_per_seq * block_size` must be
    /// rejected by eval_gpu.
    pub fn mlx_paged_attention_eval_gpu_rejects_oversized_seq_len() -> i32;

    /// block_table with a negative entry (within the row's used region)
    /// must be rejected by eval_gpu.
    pub fn mlx_paged_attention_eval_gpu_rejects_negative_block_id() -> i32;

    /// block_table with an entry == num_blocks (one past valid) must be
    /// rejected by eval_gpu.
    pub fn mlx_paged_attention_eval_gpu_rejects_oob_block_id() -> i32;

    /// Compile a `paged_attention`-emitting function, call it with
    /// valid inputs (cache miss → factory + eval_gpu pass), then call
    /// it again with an out-of-range block id (cache HIT bypasses the
    /// factory). The eval_gpu runtime bounds check MUST throw on the
    /// second eval.
    ///
    /// Return codes:
    ///   1   — second-call eval threw `std::invalid_argument` (fix
    ///         working — the compile-cached path is bounds-checked).
    ///   0   — second-call eval did NOT throw (regression).
    ///  -1   — internal/setup error (first call failed unexpectedly).
    ///  -3   — Metal not available; eval-based verification skipped.
    pub fn mlx_paged_attention_compile_cached_oob_throws() -> i32;

    /// Reset the compile-trace counter to 0 before exercising the
    /// `mlx_paged_kv_write_compile_trace_smoke` helper.
    pub fn mlx_paged_kv_write_trace_count_reset();

    /// Read the compile-trace counter. Each cache-miss inside the
    /// MLX compile cache increments it once via the trace function.
    pub fn mlx_paged_kv_write_trace_count_get() -> i32;

    /// Build a `mlx::core::compile`-wrapped function around an
    /// internal trace function that emits a `paged_kv_write`
    /// primitive, call it twice with REAL data-backed inputs that
    /// share shapes/dtypes but differ in contents, and return the
    /// number of times the inner trace ran.
    ///
    /// Beyond counting traces, the helper EVALS each call's outputs
    /// and inspects the second call's K-pool slots after eval. This
    /// proves both that the cache HIT (counter==1) AND that runtime
    /// contents flow through `compile_replace` correctly (the second
    /// call's K bytes appear at the second call's slot positions, not
    /// the first call's).
    ///
    /// Return codes:
    ///   `count` (>=0) — trace counter at end (1 on success).
    ///   -1            — internal/setup error.
    ///   -2            — second-call slots did NOT contain second-call
    ///                   K values (compile_replace runtime-thread bug).
    ///   -3            — Metal not available; eval-based verification
    ///                   skipped (trace-count check still ran).
    pub fn mlx_paged_kv_write_compile_trace_smoke(num_tokens: i32) -> i32;

    /// Cached paged writes must bind offset K/V and retain their backing arrays.
    /// Returns 1 on exact pool parity, -3 without Metal, and <=0 on failure.
    pub fn mlx_paged_kv_write_compile_offset_views_check() -> i32;

    // =============================================================================
    // Factory must reject non-row-contiguous or nonzero-offset views for
    // Mutable pools and metadata; read-only new K/V may have an offset.
    //
    // Each helper builds a real data-backed array, applies `slice` /
    // `transpose` to produce a non-row-contiguous or nonzero-offset
    // view, then calls the public factory. Returns 1 if
    // `std::invalid_argument` is thrown, 0 otherwise. Returns -3 if
    // Metal is unavailable (the slice/transpose eval needs it).
    // =============================================================================

    /// k_pool sliced along axis 0 (`pool[1:5]`) must be rejected by the
    /// `paged_kv_write` factory.
    pub fn mlx_paged_kv_write_factory_rejects_non_contiguous_k_pool() -> i32;

    /// q transposed from `[64, 8, 1]` → `[1, 8, 64]` must be rejected
    /// by the `paged_attention` factory (right shape, wrong stride
    /// order — row_contiguous == false).
    pub fn mlx_paged_attention_factory_rejects_non_contiguous_q() -> i32;

    /// block_table sliced along axis 0 (`bt[1:3]`) must be rejected by
    /// the `paged_attention` factory.
    pub fn mlx_paged_attention_factory_rejects_non_contiguous_block_table() -> i32;

    /// seq_lens sliced as `seq_lens[1:]` (nonzero offset) must be
    /// rejected by the `paged_attention` factory.
    pub fn mlx_paged_attention_factory_rejects_non_contiguous_seq_lens() -> i32;

    /// Production FFI bridge must reject non-contiguous metadata instead
    /// of hiding it behind lazy `contiguous(...)` metadata copies.
    pub fn mlx_paged_attention_forward_rejects_non_contiguous_metadata() -> i32;

    /// Production FFI bridge must accept already-materialized metadata and
    /// evaluate the returned lazy paged-attention output successfully.
    pub fn mlx_paged_attention_forward_eval_accepts_materialized_metadata() -> i32;

    /// Production FFI bridge must emit and evaluate lazy paged-kv-write pool
    /// outputs without forcing Rust-side Metal buffer extraction.
    pub fn mlx_paged_kv_write_forward_eval_smoke() -> i32;

    // =============================================================================
    // PagedKVWrite::eval_gpu and PagedAttention::eval_gpu must mirror the
    // row-contiguous / zero-offset check that the factories already
    // perform. The compile cache key only compares rank/shape/dtype, so a
    // graph first traced with contiguous inputs can be replayed via
    // `compile_replace` with a same-shape sliced/transposed view that
    // bypasses the factory's check entirely.
    //
    // Each helper compiles a function emitting the relevant primitive,
    // calls it once with contiguous inputs (cache miss; factory +
    // eval_gpu both pass), then calls it again with the SAME shapes and
    // dtypes but with one input substituted by a non-row-contiguous /
    // nonzero-offset view. The mirrored eval_gpu check MUST throw on
    // the second eval.
    //
    // Return codes:
    //   1   — second-call eval threw `std::invalid_argument` (fix
    //         working — the compile-cached path is contiguity-checked).
    //   0   — second-call eval did NOT throw (regression — a malformed
    //         view reached the kernel).
    //  -1   — internal/setup error (first call failed unexpectedly).
    //  -3   — Metal not available; eval-based verification skipped
    //         (slice/transpose materialization needs Metal).
    // =============================================================================

    /// Compile a `paged_kv_write`-emitting function, call it once with
    /// contiguous inputs, then call it again with `new_k` substituted
    /// by a transposed (non-row-contiguous) view. The mirrored check
    /// inside `PagedKVWrite::eval_gpu` MUST throw on the second eval.
    pub fn mlx_paged_kv_write_compile_cached_non_contiguous_throws() -> i32;

    /// Compile a `paged_attention`-emitting function, call it once with
    /// contiguous inputs, then call it again with `block_table`
    /// substituted by a sliced (nonzero-offset) view. The mirrored
    /// check inside `PagedAttention::eval_gpu` MUST throw on the second
    /// eval.
    pub fn mlx_paged_attention_compile_cached_non_contiguous_throws() -> i32;

    // Defense-in-depth tests: directly construct the primitive with
    // deliberately bad scalar state and dispatch `eval_gpu` via `eval()`.
    // The factory is never invoked, so the throw must come from the
    // validator inside `eval_gpu` itself — proving that compile-cache
    // replay (which bypasses the factory) can never bypass a check the
    // helper performs. Every helper distinguishes graph construction from
    // eval, AND verifies the exception message contains the eval_gpu
    // validator context tag. Return codes:
    //   *  1 — eval_gpu validator threw `std::invalid_argument` with
    //          the expected context tag (PASS).
    //   *  0 — eval did not throw (bad inputs accepted; FAIL).
    //   *  2 — graph construction (`make_arrays` / `array(...)`)
    //          threw before eval (internal helper bug; FAIL).
    //   * -1 — non-`std::invalid_argument` exception (FAIL).
    //   * -2 — eval threw `std::invalid_argument` but message did
    //          NOT contain the eval_gpu context tag — throw site is
    //          NOT the validator (FAIL).
    pub fn mlx_paged_kv_write_eval_gpu_rejects_zero_kv_heads() -> i32;
    pub fn mlx_paged_kv_write_eval_gpu_rejects_zero_block_size() -> i32;
    pub fn mlx_paged_kv_write_eval_gpu_rejects_zero_head_size() -> i32;
    pub fn mlx_paged_kv_write_eval_gpu_rejects_x_pack_dtype_mismatch() -> i32;
    /// Same scenario as `..._rejects_zero_block_size`, but with
    /// `slot_mapping={-1,-1}` so the runtime bounds guard CANNOT fire —
    /// only the scalar validator can throw. Proves the `[validator]`
    /// marker is on the scalar reject and not on a runtime guard
    /// masquerading as one.
    pub fn mlx_paged_kv_write_eval_gpu_validator_proof_zero_block_size() -> i32;
    pub fn mlx_paged_attention_eval_gpu_rejects_zero_kv_heads() -> i32;
    pub fn mlx_paged_attention_eval_gpu_rejects_indivisible_grouping() -> i32;
    pub fn mlx_paged_attention_eval_gpu_rejects_sliding_window() -> i32;
    pub fn mlx_paged_attention_eval_gpu_rejects_zero_block_size() -> i32;

    /// Stress test (mixed paged + non-paged ops, correctness +
    /// determinism + V1/V2 coverage).
    ///
    /// Builds a small graph mixing `paged_kv_write` + non-paged
    /// `add` + `paged_attention` + `add`, runs it `iterations` times
    /// with identical inputs, and asserts:
    ///
    /// - every run is byte-equal to a synchronous reference output
    ///   computed with explicit `eval()` between write and read
    ///   (proves the encoder fence honors the write→read dep);
    /// - every run differs from a no-write baseline output computed
    ///   against a zero pool (proves the write actually landed before
    ///   the read — guards against a deterministically stale read).
    ///
    /// `seq_len` selects the V1 (no partitioning) vs V2 (with
    /// partitioning + reduce) kernel path: `max_context_len <= 512`
    /// picks V1, `> 512` picks V2.
    ///
    /// Returns:
    ///
    /// - `0` — success
    /// - `-1` — internal/setup error
    /// - `-2` — run diverged from synchronous reference (race detected)
    /// - `-3` — Metal not available; test skipped
    /// - `-4` — run matched no-write baseline (write didn't land)
    pub fn mlx_paged_phase2_stress_mixed_graph_v(iterations: i32, seq_len: i32) -> i32;

    /// Compare two `PagedAttentionVarlen` primitives via `is_equivalent`.
    /// Returns 1 iff equivalent, 0 otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_paged_attention_varlen_is_equivalent(
        scale_lhs: f32,
        softcap_lhs: f32,
        block_size_lhs: i32,
        num_q_heads_lhs: i32,
        num_kv_heads_lhs: i32,
        head_size_lhs: i32,
        sliding_window_lhs: i32,
        kv_dtype_lhs: u8,
        scale_rhs: f32,
        softcap_rhs: f32,
        block_size_rhs: i32,
        num_q_heads_rhs: i32,
        num_kv_heads_rhs: i32,
        head_size_rhs: i32,
        sliding_window_rhs: i32,
        kv_dtype_rhs: u8,
    ) -> i32;

    /// Returns 1 iff `PagedAttentionVarlen::vjp` throws
    /// `std::runtime_error`.
    pub fn mlx_paged_attention_varlen_vjp_throws() -> i32;

    /// Returns 1 iff the public `paged_attention_varlen(...)` factory
    /// accepts well-formed tracer inputs and produces an output array of
    /// the expected shape. -1 on shape mismatch, 0 on factory exception.
    pub fn mlx_paged_attention_varlen_factory_accepts_wellformed() -> i32;

    /// Returns 1 iff the public varlen C ABI rejects an unsupported
    /// `kv_dtype_raw` wire value before casting it to the native enum.
    pub fn mlx_paged_attention_varlen_forward_rejects_invalid_kv_dtype() -> i32;

    /// Size commits `dispatches` paged reads cause on a fresh GPU stream
    /// (`cu_seqlens_q` null = `paged_attention`, else the varlen read).
    /// `commit_each` ends the command buffer after every read. -1 on error.
    pub fn mlx_test_paged_attention_commit_count(
        q: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scale: *mut mlx_array,
        v_scale: *mut mlx_array,
        block_table: *mut mlx_array,
        seq_lens: *mut mlx_array,
        cu_seqlens_q: *mut mlx_array,
        kv_dtype: u8,
        dispatches: i32,
        commit_each: bool,
    ) -> i64;

    /// Returns 1 iff `PagedAttentionVarlen::eval_gpu` rejects a per-sequence
    /// query span larger than the matching `seq_lens` context. Returns -3 when
    /// Metal is unavailable and -1 on test setup errors.
    pub fn mlx_paged_attention_varlen_eval_gpu_rejects_query_span_exceeds_seq_len() -> i32;

    /// Returns 1 iff the factory rejects a `cu_seqlens_q` array whose
    /// length is not `num_seqs + 1`.
    pub fn mlx_paged_attention_varlen_factory_rejects_cu_seqlens_len() -> i32;

    /// Returns 1 iff the factory rejects a `cu_seqlens_q` array whose
    /// dtype is not int32.
    pub fn mlx_paged_attention_varlen_factory_rejects_cu_seqlens_dtype() -> i32;

    /// Returns 1 iff `paged_attention_varlen(...)` composes inside
    /// `mlx::core::compile(...)` and returns an output of the expected
    /// shape. -1 on any thrown exception or shape mismatch.
    pub fn mlx_paged_attention_varlen_compile_trace_smoke() -> i32;

    /// Model-free exact-shape graph-native numerical parity probe for the
    /// grouped Qwen3.5/3.6 paged decode kernel. Pass 1 for normal decode or 2
    /// for the varlen MTP verifier, plus 24/4 or 16/2 for the head shape.
    /// Returns 1 on success, -3 without Metal.
    pub fn mlx_paged_grouped_qwen35_graph_parity(
        query_rows: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
    ) -> i32;

    /// Reset/read the environment-gated grouped-route test probe. Production
    /// dispatch only touches its atomic counter when
    /// `MLX_PAGED_GROUPED_QWEN35_TEST_PROBE=1` was set before first use.
    pub fn mlx_paged_grouped_qwen35_test_probe_reset();
    pub fn mlx_paged_grouped_qwen35_test_probe_count() -> u64;

    /// Pure shape/threshold guard used to pin the grouped Qwen3.5/3.6 route.
    /// This bypasses the environment escape hatch and GPU capability check.
    /// `cache_dtype` is the `KvDtype` code (1 Bf16, 3 Int8).
    pub fn mlx_paged_grouped_qwen35_shape_guard_for_test(
        num_q_heads: i32,
        num_kv_heads: i32,
        query_rows: i32,
        max_context_len: i32,
        cache_dtype: u8,
    ) -> i32;

    /// Reset/read the geometry-based grouped D512 route probe.
    pub fn mlx_paged_grouped_d512_test_probe_reset();
    pub fn mlx_paged_grouped_d512_test_probe_count() -> u64;

    /// Maximum legal D128 partitions under live pipeline, storage and context limits
    /// for the specified `(num_q_heads, num_kv_heads)` geometry.
    pub fn mlx_paged_grouped_d128_max_stripes(
        context: u32,
        attention_layers: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
    ) -> u32;

    /// Return 1 when the canonical direct-read D512 Metal pipeline, reducer,
    /// and threadgroup limits
    /// support this shipped Q/KV-head geometry, 0 when unsupported, and -1
    /// when Metal capability probing fails. The caller must separately
    /// enforce BF16, D512, BS16, q_len=1, and one sequence.
    pub fn mlx_paged_grouped_d512_capability(num_q_heads: i32, num_kv_heads: i32) -> i32;

    /// GPU cores of the default Metal device (IORegistry `gpu-core-count`,
    /// 8 when unpublished); 0 without Metal.
    pub fn mlx_gpu_core_count() -> i32;

    /// GPU cores the default Metal device publishes in the IORegistry; 0
    /// when it publishes none or without Metal.
    pub fn mlx_gpu_reported_core_count() -> i32;

    /// K splits of a K-quant Tiled64 call of an `[n, k]` weight on `cores`
    /// GPU cores: one law at 8, 16, 24 and 32 rows and for every K-quant
    /// mode. 0 without Metal.
    pub fn mlx_kquant_tiled_splits(n: i32, k: i32, cores: i32) -> i32;

    /// Pure selector guard for the supported BF16 D512/BS16 GQA layouts.
    /// selector_mode: 0=disabled, 1=auto, 2=force.
    pub fn mlx_paged_grouped_d512_shape_guard_for_test(
        selector_mode: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        query_rows: i32,
        max_context_len: i32,
    ) -> i32;

    /// Compatibility selector for the original 16Q/1KV Gemma 4 route.
    /// selector_mode: 0=disabled, 1=auto, 2=force.
    pub fn mlx_paged_grouped_gemma4_shape_guard_for_test(
        selector_mode: i32,
        query_rows: i32,
        max_context_len: i32,
    ) -> i32;

    /// Model-free graph-native numerical parity for the direct-read BF16
    /// D512/BS16 kernel at the requested runtime geometry and context.
    /// Returns 1 on success and -3 without Metal.
    pub fn mlx_paged_grouped_d512_graph_parity(
        num_q_heads: i32,
        num_kv_heads: i32,
        context_len: i32,
        grouped_stripes: u32,
    ) -> i32;
}

// ================================================================================
// Quantization Operations (for QuantizedKVCache)
// ================================================================================

unsafe extern "C-unwind" {
    /// Quantize a matrix along its last axis.
    /// Mode: "affine" (returns 3 arrays: weight, scales, biases),
    ///       "mxfp4" / "mxfp8" / "nvfp4" (returns 2 arrays: weight, scales).
    pub fn mlx_quantize(
        w: *mut mlx_array,
        group_size: i32,
        bits: i32,
        mode: *const std::os::raw::c_char,
        out_quantized: *mut *mut mlx_array,
        out_scales: *mut *mut mlx_array,
        out_biases: *mut *mut mlx_array,
    ) -> bool;

    /// Dequantize a matrix that was quantized with mlx_quantize.
    /// Mode must match the mode used during quantization.
    pub fn mlx_dequantize(
        quantized: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array, // nullable
        group_size: i32,
        bits: i32,
        out_dtype: i32, // -1 for input dtype
        mode: *const std::os::raw::c_char,
    ) -> *mut mlx_array;

    // 2D Convolution using MLX native conv2d
    pub fn mlx_conv2d(
        input: *mut mlx_array,
        weight: *mut mlx_array,
        stride_h: i32,
        stride_w: i32,
        padding_h: i32,
        padding_w: i32,
        dilation_h: i32,
        dilation_w: i32,
        groups: i32,
    ) -> *mut mlx_array;

    // 3D Convolution using MLX native conv3d
    pub fn mlx_conv3d(
        input: *mut mlx_array,
        weight: *mut mlx_array,
        stride_d: i32,
        stride_h: i32,
        stride_w: i32,
        padding_d: i32,
        padding_h: i32,
        padding_w: i32,
        dilation_d: i32,
        dilation_h: i32,
        dilation_w: i32,
        groups: i32,
    ) -> *mut mlx_array;

    // 2D Transposed Convolution using MLX native conv_transpose2d
    pub fn mlx_conv_transpose2d(
        input: *mut mlx_array,
        weight: *mut mlx_array,
        stride_h: i32,
        stride_w: i32,
        padding_h: i32,
        padding_w: i32,
        dilation_h: i32,
        dilation_w: i32,
        groups: i32,
    ) -> *mut mlx_array;

    /// Fused PaddleOCR-VL forward pass - entire transformer forward in one FFI call.
    /// Uses mRoPE (multimodal rotary position embedding) instead of standard RoPE.
    /// 9 weights per layer: [input_norm, post_attn_norm, q, k, v, o, gate, up, down]
    pub fn mlx_paddleocr_vl_forward_step(
        input_embeds: *mut mlx_array,         // [batch, seq_len, hidden_size]
        layer_weights: *const *mut mlx_array, // [num_layers * 9]
        num_layers: i32,
        final_norm_weight: *mut mlx_array, // [hidden_size]
        lm_head_weight: *mut mlx_array,    // [vocab_size, hidden_size]
        inv_freq: *mut mlx_array,          // [1, 1, half_dim, 1]
        position_ids: *mut mlx_array,      // [3, batch, seq_len]
        mrope_section: *const i32,         // [3] e.g. {16, 24, 24}
        hidden_size: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        norm_eps: f32,
        kv_keys_in: *const *mut mlx_array,   // [num_layers] or null
        kv_values_in: *const *mut mlx_array, // [num_layers] or null
        cache_idx_in: i32,
        out_logits: *mut *mut mlx_array,
        out_kv_keys: *mut *mut mlx_array,   // [num_layers]
        out_kv_values: *mut *mut mlx_array, // [num_layers]
        out_cache_idx: *mut i32,
    );

    /// Batched PaddleOCR-VL forward pass with left-padding-aware attention masking.
    /// Like mlx_paddleocr_vl_forward_step but supports batch > 1 during decode.
    pub fn mlx_paddleocr_vl_forward_step_batched(
        input_embeds: *mut mlx_array,         // [batch, seq_len, hidden_size]
        layer_weights: *const *mut mlx_array, // [num_layers * 9]
        num_layers: i32,
        final_norm_weight: *mut mlx_array,
        lm_head_weight: *mut mlx_array,
        inv_freq: *mut mlx_array,
        position_ids: *mut mlx_array, // [3, batch, seq_len]
        mrope_section: *const i32,
        hidden_size: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        norm_eps: f32,
        left_padding: *mut mlx_array, // [batch] - left padding amounts
        kv_keys_in: *const *mut mlx_array,
        kv_values_in: *const *mut mlx_array,
        cache_idx_in: i32,
        out_logits: *mut *mut mlx_array,
        out_kv_keys: *mut *mut mlx_array,
        out_kv_values: *mut *mut mlx_array,
        out_cache_idx: *mut i32,
    );

    // ============================================
    // Conv1d
    // ============================================
    pub fn mlx_conv_transpose1d(
        input: *mut mlx_array,
        weight: *mut mlx_array,
        stride: i32,
        padding: i32,
        dilation: i32,
        output_padding: i32,
        groups: i32,
    ) -> *mut mlx_array;

    pub fn mlx_conv1d(
        input: *mut mlx_array,
        weight: *mut mlx_array,
        stride: i32,
        padding: i32,
        dilation: i32,
        groups: i32,
    ) -> *mut mlx_array;

    // ============================================
    // Gather MM (for MoE / SwitchLinear)
    // ============================================
    pub fn mlx_gather_mm(
        a: *mut mlx_array,
        b: *mut mlx_array,
        lhs_indices: *mut mlx_array, // nullable
        rhs_indices: *mut mlx_array, // nullable
        sorted_indices: bool,
    ) -> *mut mlx_array;

    // ============================================
    // Quantized Matmul (for QuantizedLinear)
    // ============================================
    /// Inference-only Q4/group32 matvec with exact FP16/FP32 sidecars and
    /// BF16 activations/output. Requires M=1, K divisible by 32, N by 8.
    pub fn mlx_affine_qmv_bf16(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_quantized_matmul(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array, // nullable
        transpose: bool,
        group_size: i32,
        bits: i32,
        mode: *const std::os::raw::c_char,
    ) -> *mut mlx_array;

    /// Q8_1 activation x row-major K-quant weights for 2-8 rows on CUDA.
    /// Returns null for unsupported formats, shapes, dtypes, or backends.
    pub fn mlx_kquant_few(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        mode: *const std::os::raw::c_char,
    ) -> *mut mlx_array;

    pub fn mlx_kquant_prefill(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        mode: *const std::os::raw::c_char,
    ) -> *mut mlx_array;

    pub fn mlx_kquant_few_multi(
        x: *mut mlx_array,
        count: u32,
        weights: *const *mut mlx_array,
        scales: *const *mut mlx_array,
        biases: *const *mut mlx_array,
        modes: *const *const std::os::raw::c_char,
        out_handles: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_kquant_prefill_multi(
        x: *mut mlx_array,
        count: u32,
        weights: *const *mut mlx_array,
        scales: *const *mut mlx_array,
        biases: *const *mut mlx_array,
        modes: *const *const std::os::raw::c_char,
        out_handles: *mut *mut mlx_array,
    ) -> bool;

    /// Fused stacked `gate_up` SwiGLU (`silu(gate) * up`) for Q4_K / Q4_KU Tiled64
    /// on CUDA (`M >= 1`, `K >= 256 && K % 256 == 0`, `N = 2 * I`, `I % 64 == 0`).
    /// Writes `[..., I]` BF16 without materializing `[..., 2 * I]` to DRAM.
    pub fn mlx_kquant_matmul_swiglu_stacked_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        mode: *const std::os::raw::c_char,
        out: *mut *mut mlx_array,
    ) -> bool;

    /// Zero-DRAM 2-stage Q6_K RowMajor greedy argmax LM head on CUDA (`M in 1..=16`,
    /// `K % 256 == 0`). Writes `(argmax_ids: i32 [M], max_vals: f32 [M])` without
    /// materializing `[M, V]` logits.
    pub fn mlx_kquant_q6k_lm_head_argmax_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        out_ids: *mut *mut mlx_array,
        out_vals: *mut *mut mlx_array,
    ) -> bool;

    /// Direct BF16 -> BF16 small-row (M in 1..=16) affine/symmetric 8-bit group_size=32
    /// quantized matmul with F32/BF16/F16 scales and optional biases on CUDA.
    pub fn mlx_affine_q8_few_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
    ) -> *mut mlx_array;

    /// Direct BF16 -> BF16 small-row (M in 1..=8) affine/symmetric 8-bit group_size=64
    /// quantized matmul with F32/BF16/F16 scales and optional biases on CUDA.
    pub fn mlx_affine_q8_g64_few_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
    ) -> *mut mlx_array;

    /// Direct BF16 -> BF16 paired small-row (M in 1..=16) affine/symmetric 8-bit
    /// group_size=32 quantized matmul for two independent `(x0 @ W0^T, x1 @ W1^T)`
    /// projections with matching `(M, N, K)` in a single CUDA launch.
    pub fn mlx_affine_q8_few_pair_cuda(
        x0: *mut mlx_array,
        w0: *mut mlx_array,
        s0: *mut mlx_array,
        b0: *mut mlx_array,
        x1: *mut mlx_array,
        w1: *mut mlx_array,
        s1: *mut mlx_array,
        b1: *mut mlx_array,
        group_size: i32,
        out0: *mut *mut mlx_array,
        out1: *mut *mut mlx_array,
    ) -> bool;

    /// Direct BF16 -> BF16 small-row (M in 1..=8) affine 4-bit group_size=64
    /// quantized matmul with BF16 scales and biases on CUDA (8-warp split-K MMA).
    pub fn mlx_affine_q4_g64_few_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
    ) -> *mut mlx_array;

    /// Bandwidth-bound BF16 small-row (M in 1..=16) linear projection Y = X @ W^T on CUDA.
    pub fn mlx_bf16_gemm_few_cuda(x: *mut mlx_array, w: *mut mlx_array) -> *mut mlx_array;

    /// Bandwidth-bound paired BF16 small-row (M in 1..=16) linear projections
    /// `(x0 @ W0^T, x1 @ W1^T)` with matching `(M, N, K)` in a single CUDA launch.
    pub fn mlx_bf16_gemm_few_pair_cuda(
        x0: *mut mlx_array,
        w0: *mut mlx_array,
        x1: *mut mlx_array,
        w1: *mut mlx_array,
        out0: *mut *mut mlx_array,
        out1: *mut *mut mlx_array,
    ) -> bool;

    /// Tensor-Core split-KV causal Flash-Decoding for D=256, GQA folded M=gqa*Q<=64 on CUDA.
    pub fn mlx_sdpa_tc_few_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        scale: f32,
    ) -> *mut mlx_array;

    /// Tensor-Core split-KV Flash-Decoding for D in {128, 256} with optional [1,1,Q,K] bool mask.
    pub fn mlx_sdpa_tc_few_masked_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        mask: *mut mlx_array,
        scale: f32,
        is_causal: bool,
    ) -> *mut mlx_array;

    /// Tensor-Core split-KV Flash-Decoding for D in {128, 256} with optional [1,1,Q,K] bool mask,
    /// outputting directly in fused `[B, Q, Hq * D]` (BTHD) layout (zero output transpose copy).
    pub fn mlx_sdpa_tc_few_masked_bthd_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        mask: *mut mlx_array,
        scale: f32,
        is_causal: bool,
    ) -> *mut mlx_array;

    /// Tensor-Core split-KV Flash-Decoding for D in {128, 256} with fused
    /// `[B, Q, Hq * D]` (BTHD) output layout and `sigmoid(gate)` epilogue.
    pub fn mlx_sdpa_tc_few_gated_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        gate: *mut mlx_array,
        mask: *mut mlx_array,
        scale: f32,
        is_causal: bool,
    ) -> *mut mlx_array;

    /// Zero-copy shared-prefix Tensor-Core split-KV Flash-Decoding (`Q in 1..=16`,
    /// `D in {128, 256}`, BF16). Reads immutable shared prefix `k_pre`/`v_pre`
    /// `[1, Hkv, P, D]` and per-sequence suffix `k_suf`/`v_suf` `[B, Hkv, S, D]`
    /// (respecting explicit `mask` entries across both `[0..P)` and `[P..P+S)`).
    /// When `gate` is non-null, outputs fused `[B, Q, Hq * D]` multiplied by
    /// `sigmoid(gate)`; otherwise `[B, Hq, Q, D]`.
    pub fn mlx_sdpa_tc_few_shared_prefix_cuda(
        q: *mut mlx_array,
        k_pre: *mut mlx_array,
        v_pre: *mut mlx_array,
        k_suf: *mut mlx_array,
        v_suf: *mut mlx_array,
        gate: *mut mlx_array,
        mask: *mut mlx_array,
        scale: f32,
        is_causal: bool,
    ) -> *mut mlx_array;

    /// Tensor-Core split-KV Flash-Decoding for tree verify (`Q in 1..=16`, D in {128, 256},
    /// `tree_mask` uint32 `[Q]` bitmask over speculative tree nodes past `cache_len`).
    pub fn mlx_sdpa_tc_tree_few_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        tree_mask: *mut mlx_array,
        cache_len: i32,
        scale: f32,
    ) -> *mut mlx_array;

    /// FlashAttention-2 D=256 BF16 causal prefill SDPA on CUDA.
    pub fn mlx_sdpa_prefill_d256_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        scale: f32,
    ) -> *mut mlx_array;

    /// FlashAttention-2 D=256 BF16 prefill SDPA on CUDA with optional boolean mask.
    ///
    /// When `is_causal == true` and `mask` is non-null (`MASK_MODE = 3`), `mask`
    /// must be a 4D bool tensor of shape `[1 | B, 1, 1, >= K_len]` and the kernel
    /// applies `causal & (mask | self_diagonal)`, i.e. key `k` is attended by
    /// query row `q` iff `(k <= K_len - Q_len + q) && (mask[b, 0, 0, k] || k == K_len - Q_len + q)`.
    /// Forcing the causal self-diagonal keeps softmax well-defined on padded query rows
    /// where all preceding keys are masked out.
    pub fn mlx_sdpa_prefill_d256_masked_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        mask: *mut mlx_array,
        scale: f32,
        is_causal: bool,
    ) -> *mut mlx_array;

    /// FlashAttention-2 D=256 BF16 prefill SDPA on CUDA with fused
    /// `[B, Q_len, Hq * 256]` output layout and `sigmoid(gate)` epilogue.
    ///
    /// `gate` must be a 3D BF16 tensor of shape `[B, Q_len, Hq * 256]`
    /// (accepts strided views along `B`/`Q_len` when last-dim stride is 1,
    /// outer strides are even, and base pointer is 4-byte aligned).
    /// `mask` and `is_causal` follow [`mlx_sdpa_prefill_d256_masked_cuda`].
    pub fn mlx_cuda_sdpa_prefill_d256_gated(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        gate: *mut mlx_array,
        mask: *mut mlx_array,
        scale: f32,
        is_causal: bool,
    ) -> *mut mlx_array;

    /// Two-phase shared-prefix FlashAttention-2 D=256 BF16 prefill SDPA on CUDA.
    /// Reads shared prefix `k_pre`/`v_pre` `[1, Hkv, P, 256]` (L2-shared across
    /// all `B`) followed by per-sequence suffix `k_suf`/`v_suf` `[B, Hkv, S, 256]`,
    /// applying explicit `mask` entries across both `[0..P)` and `[P..P+S)`.
    /// When `gate` is non-null, fuses `[B, Q, Hq * 256]` layout + `sigmoid(gate)` epilogue.
    pub fn mlx_cuda_sdpa_prefill_d256_shared_prefix(
        q: *mut mlx_array,
        k_pre: *mut mlx_array,
        v_pre: *mut mlx_array,
        k_suf: *mut mlx_array,
        v_suf: *mut mlx_array,
        gate: *mut mlx_array,
        mask: *mut mlx_array,
        scale: f32,
        is_causal: bool,
    ) -> *mut mlx_array;

    /// BF16 `x` times a transposed affine projection whose scales/biases are
    /// F32: BF16 result from one primitive with the promoted path's F32 math.
    /// Null unless the operands have exactly that form (and Metal is present).
    pub fn mlx_quantized_matmul_affine_bf16(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        group_size: i32,
        bits: i32,
    ) -> *mut mlx_array;

    /// Whether the Tiled64 K-quant `mode` ("q4k@t64") at `bits` takes the
    /// 8-row tensor-op tier for an `[n, k]` weight at M = 8 on this device.
    pub fn mlx_kquant_lane_tier_available(
        mode: *const std::os::raw::c_char,
        bits: i32,
        n: i32,
        k: i32,
    ) -> bool;

    /// `x` `[16 | 24 | 32, k]` bf16 of 8-row lanes on the 16/32-row tier: each
    /// lane's rows get the bits of an 8-row call. Null when the projection or
    /// `x` does not fit.
    pub fn mlx_quantized_matmul_lane_tier(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        group_size: i32,
        bits: i32,
        mode: *const std::os::raw::c_char,
    ) -> *mut mlx_array;

    // ============================================
    // Gather QMM (for QuantizedSwitchLinear / MoE)
    // ============================================
    /// Exact baseline M1 gather arithmetic on a T64 expert stack.
    /// 1 = built, 0 = unsupported, -1 = construction error; null output on 0/-1.
    pub fn mlx_tiled_gather_qmv_m1(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        indices: *mut mlx_array,
        bits: i32,
        output: *mut *mut mlx_array,
    ) -> i32;

    pub fn mlx_gather_qmm(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,      // nullable
        lhs_indices: *mut mlx_array, // nullable
        rhs_indices: *mut mlx_array, // nullable
        transpose: bool,
        group_size: i32,
        bits: i32,
        mode: *const std::os::raw::c_char,
        sorted_indices: bool,
    ) -> *mut mlx_array;

    /// Row-major K-quant experts: `x [..B, 1, K]` through `w[rhs_indices].T`
    /// with `rhs_indices [..B]` ascending, on the sorted-rhs kernel at every
    /// row and expert count (one fixed tile).
    pub fn mlx_kquant_gather_qmm_sorted(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        rhs_indices: *mut mlx_array,
        group_size: i32,
        bits: i32,
        mode: *const std::os::raw::c_char,
    ) -> *mut mlx_array;

    /// Same as [`mlx_kquant_gather_qmm_sorted`] with per-op TF32 NAX enabled
    /// on F32 activations without mutating thread-local TF32 state.
    /// `max_y_tiles > 0` caps grid.y for the fixed BM=32 tile; `max_group > 0`
    /// caps `num_groups` to `max_slot + 1` (0 = full `w.shape(0)`).
    pub fn mlx_kquant_gather_qmm_sorted_nax(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        rhs_indices: *mut mlx_array,
        group_size: i32,
        bits: i32,
        mode: *const std::os::raw::c_char,
        max_y_tiles: i32,
        max_group: i32,
    ) -> *mut mlx_array;

    /// TEST-ONLY: per-thread K-quant kernel-family counters. Enabling or
    /// disabling resets this thread's counts.
    pub fn mlx_test_kquant_counting(enable: bool);
    pub fn mlx_test_kquant_gather_rhs_fallback(force: bool);
    /// TEST-ONLY: this thread's dispatch count for a kernel family
    /// (e.g. `qmv_fast`, `qmv_wide_nv8`, `qmm_t_nax`, `gather_qmm_rhs_nt`).
    pub fn mlx_test_kquant_family_count(family: *const std::os::raw::c_char) -> u64;
    /// TEST-ONLY: the GPU generation the Metal dispatcher sees, -1 without Metal.
    pub fn mlx_test_kquant_gpu_gen() -> i32;
    /// TEST-ONLY: whether the Tiled64 bfloat16 route of `x[M, K] @ w[N, K].T`
    /// at `bits` per weight takes a tensor-op row tier
    /// (`qmm_m8/m16/m32_nax_t64`) on this device.
    /// `affine` selects the affine contracts' rule (the 8..32-row tiers
    /// behind the grid rule); the K-quant modes take the 8-row tier at
    /// M = 8 only.
    pub fn mlx_test_kquant_tensor_op_tier(m: i32, n: i32, k: i32, bits: i32, affine: bool) -> bool;
    /// TEST-ONLY: the M from which the Tiled64 route of `x[M, K] @ w[N, K].T`
    /// takes the GEMM instead of the matvec kernels on this device (MLX's
    /// qmv batch limit, or `MLX_QMM_SPLITK_MIN_M`); 0 without Metal.
    pub fn mlx_test_kquant_qmv_vector_limit(k: i32, n: i32) -> i32;
    /// TEST-ONLY: checks `paged_attn.metallib` against every K-quant kernel
    /// name the Metal dispatcher and the GGUF planes primitives can build.
    /// `counts` (5 slots) receives base names, NAX names, K-quant and `gguf_`
    /// functions in the library, pipelines built and GGUF planes names;
    /// `report` receives "missing <name>" / "unexpected <name>" lines.
    /// `build_pipelines` also builds every pipeline this device can request.
    /// False without Metal, on error, or when `len` is too small.
    pub fn mlx_test_kquant_metallib_check(
        build_pipelines: bool,
        counts: *mut i64,
        report: *mut std::ffi::c_char,
        len: usize,
    ) -> bool;
    /// TEST-ONLY: compiles the generated K-quant JIT preamble with a concrete
    /// SG8 kernel, including its local SG8 and split helpers. False without
    /// Metal or on a compiler error.
    pub fn mlx_test_kquant_jit_preamble_check() -> bool;
    /// TEST-ONLY: checks `paged_attn.metallib` against the kernels the
    /// segmented SDPA (`family` "segmented_sdpa") or mixed-affine
    /// ("affine_mixed") dispatcher can request. `counts` (3 slots) receives
    /// dispatcher names, the family's functions in the library and pipelines
    /// built; `report` receives "missing <name>" / "unexpected <name>" lines.
    /// `build_pipelines` also builds every pipeline the dispatcher can build,
    /// each function-constant specialization included, when no name is
    /// missing. False without Metal, for an unknown family, on error, or when
    /// `len` is too small.
    pub fn mlx_test_bridge_metallib_check(
        family: *const std::ffi::c_char,
        build_pipelines: bool,
        counts: *mut i64,
        report: *mut std::ffi::c_char,
        len: usize,
    ) -> bool;
    /// TEST-ONLY: true on a Metal device of no Apple GPU family (a hosted VM
    /// GPU), whose compiler rejects the paged prefill kernels.
    pub fn mlx_test_gpu_lacks_apple_family() -> bool;
    /// TEST-ONLY: the error (NUL-terminated) a paged prefill attention
    /// pipeline request for function `name` throws; false without Metal,
    /// when the pipeline builds, or when `len` is too small.
    pub fn mlx_test_paged_prefill_pipeline_error(
        name: *const std::ffi::c_char,
        report: *mut std::ffi::c_char,
        len: usize,
    ) -> bool;
    /// TEST-ONLY: the Metal architecture name (NUL-terminated) of the hardware
    /// (`hardware`) or the one the dispatcher routes by (honours
    /// `MLX_METAL_GPU_ARCH`); false without Metal or when `len` is too small.
    pub fn mlx_test_metal_architecture(
        hardware: bool,
        out: *mut std::ffi::c_char,
        len: usize,
    ) -> bool;

    /// TEST-ONLY: the bridge K-quant ops on an explicit device (0 CPU, 1 GPU).
    pub fn mlx_test_kquant_quantized_matmul(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        transpose: bool,
        group_size: i32,
        bits: i32,
        mode: *const std::os::raw::c_char,
        device: i32,
    ) -> *mut mlx_array;

    /// TEST-ONLY, see `mlx_test_kquant_quantized_matmul`.
    pub fn mlx_test_kquant_gather_qmm(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        lhs_indices: *mut mlx_array,
        rhs_indices: *mut mlx_array,
        transpose: bool,
        group_size: i32,
        bits: i32,
        mode: *const std::os::raw::c_char,
        sorted_indices: bool,
        device: i32,
    ) -> *mut mlx_array;

    /// TEST-ONLY, see `mlx_test_kquant_quantized_matmul`.
    pub fn mlx_test_kquant_dequantize(
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        group_size: i32,
        bits: i32,
        out_dtype: i32,
        mode: *const std::os::raw::c_char,
        device: i32,
    ) -> *mut mlx_array;

    /// TEST-ONLY: shapeless-compiles the bridge K-quant matmul on `trace_x`,
    /// then replays it on `x`; writes the replay and the eager result.
    pub fn mlx_test_kquant_shapeless_replay(
        trace_x: *mut mlx_array,
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        transpose: bool,
        group_size: i32,
        bits: i32,
        mode: *const std::os::raw::c_char,
        device: i32,
        out_replay: *mut *mut mlx_array,
        out_eager: *mut *mut mlx_array,
    ) -> bool;

    /// TEST-ONLY: shapeless-compiles the mixed BF16/F32 affine matmul on
    /// `trace_x`, then replays it on `x`; writes the replay and the eager result.
    pub fn mlx_test_affine_mixed_shapeless_replay(
        trace_x: *mut mlx_array,
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        group_size: i32,
        bits: i32,
        out_replay: *mut *mut mlx_array,
        out_eager: *mut *mut mlx_array,
    ) -> bool;

    // Gated Delta Recurrence Metal Kernel
    pub fn mlx_gated_delta_kernel(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state: *mut mlx_array,
        mask: *mut mlx_array, // nullptr if no mask
        out_y: *mut *mut mlx_array,
        out_state: *mut *mut mlx_array,
    ) -> bool;

    // One CUDA launch computes (I + A)^-1 for contiguous batches of strictly
    // lower-triangular 64x64 f32 matrices. Null when CUDA is unavailable or the
    // input violates that contract.
    pub fn mlx_gdn_invert64(a: *mut mlx_array) -> *mut mlx_array;

    // One CUDA kernel evaluates the scalar-gate GDN recurrence over the full
    // input window and returns a flat f32 [outputs, final_state] buffer.
    pub fn mlx_gdn_recurrent(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state: *mut mlx_array,
    ) -> *mut mlx_array;

    // Fused compute_g: g = exp(-exp(A_log) * softplus(a + dt_bias))
    pub fn mlx_fused_compute_g(
        a_log: *mut mlx_array,
        a: *mut mlx_array,
        dt_bias: *mut mlx_array,
    ) -> *mut mlx_array;

    // Fused accepted-prefix replay for the eager-MTP GDN tape: ONE dispatch
    // replays `replay_steps` recorded window tokens, rounding the state through
    // the store dtype after every token (bit-identical to the T=1 kernel chain).
    pub fn mlx_gated_delta_replay(
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state: *mut mlx_array,
        replay_steps: i32,
        window_stride: i32,
        out_state: *mut *mut mlx_array,
    ) -> bool;

    // True when both arrays are evaluated and are the same bytes of the same
    // buffer (offset, size and shape equal).
    pub fn mlx_array_aliases(a: *const mlx_array, b: *const mlx_array) -> bool;

    // Fused GDN step for one window: the per-step recurrence over every
    // value column of a head in one threadgroup, then the gated RMSNorm and
    // `sigmoid(z) * z * norm(y)` on the window rows — bit-identical to the
    // per-step kernel -> fast::rms_norm -> compiled swiglu chain. `z` is
    // `[B, T, Hv * Dv]` read through its strides; `state_dst` (nullable)
    // is a `[B, Hv, Dv, Dk]` f32 view the new state is written into (its
    // buffer becomes `out_state`). Returns false when off-contract.
    pub fn mlx_gdn_fused_step(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state: *mut mlx_array,
        z: *mut mlx_array,
        w: *mut mlx_array,
        eps: f32,
        state_dst: *mut mlx_array,
        out: *mut *mut mlx_array,
        out_state: *mut *mut mlx_array,
    ) -> bool;

    /// CUDA fused GDN step with the same output and state_dst contract.
    /// `tiled_heads` selects compact hv % Hk versus grouped hv / (Hv / Hk).
    pub fn mlx_gdn_fused_step_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state: *mut mlx_array,
        z: *mut mlx_array,
        w: *mut mlx_array,
        eps: f32,
        tiled_heads: i32,
        state_dst: *mut mlx_array,
        out: *mut *mut mlx_array,
        out_state: *mut *mut mlx_array,
    ) -> bool;

    /// Extended CUDA fused GDN step supporting `sigmoid_gate` (Qwen4 Sigmoid vs
    /// Qwen3.5 SiLU), BF16/FP32 `beta`, and BF16/FP32 `w`.
    pub fn mlx_gdn_fused_step_cuda_ex(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state: *mut mlx_array,
        z: *mut mlx_array,
        w: *mut mlx_array,
        eps: f32,
        tiled_heads: i32,
        sigmoid_gate: bool,
        state_dst: *mut mlx_array,
        out: *mut *mut mlx_array,
        out_state: *mut *mut mlx_array,
    ) -> bool;

    /// CUDA deferred-fold fused GDN step: folds `prev_keep` accepted rows from
    /// `(prev_k, prev_v, prev_g, prev_beta)` into `state_base` before stepping
    /// the current window and returning `(out_y, out_committed_state)`.
    /// When `prev_keep == 0`, `prev_*` may be null and `out_committed_state`
    /// aliases `state_base`.
    pub fn mlx_gdn_fused_step_deferred_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state_base: *mut mlx_array,
        prev_k: *mut mlx_array,
        prev_v: *mut mlx_array,
        prev_g: *mut mlx_array,
        prev_beta: *mut mlx_array,
        prev_keep: i32,
        z: *mut mlx_array,
        norm_weight: *mut mlx_array,
        eps: f32,
        tiled_heads: i32,
        out_y: *mut *mut mlx_array,
        out_committed_state: *mut *mut mlx_array,
    ) -> bool;

    /// Extended CUDA deferred-fold fused GDN step with `sigmoid_gate` and BF16/FP32 `norm_weight`.
    pub fn mlx_gdn_fused_step_deferred_cuda_ex(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state_base: *mut mlx_array,
        prev_k: *mut mlx_array,
        prev_v: *mut mlx_array,
        prev_g: *mut mlx_array,
        prev_beta: *mut mlx_array,
        prev_keep: i32,
        z: *mut mlx_array,
        norm_weight: *mut mlx_array,
        eps: f32,
        tiled_heads: i32,
        sigmoid_gate: bool,
        out_y: *mut *mut mlx_array,
        out_committed_state: *mut *mut mlx_array,
    ) -> bool;

    /// Extended CUDA deferred-fold fused GDN step with optional in-place `state_dst`
    /// aliasing when `prev_keep > 0` (avoids 3.145 MB/layer allocation churn and SM121
    /// 25 MB graph splits when caller owns `state_base` exclusively).
    pub fn mlx_gdn_fused_step_deferred_cuda_inplace(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state_base: *mut mlx_array,
        prev_k: *mut mlx_array,
        prev_v: *mut mlx_array,
        prev_g: *mut mlx_array,
        prev_beta: *mut mlx_array,
        prev_keep: i32,
        z: *mut mlx_array,
        norm_weight: *mut mlx_array,
        eps: f32,
        tiled_heads: i32,
        sigmoid_gate: bool,
        state_dst: *mut mlx_array,
        out_y: *mut *mut mlx_array,
        out_committed_state: *mut *mut mlx_array,
    ) -> bool;

    /// CUDA tree-verify fused GDN step with deferred fold (`parent` is int32 `[T]`,
    /// `prev_indices` is nullable int32 `[prev_keep]`).
    pub fn mlx_gdn_tree_step_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state_base: *mut mlx_array,
        prev_k: *mut mlx_array,
        prev_v: *mut mlx_array,
        prev_g: *mut mlx_array,
        prev_beta: *mut mlx_array,
        prev_keep: i32,
        prev_indices: *mut mlx_array,
        parent: *mut mlx_array,
        z: *mut mlx_array,
        norm_weight: *mut mlx_array,
        eps: f32,
        tiled_heads: i32,
        out_y: *mut *mut mlx_array,
        out_committed_state: *mut *mut mlx_array,
    ) -> bool;

    /// Extended CUDA tree-verify fused GDN step with `sigmoid_gate` and BF16/FP32 `norm_weight`.
    pub fn mlx_gdn_tree_step_cuda_ex(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state_base: *mut mlx_array,
        prev_k: *mut mlx_array,
        prev_v: *mut mlx_array,
        prev_g: *mut mlx_array,
        prev_beta: *mut mlx_array,
        prev_keep: i32,
        prev_indices: *mut mlx_array,
        parent: *mut mlx_array,
        z: *mut mlx_array,
        norm_weight: *mut mlx_array,
        eps: f32,
        tiled_heads: i32,
        sigmoid_gate: bool,
        out_y: *mut *mut mlx_array,
        out_committed_state: *mut *mut mlx_array,
    ) -> bool;

    /// Extended CUDA tree-verify fused GDN step with optional in-place `state_dst`
    /// aliasing when `prev_keep > 0` (avoids 3.145 MB/layer allocation churn and SM121
    /// 25 MB graph splits when caller owns `state_base` exclusively).
    pub fn mlx_gdn_tree_step_cuda_inplace(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state_base: *mut mlx_array,
        prev_k: *mut mlx_array,
        prev_v: *mut mlx_array,
        prev_g: *mut mlx_array,
        prev_beta: *mut mlx_array,
        prev_keep: i32,
        prev_indices: *mut mlx_array,
        parent: *mut mlx_array,
        z: *mut mlx_array,
        norm_weight: *mut mlx_array,
        eps: f32,
        tiled_heads: i32,
        sigmoid_gate: bool,
        state_dst: *mut mlx_array,
        out_y: *mut *mut mlx_array,
        out_committed_state: *mut *mut mlx_array,
    ) -> bool;

    /// CUDA fused GDN accepted-prefix recurrent-state replay (no q/output).
    pub fn mlx_gdn_replay_cuda(
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state: *mut mlx_array,
        accepted_steps: i32,
        tiled_heads: i32,
        out_state: *mut *mut mlx_array,
    ) -> bool;

    /// CUDA fused GDN preparation (conv1d + SiLU + q|k|v + q/k norm + gating + next history).
    pub fn mlx_gdn_prepare_cuda(
        qkv: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        conv: *mut mlx_array,
        history: *mut mlx_array,
        scale: *mut mlx_array,
        dt: *mut mlx_array,
        mean_eps: bool,
        beta_input_dtype: bool,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    /// Batched CUDA fused GDN preparation supporting arbitrary `(Hk, Hv)`, `B >= 1`,
    /// 2D `[3, W]` (`B == 1`) or 3D `[B, 3, W]` history, and nullable `int32 [B]`
    /// `valid_lengths` for per-row `next_history` extraction.
    pub fn mlx_gdn_prepare_batched_cuda(
        qkv_handle: *mut mlx_array,
        a_handle: *mut mlx_array,
        b_handle: *mut mlx_array,
        conv_handle: *mut mlx_array,
        history_handle: *mut mlx_array,
        scale_handle: *mut mlx_array,
        dt_handle: *mut mlx_array,
        valid_lengths_handle: *mut mlx_array,
        mean_eps: bool,
        bf16_beta: bool,
        out_handles: *mut *mut mlx_array,
    ) -> bool;

    /// Tree-conv1d variant of fused CUDA GDN preparation (`conv_taps` is int32 `[T, 4]`).
    pub fn mlx_gdn_prepare_tree_cuda(
        qkv: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        conv: *mut mlx_array,
        history: *mut mlx_array,
        scale: *mut mlx_array,
        dt: *mut mlx_array,
        conv_taps: *mut mlx_array,
        mean_eps: bool,
        beta_input_dtype: bool,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_gdn_prefill_chain_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state: *mut mlx_array,
        tiled_heads: i32,
        out_y: *mut *mut mlx_array,
        out_state: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_gdn_prefill_chain_gated_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state: *mut mlx_array,
        z: *mut mlx_array,
        norm_weight: *mut mlx_array,
        eps: f32,
        tiled_heads: i32,
        out_y: *mut *mut mlx_array,
        out_state: *mut *mut mlx_array,
    ) -> bool;

    /// Extended CUDA prefill GDN recurrence with fused RMSNormGated supporting
    /// `sigmoid_gate` and BF16/FP32 `norm_weight`.
    pub fn mlx_gdn_prefill_chain_gated_cuda_ex(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state: *mut mlx_array,
        z: *mut mlx_array,
        norm_weight: *mut mlx_array,
        eps: f32,
        tiled_heads: i32,
        sigmoid_gate: bool,
        out_y: *mut *mut mlx_array,
        out_state: *mut *mut mlx_array,
    ) -> bool;

    /// CUDA prefill GDN recurrence with fused RMSNormGated and optional
    /// mid-pass recurrent state capture after `capture_step` tokens (`1..=W`)
    /// into `out_state_cap` (pass `capture_step <= 0` / null `out_state_cap`
    /// for no mid-pass capture).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_gdn_prefill_chain_gated_cuda_cap(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state: *mut mlx_array,
        z: *mut mlx_array,
        norm_weight: *mut mlx_array,
        eps: f32,
        tiled_heads: i32,
        sigmoid_gate: bool,
        capture_step: i32,
        out_y: *mut *mut mlx_array,
        out_state: *mut *mut mlx_array,
        out_state_cap: *mut *mut mlx_array,
    ) -> bool;

    // The complete fused GDN layer core: `qwen4_gdn_prepare` (conv + SiLU +
    // q/k norm + gates) + recurrence + gated RMSNorm + z gate in one
    // dispatch (B = 1, Dk = Dv = 128, T <= 16, value head hv on key head
    // hv % Hk). `outputs[8]`: out, state, q, k, v, decay, beta,
    // next_history — bit-identical to `mlx_qwen4_gdn_prepare` followed by
    // `mlx_gdn_fused_step`. `history_dst` (nullable) is a `[3, W]` bf16 view
    // next_history is written into. Returns false when off-contract.
    pub fn mlx_gdn_fused_complete(
        qkv: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        conv: *mut mlx_array,
        history: *mut mlx_array,
        scale: *mut mlx_array,
        dt: *mut mlx_array,
        state: *mut mlx_array,
        z: *mut mlx_array,
        w: *mut mlx_array,
        eps: f32,
        state_dst: *mut mlx_array,
        history_dst: *mut mlx_array,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    // Ten outputs: the ordinary eight, packed uint32 SG8 operands and F32 sums.
    // Splash `gdn_decode_batch_phase`: pending = the prior step's k, v,
    // decay, beta, raw inputs and keep int32[1], folded before the window;
    // state/history outputs are that folded state. One more output after
    // the complete kernel's: the window's raw inputs [1, T, W]. `tiled_heads`
    // picks hv % Hk (GGUF rows), else hv / (Hv / Hk).
    pub fn mlx_gdn_fused_complete_deferred(
        qkv: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        conv: *mut mlx_array,
        history: *mut mlx_array,
        scale: *mut mlx_array,
        dt: *mut mlx_array,
        state: *mut mlx_array,
        z: *mut mlx_array,
        w: *mut mlx_array,
        eps: f32,
        state_dst: *mut mlx_array,
        history_dst: *mut mlx_array,
        pending: *const *mut mlx_array,
        prepared: bool,
        tiled_heads: bool,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_gdn_fused_complete_prepared(
        qkv: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        conv: *mut mlx_array,
        history: *mut mlx_array,
        scale: *mut mlx_array,
        dt: *mut mlx_array,
        state: *mut mlx_array,
        z: *mut mlx_array,
        w: *mut mlx_array,
        eps: f32,
        state_dst: *mut mlx_array,
        history_dst: *mut mlx_array,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    // Chunked fused GDN prefill for one prompt window, any T (the prompt
    // counterpart of `mlx_gdn_fused_step`): the fused gating + q/k rms_norm
    // + recurrence (16 state rows of a value head per threadgroup) + gated
    // RMSNorm and z gate in one primitive of three dispatches, bit-identical
    // to the unfused prefill chain. `q`/`k` are the PRE-NORM conv outputs and `a`/`b` the
    // raw gate views — all read through their row strides; `state` may be
    // null for in-kernel zero init; `tiled` selects hk = hv % Hk (tiled
    // GGUF) vs the repeat-expansion map hk = hv / (Hv / Hk). Returns false
    // when off-contract.
    pub fn mlx_gdn_fused_prefill(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        a_log: *mut mlx_array,
        dt_bias: *mut mlx_array,
        state: *mut mlx_array,
        wq: *mut mlx_array,
        wk: *mut mlx_array,
        z: *mut mlx_array,
        w: *mut mlx_array,
        eps: f32,
        qk_eps: f32,
        tiled: i32,
        out: *mut *mut mlx_array,
        out_state: *mut *mut mlx_array,
    ) -> bool;

    // In-place KV row store: one dispatch writes `tensors` row blocks
    // (`src[i]`, `[B, H, T(, D)]`) into the matching flat cache buffers
    // (`dst[i]`) at row `offsets[i]`; `out[i]` are the cache handles to
    // adopt (same buffers). A bit copy, equal to one slice_update per
    // tensor. More than one layer's tensors need residency sets (quiet
    // `false` otherwise).
    pub fn mlx_kv_store_rows(
        tensors: i32,
        dst: *const *mut mlx_array,
        src: *const *mut mlx_array,
        offsets: *const i32,
        out: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qk_norm_rope_kv_store_cuda(
        q_in: *mut mlx_array,
        k_in: *mut mlx_array,
        v_in: *mut mlx_array,
        q_norm_w: *mut mlx_array,
        k_norm_w: *mut mlx_array,
        k_cache: *mut mlx_array,
        v_cache: *mut mlx_array,
        eps: f32,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        offset: i32,
        out_q: *mut *mut mlx_array,
        out_k_cache: *mut *mut mlx_array,
        out_v_cache: *mut *mut mlx_array,
    ) -> bool;

    /// Tree-RoPE variant of fused CUDA QK-Norm + partial RoPE + in-place KV cache store.
    /// RoPE position for token `t` is `offset + depths[t]`, while KV writes at `offset + t`.
    pub fn mlx_qk_norm_rope_kv_store_tree_cuda(
        q_in: *mut mlx_array,
        k_in: *mut mlx_array,
        v_in: *mut mlx_array,
        q_norm_w: *mut mlx_array,
        k_norm_w: *mut mlx_array,
        k_cache: *mut mlx_array,
        v_cache: *mut mlx_array,
        depths: *mut mlx_array,
        eps: f32,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        offset: i32,
        out_q: *mut *mut mlx_array,
        out_k_cache: *mut *mut mlx_array,
        out_v_cache: *mut *mut mlx_array,
    ) -> bool;

    /// Explicit-positions variant of fused CUDA QK-Norm + partial RoPE + in-place
    /// KV cache store (`positions` int32 `[B, T]`; KV writes at slot `offset + t`).
    pub fn mlx_qk_norm_rope_kv_store_positions_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        q_norm_w: *mut mlx_array,
        k_norm_w: *mut mlx_array,
        k_cache: *mut mlx_array,
        v_cache: *mut mlx_array,
        positions: *mut mlx_array,
        offset: i32,
        eps: f32,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        precise_f32: bool,
        out_q: *mut *mut mlx_array,
        out_k_cache: *mut *mut mlx_array,
        out_v_cache: *mut *mut mlx_array,
    ) -> bool;

    /// Extended fused CUDA optional QK-Norm + split-half/traditional partial RoPE +
    /// in-place KV cache store with separate KV write offset and RoPE offset,
    /// BF16/F32 support, and optional BTHD memory layout for `out_q`.
    pub fn mlx_qk_norm_rope_kv_store_ext_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        q_w: *mut mlx_array,
        k_w: *mut mlx_array,
        k_cache: *mut mlx_array,
        v_cache: *mut mlx_array,
        kv_offset: i32,
        rope_offset: i32,
        eps: f32,
        rope_base: f32,
        rope_scale: f32,
        rope_dims: i32,
        traditional: bool,
        apply_norm: bool,
        q_out_bthd: bool,
        out_q: *mut *mut mlx_array,
        out_k_cache: *mut *mut mlx_array,
        out_v_cache: *mut *mut mlx_array,
    ) -> bool;

    /// Fused streaming CUDA depthwise CausalConv1d (`groups == C`, `dilation == 1`,
    /// `2 <= K <= 16`) + optional bias + next_history update in a single launch.
    pub fn mlx_causal_depthwise_conv1d_cuda(
        x: *mut mlx_array,
        history: *mut mlx_array,
        weight: *mut mlx_array,
        bias: *mut mlx_array,
        out: *mut *mut mlx_array,
        next_history: *mut *mut mlx_array,
    ) -> bool;

    /// Fused overlap-add + streaming tail carry + optional bias + SnakeBeta for
    /// CausalTransposeConv1d (`kernel == 2 * stride`).
    pub fn mlx_causal_transpose_overlap_add_snake(
        y: *mut mlx_array,
        tail: *mut mlx_array,
        bias: *mut mlx_array,
        alpha: *mut mlx_array,
        inv_alpha: *mut mlx_array,
        out_emit: *mut *mut mlx_array,
        out_snake: *mut *mut mlx_array,
        out_tail: *mut *mut mlx_array,
    ) -> bool;

    /// Fused `snake_beta(x + (bias ? bias : 0) + residual)` returning only the
    /// activated output (omitting the residual sum write).
    pub fn mlx_add_bias_residual_snake_beta_only(
        x: *mut mlx_array,
        bias: *mut mlx_array,
        residual: *mut mlx_array,
        alpha: *mut mlx_array,
        inv_beta: *mut mlx_array,
    ) -> *mut mlx_array;

    /// Race-free in-place CUDA KV cache row compaction for tree acceptance (`keep <= 16`).
    pub fn mlx_kv_compact_rows_cuda(
        k_cache: *mut mlx_array,
        v_cache: *mut mlx_array,
        base_offset: i32,
        accepted_nodes: *mut mlx_array,
        out_k: *mut *mut mlx_array,
        out_v: *mut *mut mlx_array,
    ) -> bool;

    // Draft proposal tail store. Six inputs: full K/V, live+reserved K/V
    // views, new K/V. Four outputs alias the full buffers and written views.
    // Physical view offsets and tail lengths are resolved at GPU replay.
    pub fn mlx_kv_store_window_tail(
        inputs: *const *mut mlx_array,
        outputs: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_kv_store_window_tail_cuda(
        inputs: *const *mut mlx_array,
        outputs: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_kv_store_window_tail_batched(
        windows: *const *mut mlx_array,
        block_keys: *mut mlx_array,
        block_values: *mut mlx_array,
        num_lanes: i32,
        outputs: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_kv_store_window_tail_batched_cuda(
        windows: *const *mut mlx_array,
        block_keys: *mut mlx_array,
        block_values: *mut mlx_array,
        num_lanes: i32,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    // Whether `mlx_kv_store_rows` can store several layers in one dispatch
    // (Metal device with residency sets).
    pub fn mlx_kv_store_batched_available() -> bool;

    // 1-dispatch zero-budget Q4_K embedding lookup on Metal (row-major or
    // Tiled64, standard Q4_K or uniform Q4_KU). Returns null on non-Metal
    // hosts or unsupported inputs so the caller falls back cleanly.
    pub fn mlx_q4k_embedding_lookup(
        ids: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        is_tiled64: bool,
        is_uniform: bool,
        out_dtype: i32,
        k: i32,
    ) -> *mut mlx_array;

    // 1-dispatch zero-budget Q6_K embedding lookup on Metal (row-major or
    // Tiled64). Returns null on non-Metal hosts or unsupported inputs so the
    // caller falls back cleanly.
    pub fn mlx_q6k_embedding_lookup(
        ids: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        is_tiled64: bool,
        out_dtype: i32,
        k: i32,
    ) -> *mut mlx_array;

    // 1-dispatch zero-budget IQ4_XS embedding lookup on Metal (row-major or
    // Tiled64). Returns null on non-Metal hosts or unsupported inputs so the
    // caller falls back cleanly.
    pub fn mlx_iq4xs_embedding_lookup(
        ids: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        is_tiled64: bool,
        out_dtype: i32,
        k: i32,
    ) -> *mut mlx_array;

    // The DFlash2 4-bit draft context window: a u8 buffer of `slots` rows of
    // `width` values (codes first, then fp16 scale/minimum per 64-value
    // group); row p lives in slot p % slots. The store writes bf16 `rows`
    // `[n, width]` (n <= slots) starting at row `first_row` in place, and
    // the copy writes `src`'s bytes into `dst` in place; `out` is the window
    // handle to adopt. The load reads rows `[first_row, first_row + rows)`
    // as bf16 `[rows, width]`. All return false without Metal/CUDA or on a
    // contract violation.
    pub fn mlx_draft_context_supported() -> bool;
    pub fn mlx_draft_context_store(
        window: *mut mlx_array,
        rows: *mut mlx_array,
        first_row: u32,
        width: u32,
        slots: u32,
        out: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_draft_context_load(
        window: *mut mlx_array,
        first_row: u32,
        rows: u32,
        width: u32,
        slots: u32,
        out: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_draft_context_copy(
        dst: *mut mlx_array,
        src: *mut mlx_array,
        out: *mut *mut mlx_array,
    ) -> bool;

    // Store `rows` `[n, dim]` into a page pool's bf16, f16, or (CUDA) uint8 FP8
    // index plane at plane rows `slots` (int32 `[n]`), in place; `out` is
    // the plane handle to adopt. False without GPU or on a contract violation.
    pub fn mlx_paged_index_store(
        plane: *mut mlx_array,
        rows: *mut mlx_array,
        slots: *mut mlx_array,
        out: *mut *mut mlx_array,
    ) -> bool;

    // Dequantize a uint8 signed FP8 E4M3 tensor (e.g. gathered index rows)
    // to BFloat16 on CUDA. Returns null on non-CUDA builds or contract error.
    pub fn mlx_paged_index_dequant_fp8_cuda(src: *mut mlx_array) -> *mut mlx_array;

    // Fused DFlash2 grouped dynamic causal conv: one elementwise dispatch
    // reproducing the pad/slice/add/mul/add chain bit-exactly (per-op dtype
    // rounding preserved inside the kernel).
    pub fn mlx_dflash2_conv(
        x: *mut mlx_array,
        dyn_: *mut mlx_array,
        base: *mut mlx_array,
        side: i32,
        out: *mut *mut mlx_array,
    ) -> bool;

    // GPU architecture generation (M1=13, M2=14, M3=15, M4=16, M5=17)
    pub fn mlx_gpu_architecture_gen() -> i32;

    // NA (Neural Accelerator) int8 W8A8 prefill GEMM primitives.
    //
    // All three gate internally on M5+ (gpu gen>=17) AND K % 16 == 0, returning
    // false on unsupported/failure so the Rust caller can fall back to bf16.
    // int8 lives entirely C++-side (Rust has no Int8 DType): the int8 GEMM takes
    // bf16/f32 arrays holding integer values in [-127,127]; the W8A8 ops hold the
    // int8 weight as an opaque mlx_array Rust never introspects.

    // int8 x @ w^T -> int32 [M,N]. x,w are bf16/f32 INTEGER-valued arrays; w is
    // [N,K] (rows = output channels). out_i32 is int32 [M,N] on success.
    pub fn mlx_matmul_int8(
        x: *mut mlx_array,
        w: *mut mlx_array,
        out_i32: *mut *mut mlx_array,
    ) -> bool;

    // Per-output-channel symmetric int8 weight quant (load-time, runs once).
    // w_bf16: [N,K] -> out_w_i8: opaque int8 PRE-TRANSPOSED to [K,N] kernel
    // layout (Stage 4b — hoists the per-forward transpose to load), out_s_w:
    // f32 [N] indexing the output channel N.
    pub fn mlx_quantize_weight_int8(
        w: *mut mlx_array,
        out_w_i8: *mut *mut mlx_array,
        out_s_w: *mut *mut mlx_array,
    ) -> bool;

    // CONVERT-time sym8 quantizer (checkpoint layout). Same per-output-channel
    // symmetric math as mlx_quantize_weight_int8 but WITHOUT the [K,N] kernel
    // transpose: returns the STORABLE int8 [N,K] weight (source orientation)
    // plus f32 [N] scales. Dequant: w[n,k] ≈ scales[n] * q[n,k]. 2D-only.
    pub fn mlx_sym8_quantize_store(
        w: *mut mlx_array,
        out_q: *mut *mut mlx_array,
        out_scales: *mut *mut mlx_array,
    ) -> bool;

    // LOAD-time sym8 kernel-operand builder: stored checkpoint int8 [N,K]
    // weight -> contiguous [K,N] int8 kernel operand (the exact
    // transpose+contiguous tail of mlx_quantize_weight_int8, requant-free).
    // Fail-loud on non-2D / non-int8 input. Evals before returning so the
    // transpose copy happens ONCE at load.
    pub fn mlx_sym8_kernel_operand(w: *mut mlx_array, out_w_kn: *mut *mut mlx_array) -> bool;

    // W8A8 linear: per-token int8 act quant + int8 GEMM + rescale -> bf16 [M,N].
    // x_bf16: [M,K], w_i8: [K,N] int8 (opaque, pre-transposed at load), s_w:
    // f32 [N]. Returns a LAZY array (Stage 4b — no force-eval); caller evals at
    // end of forward.
    pub fn mlx_w8a8_linear(
        x: *mut mlx_array,
        w_i8: *mut mlx_array,
        s_w: *mut mlx_array,
        out_bf16: *mut *mut mlx_array,
    ) -> bool;

    // Single-residency W8A8 prefill graph consuming the checkpoint-native
    // int8 [N,K] layout through MPP NT, with no [K,N] duplicate.
    pub fn mlx_w8a8_linear_nk(
        x: *mut mlx_array,
        w_nk: *mut mlx_array,
        s_w: *mut mlx_array,
        out_bf16: *mut *mut mlx_array,
    ) -> bool;

    // Single-residency W8A16 sym8 decode matvec (QMV): bf16 activations read
    // directly with f32 accumulation on checkpoint-native w_nk [N,K]. Returns a
    // lazy bf16 [M,N] array; false on gen<17 / K%16!=0.
    pub fn mlx_int8_qmv_w8a16_nk(
        x: *mut mlx_array,
        w_nk: *mut mlx_array,
        s_w: *mut mlx_array,
        out_bf16: *mut *mut mlx_array,
    ) -> bool;

    // MEASUREMENT ONLY (profiler/test scope). Pure int8 GEMM with a
    // PRE-TRANSPOSED [K,N] weight — isolates the kernel from the per-call
    // int8_weight_to_kn transpose. x: [M,K] bf16/f32 int-valued (cast to int8),
    // w_kn: [K,N] int8 (opaque, from mlx_quantize_weight_int8) used directly.
    // out_i32: int32 [M,N] = x @ w^T. NOT a production op.
    pub fn mlx_int8_gemm_pretransposed(
        x: *mut mlx_array,
        w_kn: *mut mlx_array,
        out_i32: *mut *mut mlx_array,
    ) -> bool;

    // MEASUREMENT ONLY. Same as above but mode::multiply + init_value=nullopt →
    // skips MLX's per-call full-output zero fill. Isolates the fill cost. NOT a
    // production op.
    pub fn mlx_int8_gemm_pretransposed_nofill(
        x: *mut mlx_array,
        w_kn: *mut mlx_array,
        out_i32: *mut *mut mlx_array,
    ) -> bool;

    // MEASUREMENT ONLY (parity test scope). FUSED v1 activation-quant kernel.
    // x_bf16 [M,K] -> out_i8_as_i32 = int32([M,K] int8 quant) (Rust has no Int8
    // dtype, so widened to int32 for readback), out_s_x = f32 [M,1].
    pub fn mlx_int8_act_quant_fused(
        x: *mut mlx_array,
        out_i8_as_i32: *mut *mut mlx_array,
        out_s_x: *mut *mut mlx_array,
    ) -> bool;

    // MEASUREMENT ONLY. The LAZY activation-quant chain (parity reference for the
    // fused kernel — must be bit-identical). Same I/O as the fused FFI.
    pub fn mlx_int8_act_quant_lazy(
        x: *mut mlx_array,
        out_i8_as_i32: *mut *mut mlx_array,
        out_s_x: *mut *mut mlx_array,
    ) -> bool;

    // MEASUREMENT ONLY (parity test scope). FUSED v1 rescale kernel.
    // acc [M,N] int32, s_x [M,1] f32, s_w [N] f32 -> y bf16 [M,N].
    pub fn mlx_int8_rescale_fused(
        acc: *mut mlx_array,
        s_x: *mut mlx_array,
        s_w: *mut mlx_array,
        out_bf16: *mut *mut mlx_array,
    ) -> bool;

    // MEASUREMENT ONLY. The LAZY rescale (parity reference for the fused kernel —
    // must match to bf16 eps). Same I/O as the fused FFI.
    pub fn mlx_int8_rescale_lazy(
        acc: *mut mlx_array,
        s_x: *mut mlx_array,
        s_w: *mut mlx_array,
        out_bf16: *mut *mut mlx_array,
    ) -> bool;

    // Fused GDN gating: beta = sigmoid(b), g = exp(-exp(a_log) * softplus(a + dt_bias)).
    pub fn mlx_fused_gdn_gating(
        b: *mut mlx_array,
        a: *mut mlx_array,
        a_log: *mut mlx_array,
        dt_bias: *mut mlx_array,
        num_heads: i32,
        total_elements: i32,
        out_beta: *mut *mut mlx_array,
        out_g: *mut *mut mlx_array,
    ) -> bool;

    /// Active byte-size threshold above which SafeTensors loads use the
    /// `F_NOCACHE` reader on macOS (`u64::MAX` when disabled or non-Apple).
    pub fn mlx_safetensors_nocache_threshold_bytes() -> u64;

    /// TEST-ONLY (pure CPU): verifies `NocacheFdReader::read_range_parallel`
    /// drains every active worker future before unwinding when any slice throws.
    pub fn mlx_nocache_reader_test_parallel_exception_drain(
        path: *const std::os::raw::c_char,
    ) -> bool;

    /// Load safetensors file with explicit `F_NOCACHE` mode selection:
    /// `0` = auto (env + threshold), `>0` = force `F_NOCACHE` (Apple), `<0` = force cached.
    pub fn mlx_load_safetensors_with_nocache(
        path: *const std::os::raw::c_char,
        nocache_mode: i32,
        callback: unsafe extern "C-unwind" fn(
            name: *const std::os::raw::c_char,
            name_len: usize,
            handle: *mut mlx_array,
            ctx: *mut std::os::raw::c_void,
        ),
        ctx: *mut std::os::raw::c_void,
    ) -> i32;

    /// Load safetensors file using MLX's lazy loading (data read on eval, not upfront).
    /// Calls `callback` for each tensor with (name, name_len, array_handle, ctx).
    /// Returns number of tensors loaded, or -1 on error.
    pub fn mlx_load_safetensors(
        path: *const std::os::raw::c_char,
        callback: unsafe extern "C-unwind" fn(
            name: *const std::os::raw::c_char,
            name_len: usize,
            handle: *mut mlx_array,
            ctx: *mut std::os::raw::c_void,
        ),
        ctx: *mut std::os::raw::c_void,
    ) -> i32;
}

// Gradient computation types
pub type LossFunctionPtr = extern "C-unwind" fn(
    inputs: *const *mut mlx_array,
    input_count: usize,
    context: *mut std::os::raw::c_void,
) -> *mut mlx_array;

// Checkpoint layer function type: takes inputs, writes outputs, returns count
pub type LayerFunctionPtr = extern "C-unwind" fn(
    inputs: *const *mut mlx_array,
    input_count: usize,
    outputs: *mut *mut mlx_array,
    max_outputs: usize,
    context: *mut std::os::raw::c_void,
) -> usize;

// Compiled-graph builder: receives owning `mlx_array` handles for the traced
// inputs, writes `n_outputs` owning handles to `outputs`, returns success.
pub type MlxGraphBuilder = unsafe extern "C" fn(
    ctx: *mut std::os::raw::c_void,
    inputs: *const *const mlx_array,
    n_inputs: usize,
    outputs: *mut *mut mlx_array,
    n_outputs: usize,
) -> bool;

unsafe extern "C" {
    pub fn mlx_qwen4_gather_pages(
        keys: *mut mlx_array,
        values: *mut mlx_array,
        key_scales: *mut mlx_array,
        value_scales: *mut mlx_array,
        slots: *mut mlx_array,
        heads: i32,
        dim: i32,
        block_size: i32,
        out_keys: *mut *mut mlx_array,
        out_values: *mut *mut mlx_array,
    ) -> bool;
}

unsafe extern "C" {
    pub fn mlx_qwen4_singleton_routes(
        logits: *mut mlx_array,
        ids: *mut *mut mlx_array,
        scores: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_qwen4_prefill_ple_conv(
        full: *mut mlx_array,
        weight: *mut mlx_array,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_prefill_routes(
        logits: *mut mlx_array,
        ids: *mut *mut mlx_array,
        scores: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_qwen4_route_sort(
        ids: *mut mlx_array,
        experts: i32,
        order: *mut *mut mlx_array,
        inverse: *mut *mut mlx_array,
        sorted_ids: *mut *mut mlx_array,
    ) -> bool;
}

unsafe extern "C" {
    pub fn mlx_qwen4_gdn_prepare(
        qkv: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        conv: *mut mlx_array,
        history: *mut mlx_array,
        scale: *mut mlx_array,
        dt: *mut mlx_array,
        mean_eps: bool,
        beta_input_dtype: bool,
        outputs: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_dflash2_topk16(
        logits: *mut mlx_array,
        out_ids: *mut *mut mlx_array,
        out_values: *mut *mut mlx_array,
    ) -> bool;
    /// CUDA status: 1=fused outputs, 0=invalid/unsupported, -1=construction error.
    pub fn mlx_dflash2_topk16_cuda(
        logits: *mut mlx_array,
        out_ids: *mut *mut mlx_array,
        out_values: *mut *mut mlx_array,
    ) -> i32;
    /// Test status: 1=fused outputs, 0=invalid/unsupported, -1=construction error.
    pub fn mlx_dflash2_topk16_test(
        logits: *mut mlx_array,
        out_ids: *mut *mut mlx_array,
        out_values: *mut *mut mlx_array,
    ) -> i32;
    /// Optional Splash-style FP32 selector edge scores, K=16 and rank=256.
    /// All arguments are explicit lazy inputs; returns null off-contract.
    pub fn mlx_dflash2_selector_edges(
        candidates: *mut mlx_array,
        unary: *mut mlx_array,
        hidden: *mut mlx_array,
        predecessor: *mut mlx_array,
        successor: *mut mlx_array,
        anchor: *mut mlx_array,
        softcap: f32,
    ) -> *mut mlx_array;
    /// Fused device-resident greedy predecessor walk for DFlash2 selector
    /// candidates `[1,L,K]` i32 and score tables `[L,K,K]` f32. Returns a
    /// lazy `[L]` i32 path, or false when the input contract is not met.
    pub fn mlx_dflash2_greedy_path_confidence(
        candidates: *mut mlx_array,
        scores: *mut mlx_array,
        out_path: *mut *mut mlx_array,
        out_confidence: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_dflash2_verify_budget(
        confidence: *mut mlx_array,
        parameters: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_dflash2_greedy_path(
        candidates: *mut mlx_array,
        scores: *mut mlx_array,
        out_path: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_dflash2_greedy_path_cuda(
        candidates: *mut mlx_array,
        scores: *mut mlx_array,
        out_path: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_dflash2_greedy_path_confidence_cuda(
        candidates: *mut mlx_array,
        scores: *mut mlx_array,
        out_path: *mut *mut mlx_array,
        out_confidence: *mut *mut mlx_array,
    ) -> bool;
    /// Single-block GPU-resident DFlash2 speculative verification tree builder.
    /// Outputs 6 arrays into `outputs[0..6]`:
    /// `[tree_tokens [1,T] u32, parent [T] i32, depths [T] i32, ancestors_mask [T] u32,
    ///  conv_taps [T,4] i32, node_meta [T,4] f32]`.
    pub fn mlx_dflash2_select_tree_cuda(
        candidates: *mut mlx_array,
        scores: *mut mlx_array,
        lookup_tokens: *mut mlx_array,
        lookup_rates: *mut mlx_array,
        budget_intercepts: *mut mlx_array,
        anchor: u32,
        lookup_len: i32,
        max_nodes: i32,
        max_depth: i32,
        budget_slope: f32,
        outputs: *mut *mut mlx_array,
    ) -> bool;
    /// Single-block (128-thread) CUDA GPU-resident DFlash2 speculative
    /// verification tree builder with optional cost-aware sizing and greedy
    /// stop-token pruning. Outputs 8 lazy arrays into `outputs[0..8]`:
    /// `[tree_tokens [1,T] u32, parent [T] i32, depths [T] i32, ancestors_mask [T] u32,
    ///  conv_taps [T,4] i32, node_meta [T,4] f32, tree_rows [T,2] u32, offsets [T] i32]`.
    pub fn mlx_dflash2_select_tree_v2_cuda(
        candidates: *mut mlx_array,
        scores: *mut mlx_array,
        lookup_tokens: *mut mlx_array,
        lookup_rates: *mut mlx_array,
        budget_intercepts: *mut mlx_array,
        anchor: u32,
        anchor_pos: u32,
        lookup_len: i32,
        max_nodes: i32,
        max_depth: i32,
        budget_slope: f32,
        cost_enabled: bool,
        cost_base_ms: f32,
        cost_slope_ms: f32,
        cost_min_nodes: i32,
        cost_bucketed: bool,
        stop_tokens: *const u32,
        stop_count: i32,
        outputs: *mut *mut mlx_array,
    ) -> bool;
    /// Single-threadgroup (128-thread) Metal GPU-resident DFlash2 speculative
    /// verification tree builder with optional cost-aware sizing and greedy
    /// stop-token pruning. Outputs 8 lazy arrays into `outputs[0..8]`:
    /// `[tree_tokens [1,T] u32, parent [T] i32, depths [T] i32, ancestors_mask [T] u32,
    ///  conv_taps [T,4] i32, node_meta [T,4] f32, tree_rows [T,2] u32, offsets [T] i32]`.
    pub fn mlx_dflash2_select_tree_metal(
        candidates: *mut mlx_array,
        scores: *mut mlx_array,
        lookup_tokens: *mut mlx_array,
        lookup_rates: *mut mlx_array,
        budget_intercepts: *mut mlx_array,
        anchor: u32,
        anchor_pos: u32,
        lookup_len: i32,
        max_nodes: i32,
        max_depth: i32,
        budget_slope: f32,
        cost_enabled: bool,
        cost_base_ms: f32,
        cost_slope_ms: f32,
        cost_min_nodes: i32,
        cost_bucketed: bool,
        stop_tokens: *const u32,
        stop_count: i32,
        outputs: *mut *mut mlx_array,
    ) -> bool;
    /// Sampled DFlash2 predecessor walk: candidates `[1,L,K]` i32, score
    /// tables `[L,K,K]` f32, uniforms `[L]` f32, temperature `[1]` f32.
    /// Returns a lazy `[L]` i32 path and the `[L,K]` f32 probabilities each
    /// position drew from, or false when the input contract is not met.
    pub fn mlx_dflash2_sampled_path(
        candidates: *mut mlx_array,
        scores: *mut mlx_array,
        uniforms: *mut mlx_array,
        temperature: *mut mlx_array,
        out_path: *mut *mut mlx_array,
        out_q: *mut *mut mlx_array,
    ) -> bool;
    /// CUDA sampled DFlash2 predecessor walk: candidates `[1,L,K]` i32, score
    /// tables `[L,K,K]` f32, uniforms `[L]` f32, temperature `[1]` f32.
    /// Returns a lazy `[L]` i32 path and the `[L,K]` f32 probabilities each
    /// position drew from, or false when the input contract is not met.
    pub fn mlx_dflash2_sampled_path_cuda(
        candidates: *mut mlx_array,
        scores: *mut mlx_array,
        uniforms: *mut mlx_array,
        temperature: *mut mlx_array,
        out_path: *mut *mut mlx_array,
        out_q: *mut *mut mlx_array,
    ) -> bool;
    /// Fused residual-add + RMSNorm: writes `h = x + res` and
    /// `normed = rms_norm(h) * w` into the out pointers. Returns false on
    /// contract violation (shape/dtype/contiguity) or kernel build failure.
    pub fn mlx_fused_add_rmsnorm(
        x: *mut mlx_array,
        res: *mut mlx_array,
        w: *mut mlx_array,
        eps: *mut mlx_array,
        out_h: *mut *mut mlx_array,
        out_normed: *mut *mut mlx_array,
    ) -> bool;
    /// Fused sandwich norm: writes `h = x + rms_norm(delta, w_post, eps_post)`
    /// and `normed = rms_norm(h, w_pre, eps_pre)` in one GPU dispatch (Metal &
    /// CUDA). Returns false on CPU, contract violation, or kernel build failure.
    pub fn mlx_fused_post_norm_add_pre_norm(
        x: *mut mlx_array,
        delta: *mut mlx_array,
        w_post: *mut mlx_array,
        w_pre: *mut mlx_array,
        eps_post: f32,
        eps_pre: f32,
        out_h: *mut *mut mlx_array,
        out_normed: *mut *mut mlx_array,
    ) -> bool;
    /// Fused SnakeBeta: `y = x + (sin(x * alpha)^2) * inv_beta` in F32 registers.
    pub fn mlx_snake_beta(
        x: *mut mlx_array,
        alpha: *mut mlx_array,
        inv_beta: *mut mlx_array,
    ) -> *mut mlx_array;
    /// Fused bias + SnakeBeta: `z = x + bias; y = snake_beta(z)` in F32 registers.
    pub fn mlx_bias_snake_beta(
        x: *mut mlx_array,
        bias: *mut mlx_array,
        alpha: *mut mlx_array,
        inv_beta: *mut mlx_array,
    ) -> *mut mlx_array;
    /// Fused `h = x + (bias ? bias : 0) + residual` and `y = snake_beta(h)` in one kernel.
    pub fn mlx_add_bias_residual_snake_beta(
        x: *mut mlx_array,
        bias: *mut mlx_array,
        residual: *mut mlx_array,
        alpha: *mut mlx_array,
        inv_beta: *mut mlx_array,
        out_h: *mut *mut mlx_array,
        out_y: *mut *mut mlx_array,
    ) -> bool;
    /// Fused Metal `h = x + (bias ? bias : 0) + res` and `normed = LayerNorm(h)`.
    pub fn mlx_fused_add_bias_layernorm(
        x: *mut mlx_array,
        bias: *mut mlx_array,
        res: *mut mlx_array,
        w: *mut mlx_array,
        ln_bias: *mut mlx_array,
        eps_f32: f32,
        out_h: *mut *mut mlx_array,
        out_normed: *mut *mut mlx_array,
    ) -> bool;
    /// Fused Metal overlap-add + streaming tail carry + optional bias for
    /// CausalTransposeConv1d (`kernel == 2 * stride`).
    pub fn mlx_causal_transpose_overlap_add(
        y: *mut mlx_array,
        tail: *mut mlx_array,
        bias: *mut mlx_array,
        out_emit: *mut *mut mlx_array,
        out_tail: *mut *mut mlx_array,
    ) -> bool;
    /// Fused Metal causal im2col + streaming history update for dense CausalConv1d.
    pub fn mlx_causal_im2col(
        input: *mut mlx_array,
        history: *mut mlx_array,
        kernel: i32,
        dilation: i32,
        out_columns: *mut *mut mlx_array,
        out_next_history: *mut *mut mlx_array,
    ) -> bool;
    /// Fused CUDA residual-add + PreciseF32 RMSNorm (BF16/FP16 I/O, FP32 weight).
    pub fn mlx_fused_add_rmsnorm_precise_f32_cuda(
        x: *mut mlx_array,
        residual: *mut mlx_array,
        weight_f32: *mut mlx_array,
        eps: f32,
        out_h: *mut *mut mlx_array,
        out_normed: *mut *mut mlx_array,
    ) -> bool;
    /// Standalone CUDA PreciseF32 RMSNorm (BF16/FP16 I/O, FP32 weight).
    pub fn mlx_rmsnorm_precise_f32_cuda(
        x: *mut mlx_array,
        weight_f32: *mut mlx_array,
        eps: f32,
    ) -> *mut mlx_array;
    /// Fused CUDA 2D Vision RoPE + QKV split + layout transpose to `[K, H, L, D]`.
    pub fn mlx_vision_qkv_rope_split_cuda(
        qkv: *const mlx_array,
        cos: *const mlx_array,
        sin: *const mlx_array,
        num_heads: i32,
        head_dim: i32,
        batch_segments: i32,
        out_q: *mut *mut mlx_array,
        out_k: *mut *mut mlx_array,
        out_v: *mut *mut mlx_array,
    ) -> bool;
    /// Fused CUDA grammar bitmask + argmax + FP64-accumulated log-sum-exp.
    pub fn mlx_clairic_grammar_select_cuda(
        logits: *mut mlx_array,
        bitmask: *mut mlx_array,
        score_token_ids: *mut mlx_array,
        grammar_vocab: i32,
        out_choice: *mut *mut mlx_array,
        out_choice_lp: *mut *mut mlx_array,
        out_scored_lps: *mut *mut mlx_array,
    ) -> bool;
    /// Owning handle copy sharing the source's ArrayDesc (no graph node —
    /// unlike `mlx_array_copy`). Used by the compiled-graph builder to hand
    /// outputs across the FFI boundary.
    pub fn mlx_array_clone_handle(handle: *const mlx_array) -> *mut mlx_array;
    pub fn mlx_compiled_graph_invoke(
        fn_id: u64,
        builder: Option<MlxGraphBuilder>,
        ctx: *mut std::ffi::c_void,
        inputs: *const *const mlx_array,
        n_inputs: usize,
        outputs: *mut *mut mlx_array,
        n_outputs: usize,
        shapeless: bool,
    ) -> bool;
    pub fn mlx_compiled_graph_invoke_with_mode(
        fn_id: u64,
        builder: Option<MlxGraphBuilder>,
        ctx: *mut std::ffi::c_void,
        inputs: *const *const mlx_array,
        n_inputs: usize,
        outputs: *mut *mut mlx_array,
        n_outputs: usize,
        shapeless: bool,
        no_fuse: bool,
    ) -> bool;
    /// Erase every cached compiled-graph entry whose fn_id matches `value`
    /// under `mask`. Erasing drops the compiled `std::function`, whose
    /// shared_ptr deleter also removes MLX's internal tape cache — releasing
    /// the constants (model weights) the tape retains.
    pub fn mlx_compiled_graph_erase_matching(mask: u64, value: u64);
    /// Test hook: toggle MLX's global compile mode so tests can exercise the
    /// raw-closure path (builder runs on every invoke).
    pub fn mlx_compiled_graph_set_compile_disabled(disabled: bool);
    /// Test hook: number of primitive nodes reachable from `outputs` that
    /// depend on none of `inputs` (lazy constants baked into a compiled
    /// tape); their names go to `names` (NUL-terminated, truncated).
    pub fn mlx_graph_count_input_free_ops(
        outputs: *const *const mlx_array,
        n_outputs: usize,
        inputs: *const *const mlx_array,
        n_inputs: usize,
        names: *mut std::ffi::c_char,
        names_len: usize,
    ) -> usize;
    pub fn mlx_qwen4_window_conv(
        x: *mut mlx_array,
        history: *mut mlx_array,
        weight: *mut mlx_array,
        out: *mut *mut mlx_array,
        next_history: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_qwen4_gdn_epilogue(
        out: *mut mlx_array,
        z: *mut mlx_array,
        norm: *mut mlx_array,
        eps: f64,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_prefill_norm(x: *mut mlx_array, w: *mut mlx_array, eps: f64)
    -> *mut mlx_array;
    pub fn mlx_qwen4_decode_norm(x: *mut mlx_array, w: *mut mlx_array, eps: f64) -> *mut mlx_array;
    pub fn mlx_qwen4_inject_norm(
        x: *mut mlx_array,
        branch: *mut mlx_array,
        gate: *mut mlx_array,
        weight: *mut mlx_array,
        eps: f64,
        stream: *mut *mut mlx_array,
        normed: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_qwen4_decode_mixer_act(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_norm(
        x: *mut mlx_array,
        w: *mut mlx_array,
        group: i32,
        eps: f64,
        centered: bool,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_gdn_gates(
        a: *mut mlx_array,
        b: *mut mlx_array,
        scale: *mut mlx_array,
        dt: *mut mlx_array,
        decay: *mut *mut mlx_array,
        beta: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_qwen4_inject(
        x: *mut mlx_array,
        y: *mut mlx_array,
        g: *mut mlx_array,
    ) -> *mut mlx_array;
}

unsafe extern "C" {
    pub fn mlx_qwen4_gather_window(
        keys: *mut mlx_array,
        values: *mut mlx_array,
        key_scales: *mut mlx_array,
        value_scales: *mut mlx_array,
        table: *mut mlx_array,
        tokens: *mut mlx_array,
        fresh_k: *mut mlx_array,
        fresh_v: *mut mlx_array,
        base: i32,
        block_size: i32,
        out_k: *mut *mut mlx_array,
        out_v: *mut *mut mlx_array,
    ) -> bool;
    pub fn mlx_qwen4_qsa_attention(
        queries: *mut mlx_array,
        keys: *mut mlx_array,
        values: *mut mlx_array,
        selected: *mut mlx_array,
        query_ends: *mut mlx_array,
        scale: f32,
        block_size: i32,
        heads_per_group: i32,
        out: *mut *mut mlx_array,
    ) -> i32;
    pub fn mlx_qwen4_qsa_attention_pipeline_threads(
        queries: *mut mlx_array,
        keys: *mut mlx_array,
        values: *mut mlx_array,
        selected: *mut mlx_array,
        query_ends: *mut mlx_array,
        block_size: i32,
        heads_per_group: i32,
    ) -> i32;
    /// TEST-ONLY: the calling thread's next `count` QSA pipeline probes that
    /// miss the cache throw as a failed Metal compile would; returns the count
    /// armed before the call.
    pub fn mlx_test_qwen4_qsa_fail_probes(count: i32) -> i32;
    /// AOT batched paged QSA attention reading directly from token-major KV pools
    /// (`int8` with scales or `bf16`), unifying dense and sparse rows across lanes.
    pub fn mlx_qwen4_paged_qsa_attention_batch(
        queries: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        block_tables: *mut mlx_array,
        row_to_lane: *mut mlx_array,
        query_ends: *mut mlx_array,
        selected_blocks: *mut mlx_array,
        dense_mode: *mut mlx_array,
        scale: f32,
        page_size: i32,
        block_size: i32,
    ) -> *mut mlx_array;
    /// Same as `mlx_qwen4_paged_qsa_attention_batch`, with an explicit
    /// `logical_max_pages` width hint for split-K selection when `block_tables`
    /// has padded row-contiguous capacity `shape[1] >= logical_max_pages`.
    pub fn mlx_qwen4_paged_qsa_attention_batch_strided(
        queries: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        block_tables: *mut mlx_array,
        row_to_lane: *mut mlx_array,
        query_ends: *mut mlx_array,
        selected_blocks: *mut mlx_array,
        dense_mode: *mut mlx_array,
        scale: f32,
        page_size: i32,
        block_size: i32,
        logical_max_pages: i32,
    ) -> *mut mlx_array;
}

unsafe extern "C" {
    pub fn mlx_qwen4_prefill_indirect(
        x: *mut mlx_array,
        ids: *mut mlx_array,
        token_rows: *mut mlx_array,
        wg: *mut mlx_array,
        sg: *mut mlx_array,
        bg: *mut mlx_array,
        wu: *mut mlx_array,
        su: *mut mlx_array,
        bu: *mut mlx_array,
        wd: *mut mlx_array,
        sd: *mut mlx_array,
        bd: *mut mlx_array,
        experts: i32,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_expert_tiles(ids: *mut mlx_array, experts: i32) -> *mut mlx_array;
    pub fn mlx_qwen4_sorted_combine(
        values: *mut mlx_array,
        scores: *mut mlx_array,
        inverse: *mut mlx_array,
        top: i32,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_dense_prefill(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_dense_decode(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_dense_nax(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_dense_sym_nax(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
    ) -> *mut mlx_array;
    /// Row-batched twins of the single-row decode kernels: `x` is `[1, R, K]`
    /// with `R` in `1..=16`, every row's weight read is shared, and row `j`
    /// carries the bits of the single-row entry on row `j` alone.
    pub fn mlx_qwen4_dense_decode_rows(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_decode_mixer_act_rows(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_mixer_sums(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        split: bool,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_hyper_up_rows(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        normed: *mut mlx_array,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_routed_shared_experts_rows(
        inputs: *const *mut mlx_array,
        count: usize,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_grouped_moe(inputs: *const *mut mlx_array, count: usize) -> *mut mlx_array;
    pub fn mlx_qwen4_prefill_mixer_act(
        input: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_prefill_hc_mix(up: *mut mlx_array, normed: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_qwen4_hyper_up(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        normed: *mut mlx_array,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_expert_prefill(
        x: *mut mlx_array,
        ids: *mut mlx_array,
        tiles: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        experts: i32,
        group: i32,
        bits: i32,
        mode: *const std::ffi::c_char,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_affine_expert_gemv(
        x: *mut mlx_array,
        ids: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        experts: i32,
        group: i32,
        bits: i32,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_routed_shared_experts(
        inputs: *const *mut mlx_array,
        count: usize,
    ) -> *mut mlx_array;
    pub fn mlx_kquant_sg8_prepared(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        packed: *mut mlx_array,
        sums: *mut mlx_array,
        output: *mut *mut mlx_array,
    ) -> i32;
    /// `x @ w.T` on a Tiled64 K-quant weight (`mode` "<mode>@t64") with the
    /// GEMM store applying `epilogue` to `aux`:
    /// 1 = `aux + y` (2D), 2 = `sigmoid(aux) * aux * y` (2D),
    /// 3 = `y + aux[n]` (1D `[N]` bf16, `M >= 65` p128),
    /// 4 = `gelu_approx(y + aux[n])` (1D `[N]` bf16, `M >= 65` p128).
    /// Returns 1 with `output` set, 0 when the operands do not take the
    /// epilogue GEMM, -1 on error.
    pub fn mlx_kquant_matmul_epilogue(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        aux: *mut mlx_array,
        mode: *const std::ffi::c_char,
        epilogue: i32,
        output: *mut *mut mlx_array,
    ) -> i32;
    /// Metal 4 NAX `p128_bf16` K-quant (`Q6K` = 0, `Q5K` = 2) fused GEMM + LoRA Up
    /// (`epilogue`: 0 / 3 = optional 1D bias, 4 = optional 1D bias + GELU approx).
    /// Returns 1 on fused execution, 0 on declined fallback, -1 on error.
    pub fn mlx_kquant_matmul_lora_epilogue(
        x: *const mlx_array,
        w: *const mlx_array,
        scales: *const mlx_array,
        biases: *const mlx_array,
        bias_opt: *const mlx_array,
        lora_h: *const mlx_array,
        lora_up: *const mlx_array,
        mode: i32,
        epilogue: i32,
        out: *mut *mut mlx_array,
    ) -> i32;
    /// Metal 4 NAX `p128_bf16` K-quant (`Q6K` = 0, `Q5K` = 2) fused GEMM with optional LoRA Up,
    /// optional 1D bias, GELU approx, and Splash Tiled64 INT8 `(xq, x_sa)` emission.
    /// When `emit_bf16` is false, `*out_y` stays null (`out_y` may be null).
    /// Returns 1 on fused execution, 0 on declined fallback, -1 on error.
    pub fn mlx_kquant_matmul_gelu_i8out(
        x: *const mlx_array,
        w: *const mlx_array,
        scales: *const mlx_array,
        biases: *const mlx_array,
        bias_opt: *const mlx_array,
        lora_h_opt: *const mlx_array,
        lora_up_opt: *const mlx_array,
        mode: i32,
        emit_bf16: bool,
        out_y: *mut *mut mlx_array,
        out_xq: *mut *mut mlx_array,
        out_x_sa: *mut *mut mlx_array,
    ) -> i32;
    /// Whether `m` bfloat16 rows times a Tiled64 `mode` weight of `(n, k)`
    /// take the store-epilogue GEMM.
    pub fn mlx_kquant_store_epilogue_route(
        mode: *const std::ffi::c_char,
        m: i32,
        n: i32,
        k: i32,
    ) -> bool;
    /// Per-64 symmetric INT8 activation quantizer for Tiled64 NAX prefill:
    /// `x` (`bfloat16 [..., M, K]`, `K % 256 == 0`) -> `(out_xq: int8 [M_pad, K],
    /// out_x_sa: float32 [K/64, M_pad], out_x_ysum: float32 [M_pad, U_pad])`
    /// where `M_pad = ((M + 31)/32)*32` and `U_pad = (((K/32) + 15)/16)*16`.
    /// Returns 1 on success, 0 when unsupported, -1 on error.
    pub fn mlx_kquant_quantize_prefill_int8(
        x: *mut mlx_array,
        out_xq: *mut *mut mlx_array,
        out_x_sa: *mut *mut mlx_array,
        out_x_ysum: *mut *mut mlx_array,
    ) -> i32;
    /// Tiled64 INT8-activation NAX prefill GEMM (`int8 x int8 -> int32`) over
    /// pre-quantized `(xq, x_sa, x_ysum)` for `{q4k, q5k, iq4xs, iq4nl}`:
    /// `epilogue` 0 = plain, 1 = residual (`aux + y`), 2 = SwiGLU (`silu(aux) * y`).
    /// `aux` may be null when `epilogue == 0`. Returns 1 on success, 0 when
    /// unsupported, -1 on error.
    pub fn mlx_kquant_matmul_int8(
        xq: *mut mlx_array,
        x_sa: *mut mlx_array,
        x_ysum: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        aux: *mut mlx_array,
        orig_shape: *const i64,
        orig_ndim: usize,
        mode: *const std::ffi::c_char,
        epilogue: i32,
        output: *mut *mut mlx_array,
    ) -> i32;
    /// Whether Apple10+ Metal 4 NAX MatmulLaneQuads Q4_K kernels (and uniform
    /// `q4ku` compaction) are supported on the active GPU device.
    pub fn mlx_kquant_q4k_matrix_nax_supported() -> bool;
    /// Whether Apple10+ Metal 4 NAX MatmulLaneQuads non-uniform UpWithGate
    /// SwiGLU decode kernels (`M = 1..32`, BF16) are supported for `mode`
    /// (`"q4k@t64"` or `"iq3s@t64"`) on the active GPU device.
    pub fn mlx_kquant_matrix_swiglu_supported(mode: *const std::ffi::c_char) -> bool;
    /// Whether Apple10+ Metal 4 NAX MatmulLaneQuads fused stacked `gate|up`
    /// SwiGLU decode kernels (`M = 1..32`, BF16) are supported for `mode`
    /// (`"q4k@t64"`, `"iq3s@t64"`, or `"a4g64@t64"`) on the active GPU device.
    pub fn mlx_kquant_matrix_swiglu_stacked_supported(mode: *const std::ffi::c_char) -> bool;
    /// Fused single-dispatch stacked `gate|up` SwiGLU 8-SG MatmulLaneQuads
    /// projection computing `silu(x @ W_gate.T) * (x @ W_up.T)` directly from
    /// merged `[2 * N_half, K]` Tiled64 weights into `[..., N_half]` BF16 for
    /// `"q4k@t64"` (general or uniform `q4ku`), `"iq3s@t64"`, and `"a4g64@t64"`.
    /// Returns 1 on success, 0 when off-contract or unsupported, -1 on error.
    pub fn mlx_kquant_matmul_swiglu_stacked(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        mode: *const std::ffi::c_char,
        lane_tiers: bool,
        output: *mut *mut mlx_array,
    ) -> i32;
    /// Fused single-dispatch dual-quant 8-SG `matrix_nax` projection computing
    /// `concat(x @ w_a.T, x @ w_b.T, axis=-1)` for `1 <= M <= 32` BF16 `x` and
    /// supported `(mode_a, mode_b)` Tiled64 pairs (`(q5k, iq3s)`, `(q5k, q4k)`,
    /// `(q4k, iq3s)`, `(q6k, iq3s)`). Returns null when off-contract or
    /// unsupported so callers fall back cleanly.
    pub fn mlx_kquant_dual_matrix_matmul(
        x: *mut mlx_array,
        w_a: *mut mlx_array,
        scales_a: *mut mlx_array,
        biases_a: *mut mlx_array,
        mode_a: *const std::ffi::c_char,
        w_b: *mut mlx_array,
        scales_b: *mut mlx_array,
        biases_b: *mut mlx_array,
        mode_b: *const std::ffi::c_char,
    ) -> *mut mlx_array;
    /// Direct FP32-output `x @ w.T` on a Tiled64 Q4_K (general `M = 3..32` or
    /// uniform `q4ku` `M = 1..32`) weight via MatmulLaneQuads / uniform column
    /// kernels. Returns 1 on success, 0 when unsupported, -1 on error.
    pub fn mlx_kquant_matmul_q4k_f32(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        output: *mut *mut mlx_array,
    ) -> i32;
    /// Fused 2-stage Tiled64 `q4k@t64` (general or uniform `q4ku`, `1 <= M <= 32`,
    /// `N % 64 == 0`, `K % 256 == 0`, BF16 `x`) GPU argmax with optional exact
    /// softcap (`softcap > 0.0`) returning `[M]` Int32 without writing `[M, N]`
    /// logits to DRAM. Returns 1 on success, 0 when unsupported, -1 on error.
    pub fn mlx_kquant_matmul_q4k_argmax(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        softcap: f32,
        out_ids: *mut *mut mlx_array,
    ) -> i32;
    /// Fused 2-stage zero-DRAM Tiled64 `q4k@t64` (general or uniform `q4ku`,
    /// `1 <= M <= 32`) softcap + suppressed-token mask + optional full-vocab
    /// online-softmax mass + top-K (`1 <= top_k <= 64`) returning
    /// `(out_ids [M, top_k] i32, out_vals [M, top_k] f32, out_masses [M, 3] u32)`
    /// (`uint32`: bit-packed `(max_bits, sum_bits, admissible_count)`, or all
    /// zeros when `MLX_KQUANT_TOPK64_FLAG_SKIP_MASS` is set) descending by
    /// `(val DESC, id ASC)` by default (or ascending `(val ASC, id DESC)` when
    /// `MLX_KQUANT_TOPK64_FLAG_ASCENDING` is set). `suppressed_token == u32::MAX`
    /// disables suppression. Returns 1/0/-1.
    pub fn mlx_kquant_matmul_q4k_topk64(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        valid_vocab: i32,
        top_k: i32,
        softcap: f32,
        suppressed_token: u32,
        flags: u32,
        out_ids: *mut *mut mlx_array,
        out_vals: *mut *mut mlx_array,
        out_masses: *mut *mut mlx_array,
    ) -> i32;
    /// Fused Tiled64 Q4_K / uniform Q4_KU INT8-activation prefill GEMM + SwiGLU
    /// (`silu(aux) * (x @ w.T)`) directly emitting `(out_xq, out_x_sa,
    /// out_x_ysum)` for downstream `down_proj`. Returns 1 on success, 0 when
    /// unsupported, -1 on error.
    pub fn mlx_kquant_matmul_int8_swiglu_i8out(
        xq: *mut mlx_array,
        x_sa: *mut mlx_array,
        x_ysum: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        aux: *mut mlx_array,
        orig_shape: *const i64,
        orig_ndim: usize,
        mode: *const std::ffi::c_char,
        out_xq: *mut *mut mlx_array,
        out_x_sa: *mut *mut mlx_array,
        out_x_ysum: *mut *mut mlx_array,
    ) -> i32;
    pub fn mlx_kquant_head_f32(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        output: *mut *mut mlx_array,
    ) -> i32;
    /// One dispatch for 2-3 projections of the same 8-row bf16 `x`:
    /// `inputs` = x, then (weight, scales, biases) per segment; `formats`
    /// one `MixedProjectionFormat` code per segment
    /// (`metal/mixed_projection/abi.h`). 1 = outputs built, 0 = not this
    /// route, -1 = malformed operands.
    pub fn mlx_mixed_projection(
        inputs: *const *mut mlx_array,
        count: usize,
        formats: *const u32,
        segments: u32,
        outputs: *mut *mut mlx_array,
    ) -> i32;
    /// Whether `MLX_MIXED_PROJECTION_GLOBAL_SPLIT=1`: the mixed dispatch splits
    /// K by the segments' joint width, not each projection's own.
    pub fn mlx_mixed_projection_global_split() -> bool;
    /// The target rows of a sampled DFlash2 cycle: `logits` `[R, V]` f32,
    /// `uniforms` `[R]` f32 and, for the `D` drafted rows (null for none),
    /// `draft_ids` `[D]` i32, `candidate_ids` `[D, C]` i32 and
    /// `candidate_probabilities` `[D, C]` f32. The output is `[R, 4]` f32, one
    /// record per row: the draft token's target probability, its draft
    /// probability, the row's drawn token (-1: none) and its kept count.
    /// Returns 1 when constructed, 0 when not taken (no Metal, a GPU the
    /// kernels do not launch on, or a shape, dtype or `top_k` outside
    /// 1..=256), -1 on an invalid argument.
    pub fn mlx_dflash2_sampled_rows(
        logits: *mut mlx_array,
        uniforms: *mut mlx_array,
        draft_ids: *mut mlx_array,
        candidate_ids: *mut mlx_array,
        candidate_probabilities: *mut mlx_array,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        output: *mut *mut mlx_array,
    ) -> i32;
    /// Same as [`mlx_dflash2_sampled_rows`] with `DFLASH2_ROWS_BONUS_SENTINEL`
    /// enabled so rows with `draft_ids[r] < 0` are sampled as bonus rows in a
    /// batched multi-lane dispatch.
    pub fn mlx_dflash2_sampled_rows_batched(
        logits: *mut mlx_array,
        uniforms: *mut mlx_array,
        draft_ids: *mut mlx_array,
        candidate_ids: *mut mlx_array,
        candidate_probabilities: *mut mlx_array,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        output: *mut *mut mlx_array,
    ) -> i32;
    /// Whether [`mlx_dflash2_sampled_rows`] launches on this GPU (Metal or CUDA).
    pub fn mlx_dflash2_sampled_rows_supported() -> bool;
    /// Whether [`mlx_dflash2_sampled_tree_rows`] launches on this GPU (Metal or CUDA).
    pub fn mlx_dflash2_sampled_tree_supported() -> bool;
    /// Whether [`mlx_dflash2_sampled_tree_rows_sparse`] launches on this GPU (Metal).
    pub fn mlx_dflash2_sampled_tree_sparse_supported() -> bool;
    /// Exact multi-child VerifyTree rejection sampling without replacement on GPU
    /// (Metal or CUDA). Returns 1 when constructed, 0 when declined, -1 on error.
    pub fn mlx_dflash2_sampled_tree_rows(
        logits: *mut mlx_array,
        candidate_ids: *mut mlx_array,
        candidate_probabilities: *mut mlx_array,
        child_draws: *mut mlx_array,
        child_uniforms: *mut mlx_array,
        residual_uniforms: *mut mlx_array,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        output: *mut *mut mlx_array,
    ) -> i32;
    /// Zero-DRAM sparse multi-child VerifyTree rejection sampling over pre-selected
    /// `(top_ids [R, K] i32, top_vals [R, K] f32, masses [R, 3] u32)` (`uint32`:
    /// bit-packed `(max_bits, sum_bits, admissible_count)`). Returns 1/0/-1.
    pub fn mlx_dflash2_sampled_tree_rows_sparse(
        top_ids: *mut mlx_array,
        top_vals: *mut mlx_array,
        masses: *mut mlx_array,
        vocab: i32,
        candidate_ids: *mut mlx_array,
        candidate_probabilities: *mut mlx_array,
        child_draws: *mut mlx_array,
        child_uniforms: *mut mlx_array,
        residual_uniforms: *mut mlx_array,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        output: *mut *mut mlx_array,
    ) -> i32;
    /// Whether fused zero-sort Metal AR sampling (`mlx_metal_sample_with_presence`
    /// and `mlx_presence_bitmap_mark`) is available on the active Metal GPU.
    pub fn mlx_metal_sample_ar_supported() -> bool;
    /// Mark `token_id` as present in a 1D `uint32` GPU presence bitmap (1-thread
    /// Metal kernel, zero-copy in-place when donatable, copy-on-write otherwise).
    pub fn mlx_presence_bitmap_mark(bitmap: *mut mlx_array, token_id: u32) -> *mut mlx_array;
    /// Fused zero-sort Metal AR sampling with optional GPU presence bitmap,
    /// optional 1-element GPU pending token, and optional suppressed token ID
    /// (`u32::MAX` = disabled). Returns a `uint32` token array matching
    /// `logits.shape()[:-1]`, or null if unsupported so the caller falls back.
    pub fn mlx_metal_sample_with_presence(
        logits: *mut mlx_array,
        presence_bitmap: *mut mlx_array,
        pending_token: *mut mlx_array,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        presence_penalty: f32,
        suppressed_token_id: u32,
        sampler_mode: i32,
    ) -> *mut mlx_array;
    pub fn mlx_splash_moe_available() -> bool;
    /// Test-only real Metal encoder scheduling and resource-accounting regression.
    pub fn mlx_test_sparse_input_budget_encoder() -> bool;
    /// Real-encoder persistent scratch lifetime, fence and fallback regression.
    pub fn mlx_test_persistent_workspace_encoder() -> bool;
    pub fn mlx_test_splash_moe_route_group(
        logits: *mut mlx_array,
        shared: *mut mlx_array,
        top_k: i32,
        normalize: bool,
    ) -> *mut mlx_array;
    pub fn mlx_test_splash_moe_stage(
        inputs: *const *mut mlx_array,
        count: usize,
        formats: *const u32,
        top_k: i32,
        normalize: bool,
        stage: i32,
    ) -> *mut mlx_array;
    /// Research-only cumulative dispatch timing; returns one initialized uint32.
    pub fn mlx_test_splash_moe_profile(
        inputs: *const *mut mlx_array,
        count: usize,
        formats: *const u32,
        top_k: i32,
        normalize: bool,
        stage: i32,
    ) -> *mut mlx_array;
    pub fn mlx_splash_moe(
        inputs: *const *mut mlx_array,
        count: usize,
        formats: *const u32,
        top_k: i32,
        normalize: bool,
    ) -> *mut mlx_array;
    pub fn mlx_splash_moe_routed(
        inputs: *const *mut mlx_array,
        count: usize,
        formats: *const u32,
        top_k: i32,
        normalize: bool,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_routed_experts(
        x: *mut mlx_array,
        ids: *mut mlx_array,
        scores: *mut mlx_array,
        wg: *mut mlx_array,
        sg: *mut mlx_array,
        bg: *mut mlx_array,
        wu: *mut mlx_array,
        su: *mut mlx_array,
        bu: *mut mlx_array,
        wd: *mut mlx_array,
        sd: *mut mlx_array,
        bd: *mut mlx_array,
    ) -> *mut mlx_array;
    pub fn mlx_qwen4_expert_gemv(
        x: *mut mlx_array,
        ids: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        experts: i32,
        group: i32,
        bits: i32,
        mode: *const std::ffi::c_char,
    ) -> *mut mlx_array;
}

unsafe extern "C" {
    pub fn mlx_qwen4_complete_gdn(
        qkv: *mut mlx_array,
        z: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        conv: *mut mlx_array,
        history: *mut mlx_array,
        scale: *mut mlx_array,
        dt: *mut mlx_array,
        state: *mut mlx_array,
        norm: *mut mlx_array,
        eps: f64,
        out: *mut *mut mlx_array,
        next: *mut *mut mlx_array,
        next_history: *mut *mut mlx_array,
    ) -> bool;

    /// AOT batched multi-lane deferred-fold GDN kernel: folds prior accepted
    /// `0..prev_keep[l]` steps in registers (writing settled state_out/conv_out
    /// once), then speculates current wave's rows in registers only (emitting
    /// tiny tape without writing speculative states to DRAM).
    pub fn mlx_qwen4_gdn_verify_batch_deferred(
        qkv: *mut mlx_array,
        z: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        conv_w: *mut mlx_array,
        scale: *mut mlx_array,
        dt: *mut mlx_array,
        norm_w: *mut mlx_array,
        state_in: *mut mlx_array,
        conv_in: *mut mlx_array,
        prev_qkv: *mut mlx_array,
        prev_k: *mut mlx_array,
        prev_v: *mut mlx_array,
        prev_g: *mut mlx_array,
        prev_beta: *mut mlx_array,
        row_offsets: *mut mlx_array,
        prev_row_offsets: *mut mlx_array,
        prev_keep: *mut mlx_array,
        eps: f64,
        tiled_heads: bool,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    /// Returns `true` iff `state` satisfies every native MLX buffer/shape/layout
    /// invariant required for in-place Metal deferred-GDN donation (`S_pre -> S_settled`):
    /// evaluated, non-tracer, uniquely owned (`is_donatable()`, `data_shared_ptr().use_count() == 1`,
    /// and `is_owned()`), row-contiguous, `offset() == 0`, `[1, HV, 128, 128]` FP32, and
    /// `buffer_size()` within `[nbytes, allocator::max_reusable_size(nbytes)]`.
    pub fn mlx_qwen4_gdn_state_can_donate(state: *const mlx_array) -> bool;

    /// Zero-concat multi-lane (`1..=8` lanes) AOT Metal deferred-fold GDN verify
    /// kernel taking separate per-lane `state_ins[0..num_lanes]`, indirect
    /// `conv_in_lane_idx[0..num_lanes]`, inline `row_offsets`/`prev_row_offsets`/
    /// `prev_masks`, and writing `6 + num_lanes` outputs (`out`, `conv_out`,
    /// `k_tape`, `v_tape`, `g_tape`, `beta_tape`, `state_out_0..state_out_{N-1}`)
    /// with zero-alloc aliasing for inactive (`prev_masks[l] == 0`) lanes.
    /// Lanes `> 4` dispatch in concurrent `<= 4`-lane chunks inside one encoder.
    pub fn mlx_qwen4_gdn_verify_batch_deferred_lanes(
        qkv: *mut mlx_array,
        z: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        conv_w: *mut mlx_array,
        scale: *mut mlx_array,
        dt: *mut mlx_array,
        norm_w: *mut mlx_array,
        state_ins: *const *const mlx_array,
        num_lanes: i32,
        conv_in: *mut mlx_array,
        prev_qkv: *mut mlx_array,
        prev_k: *mut mlx_array,
        prev_v: *mut mlx_array,
        prev_g: *mut mlx_array,
        prev_beta: *mut mlx_array,
        row_offsets: *const i32,
        prev_row_offsets: *const i32,
        prev_masks: *const u32,
        conv_in_lane_idx: *const u32,
        inplace_state_mask: u32,
        eps: f64,
        tiled_heads: bool,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    /// Zero-concat multi-lane (`1..=8` lanes, `T_tot <= 32`, per-lane `T_l <= 16`)
    /// AOT Metal deferred-fold GDN verify-tree kernel taking separate per-lane
    /// `state_ins[0..num_lanes]`, inline `tree_ancestors[0..T_tot]` (`u16` local
    /// bitmasks) and `conv_taps[0..T_tot * kc]` (`i8` local tap indices), and
    /// writing `6 + num_lanes` outputs (`out`, `conv_out`, `k_tape`, `v_tape`,
    /// `g_tape`, `beta_tape`, `state_out_0..state_out_{N-1}`).
    pub fn mlx_qwen4_gdn_verify_tree_deferred_lanes(
        qkv: *mut mlx_array,
        z: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        conv_w: *mut mlx_array,
        scale: *mut mlx_array,
        dt: *mut mlx_array,
        norm_w: *mut mlx_array,
        state_ins: *const *const mlx_array,
        num_lanes: i32,
        conv_in: *mut mlx_array,
        prev_qkv: *mut mlx_array,
        prev_k: *mut mlx_array,
        prev_v: *mut mlx_array,
        prev_g: *mut mlx_array,
        prev_beta: *mut mlx_array,
        row_offsets: *const i32,
        prev_row_offsets: *const i32,
        prev_masks: *const u32,
        conv_in_lane_idx: *const u32,
        tree_ancestors: *const u16,
        conv_taps: *const i8,
        inplace_state_mask: u32,
        eps: f64,
        tiled_heads: bool,
        sigmoid_gate: bool,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    /// AOT deferred GDN settle kernel: replays exact Phase-1 fold for
    /// `0..prev_keep[l]` rows and writes settled `(state_out, conv_out)`.
    pub fn mlx_qwen4_gdn_replay_settle(
        state_in: *mut mlx_array,
        conv_in: *mut mlx_array,
        prev_qkv: *mut mlx_array,
        prev_k: *mut mlx_array,
        prev_v: *mut mlx_array,
        prev_g: *mut mlx_array,
        prev_beta: *mut mlx_array,
        prev_row_offsets: *mut mlx_array,
        prev_keep: *mut mlx_array,
        tiled_heads: bool,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_gated_delta_kernel(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        g: *mut mlx_array,
        beta: *mut mlx_array,
        state: *mut mlx_array,
        mask: *mut mlx_array,
        out_y: *mut *mut mlx_array,
        out_state: *mut *mut mlx_array,
    ) -> bool;

    // Qwen3.8-Flash-Next (qwen4_exp) Metal AOT decode, tree-verify, and prefill primitives.
    pub fn mlx_qwen4_paged_indexer_select(
        iq_rot: *mut mlx_array,
        plane: *mut mlx_array,
        block_tables: *mut mlx_array,
        row_to_lane: *mut mlx_array,
        nb_per_row: *mut mlx_array,
        topk: i32,
        max_blocks: i32,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_paged_indexer_select_with_scores(
        iq_rot: *mut mlx_array,
        plane: *mut mlx_array,
        block_tables: *mut mlx_array,
        row_to_lane: *mut mlx_array,
        nb_per_row: *mut mlx_array,
        topk: i32,
        max_blocks: i32,
        out_selected: *mut *mut mlx_array,
        out_scores: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_paged_indexer_select_dual(
        iq_rot: *mut mlx_array,
        plane: *mut mlx_array,
        block_tables: *mut mlx_array,
        row_to_lane: *mut mlx_array,
        nb_per_row: *mut mlx_array,
        resident_bits: *mut mlx_array,
        topk: i32,
        max_blocks: i32,
        out_resident: *mut *mut mlx_array,
        out_all: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_paged_indexer_select_dual_biased(
        iq_rot: *mut mlx_array,
        plane: *mut mlx_array,
        block_tables: *mut mlx_array,
        row_to_lane: *mut mlx_array,
        nb_per_row: *mut mlx_array,
        resident_bits: *mut mlx_array,
        topk: i32,
        max_blocks: i32,
        residency_bonus: f32,
        out_resident: *mut *mut mlx_array,
        out_all: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_paged_indexer_select_resident_only(
        iq_rot: *mut mlx_array,
        plane: *mut mlx_array,
        block_tables: *mut mlx_array,
        row_to_lane: *mut mlx_array,
        nb_per_row: *mut mlx_array,
        resident_bits: *mut mlx_array,
        topk: i32,
        max_blocks: i32,
        out_resident: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_merge_sparse_tree_topk(
        sel_old: *mut mlx_array,
        scores_old: *mut mlx_array,
        scores_new: *mut mlx_array,
        valid_new: *mut mlx_array,
        init_ancestors: *mut mlx_array,
        bmasks_new: *mut mlx_array,
        iq_rot: *mut mlx_array,
        new_block_keys: *mut mlx_array,
        row_new_uid: *mut mlx_array,
        idx_scale: f32,
        prefer_latest_on_tie: bool,
        out_selected: *mut *mut mlx_array,
        out_ancestors: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_small_dense_bf16(
        x: *mut mlx_array,
        w: *mut mlx_array,
        out_f32: bool,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_gdn_ab_proj_f32(
        x: *mut mlx_array,
        w_alpha: *mut mlx_array,
        w_beta: *mut mlx_array,
        out_a: *mut *mut mlx_array,
        out_b: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_fused_router(
        x: *mut mlx_array,
        gate_w_bf16: *mut mlx_array,
        shared_w_bf16: *mut mlx_array,
        top_k: i32,
        out_ids: *mut *mut mlx_array,
        out_scores: *mut *mut mlx_array,
        out_shared_g: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_stream_mean_bf16(x: *mut mlx_array) -> *mut mlx_array;

    pub fn mlx_qwen4_lm_head_q8_argmax(
        x: *mut mlx_array,
        w_u32: *mut mlx_array,
        scales_f16: *mut mlx_array,
        round_bf16: bool,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_paged_qsa_attention_tree_batch(
        queries: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        block_tables: *mut mlx_array,
        row_to_lane: *mut mlx_array,
        query_ends: *mut mlx_array,
        selected_blocks: *mut mlx_array,
        dense_mode: *mut mlx_array,
        tree_ancestors: *mut mlx_array,
        tree_anchors: *mut mlx_array,
        scale: f32,
        page_size: i32,
        block_size: i32,
        max_active_tokens: i32,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_gdn_decode_batch(
        qkv: *mut mlx_array,
        z: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        conv_w: *mut mlx_array,
        scale: *mut mlx_array,
        dt: *mut mlx_array,
        norm_w: *mut mlx_array,
        state_in: *mut mlx_array,
        conv_in: *mut mlx_array,
        eps: f64,
        out_y: *mut *mut mlx_array,
        out_state: *mut *mut mlx_array,
        out_conv: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_gdn_verify_tree_deferred(
        qkv: *mut mlx_array,
        z: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        conv_w: *mut mlx_array,
        scale: *mut mlx_array,
        dt: *mut mlx_array,
        norm_w: *mut mlx_array,
        state_in: *mut mlx_array,
        conv_in: *mut mlx_array,
        prev_qkv: *mut mlx_array,
        prev_k: *mut mlx_array,
        prev_v: *mut mlx_array,
        prev_g: *mut mlx_array,
        prev_beta: *mut mlx_array,
        prev_path_mask: *mut mlx_array,
        tree_ancestors: *mut mlx_array,
        conv_taps: *mut mlx_array,
        eps: f64,
        tiled_heads: bool,
        sigmoid_gate: bool,
        inplace_state: bool,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_ple_gate_conv_metal(
        x: *mut mlx_array,
        key: *mut mlx_array,
        value: *mut mlx_array,
        norm_key_w: *mut mlx_array,
        norm_query_w: *mut mlx_array,
        norm_conv_w: *mut mlx_array,
        conv_w: *mut mlx_array,
        history: *mut mlx_array,
        eps: f32,
        weight_offset: f32,
        fuse_residual: bool,
        out_x: *mut *mut mlx_array,
        out_hist: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_ple_gate_conv_metal_ckpt(
        x: *mut mlx_array,
        key: *mut mlx_array,
        value: *mut mlx_array,
        norm_key_w: *mut mlx_array,
        norm_query_w: *mut mlx_array,
        norm_conv_w: *mut mlx_array,
        conv_w: *mut mlx_array,
        history: *mut mlx_array,
        eps: f32,
        weight_offset: f32,
        fuse_residual: bool,
        ckpt_row: i32,
        out_x: *mut *mut mlx_array,
        out_hist: *mut *mut mlx_array,
        out_hist_ckpt: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_sparse_qsa_qkv_prep_store(
        qg: *mut mlx_array,
        k_in: *mut mlx_array,
        v_in: *mut mlx_array,
        q_norm_w: *mut mlx_array,
        k_norm_w: *mut mlx_array,
        cos_tbl: *mut mlx_array,
        sin_tbl: *mut mlx_array,
        block_table: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        base: i32,
        page_size: i32,
        rope_dims: i32,
        eps: f32,
        weight_offset: f32,
        out_q_staged: *mut *mut mlx_array,
        out_k_pool: *mut *mut mlx_array,
        out_v_pool: *mut *mut mlx_array,
        out_k_scales: *mut *mut mlx_array,
        out_v_scales: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_sparse_qsa_qkv_prep_store_v2(
        qg_h: *mut mlx_array,
        k_in_h: *mut mlx_array,
        v_in_h: *mut mlx_array,
        q_norm_w_h: *mut mlx_array,
        k_norm_w_h: *mut mlx_array,
        cos_tbl_h: *mut mlx_array,
        sin_tbl_h: *mut mlx_array,
        block_table_h: *mut mlx_array,
        k_pool_h: *mut mlx_array,
        v_pool_h: *mut mlx_array,
        k_scales_h: *mut mlx_array,
        v_scales_h: *mut mlx_array,
        base: i32,
        page_size: i32,
        rope_dims: i32,
        rope_theta: f32,
        eps: f32,
        weight_offset: f32,
        out_q_staged: *mut *mut mlx_array,
        out_k_pool: *mut *mut mlx_array,
        out_v_pool: *mut *mut mlx_array,
        out_k_scales: *mut *mut mlx_array,
        out_v_scales: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_sparse_qsa_prefill(
        q_staged: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        block_table: *mut mlx_array,
        selected: *mut mlx_array,
        query_ends: *mut mlx_array,
        qg: *mut mlx_array,
        base: i32,
        rows: i32,
        page_size: i32,
        ratio: i32,
        scale: f32,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_sparse_qsa_prefill_with_split_window(
        q_staged: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        block_table: *mut mlx_array,
        selected: *mut mlx_array,
        query_ends: *mut mlx_array,
        qg: *mut mlx_array,
        base: i32,
        rows: i32,
        page_size: i32,
        ratio: i32,
        scale: f32,
        split_base: i32,
        split_rows: i32,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_sparse_qsa_prefill_supported(num_attention_heads: i32, is_int8: bool) -> bool;

    pub fn mlx_qwen4_sparse_qsa_varpage_supported() -> bool;

    pub fn mlx_qwen4_prefill_int8_available() -> bool;

    pub fn mlx_qwen4_prefill_int8_quantize(
        x: *mut mlx_array,
        out_xq: *mut *mut mlx_array,
        out_x_sa: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_q8_prefill_int8_quantized(
        xq: *mut mlx_array,
        x_sa: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        aux: *mut mlx_array,
        rows: i32,
        epilogue: i32,
        out_ndim: i32,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_q8_prefill_int8(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        aux: *mut mlx_array,
        epilogue: i32,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_gdn_prefill_fused(
        qkv: *mut mlx_array,
        z: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        conv_w: *mut mlx_array,
        scale: *mut mlx_array,
        dt: *mut mlx_array,
        norm_w: *mut mlx_array,
        state_in: *mut mlx_array,
        history_in: *mut mlx_array,
        eps: f32,
        tiled_heads: bool,
        sigmoid_gate: bool,
        force_non_nax: bool,
        out_y: *mut *mut mlx_array,
        out_state: *mut *mut mlx_array,
        out_history: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_gdn_prefill_fused_ckpt(
        qkv: *mut mlx_array,
        z: *mut mlx_array,
        a: *mut mlx_array,
        b: *mut mlx_array,
        conv_w: *mut mlx_array,
        scale: *mut mlx_array,
        dt: *mut mlx_array,
        norm_w: *mut mlx_array,
        state_in: *mut mlx_array,
        history_in: *mut mlx_array,
        eps: f32,
        tiled_heads: bool,
        sigmoid_gate: bool,
        force_non_nax: bool,
        ckpt_row: i32,
        out_y: *mut *mut mlx_array,
        out_state: *mut *mut mlx_array,
        out_history: *mut *mut mlx_array,
        out_state_ckpt: *mut *mut mlx_array,
        out_history_ckpt: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_metal_prefill_ckpt_supported() -> bool;

    // Qwen3.8-Flash-Next Wave 3 Metal AOT primitives (`mlx_qwen4_tiled64.cpp`,
    // `mlx_qwen4_moe_prefill.cpp`, `mlx_qwen4_ops_metal.cpp`, `mlx_qwen4_prefill_ops.cpp`).
    /// Returns `true` only on Metal NAX when the active `paged_attn.metallib` contains
    /// the complete Q8_0 Splash Tiled64 repack, quantize, split-reduce, and 1D bias /
    /// bias+GELU epilogue kernel suite across all `M = 1..65536` regimes.
    pub fn mlx_qwen4_tiled64_q8_bias_epilogue_supported() -> bool;

    /// Returns `true` only when the Splash Tiled64 Q8 INT8-activation prefill path is
    /// enabled by the active precision plan and environment AND every required `bm64`
    /// pipeline (`need_lora`, `need_i8out`) is available on the active Metal NAX device.
    pub fn mlx_qwen4_tiled64_q8_prefill_int8_supported(need_lora: bool, need_i8out: bool) -> bool;

    pub fn mlx_qwen4_repack_q8_to_tiled64(
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        plane0_out: *mut *mut mlx_array,
        meta_out: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_tiled64_int8_quantize(
        x: *mut mlx_array,
        xq_out: *mut *mut mlx_array,
        x_sa_out: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_tiled64_q8_prefill_int8(
        xq: *mut mlx_array,
        x_sa: *mut mlx_array,
        plane0: *mut mlx_array,
        meta: *mut mlx_array,
        aux: *mut mlx_array,
        rows: i32,
        epilogue: i32,
        out_ndim: i32,
    ) -> *mut mlx_array;

    /// Splash Tiled64 Q8_0 `bm64` pre-quantized INT8 GEMM with fused BF16 LoRA Up
    /// (`epilogue`: 0 = None (+ opt bias), 4 = Bias, 5 = Bias + GELU approx).
    pub fn mlx_qwen4_tiled64_q8_prefill_int8_lora(
        x_q: *const mlx_array,
        x_sa: *const mlx_array,
        w_t64: *const mlx_array,
        w_s: *const mlx_array,
        bias: *const mlx_array,
        lora_h: *const mlx_array,
        lora_up: *const mlx_array,
        orig_m: i32,
        out_ndim: i32,
        out_shape: *const i32,
        epilogue: i32,
    ) -> *mut mlx_array;

    /// Splash Tiled64 Q8_0 `bm64` pre-quantized INT8 GEMM + optional LoRA Up +
    /// optional 1D bias + GELU approx + fused Splash Tiled64 INT8 `(xq, x_sa)` emission.
    pub fn mlx_qwen4_tiled64_q8_prefill_int8_gelu_i8out(
        x_q: *const mlx_array,
        x_sa: *const mlx_array,
        w_t64: *const mlx_array,
        w_s: *const mlx_array,
        bias: *const mlx_array,
        lora_h_opt: *const mlx_array,
        lora_up_opt: *const mlx_array,
        orig_m: i32,
        out_ndim: i32,
        out_shape: *const i32,
        emit_bf16: bool,
        out_y: *mut *mut mlx_array,
        out_xq: *mut *mut mlx_array,
        out_x_sa: *mut *mut mlx_array,
    ) -> bool;

    /// Splash Tiled64 Q8_0 `bm64` pre-quantized INT8 GEMM + SwiGLU (`silu(gate) * up`) +
    /// fused Splash Tiled64 INT8 `(xq, x_sa)` emission (and optional BF16 `y`).
    pub fn mlx_qwen4_tiled64_q8_prefill_int8_swiglu_i8out(
        x_q: *const mlx_array,
        x_sa: *const mlx_array,
        plane0: *const mlx_array,
        meta: *const mlx_array,
        gate: *const mlx_array,
        orig_m: i32,
        out_ndim: i32,
        out_shape: *const i32,
        emit_bf16: bool,
        out_y: *mut *mut mlx_array,
        out_xq: *mut *mut mlx_array,
        out_x_sa: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_tiled64_q8_linear(
        x: *mut mlx_array,
        plane0: *mut mlx_array,
        meta: *mut mlx_array,
        aux: *mut mlx_array,
        epilogue: i32,
    ) -> *mut mlx_array;

    /// Extended Splash Tiled64 Q8_0 linear with explicit `allow_int8_act` control
    /// (`false` forces BF16-act NAX/SIMD path for A/B quality/speed testing) and
    /// epilogues `0..=5` (`4 = 1D [N] bf16 bias`, `5 = 1D [N] bf16 bias + gelu_approx`).
    pub fn mlx_qwen4_tiled64_q8_linear_ex(
        x: *mut mlx_array,
        plane0: *mut mlx_array,
        meta: *mut mlx_array,
        aux: *mut mlx_array,
        epilogue: i32,
        allow_int8_act: bool,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_hc_down_inject_fused(
        x: *mut mlx_array,
        w_down: *mut mlx_array,
        scales_down: *mut mlx_array,
        biases_down: *mut mlx_array,
        is_tiled64: bool,
        w_inject: *mut mlx_array,
        post_scale: f32,
        out_down: *mut *mut mlx_array,
        out_inject: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_inject_norm_hc_down_inject(
        x: *mut mlx_array,
        branch: *mut mlx_array,
        prev_inj: *mut mlx_array,
        norm_w: *mut mlx_array,
        eps: f64,
        w_down: *mut mlx_array,
        scales_down: *mut mlx_array,
        biases_down: *mut mlx_array,
        is_tiled64: bool,
        w_inject: *mut mlx_array,
        post_scale: f32,
        out_stream: *mut *mut mlx_array,
        out_normed: *mut *mut mlx_array,
        out_down: *mut *mut mlx_array,
        out_inject: *mut *mut mlx_array,
    ) -> bool;

    /// Set thread-local `qwen4_exp` precision Plan bitmask override (`-1` clears).
    /// Returns the previous thread-local value.
    pub fn mlx_qwen4_set_thread_plan(bits: i32) -> i32;
    /// Set process-wide default `qwen4_exp` precision Plan bitmask (`-1` clears).
    pub fn mlx_qwen4_set_default_plan(bits: i32);
    /// Pure-CPU query: true when NAX accumulation is disabled by Plan or env.
    pub fn mlx_qwen4_nax_disabled() -> bool;
    /// Pure-CPU query: Metal MoE BM64 policy (`0` = off, `1` = on, `-1` = auto).
    pub fn mlx_qwen4_moe_bm64_policy() -> i32;
    /// Pure-CPU query: true when Plan explicitly disables Metal INT8 prefill act.
    pub fn mlx_qwen4_int8_prefill_disabled() -> bool;

    pub fn mlx_qwen4_hc_inject_scale_bf16(w: *mut mlx_array, inv_hc: f32) -> *mut mlx_array;

    pub fn mlx_qwen4_hc_prefill_prologue(
        x: *mut mlx_array,
        branch: *mut mlx_array,
        prev_inj: *mut mlx_array,
        norm_w: *mut mlx_array,
        w_inject: *mut mlx_array,
        eps: f64,
        inv_hc: f32,
        emit_quant: bool,
        out_stream: *mut *mut mlx_array,
        out_normed: *mut *mut mlx_array,
        out_xq: *mut *mut mlx_array,
        out_x_sa: *mut *mut mlx_array,
        out_inject: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_paged_qsa_attention_gated_batch(
        queries: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        block_tables: *mut mlx_array,
        row_to_lane: *mut mlx_array,
        query_ends: *mut mlx_array,
        selected_blocks: *mut mlx_array,
        dense_mode: *mut mlx_array,
        scale: f32,
        page_size: i32,
        block_size: i32,
        gate_buf: *mut mlx_array,
        gate_mode: i32,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_paged_qsa_attention_gated_batch_strided(
        queries: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        block_tables: *mut mlx_array,
        row_to_lane: *mut mlx_array,
        query_ends: *mut mlx_array,
        selected_blocks: *mut mlx_array,
        dense_mode: *mut mlx_array,
        scale: f32,
        page_size: i32,
        block_size: i32,
        gate_buf: *mut mlx_array,
        gate_mode: i32,
        logical_max_pages: i32,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_paged_qsa_attention_tree_gated_batch(
        queries: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        block_tables: *mut mlx_array,
        row_to_lane: *mut mlx_array,
        query_ends: *mut mlx_array,
        selected_blocks: *mut mlx_array,
        dense_mode: *mut mlx_array,
        tree_ancestors: *mut mlx_array,
        tree_anchors: *mut mlx_array,
        scale: f32,
        page_size: i32,
        block_size: i32,
        max_active_tokens: i32,
        gate_buf: *mut mlx_array,
        gate_mode: i32,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_prefill_moe_fused(
        inputs: *const *mut mlx_array,
        count: usize,
        num_experts: i32,
        top_k: i32,
        routed_gu_fmt: i32,
        routed_dn_fmt: i32,
        shared_gu_fmt: i32,
        shared_dn_fmt: i32,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_ple_gate_conv_tree_metal(
        x: *mut mlx_array,
        key: *mut mlx_array,
        value: *mut mlx_array,
        norm_key_w: *mut mlx_array,
        norm_query_w: *mut mlx_array,
        norm_conv_w: *mut mlx_array,
        conv_w: *mut mlx_array,
        history: *mut mlx_array,
        parent_idx: *mut mlx_array,
        kernel_size: i32,
        dilation: i32,
        eps: f32,
        weight_offset: f32,
        fuse_residual: bool,
        out_x: *mut *mut mlx_array,
        out_conv_in: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_sparse_qsa_qkv_prep_store_indexed(
        qg: *mut mlx_array,
        k_in: *mut mlx_array,
        v_in: *mut mlx_array,
        q_norm_w: *mut mlx_array,
        k_norm_w: *mut mlx_array,
        positions: *mut mlx_array,
        cos_tbl: *mut mlx_array,
        sin_tbl: *mut mlx_array,
        slot_mapping: *mut mlx_array,
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        page_size: i32,
        rope_dims: i32,
        rope_theta: f32,
        eps: f32,
        weight_offset: f32,
        out_q: *mut *mut mlx_array,
        out_k_pool: *mut *mut mlx_array,
        out_v_pool: *mut *mut mlx_array,
        out_k_scales: *mut *mut mlx_array,
        out_v_scales: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_block_indexer_q_prep(
        iq_raw: *mut mlx_array,
        q_norm_w: *mut mlx_array,
        positions: *mut mlx_array,
        cos_tbl: *mut mlx_array,
        sin_tbl: *mut mlx_array,
        num_heads: i32,
        base_pos: i32,
        rope_dims: i32,
        rope_theta: f32,
        eps: f32,
        weight_offset: f32,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_block_indexer_k_pool_store(
        k_rows: *mut mlx_array,
        row_indices: *mut mlx_array,
        k_norm_w: *mut mlx_array,
        block_start_pos: *mut mlx_array,
        cos_tbl: *mut mlx_array,
        sin_tbl: *mut mlx_array,
        block_slots: *mut mlx_array,
        index_plane: *mut mlx_array,
        num_blocks: i32,
        ratio: i32,
        base_pos: i32,
        rope_dims: i32,
        rope_theta: f32,
        eps: f32,
        weight_offset: f32,
        out_keys: *mut *mut mlx_array,
        out_plane: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_block_indexer_k_pool_store_tail(
        k_rows: *mut mlx_array,
        tail0: *mut mlx_array,
        tail1: *mut mlx_array,
        tail2: *mut mlx_array,
        tail_len: i32,
        row_indices: *mut mlx_array,
        k_norm_w: *mut mlx_array,
        block_start_pos: *mut mlx_array,
        cos_tbl: *mut mlx_array,
        sin_tbl: *mut mlx_array,
        block_slots: *mut mlx_array,
        index_plane: *mut mlx_array,
        num_blocks: i32,
        ratio: i32,
        base_pos: i32,
        rope_dims: i32,
        rope_theta: f32,
        eps: f32,
        weight_offset: f32,
        out_keys: *mut *mut mlx_array,
        out_plane: *mut *mut mlx_array,
    ) -> bool;

    // Qwen3.8-Flash-Next (qwen4_exp) CUDA primitives (`mlx_qwen4_moe_cuda.cpp`,
    // `mlx_qwen4_ops_cuda.cpp`). All return null/false on non-CUDA builds.
    pub fn mlx_qwen4_moe_routed_shared_few_cuda(
        x: *mut mlx_array,
        ids: *mut mlx_array,
        scores: *mut mlx_array,
        wg: *mut mlx_array,
        sg: *mut mlx_array,
        bg: *mut mlx_array,
        wu: *mut mlx_array,
        su: *mut mlx_array,
        bu: *mut mlx_array,
        wd: *mut mlx_array,
        sd: *mut mlx_array,
        bd: *mut mlx_array,
        mode_gu: i32,
        bits_dn: i32,
        swg: *mut mlx_array,
        ssg: *mut mlx_array,
        sbg: *mut mlx_array,
        swu: *mut mlx_array,
        ssu: *mut mlx_array,
        sbu: *mut mlx_array,
        swd: *mut mlx_array,
        ssd: *mut mlx_array,
        sbd: *mut mlx_array,
        shared_gate: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_moe_prefill_cuda(
        x: *mut mlx_array,
        ids: *mut mlx_array,
        scores: *mut mlx_array,
        wg: *mut mlx_array,
        sg: *mut mlx_array,
        bg: *mut mlx_array,
        wu: *mut mlx_array,
        su: *mut mlx_array,
        bu: *mut mlx_array,
        wd: *mut mlx_array,
        sd: *mut mlx_array,
        bd: *mut mlx_array,
        mode_gu: i32,
        bits_dn: i32,
        shared_out: *mut mlx_array,
        shared_gate: *mut mlx_array,
    ) -> *mut mlx_array;

    /// Parametric NVFP4 MoE CUDA kernel (`M==1` streaming u4/u2 fused down+combine,
    /// `M in 2..=16` grouped BF16-TC m16n8k16, `M > 16` Blackwell native m16n8k64
    /// FP4xFP4 persistent gate+up + 2D-grid down + zero-atomic combine).
    /// Supports arbitrary `E <= 512, top_k <= 16, H % 128 == 0, I % 64 == 0`,
    /// `i32`/`u32` `top_ids`, optional `shared_out` + optional `shared_logits`
    /// (when non-null, fuses `sigmoid(shared_logits) * shared_out` into combine),
    /// and per-expert/scalar/null `g_outer`/`u_outer`/`d_outer`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_qwen4_moe_nvfp4_cuda(
        x: *mut mlx_array,
        top_ids: *mut mlx_array,
        top_w: *mut mlx_array,
        shared_out: *mut mlx_array,
        shared_logits: *mut mlx_array,
        wg: *mut mlx_array,
        sg: *mut mlx_array,
        g_outer: *mut mlx_array,
        wu: *mut mlx_array,
        su: *mut mlx_array,
        u_outer: *mut mlx_array,
        wd: *mut mlx_array,
        sd: *mut mlx_array,
        d_outer: *mut mlx_array,
        top_k: i32,
    ) -> *mut mlx_array;

    /// Qwen3.5 grouped CUDA MoE (decode `M <= 16` + prefill `M >= 17`) with fused
    /// softmax-then-topK router, K-Quant (`Q4_K`/`Q5_K`/`Q6_K`) INT8-TC / NVFP4
    /// Blackwell FP4-TC (`m16n8k64`) + BF16-TC fallback, and fused shared-expert
    /// sigmoid combine. Returns null if unsupported (caller falls back cleanly).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_qwen35_moe_cuda(
        x: *mut mlx_array,
        router_input: *mut mlx_array,
        router_is_weight: bool,
        shared_out: *mut mlx_array,
        shared_logits: *mut mlx_array,
        wg: *mut mlx_array,
        sg: *mut mlx_array,
        bg: *mut mlx_array,
        g_outer: *mut mlx_array,
        wu: *mut mlx_array,
        su: *mut mlx_array,
        bu: *mut mlx_array,
        u_outer: *mut mlx_array,
        wd: *mut mlx_array,
        sd: *mut mlx_array,
        bd: *mut mlx_array,
        d_outer: *mut mlx_array,
        g_fmt: i32,
        u_fmt: i32,
        d_fmt: i32,
        top_k: i32,
        norm_topk_prob: bool,
    ) -> *mut mlx_array;

    /// Qwen4 variant of `mlx_qwen35_moe_cuda` with lower-ID tie-breaking and
    /// exact FP32 softmax + renormalization matching `mlx_qwen4_router_topk_cuda`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_qwen4_moe_kquant_cuda(
        x: *mut mlx_array,
        router_input: *mut mlx_array,
        router_is_weight: bool,
        shared_out: *mut mlx_array,
        shared_logits: *mut mlx_array,
        wg: *mut mlx_array,
        sg: *mut mlx_array,
        bg: *mut mlx_array,
        g_outer: *mut mlx_array,
        wu: *mut mlx_array,
        su: *mut mlx_array,
        bu: *mut mlx_array,
        u_outer: *mut mlx_array,
        wd: *mut mlx_array,
        sd: *mut mlx_array,
        bd: *mut mlx_array,
        d_outer: *mut mlx_array,
        g_fmt: i32,
        u_fmt: i32,
        d_fmt: i32,
        top_k: i32,
        norm_topk_prob: bool,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_inject_norm_cuda(
        x: *mut mlx_array,
        branch: *mut mlx_array,
        gate: *mut mlx_array,
        norm_w: *mut mlx_array,
        eps: f32,
        weight_offset: f32,
        out_x: *mut *mut mlx_array,
        out_normed: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_hc_down_act_cuda(
        normed: *mut mlx_array,
        w_down: *mut mlx_array,
        s_down: *mut mlx_array,
        b_down: *mut mlx_array,
        w_inj: *mut mlx_array,
        s_inj: *mut mlx_array,
        b_inj: *mut mlx_array,
        inj_mode: i32,
        out_down: *mut *mut mlx_array,
        out_inj: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_hc_up_mix_cuda(
        down_act: *mut mlx_array,
        normed: *mut mlx_array,
        w_up: *mut mlx_array,
        s_up: *mut mlx_array,
        b_up: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_fused_hc_prefill_cuda(
        x: *mut mlx_array,
        branch: *mut mlx_array,
        prev_gate: *mut mlx_array,
        norm_w: *mut mlx_array,
        w_down: *mut mlx_array,
        w_up: *mut mlx_array,
        w_inj: *mut mlx_array,
        inj_mode: i32,
        eps: f32,
        weight_offset: f32,
        out_x: *mut *mut mlx_array,
        out_mixed: *mut *mut mlx_array,
        out_next_gate: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_router_topk_cuda(
        logits: *mut mlx_array,
        top_k: i32,
        out_ids: *mut *mut mlx_array,
        out_scores: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_qsa_sparse_sdpa_cuda(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        iq: *mut mlx_array,
        pooled_k: *mut mlx_array,
        tree_mask: *mut mlx_array,
        kv_len: i32,
        num_blocks: i32,
        scale: f32,
        idx_scale: f32,
        mask_mode: i32,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_ple_gate_conv_cuda(
        x: *mut mlx_array,
        key: *mut mlx_array,
        value: *mut mlx_array,
        norm_key_w: *mut mlx_array,
        norm_query_w: *mut mlx_array,
        norm_conv_w: *mut mlx_array,
        conv_w: *mut mlx_array,
        history: *mut mlx_array,
        conv_taps: *mut mlx_array,
        eps: f32,
        weight_offset: f32,
        fuse_residual: bool,
        out_x: *mut *mut mlx_array,
        out_hist: *mut *mut mlx_array,
        out_conv_in: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_prefill_hc_mix_cuda(
        up: *mut mlx_array,
        normed: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_stream_mean_cuda(x: *mut mlx_array) -> *mut mlx_array;

    pub fn mlx_qwen4_dequant_q8_bf16_cuda(
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_q8_prefill_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        gs_shift: i32,
        general_bias: bool,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_hc_up_mix_prefill_cuda(
        down_act: *mut mlx_array,
        normed: *mut mlx_array,
        w_up: *mut mlx_array,
        s_up: *mut mlx_array,
        b_up: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_index_kpool_compress_cuda(
        raw_h: *mut mlx_array,
        norm_w_h: *mut mlx_array,
        inv_freq_h: *mut mlx_array,
        rope_dims: i32,
        rope_base: f32,
        mscale: f32,
        eps: f32,
        weight_offset: f32,
        start_pos: i32,
        pos_stride: i32,
        cos_tbl_h: *mut mlx_array,
        sin_tbl_h: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_index_kpool_compress_gather_cuda(
        ik_all_h: *mut mlx_array,
        tail_rows_h: *const *const mlx_array,
        num_tail_slots: i32,
        src_indices_h: *mut mlx_array,
        block_positions_h: *mut mlx_array,
        norm_w_h: *mut mlx_array,
        inv_freq_h: *mut mlx_array,
        rope_dims: i32,
        rope_base: f32,
        mscale: f32,
        eps: f32,
        weight_offset: f32,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_qk_norm_rope_kv_store_yarn_cuda(
        q_in_h: *mut mlx_array,
        k_in_h: *mut mlx_array,
        v_in_h: *mut mlx_array,
        q_norm_w_h: *mut mlx_array,
        k_norm_w_h: *mut mlx_array,
        inv_freq_h: *mut mlx_array,
        depths_h: *mut mlx_array,
        k_cache_h: *mut mlx_array,
        v_cache_h: *mut mlx_array,
        eps: f32,
        rope_dims: i32,
        rope_scale: f32,
        mscale: f32,
        offset: i32,
        out_q: *mut *mut mlx_array,
        out_k_cache: *mut *mut mlx_array,
        out_v_cache: *mut *mut mlx_array,
        cos_tbl_h: *mut mlx_array,
        sin_tbl_h: *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_paged_qk_norm_rope_kv_write_cuda(
        q_in_h: *mut mlx_array,
        k_in_h: *mut mlx_array,
        v_in_h: *mut mlx_array,
        q_norm_w_h: *mut mlx_array,
        k_norm_w_h: *mut mlx_array,
        k_pool_h: *mut mlx_array,
        v_pool_h: *mut mlx_array,
        k_scales_h: *mut mlx_array,
        v_scales_h: *mut mlx_array,
        slot_mapping_h: *mut mlx_array,
        positions_h: *mut mlx_array,
        inv_freq_h: *mut mlx_array,
        eps: f32,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        mscale: f32,
        q_head_stride: i32,
        weight_offset: f32,
        out_q: *mut *mut mlx_array,
        out_k_pool: *mut *mut mlx_array,
        out_v_pool: *mut *mut mlx_array,
        out_k_scales: *mut *mut mlx_array,
        out_v_scales: *mut *mut mlx_array,
        cos_tbl_h: *mut mlx_array,
        sin_tbl_h: *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_paged_qsa_prefill_cuda(
        q_h: *mut mlx_array,
        iq_h: *mut mlx_array,
        iw_h: *mut mlx_array,
        k_pool_h: *mut mlx_array,
        v_pool_h: *mut mlx_array,
        k_scales_h: *mut mlx_array,
        v_scales_h: *mut mlx_array,
        index_pool_h: *mut mlx_array,
        block_table_h: *mut mlx_array,
        base_pos: i32,
        num_index_blocks: i32,
        scale: f32,
        top_k_blocks: i32,
        qg_h: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_paged_qsa_attention_batch_cuda(
        q_h: *mut mlx_array,
        iq_h: *mut mlx_array,
        iw_h: *mut mlx_array,
        k_pool_h: *mut mlx_array,
        v_pool_h: *mut mlx_array,
        k_scales_h: *mut mlx_array,
        v_scales_h: *mut mlx_array,
        index_pool_h: *mut mlx_array,
        block_table_h: *mut mlx_array,
        row_to_lane_h: *mut mlx_array,
        query_ends_h: *mut mlx_array,
        lane_num_blocks_h: *mut mlx_array,
        tree_mask_h: *mut mlx_array,
        lane_tree_base_pos_h: *mut mlx_array,
        lane_tree_len_h: *mut mlx_array,
        scale: f32,
        top_k_blocks: i32,
        extra_index_keys_h: *mut mlx_array,
        extra_kv_slots_h: *mut mlx_array,
        row_extra_ids_h: *mut mlx_array,
        row_extra_cnt_h: *mut mlx_array,
        tail_mask_h: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_paged_qsa_attention_batch_with_blocks_cuda(
        q_h: *mut mlx_array,
        iq_h: *mut mlx_array,
        iw_h: *mut mlx_array,
        k_pool_h: *mut mlx_array,
        v_pool_h: *mut mlx_array,
        k_scales_h: *mut mlx_array,
        v_scales_h: *mut mlx_array,
        index_pool_h: *mut mlx_array,
        block_table_h: *mut mlx_array,
        row_to_lane_h: *mut mlx_array,
        query_ends_h: *mut mlx_array,
        lane_num_blocks_h: *mut mlx_array,
        tree_mask_h: *mut mlx_array,
        lane_tree_base_pos_h: *mut mlx_array,
        lane_tree_len_h: *mut mlx_array,
        scale: f32,
        top_k_blocks: i32,
        extra_index_keys_h: *mut mlx_array,
        extra_kv_slots_h: *mut mlx_array,
        row_extra_ids_h: *mut mlx_array,
        row_extra_cnt_h: *mut mlx_array,
        tail_mask_h: *mut mlx_array,
        out_attn: *mut *mut mlx_array,
        out_block_ids: *mut *mut mlx_array,
        out_num_selected: *mut *mut mlx_array,
        out_row_is_dense: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_gather_pages_cuda(
        keys_h: *mut mlx_array,
        values_h: *mut mlx_array,
        key_scales_h: *mut mlx_array,
        value_scales_h: *mut mlx_array,
        slots_h: *mut mlx_array,
        heads: i32,
        dim: i32,
        block_size: i32,
        out_keys: *mut *mut mlx_array,
        out_values: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_gather_window_cuda(
        keys_h: *mut mlx_array,
        values_h: *mut mlx_array,
        key_scales_h: *mut mlx_array,
        value_scales_h: *mut mlx_array,
        table_h: *mut mlx_array,
        tokens_h: *mut mlx_array,
        fresh_k_h: *mut mlx_array,
        fresh_v_h: *mut mlx_array,
        base: i32,
        block_size: i32,
        out_keys: *mut *mut mlx_array,
        out_values: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_paged_kv_compact_rows_cuda(
        k_pool_h: *mut mlx_array,
        v_pool_h: *mut mlx_array,
        k_scales_h: *mut mlx_array,
        v_scales_h: *mut mlx_array,
        src_slots_h: *mut mlx_array,
        dst_slots_h: *mut mlx_array,
        keep: i32,
        out_k_pool: *mut *mut mlx_array,
        out_v_pool: *mut *mut mlx_array,
        out_k_scales: *mut *mut mlx_array,
        out_v_scales: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_paged_kv_compact_rows_batch_cuda(
        k_pool: *mut mlx_array,
        v_pool: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        src_slots: *mut mlx_array,
        dst_slots: *mut mlx_array,
        lane_offsets: *const i32,
        num_lanes: i32,
        out_k_pool: *mut *mut mlx_array,
        out_v_pool: *mut *mut mlx_array,
        out_k_scales: *mut *mut mlx_array,
        out_v_scales: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_build_archive_gather_idx_cuda(
        block_ids: *mut mlx_array,
        num_selected: *mut mlx_array,
        row_is_dense: *mut mlx_array,
        row_idx: i32,
        archive_start: i64,
        archive_end: i64,
        archive_cap: i64,
        window_rows: i32,
        max_blocks: i32,
        min_blocks: i32,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_ssd_kv_index_select_cuda(
        iq_h: *mut mlx_array,
        iw_h: *mut mlx_array,
        index_pool_h: *mut mlx_array,
        resident_bits_h: *mut mlx_array,
        base_pos: i32,
        num_index_blocks: i32,
        top_k_blocks: i32,
        idx_fp8: bool,
        residency_bonus: f32,
        out_sel_a: *mut *mut mlx_array,
        out_sel_b: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_ssd_kv_prefill_cuda(
        q_h: *mut mlx_array,
        iq_h: *mut mlx_array,
        iw_h: *mut mlx_array,
        k_pool_h: *mut mlx_array,
        v_pool_h: *mut mlx_array,
        k_scales_h: *mut mlx_array,
        v_scales_h: *mut mlx_array,
        index_pool_h: *mut mlx_array,
        block_table_h: *mut mlx_array,
        preselected_block_ids_h: *mut mlx_array,
        sel_row_offset: i32,
        base_pos: i32,
        num_index_blocks: i32,
        scale: f32,
        top_k_blocks: i32,
        qg_h: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_qwen4_ssd_kv_attention_batch_cuda(
        q_h: *mut mlx_array,
        iq_h: *mut mlx_array,
        iw_h: *mut mlx_array,
        k_pool_h: *mut mlx_array,
        v_pool_h: *mut mlx_array,
        k_scales_h: *mut mlx_array,
        v_scales_h: *mut mlx_array,
        index_pool_h: *mut mlx_array,
        block_table_h: *mut mlx_array,
        query_ends_h: *mut mlx_array,
        preselected_block_ids_h: *mut mlx_array,
        resident_bits_h: *mut mlx_array,
        num_index_blocks: i32,
        scale: f32,
        top_k_blocks: i32,
        residency_bonus: f32,
        out_attn: *mut *mut mlx_array,
        out_sel_next: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_gdn_verify_batch_cuda(
        qkv_h: *mut mlx_array,
        z_h: *mut mlx_array,
        a_h: *mut mlx_array,
        b_h: *mut mlx_array,
        conv_w_h: *mut mlx_array,
        scale_h: *mut mlx_array,
        dt_h: *mut mlx_array,
        norm_w_h: *mut mlx_array,
        state_in_h: *mut mlx_array,
        conv_in_h: *mut mlx_array,
        prev_qkv_h: *mut mlx_array,
        prev_k_h: *mut mlx_array,
        prev_v_h: *mut mlx_array,
        prev_g_h: *mut mlx_array,
        prev_beta_h: *mut mlx_array,
        row_offsets_h: *mut mlx_array,
        prev_row_offsets_h: *mut mlx_array,
        prev_keep_h: *mut mlx_array,
        eps: f64,
        tiled_heads: bool,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_gdn_verify_batch_lanes_cuda(
        qkv_h: *mut mlx_array,
        z_h: *mut mlx_array,
        a_h: *mut mlx_array,
        b_h: *mut mlx_array,
        conv_w_h: *mut mlx_array,
        scale_h: *mut mlx_array,
        dt_h: *mut mlx_array,
        norm_w_h: *mut mlx_array,
        state_ins_h: *const *const mlx_array,
        num_lanes: i32,
        conv_in_h: *mut mlx_array,
        prev_qkv_h: *mut mlx_array,
        prev_k_h: *mut mlx_array,
        prev_v_h: *mut mlx_array,
        prev_g_h: *mut mlx_array,
        prev_beta_h: *mut mlx_array,
        row_offsets_h: *mut mlx_array,
        prev_row_offsets_h: *mut mlx_array,
        prev_keep_h: *mut mlx_array,
        active_prev_mask: u32,
        eps: f64,
        tiled_heads: bool,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_gdn_verify_batch_direct_lanes_cuda(
        qkv_h: *mut mlx_array,
        z_h: *mut mlx_array,
        a_h: *mut mlx_array,
        b_h: *mut mlx_array,
        conv_w_h: *mut mlx_array,
        scale_h: *mut mlx_array,
        dt_h: *mut mlx_array,
        norm_w_h: *mut mlx_array,
        state_ins_h: *const *const mlx_array,
        num_lanes: i32,
        conv_in_h: *mut mlx_array,
        row_offsets_h: *mut mlx_array,
        inplace_state_mask: u32,
        eps: f64,
        tiled_heads: bool,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_gdn_tree_batch_lanes_cuda(
        qkv_h: *mut mlx_array,
        z_h: *mut mlx_array,
        a_h: *mut mlx_array,
        b_h: *mut mlx_array,
        conv_w_h: *mut mlx_array,
        scale_h: *mut mlx_array,
        dt_h: *mut mlx_array,
        norm_w_h: *mut mlx_array,
        row_offsets_h: *mut mlx_array,
        conv_taps_h: *mut mlx_array,
        parent_h: *mut mlx_array,
        prev_keep_h: *mut mlx_array,
        prev_indices_h: *mut mlx_array,
        state_ins_h: *const *const mlx_array,
        conv_ins_h: *const *const mlx_array,
        prev_qkvs_h: *const *const mlx_array,
        prev_ks_h: *const *const mlx_array,
        prev_vs_h: *const *const mlx_array,
        prev_gs_h: *const *const mlx_array,
        prev_betas_h: *const *const mlx_array,
        num_lanes: i32,
        active_prev_mask: u32,
        active_prev_conv_mask: u32,
        inplace_state_mask: u32,
        eps: f64,
        tiled_heads: bool,
        sigmoid_gate: bool,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_qwen4_gdn_replay_settle_cuda(
        state_in_h: *mut mlx_array,
        conv_in_h: *mut mlx_array,
        prev_qkv_h: *mut mlx_array,
        prev_k_h: *mut mlx_array,
        prev_v_h: *mut mlx_array,
        prev_g_h: *mut mlx_array,
        prev_beta_h: *mut mlx_array,
        prev_row_offsets_h: *mut mlx_array,
        prev_keep_h: *mut mlx_array,
        tiled_heads: bool,
        outputs: *mut *mut mlx_array,
    ) -> bool;

    /// CUDA Sym8 (optional Rademacher signs + FWHT-1024) + per-token symmetric INT8 quantization.
    /// `signs` may be null (skips FWHT-1024). Outputs `int8 [..., K]` and `f32 [...]`.
    pub fn mlx_cuda_sym8_hadamard_quant(
        x: *mut mlx_array,
        signs: *mut mlx_array,
        out_xq: *mut *mut mlx_array,
        out_sx: *mut *mut mlx_array,
    ) -> bool;

    /// CUDA fused SwiGLU + optional Rademacher signs + FWHT-1024 + per-token INT8 quantization.
    /// `gate_up` has shape `[..., 2*K]` (`[gate, up]`). `signs` may be null.
    pub fn mlx_cuda_sym8_swiglu_hadamard_quant(
        gate_up: *mut mlx_array,
        signs: *mut mlx_array,
        out_xq: *mut *mut mlx_array,
        out_sx: *mut *mut mlx_array,
    ) -> bool;

    /// CUDA Sym8 IMMA GEMM (`int8 [..., K] x int8 [N, K]^T -> bfloat16 [..., N]`)
    /// with fused FP32 per-token (`s_x`) and per-channel (`s_w`) rescale epilogue.
    pub fn mlx_cuda_sym8_imma_gemm(
        x_i8: *mut mlx_array,
        w_i8: *mut mlx_array,
        s_x: *mut mlx_array,
        s_w: *mut mlx_array,
    ) -> *mut mlx_array;

    /// CUDA bit-exact FP32 weight quantizer: packed affine Q8 (`uint32 [N, K/4]`,
    /// `f16/bf16/f32 [N, K/32]` scales and optional biases) + optional `f32 [K]` signs
    /// & FWHT-1024 -> `int8 [N, K]` and `f32 [N]`.
    pub fn mlx_cuda_sym8_quantize_weight_q8(
        w_u32: *mut mlx_array,
        w_scales: *mut mlx_array,
        w_biases: *mut mlx_array,
        signs: *mut mlx_array,
        out_q: *mut *mut mlx_array,
        out_s: *mut *mut mlx_array,
    ) -> bool;

    /// CUDA bit-exact FP32 weight quantizer: packed K-quant (`Q4_K` or `Q6_K`,
    /// `RowMajor` or `Tiled64`) + optional `f32 [K]` signs & FWHT-1024 ->
    /// `int8 [N, K]` and `f32 [N]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_sym8_quantize_weight_kquant_cuda(
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        is_q6k: bool,
        tiled: bool,
        signs: *mut mlx_array,
        out_q: *mut *mut mlx_array,
        out_s: *mut *mut mlx_array,
    ) -> bool;

    /// CUDA bit-exact FP32 weight quantizer: dense `bf16/f16/f32 [N, K]` + optional
    /// `f32 [K]` signs & FWHT-1024 -> `int8 [N, K]` and `f32 [N]`.
    pub fn mlx_cuda_sym8_quantize_weight_dense(
        w: *mut mlx_array,
        signs: *mut mlx_array,
        out_q: *mut *mut mlx_array,
        out_s: *mut *mut mlx_array,
    ) -> bool;

    /// CUDA fused `(optional residual add) + RMSNorm + optional Hadamard-1024 + per-token INT8 quant`.
    /// - `h`: `bfloat16 [..., H]` (`16 <= H <= 8192`, `H % 16 == 0`; `H % 1024 == 0` when `signs` non-null).
    /// - `delta`: nullable `bfloat16` same shape as `h`; populates `out_h` iff non-null.
    /// - `w_norm`: `bfloat16 [H]` (`Native` policy) or `float32 [H]` (`PreciseF32` policy).
    /// - `signs`: nullable `float32 [H]`.
    /// - `write_normed`: populates `out_normed` (`bfloat16 [..., H]`) iff `true`.
    /// - `out_xq`: `int8 [..., H]`, `out_sx`: `float32 [...]`.
    pub fn mlx_cuda_sym8_add_rmsnorm_hadamard_quant(
        h: *mut mlx_array,
        delta: *mut mlx_array,
        w_norm: *mut mlx_array,
        signs: *mut mlx_array,
        eps: f32,
        write_normed: bool,
        out_h: *mut *mut mlx_array,
        out_normed: *mut *mut mlx_array,
        out_xq: *mut *mut mlx_array,
        out_sx: *mut *mut mlx_array,
    ) -> bool;

    // =========================================================================
    // Inkling-2-Mini CUDA primitives (`cuda/inkling2/{ops,sdpa,moe}.cpp`).
    // All return null/false on non-CUDA builds or off-contract inputs.
    // =========================================================================

    /// Block AttnRes over `n_sources` in `1..=8` `[T, D]` BF16/FP32 sources with
    /// FP32 `queries [Q, D]` and optional fused sublayer RMSNorm (`norm_weights`
    /// FP32 `[D]` or `[1|Q, D]`). Returns FP32 (no norm) or BF16 (with norm),
    /// shaped `[T, D]` when `Q == 1 && squeeze_q1` else `[Q, T, D]`.
    pub fn mlx_inkling2_block_attn_res_norm_cuda(
        sources: *const *mut mlx_array,
        n_sources: usize,
        queries: *mut mlx_array,
        norm_weights: *mut mlx_array,
        eps: f32,
        squeeze_q1: bool,
    ) -> *mut mlx_array;

    /// Fused rank-64 LoopController + sublayer RMSNorm (`g_count` in `{1, 3}`).
    /// Returns BF16 `[T, D]` when `g_count == 1 && squeeze_g1` else `[G, T, D]`.
    pub fn mlx_inkling2_loop_ctrl_norm_cuda(
        dest: *mut mlx_array,
        msg: *mut mlx_array,
        down_w: *mut mlx_array,
        gain_forget_w: *mut mlx_array,
        norm_w: *mut mlx_array,
        eps: f32,
        g_count: i32,
        squeeze_g1: bool,
    ) -> *mut mlx_array;

    /// Prefill LoopController stage 1: fused weightless RMSNorm + concat
    /// `[rms_norm(dest, eps), rms_norm(msg, eps)]` -> `[T, 2*D]` (`g_count == 1`) or
    /// `[3, T, 2*D]` (`g_count == 3`) in BF16 (`out_is_bf16 != 0`) or FP32.
    pub fn mlx_inkling2_loop_pair_rms_norm_cuda(
        dest: *mut mlx_array,
        msg: *mut mlx_array,
        g_count: i32,
        eps: f32,
        out_is_bf16: i32,
    ) -> *mut mlx_array;

    /// Prefill LoopController stage 3: fused `(1 - tanh(forget)) * dest + tanh(gain) * msg`
    /// + sublayer RMSNorm -> `[T, D]` (`g_count == 1`) or `[3, T, D]` (`g_count == 3`) BF16.
    pub fn mlx_inkling2_loop_blend_rms_norm_cuda(
        dest: *mut mlx_array,
        msg: *mut mlx_array,
        gf: *mut mlx_array,
        norm_w: *mut mlx_array,
        g_count: i32,
        eps: f32,
    ) -> *mut mlx_array;

    /// Prefill LoopController fused stage 2b+3: Tensor Core `h @ gf_w.T` +
    /// `(1 - tanh(forget)) * dest + tanh(gain) * msg` + sublayer RMSNorm ->
    /// `[T, D]` (`g_count == 1`) or `[3, T, D]` (`g_count == 3`) BF16.
    pub fn mlx_inkling2_loop_up_blend_rms_norm_cuda(
        dest: *mut mlx_array,
        msg: *mut mlx_array,
        h: *mut mlx_array,
        gf_w: *mut mlx_array,
        norm_w: *mut mlx_array,
        g_count: i32,
        eps: f32,
    ) -> *mut mlx_array;

    /// Fused Q/R L2-clip + K/V ShortConv (static SWA or dynamic Global, linear
    /// or tree `conv_taps`) + K L2-clip + V RMSNorm + Global `tau(p)` + in-place
    /// BF16/INT8 KV cache store (linear flat or circular SWA ring).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_kv_conv_prep_store_cuda(
        q_raw: *mut mlx_array,
        r_raw: *mut mlx_array,
        k_raw: *mut mlx_array,
        v_raw: *mut mlx_array,
        q_clip: *mut mlx_array,
        rel_clip: *mut mlx_array,
        k_conv_w: *mut mlx_array,
        v_conv_w: *mut mlx_array,
        dyn_k: *mut mlx_array,
        dyn_v: *mut mlx_array,
        k_hist_in: *mut mlx_array,
        v_hist_in: *mut mlx_array,
        kv_k_cache: *mut mlx_array,
        kv_v_cache: *mut mlx_array,
        kv_k_scales: *mut mlx_array,
        kv_v_scales: *mut mlx_array,
        conv_taps: *mut mlx_array,
        depths: *mut mlx_array,
        start_pos: i32,
        write_offset: i32,
        ring_cap: i32,
        is_global: bool,
        log_n_floor: f32,
        log_alpha: f32,
        update_hist: bool,
        out_q: *mut *mut mlx_array,
        out_r: *mut *mut mlx_array,
        out_k_hist: *mut *mut mlx_array,
        out_v_hist: *mut *mut mlx_array,
        out_kv_k_alias: *mut *mut mlx_array,
        out_kv_v_alias: *mut *mut mlx_array,
        out_ks_alias: *mut *mut mlx_array,
        out_vs_alias: *mut *mut mlx_array,
    ) -> bool;

    /// Static ShortConv `k=4` + optional FP32/BF16 residual add (linear or tree
    /// `conv_taps`) + optional rolling `[3, C]` history update.
    pub fn mlx_inkling2_sconv_k4_residual_cuda(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        hist_in: *mut mlx_array,
        residual: *mut mlx_array,
        conv_taps: *mut mlx_array,
        update_hist: bool,
        out_y: *mut *mut mlx_array,
        out_hist: *mut *mut mlx_array,
    ) -> bool;

    /// Fused SymQ8 / AffineQ8 / BF16 LM head + softcap (`M in 1..=16`,
    /// `unpadded_vocab <= V_pad`). `out_mode`: `0 = FP32 [M, V]`,
    /// `1 = Int32 [M]` greedy argmax, `2 = BF16 [M, V]`.
    pub fn mlx_inkling2_lm_head_softcap_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        unpadded_vocab: i32,
        softcap: f32,
        out_mode: i32,
    ) -> *mut mlx_array;

    /// Inkling-2-Mini Flash-Decoding Split-K Tensor Core SDPA (`T in 1..=16`,
    /// `D = 128`, relative bias `R @ W_rel^T`, fused gate + sink epilogue,
    /// BF16 or INT8 KV, linear or circular ring, causal or speculative tree).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_sdpa_few_cuda(
        q: *mut mlx_array,
        r: *mut mlx_array,
        k_cache: *mut mlx_array,
        v_cache: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        rel_bias_w: *mut mlx_array,
        gate: *mut mlx_array,
        sink: *mut mlx_array,
        tree_depths: *mut mlx_array,
        tree_mask: *mut mlx_array,
        start_pos: i32,
        cache_len: i32,
        kv_start_pos: i32,
        kv_phys_base: i32,
        write_offset: i32,
        ring_cap: i32,
        is_local: bool,
        sliding_window: i32,
    ) -> *mut mlx_array;

    /// Inkling-2-Mini FlashAttention Prefill Tensor Core SDPA (`T >= 1`,
    /// `D = 128`, relative bias `R @ W_rel^T`, fused gate + sink epilogue,
    /// BF16 or INT8 KV, linear or circular ring, causal or SWA).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_sdpa_prefill_cuda(
        q: *mut mlx_array,
        r: *mut mlx_array,
        k_cache: *mut mlx_array,
        v_cache: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        rel_bias_w: *mut mlx_array,
        gate: *mut mlx_array,
        sink: *mut mlx_array,
        start_pos: i32,
        cache_len: i32,
        kv_start_pos: i32,
        kv_phys_base: i32,
        write_offset: i32,
        ring_cap: i32,
        is_local: bool,
        sliding_window: i32,
    ) -> *mut mlx_array;

    /// Inkling-2-Mini fused MoE (`E=128, top_k=8, H=2304, I=1152`): router GEMV/GEMM,
    /// top-8 routing, grouped gate/up/SiTU(4,25), grouped down, combine, and optional
    /// fused post ShortConv `k=4` (linear or tree) with residual and tape outputs.
    ///
    /// Modes: `0=NVFP4, 1=SymQ8, 2=AffineQ8, 3=Q5_K (gate_up only), 4=MXFP8`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_moe_forward_cuda(
        x: *mut mlx_array,
        router_w: *mut mlx_array,
        router_bias: *mut mlx_array,
        gu_w: *mut mlx_array,
        gu_scales: *mut mlx_array,
        gu_biases: *mut mlx_array,
        gu_outer_scale: *mut mlx_array,
        gu_mode: i32,
        gu_interleaved: bool,
        dn_w: *mut mlx_array,
        dn_scales: *mut mlx_array,
        dn_biases: *mut mlx_array,
        dn_outer_scale: *mut mlx_array,
        dn_mode: i32,
        route_scale: f32,
        post_conv_w: *mut mlx_array,
        hist_in: *mut mlx_array,
        residual: *mut mlx_array,
        conv_taps: *mut mlx_array,
        update_hist: bool,
        emit_pre_conv: bool,
        out_y: *mut *mut mlx_array,
        out_hist: *mut *mut mlx_array,
        out_pre_conv: *mut *mut mlx_array,
    ) -> bool;

    /// Inkling-2-Mini ragged + tree fused MoE (`M <= 32`, `num_seqs in 1..=4`):
    /// identical to `mlx_inkling2_moe_forward_cuda` except `post_conv_hists`
    /// (`num_seqs` `[3, 2304]` handles when `!packed_hist`, or 1 `[num_seqs, 3, 2304]`
    /// handle when `packed_hist`), `cu_seqlens`, and optional `tree_rows` (`[M, 2]` Uint32).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_inkling2_moe_forward_ragged_cuda(
        x: *mut mlx_array,
        router_w: *mut mlx_array,
        router_bias: *mut mlx_array,
        gu_w: *mut mlx_array,
        gu_scales: *mut mlx_array,
        gu_biases: *mut mlx_array,
        gu_outer_scale: *mut mlx_array,
        gu_mode: i32,
        gu_interleaved: bool,
        dn_w: *mut mlx_array,
        dn_scales: *mut mlx_array,
        dn_biases: *mut mlx_array,
        dn_outer_scale: *mut mlx_array,
        dn_mode: i32,
        route_scale: f32,
        post_conv_w: *mut mlx_array,
        post_conv_hists: *const *mut mlx_array,
        num_seqs: u32,
        packed_hist: bool,
        cu_seqlens: *mut mlx_array,
        tree_rows: *mut mlx_array,
        residual: *mut mlx_array,
        conv_taps: *mut mlx_array,
        update_hist: bool,
        emit_pre_conv: bool,
        out_y: *mut *mut mlx_array,
        out_hist: *mut *mut mlx_array,
        out_pre_conv: *mut *mut mlx_array,
    ) -> bool;

    /// High-occupancy small-N BF16 projection (`N in 1..=128`, `M in 1..=16`, `K % 8 == 0`,
    /// `K >= 8`): 1 CTA per output row with cache-streaming 128-bit weight loads and exact FP32
    /// accumulation (`sink_proj [24, 2304]`, Global `{k,v}_conv_proj [32, 2304]`).
    pub fn mlx_inkling2_small_bf16_proj_cuda(
        x: *mut mlx_array,
        weight: *mut mlx_array,
    ) -> *mut mlx_array;

    /// Batched ShortConv rollback tape commit (1 launch for `<= 96` streams, up to `128` streams):
    /// reads strided `rows_in[s]` (`[T, C]` BF16) and `hists_in[s]` (`[3, C]` BF16) and writes
    /// contiguous `[3, C]` BF16 outputs into `hists_out[s]`.
    pub fn mlx_inkling2_commit_short_conv_tapes_cuda(
        hists_in: *const *mut mlx_array,
        rows_in: *const *mut mlx_array,
        n_streams: usize,
        accepted_nodes: *mut mlx_array,
        contiguous_keep: i32,
        hists_out: *mut *mut mlx_array,
    ) -> bool;

    /// Fused token embedding lookup + precise FP32 RMSNorm -> BF16.
    /// - Dense BF16: `scales = null`, `biases = null`
    /// - Symmetric Q8_0 (`bits=8, group_size=32`): `scales != null`, `biases = null`
    /// - Affine Q8_0 (`bits=8, group_size=32`): `scales != null`, `biases != null`
    pub fn mlx_inkling2_embed_rmsnorm_cuda(
        token_ids: *mut mlx_array,
        weight: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        norm_weight: *mut mlx_array,
        eps: f32,
    ) -> *mut mlx_array;

    /// Batched race-free in-place KV cache compaction across up to 192 non-overlapping caches
    /// (mixed BF16/F16/INT8/F32, 4D `[1, H_kv, cap, D]` or 3D `[1, H_kv, cap]`, 1 launch per
    /// `<= 96` caches). Outputs are graph-dependency aliases of `caches[0..n_caches]`.
    pub fn mlx_inkling2_compact_kv_batch_cuda(
        caches: *const *mut mlx_array,
        n_caches: usize,
        write_offsets: *const i32,
        accepted_nodes: *mut mlx_array,
        caches_out: *mut *mut mlx_array,
    ) -> bool;
}

unsafe extern "C" {
    // Null unless the array is available and already waited on; never waits
    // and never throws.
    pub fn mlx_array_data_ptr(handle: *mut mlx_array) -> *const std::ffi::c_void;
    // Opaque allocator buffer handle (`buffer().ptr()`) without migrating CUDA
    // device memory to host/managed memory.
    pub fn mlx_array_buffer_ptr(handle: *mut mlx_array) -> *const std::ffi::c_void;
}

unsafe extern "C" {
    // Hy4-flash CUDA kernels (crates/mlx-sys/src/cuda/hy4/{nvfp4,moe,hc_engram,mla,indexer}.cpp).
    // All return nullptr / false on non-CUDA builds (macOS / CPU).
    pub fn mlx_hy4_nvfp4_cuda_precompile_hot();

    pub fn mlx_hy4_nvfp4_swizzle_scales_cuda(scales: *mut mlx_array) -> *mut mlx_array;

    pub fn mlx_hy4_nvfp4_few_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        mode: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_nvfp4_few_scaled_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        outer_scale_opt: *mut mlx_array,
        seg_scales_opt: *mut mlx_array,
        seg_ends_opt: *mut mlx_array,
        mode: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_nvfp4_prefill_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        swizzled_scales_opt: *mut mlx_array,
        mode: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_nvfp4_prefill_scaled_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        swizzled_scales_opt: *mut mlx_array,
        outer_scale_opt: *mut mlx_array,
        seg_scales_opt: *mut mlx_array,
        seg_ends_opt: *mut mlx_array,
        mode: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_nvfp4_matmul_swiglu_stacked_cuda(
        x: *mut mlx_array,
        gu_w: *mut mlx_array,
        gu_s: *mut mlx_array,
        outer_scales_opt: *mut mlx_array,
        mode: i32,
    ) -> *mut mlx_array;

    pub fn mlx_mxfp8_few_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_mxfp8_prefill_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        swizzled_scales_opt: *mut mlx_array,
        mode: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_lm_head_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales_opt: *mut mlx_array,
        weight_mode: i32,
        out_mode: i32,
        out_a: *mut *mut mlx_array,
        out_b: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_hy4_lm_head_scaled_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales_opt: *mut mlx_array,
        outer_scale_opt: *mut mlx_array,
        softcap: f32,
        weight_mode: i32,
        out_mode: i32,
        out_a: *mut *mut mlx_array,
        out_b: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_hy4_grouped_q8_cuda(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        gate_opt: *mut mlx_array,
        n_heads: i32,
        in_dim: i32,
        out_dim: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_moe_router_topk_cuda(
        x_h: *mut mlx_array,
        router_w_h: *mut mlx_array,
        exp_probs_b_opt_h: *mut mlx_array,
        top_k: i32,
        route_scale: f32,
        norm_topk: bool,
        out_ids: *mut *mut mlx_array,
        out_weights: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_hy4_moe_routed_few_cuda(
        z_h: *mut mlx_array,
        topk_ids_h: *mut mlx_array,
        topk_weights_h: *mut mlx_array,
        gate_w_h: *mut mlx_array,
        gate_s_h: *mut mlx_array,
        up_w_h: *mut mlx_array,
        up_s_h: *mut mlx_array,
        down_w_h: *mut mlx_array,
        down_s_h: *mut mlx_array,
        mode: i32,
        swiglu_limit: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_moe_routed_prefill_cuda(
        z_h: *mut mlx_array,
        topk_ids_h: *mut mlx_array,
        topk_weights_h: *mut mlx_array,
        gate_w_h: *mut mlx_array,
        gate_s_h: *mut mlx_array,
        up_w_h: *mut mlx_array,
        up_s_h: *mut mlx_array,
        down_w_h: *mut mlx_array,
        down_s_h: *mut mlx_array,
        mode: i32,
        swiglu_limit: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_hc_pre_cuda(
        x_h: *mut mlx_array,
        w_fn_h: *mut mlx_array,
        s_fn_h: *mut mlx_array,
        scale_h: *mut mlx_array,
        base_h: *mut mlx_array,
        norm_w_h: *mut mlx_array,
        fn_mode: i32,
        norm_eps: f32,
        hc_eps: f32,
        hc_mag: f32,
        head_only: bool,
        out_h: *mut *mut mlx_array,
        out_post: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_hy4_hc_head_cuda(
        x_h: *mut mlx_array,
        w_fn_h: *mut mlx_array,
        s_fn_h: *mut mlx_array,
        scale_h: *mut mlx_array,
        base_h: *mut mlx_array,
        output_norm_h: *mut mlx_array,
        fn_mode: i32,
        norm_eps: f32,
        hc_eps: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_hc_post_cuda(
        x_h: *mut mlx_array,
        y_h: *mut mlx_array,
        post_h: *mut mlx_array,
        post_norm_w_h: *mut mlx_array,
        norm_eps: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_hc_post_pre_cuda(
        x_h: *mut mlx_array,
        y_h: *mut mlx_array,
        prev_post_h: *mut mlx_array,
        prev_post_norm_w_h: *mut mlx_array,
        w_fn_h: *mut mlx_array,
        s_fn_h: *mut mlx_array,
        scale_h: *mut mlx_array,
        base_h: *mut mlx_array,
        next_norm_w_h: *mut mlx_array,
        fn_mode: i32,
        norm_eps: f32,
        hc_eps: f32,
        hc_mag: f32,
        out_x: *mut *mut mlx_array,
        out_h: *mut *mut mlx_array,
        out_post: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_hy4_engram_lookup_norm_cuda(
        raw_rows_h: *mut mlx_array,
        lookup_norm_h: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_engram_gate_add_cuda(
        x_h: *mut mlx_array,
        kv_h: *mut mlx_array,
        kv_b_h: *mut mlx_array,
        gate_w_h: *mut mlx_array,
        pre_gamma_h: *mut mlx_array,
        hc_scale_h: *mut mlx_array,
        keep_mask_h: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_mtp_eh_norm_concat_cuda(
        emb_h: *mut mlx_array,
        hidden_h: *mut mlx_array,
        enorm_h: *mut mlx_array,
        hnorm_h: *mut mlx_array,
        norm_eps: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_ring_write_cuda(
        buf_h: *mut mlx_array,
        rows_h: *mut mlx_array,
        start_pos: i64,
        ring_cap: i32,
        force_in_place: bool,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_mla_prep_kv_store_cuda(
        q_a_opt_h: *mut mlx_array,
        kv_a_h: *mut mlx_array,
        q_a_norm_opt_h: *mut mlx_array,
        kv_a_norm_h: *mut mlx_array,
        inv_freq_h: *mut mlx_array,
        kv_buf_h: *mut mlx_array,
        slot_start: i64,
        rope_start: i64,
        ring_cap: i32,
        norm_eps: f32,
        out_qr: *mut *mut mlx_array,
        out_kv_buf: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_hy4_mla_prep_kv_store_paged_cuda(
        q_a_opt_h: *mut mlx_array,
        kv_a_h: *mut mlx_array,
        q_a_norm_opt_h: *mut mlx_array,
        kv_a_norm_h: *mut mlx_array,
        inv_freq_h: *mut mlx_array,
        k_pool_h: *mut mlx_array,
        v_pool_h: *mut mlx_array,
        slot_mapping_h: *mut mlx_array,
        rope_pos_h: *mut mlx_array,
        norm_eps: f32,
        out_qr: *mut *mut mlx_array,
        out_k_pool: *mut *mut mlx_array,
        out_v_pool: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_hy4_rope_norm_q_cuda(
        q_abs_h: *mut mlx_array,
        q_raw_h: *mut mlx_array,
        inv_freq_h: *mut mlx_array,
        rope_start: i64,
        nope_dim: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_rope_norm_q_pos_cuda(
        q_abs_h: *mut mlx_array,
        q_raw_h: *mut mlx_array,
        inv_freq_h: *mut mlx_array,
        rope_pos_h: *mut mlx_array,
        nope_dim: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_mla_sdpa_cuda(
        q_h: *mut mlx_array,
        kv_buf_h: *mut mlx_array,
        sinks_h: *mut mlx_array,
        idx_opt_h: *mut mlx_array,
        slot_start: i64,
        total_len: i32,
        ring_cap: i32,
        window: i32,
        scale: f32,
        kv_lora: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_mla_sdpa_paged_cuda(
        q_h: *mut mlx_array,
        k0_pool_h: *mut mlx_array,
        k1_pool_h: *mut mlx_array,
        sinks_h: *mut mlx_array,
        slots_h: *mut mlx_array,
        scale: f32,
        kv_lora: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_dfly2_mla_prep_q_kv_cuda(
        q_a_kv_h: *mut mlx_array,
        q_a_norm_h: *mut mlx_array,
        kv_a_norm_h: *mut mlx_array,
        inv_freq_h: *mut mlx_array,
        rope_pos_h: *mut mlx_array,
        q_lora: i32,
        kv_lora: i32,
        rope_dim: i32,
        eps: f32,
        out_qr: *mut *mut mlx_array,
        out_blk_kv: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_hy4_dfly2_mla_attn_cuda(
        q_h: *mut mlx_array,
        k_pool_h: *mut mlx_array,
        v_pool_h: *mut mlx_array,
        idx_h: *mut mlx_array,
        blk_kv_h: *mut mlx_array,
        sink_h: *mut mlx_array,
        n_lanes: i32,
        block_size: i32,
        is_split: i32,
        causal_block: i32,
        scale: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_dfly2_acorr_attend_cuda(
        q_h: *mut mlx_array,
        k_pool_h: *mut mlx_array,
        v_pool_h: *mut mlx_array,
        idx_h: *mut mlx_array,
        blk_kv_h: *mut mlx_array,
        gate_lin_h: *mut mlx_array,
        gate_bias_h: *mut mlx_array,
        rel_bias_h: *mut mlx_array,
        ctx_sink_h: *mut mlx_array,
        blk_sink_h: *mut mlx_array,
        n_lanes: i32,
        s_len: i32,
        is_split: i32,
        scale: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_kpool_compress_cuda(
        tok_k_h: *mut mlx_array,
        w_val_h: *mut mlx_array,
        w_gate_h: *mut mlx_array,
        ape_h: *mut mlx_array,
        comp_norm_h: *mut mlx_array,
        inv_freq_h: *mut mlx_array,
        pooled_buf_h: *mut mlx_array,
        start_group: i64,
        kpool: i32,
        norm_eps: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_kpool_compress_paged_cuda(
        tok_k_h: *mut mlx_array,
        w_val_h: *mut mlx_array,
        w_gate_h: *mut mlx_array,
        ape_h: *mut mlx_array,
        comp_norm_h: *mut mlx_array,
        inv_freq_h: *mut mlx_array,
        index_pool_h: *mut mlx_array,
        dst_slots_h: *mut mlx_array,
        start_group: i64,
        rope_delta: i64,
        kpool: i32,
        norm_eps: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_indexer_select_cuda(
        q_idx_raw_h: *mut mlx_array,
        w_proj_h: *mut mlx_array,
        pooled_buf_h: *mut mlx_array,
        inv_freq_h: *mut mlx_array,
        slot_start: i64,
        rope_start: i64,
        kpool: i32,
        top_k: i32,
        select_tail: bool,
        weight_scale: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_indexer_select_paged_cuda(
        q_idx_raw_h: *mut mlx_array,
        w_proj_h: *mut mlx_array,
        index_pool_h: *mut mlx_array,
        inv_freq_h: *mut mlx_array,
        page_table_h: *mut mlx_array,
        slot_start: i64,
        rope_start: i64,
        kpool: i32,
        top_k: i32,
        block_size: i32,
        select_tail: bool,
        weight_scale: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_indexer_select_paged_batch_cuda(
        q_idx_raw_h: *mut mlx_array,
        w_proj_h: *mut mlx_array,
        index_pool_h: *mut mlx_array,
        inv_freq_h: *mut mlx_array,
        page_tables_h: *mut mlx_array,
        lane_meta_h: *mut mlx_array,
        row_lane_h: *mut mlx_array,
        row_slot_h: *mut mlx_array,
        row_rope_h: *mut mlx_array,
        max_vis_all: i32,
        kpool: i32,
        top_k: i32,
        block_size: i32,
        select_tail: bool,
        weight_scale: f32,
    ) -> *mut mlx_array;
}

unsafe extern "C" {
    pub fn mlx_hy4_hc_mix_reduce(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scale: *mut mlx_array,
        base: *mut mlx_array,
        norm_eps: f32,
        hc_eps: f32,
        magnitude: f32,
        has_post: bool,
        out_h: *mut *mut mlx_array,
        out_post: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_hy4_hc_post_identity(
        y: *mut mlx_array,
        res: *mut mlx_array,
        post: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_hc_mix_reduce_norm(
        x: *mut mlx_array,
        weight: *mut mlx_array,
        scale: *mut mlx_array,
        base: *mut mlx_array,
        norm_w: *mut mlx_array,
        hc_norm_eps: f32,
        hc_eps: f32,
        magnitude: f32,
        out_norm_eps: f32,
        head_only: bool,
        out_h_norm: *mut *mut mlx_array,
        out_post: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_hy4_post_norm_hc_post(
        y: *mut mlx_array,
        res: *mut mlx_array,
        post: *mut mlx_array,
        post_norm_w: *mut mlx_array,
        post_eps: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_hc_bridge(
        y: *mut mlx_array,
        res: *mut mlx_array,
        post_prev: *mut mlx_array,
        post_norm_w: *mut mlx_array,
        next_weight: *mut mlx_array,
        next_scale: *mut mlx_array,
        next_base: *mut mlx_array,
        next_norm_w: *mut mlx_array,
        post_eps: f32,
        hc_norm_eps: f32,
        hc_eps: f32,
        magnitude: f32,
        next_eps: f32,
        skip_next_norm: bool,
        head_only: bool,
        out_x: *mut *mut mlx_array,
        out_h: *mut *mut mlx_array,
        out_post_next: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_hy4_bf16_lm_head(x: *mut mlx_array, w: *mut mlx_array) -> *mut mlx_array;

    pub fn mlx_hy4_bf16_lm_head_mmap(
        x: *mut mlx_array,
        w_buf: *mut mlx_array,
        byte_offset: u64,
        vocab: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_gguf_q8_0_embed_rows(
        ids: *mut mlx_array,
        buf: *mut mlx_array,
        byte_offset: u64,
        vocab: i32,
        dim: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_q8_dense_decode(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_affine4_dense_decode(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_q8_grouped_decode(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        gate: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_q8_dense_prefill(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        out_f16: bool,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_q8_dense_prefill_epilogue(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        aux: *mut mlx_array,
        epilogue: i32,
        out_f16: bool,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_q8_grouped_prefill(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        out_f16: bool,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_q8_grouped_prefill_gated(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        gate: *mut mlx_array,
        out_f16: bool,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_q8_dense_prefill_hilo(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        out_f16: bool,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_q8_grouped_prefill_hilo(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        out_f16: bool,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_q8_grouped_prefill_gated_hilo(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        gate: *mut mlx_array,
        out_f16: bool,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_kq_routed_decode(
        x: *mut mlx_array,
        slots: *mut mlx_array,
        weights: *mut mlx_array,
        wg: *mut mlx_array,
        sg: *mut mlx_array,
        bg: *mut mlx_array,
        wu: *mut mlx_array,
        su: *mut mlx_array,
        bu: *mut mlx_array,
        wd: *mut mlx_array,
        sd: *mut mlx_array,
        bd: *mut mlx_array,
        down_bits: i32,
        limit: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_kq_routed_subset(
        x: *mut mlx_array,
        row_ids: *mut mlx_array,
        slots: *mut mlx_array,
        weights: *mut mlx_array,
        wg: *mut mlx_array,
        sg: *mut mlx_array,
        bg: *mut mlx_array,
        wu: *mut mlx_array,
        su: *mut mlx_array,
        bu: *mut mlx_array,
        wd: *mut mlx_array,
        sd: *mut mlx_array,
        bd: *mut mlx_array,
        down_bits: i32,
        limit: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_mla_sink_attention(
        q: *mut mlx_array,
        k0: *mut mlx_array,
        k1: *mut mlx_array,
        idx: *mut mlx_array,
        sinks: *mut mlx_array,
        v_width: i32,
        scale: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_mla_prefill_nax(
        q: *mut mlx_array,
        q_pe: *mut mlx_array,
        k0: *mut mlx_array,
        k1: *mut mlx_array,
        idx: *mut mlx_array,
        sinks: *mut mlx_array,
        v_width: i32,
        scale: f32,
        out_f16: bool,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_mla_prefill_sliding_nax(
        q: *mut mlx_array,
        q_pe: *mut mlx_array,
        k: *mut mlx_array,
        sinks: *mut mlx_array,
        v_width: i32,
        scale: f32,
        start_pos: i32,
        is_ring: bool,
        ring_cap: i32,
        window_size: i32,
        first_key: i32,
        out_f16: bool,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_kq_prefill_indirect_gu(
        x: *mut mlx_array,
        token_rows: *mut mlx_array,
        tiles: *mut mlx_array,
        wg: *mut mlx_array,
        sg: *mut mlx_array,
        bg: *mut mlx_array,
        wu: *mut mlx_array,
        su: *mut mlx_array,
        bu: *mut mlx_array,
        limit: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_kq_prefill_indirect_down(
        hidden: *mut mlx_array,
        tiles: *mut mlx_array,
        wd: *mut mlx_array,
        sd: *mut mlx_array,
        bd: *mut mlx_array,
        down_bits: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_kq_sorted_combine(
        down: *mut mlx_array,
        weights: *mut mlx_array,
        inverse: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_router_mv(x: *mut mlx_array, w: *mut mlx_array) -> *mut mlx_array;

    pub fn mlx_hy4_q8_dual_down_add(
        routed_latent: *mut mlx_array,
        shared_gu: *mut mlx_array,
        w_up: *mut mlx_array,
        s_up: *mut mlx_array,
        w_sd: *mut mlx_array,
        s_sd: *mut mlx_array,
        limit: f32,
        force_decode: bool,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_q8_dual_down_prefill_hilo(
        routed_latent: *mut mlx_array,
        shared_gu: *mut mlx_array,
        w_up: *mut mlx_array,
        s_up: *mut mlx_array,
        w_sd: *mut mlx_array,
        s_sd: *mut mlx_array,
        limit: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_router_topk(
        logits: *mut mlx_array,
        bias: *mut mlx_array,
        scale: f32,
        eps: f32,
        k: i32,
        norm: bool,
        out_ids: *mut *mut mlx_array,
        out_weights: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_hy4_gguf_routed_decode(
        x: *mut mlx_array,
        slots: *mut mlx_array,
        weights: *mut mlx_array,
        gate_buf: *mut mlx_array,
        gate_off: u64,
        up_buf: *mut mlx_array,
        up_off: u64,
        down_buf: *mut mlx_array,
        down_off: u64,
        n_experts: i32,
        m: i32,
        h: i32,
        down_bits: i32,
        limit: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_affine4_routed_decode(
        x: *mut mlx_array,
        slots: *mut mlx_array,
        weights: *mut mlx_array,
        wg: *mut mlx_array,
        sg: *mut mlx_array,
        bg: *mut mlx_array,
        wu: *mut mlx_array,
        su: *mut mlx_array,
        bu: *mut mlx_array,
        wd: *mut mlx_array,
        sd: *mut mlx_array,
        bd: *mut mlx_array,
        limit: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_gguf_prefill_indirect_gu(
        x: *mut mlx_array,
        token_rows: *mut mlx_array,
        tiles: *mut mlx_array,
        gate_buf: *mut mlx_array,
        gate_off: u64,
        up_buf: *mut mlx_array,
        up_off: u64,
        n_experts: i32,
        m: i32,
        limit: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_gguf_prefill_indirect_down(
        hidden: *mut mlx_array,
        tiles: *mut mlx_array,
        down_buf: *mut mlx_array,
        down_off: u64,
        n_experts: i32,
        h: i32,
        down_bits: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_ring_write(
        buf: *mut mlx_array,
        src: *mut mlx_array,
        start_slot: i32,
        cap: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_indexer_score(
        q: *mut mlx_array,
        w: *mut mlx_array,
        k_pool: *mut mlx_array,
        page_ids: *mut mlx_array,
        visible_groups: *mut mlx_array,
        n_groups: i32,
        start_g: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_indexer_topk_cells(
        scores: *mut mlx_array,
        visible_groups: *mut mlx_array,
        tail_starts: *mut mlx_array,
        tail_lens: *mut mlx_array,
        page_ids: *mut mlx_array,
        n_top: i32,
        kpool: i32,
        kmax: i32,
        block_size: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_moe_prefill_sort_tiles(
        ids: *mut mlx_array,
        n_experts: i32,
        tile_m: i32,
        out_token_rows: *mut *mut mlx_array,
        out_tiles: *mut *mut mlx_array,
        out_inverse: *mut *mut mlx_array,
        out_sorted_slots: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_hy4_mla_prep_q_kv(
        all: *mut mlx_array,
        q_norm_w: *mut mlx_array,
        kv_norm_w: *mut mlx_array,
        pos: *mut mlx_array,
        inv_freq: *mut mlx_array,
        q_lora: i32,
        kv_lora: i32,
        rope_dim: i32,
        norm_eps: f32,
        out_f16: bool,
        split_out: bool,
        out_qr: *mut *mut mlx_array,
        out_kv0: *mut *mut mlx_array,
        out_kv1: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_hy4_q8_grouped_k192_rope(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        pos: *mut mlx_array,
        inv_freq: *mut mlx_array,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_kpool_compress(
        tail_buf: *mut mlx_array,
        tok: *mut mlx_array,
        w_val: *mut mlx_array,
        w_gate: *mut mlx_array,
        ape: *mut mlx_array,
        comp_norm: *mut mlx_array,
        inv_freq: *mut mlx_array,
        n_groups: i32,
        first_group: i32,
        open_len: i32,
        tail_start_slot: i32,
        tail_cap: i32,
        norm_eps: f32,
        out_dtype_code: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_partial_rope_tail(
        x: *mut mlx_array,
        pos: *mut mlx_array,
        inv_freq: *mut mlx_array,
        out_f16: bool,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_engram_norm_rows(
        rows: *mut mlx_array,
        lookup_norm: *mut mlx_array,
        eps: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_engram_gate_add(
        x: *mut mlx_array,
        kv_raw: *mut mlx_array,
        kv_b: *mut mlx_array,
        gate_w: *mut mlx_array,
        pre_gamma: *mut mlx_array,
        hc_scale: *mut mlx_array,
        keep_mask: *mut mlx_array,
        eps: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_f32_head_weights(
        x: *mut mlx_array,
        w: *mut mlx_array,
        scale: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_mtp_eh_norm_concat(
        e: *mut mlx_array,
        h: *mut mlx_array,
        enorm: *mut mlx_array,
        hnorm: *mut mlx_array,
        eps: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_post_norm_add_rms_norm(
        res: *mut mlx_array,
        y: *mut mlx_array,
        post_w: *mut mlx_array,
        next_w: *mut mlx_array,
        eps: f32,
        need_x_out: bool,
        out_x: *mut *mut mlx_array,
        out_h: *mut *mut mlx_array,
    ) -> bool;

    pub fn mlx_hy4_bf16_routed_decode(
        x: *mut mlx_array,
        slots: *mut mlx_array,
        weights: *mut mlx_array,
        wg: *mut mlx_array,
        wu: *mut mlx_array,
        wd: *mut mlx_array,
        limit: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_dfly2_mla_attention(
        q: *mut mlx_array,
        k0: *mut mlx_array,
        k1: *mut mlx_array,
        idx: *mut mlx_array,
        blk_kv: *mut mlx_array,
        sinks: *mut mlx_array,
        v_width: i32,
        scale: f32,
        causal: bool,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_indexer_score_decode_batched(
        q: *mut mlx_array,
        w: *mut mlx_array,
        k_pool: *mut mlx_array,
        page_table: *mut mlx_array,
        lane_meta: *mut mlx_array,
        n_g_max: i32,
        max_s_per_lane: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_indexer_topk_cells_batched(
        scores: *mut mlx_array,
        visible_groups: *mut mlx_array,
        tail_starts: *mut mlx_array,
        tail_lens: *mut mlx_array,
        page_table: *mut mlx_array,
        row_lane: *mut mlx_array,
        n_top: i32,
        kpool: i32,
        kmax: i32,
        block_size: i32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_dfly2_acorr_attend(
        query: *mut mlx_array,
        k0: *mut mlx_array,
        k1: *mut mlx_array,
        idx: *mut mlx_array,
        ctx_sinks: *mut mlx_array,
        block_kv: *mut mlx_array,
        gate_lin: *mut mlx_array,
        block_rel_bias: *mut mlx_array,
        block_gate_bias: *mut mlx_array,
        block_sink: *mut mlx_array,
        slot_idx: i32,
        scale: f32,
    ) -> *mut mlx_array;

    pub fn mlx_hy4_dfly2_acorr_block_merge(
        read_ctx: *mut mlx_array,
        query: *mut mlx_array,
        block_kv: *mut mlx_array,
        gate_lin: *mut mlx_array,
        block_rel_bias: *mut mlx_array,
        block_gate_bias: *mut mlx_array,
        block_sink: *mut mlx_array,
        slot_idx: i32,
        scale: f32,
    ) -> *mut mlx_array;
}

unsafe extern "C-unwind" {
    // Row-contiguous array over a fresh uninitialized allocator buffer
    // (`mlx_array_alloc.cpp`); `*out_data` receives its CPU-visible storage.
    // Null (and `*out_data` null) on a bad shape or dtype or allocator failure.
    pub fn mlx_array_alloc_uninit(
        shape: *const i64,
        ndim: usize,
        dtype: i32,
        out_data: *mut *mut std::ffi::c_void,
    ) -> *mut mlx_array;
    pub fn mlx_array_alloc_gpu_uninit(shape: *const i64, ndim: usize, dtype: i32)
    -> *mut mlx_array;
    pub fn mlx_array_alloc_gpu_uninit_batch(
        shapes: *const *const i64,
        ndims: *const usize,
        dtypes: *const i32,
        outputs: *mut *mut mlx_array,
        count: usize,
    ) -> usize;
    pub fn mlx_array_ensure_cuda_device(arr: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_ensure_cuda_device_batch(
        inputs: *const *mut mlx_array,
        outputs: *mut *mut mlx_array,
        count: usize,
    ) -> usize;
    pub fn mlx_array_cuda_host_bytes(arr: *mut mlx_array) -> usize;
    /// Allocate a CUDA device-resident leaf array (`device >= 0`) directly from
    /// host bytes using a persistent 4-slot pinned staging ring on
    /// `cuda_alloc_stream()` (eliminating per-tensor `cudaMallocHost`/`cudaFreeHost`
    /// and MLX's 16 KiB `move_to_device_memory` `encoder.synchronize()` cliff).
    pub fn mlx_array_from_host_bytes_cuda_pooled(
        data: *const std::ffi::c_void,
        nbytes: usize,
        shape: *const i64,
        ndim: usize,
        dtype_code: i32,
        sync_after_copy: bool,
    ) -> *mut mlx_array;
    /// Drain any queued async pooled H2D uploads on `cuda_alloc_stream()`.
    pub fn mlx_cuda_flush_upload_stream() -> bool;
    /// Drain pending pooled H2D uploads and free the pinned upload staging ring.
    pub fn mlx_cuda_release_upload_staging();
    /// External zero-initialized CUDA device KV plane allocated directly via
    /// `cudaMallocAsync`/`cudaMalloc` (outside `cu::allocator()`, so MLX's
    /// `active_memory_` does not double-count `LayerKVPool`). Returns null on
    /// non-CUDA builds, invalid shape/dtype, or allocation failure.
    pub fn mlx_array_alloc_cuda_kv_plane(
        shape: *const i64,
        ndim: usize,
        dtype_code: i32,
    ) -> *mut mlx_array;
    /// Like [`mlx_array_alloc_cuda_kv_plane`], zero-initializing only the
    /// suffix `[zero_offset_bytes .. total_bytes)` (caller overwrites
    /// `[0 .. zero_offset_bytes)` via D2D copy before exposing the plane).
    pub fn mlx_array_alloc_cuda_kv_plane_zero_from(
        shape: *const i64,
        ndim: usize,
        dtype_code: i32,
        zero_offset_bytes: usize,
    ) -> *mut mlx_array;
    /// Temporarily raise the default CUDA mempool's `ReleaseThreshold` while a
    /// batched KV resize is in flight so freed old planes stay warm for
    /// subsequent batches to reuse without OS/WDDM unmap/remap stalls.
    pub fn mlx_cuda_kv_mempool_begin_resize() -> bool;
    /// Restore the default CUDA mempool's `ReleaseThreshold` saved by
    /// [`mlx_cuda_kv_mempool_begin_resize`].
    pub fn mlx_cuda_kv_mempool_end_resize();
    /// Configure the steady-state `cudaMemPoolAttrReleaseThreshold` on the
    /// active GPU's default CUDA mempool. If a batched KV resize is currently
    /// holding the threshold at `UINT64_MAX`, updates the saved restore value so
    /// [`mlx_cuda_kv_mempool_end_resize`] restores `threshold_bytes` when done.
    /// Returns `false` on non-CUDA builds, devices without memory pools, or error.
    pub fn mlx_cuda_set_default_mempool_release_threshold(threshold_bytes: u64) -> bool;
    /// Configure the active GPU's default CUDA mempool `ReleaseThreshold` to
    /// `UINT64_MAX` so Windows WDDM keeps freed pool blocks committed across
    /// inference stages. Safe no-op returning `false` on non-CUDA builds.
    pub fn mlx_cuda_configure_mempool_for_inference() -> bool;
    /// Explicitly trim the active GPU's default CUDA mempool down to at most
    /// `min_bytes_to_keep` reserved bytes (ignoring `ReleaseThreshold`),
    /// returning unused segments to the OS/WDDM. Returns `false` on non-CUDA
    /// builds, devices without memory pools, or error.
    pub fn mlx_cuda_trim_default_mempool(min_bytes_to_keep: u64) -> bool;
    /// Monotonic count of `cudaErrorMemoryAllocation` retries inside
    /// `mlx_array_alloc_cuda_kv_plane_zero_from`.
    pub fn mlx_cuda_kv_oom_retry_count() -> u64;
    /// Synchronized device-to-device byte copy between CUDA KV plane arrays.
    pub fn mlx_cuda_kv_copy_d2d(
        dst: *mut mlx_array,
        dst_byte_offset: usize,
        src: *const mlx_array,
        src_byte_offset: usize,
        nbytes: usize,
    ) -> bool;
    /// Batched, synchronized device-to-device byte copies between CUDA KV plane
    /// arrays, executed in order on the dedicated CUDA alloc/copy stream.
    pub fn mlx_cuda_kv_copy_d2d_batch(
        dsts: *const *mut mlx_array,
        dst_offsets: *const usize,
        srcs: *const *const mlx_array,
        src_offsets: *const usize,
        nbytes: *const usize,
        count: usize,
    ) -> bool;
    /// Batched, synchronized device-to-host byte copies from CUDA KV plane
    /// arrays into caller-owned host buffers.
    pub fn mlx_cuda_kv_copy_d2h_batch(
        srcs: *const *const mlx_array,
        src_offsets: *const usize,
        host_dsts: *const *mut std::ffi::c_void,
        nbytes: *const usize,
        count: usize,
    ) -> bool;
    /// Batched device-to-host byte copies from CUDA KV plane arrays into
    /// caller-owned host buffers on `cuda_alloc_stream()` WITHOUT synchronizing
    /// MLX's default GPU compute stream.
    ///
    /// Safety contract: caller must have already synchronized all GPU streams
    /// that read/write the source slices and ensure source slices are disjoint
    /// from any concurrent work on MLX's default GPU compute stream.
    pub fn mlx_cuda_kv_copy_d2h_batch_no_compute_sync(
        srcs: *const *const mlx_array,
        src_offsets: *const usize,
        host_dsts: *const *mut std::ffi::c_void,
        nbytes: *const usize,
        count: usize,
    ) -> bool;
    /// Batched, synchronized host-to-device byte copies from caller-owned host
    /// buffers into CUDA KV plane arrays.
    pub fn mlx_cuda_kv_copy_h2d_batch(
        dsts: *const *mut mlx_array,
        dst_offsets: *const usize,
        host_srcs: *const *const std::ffi::c_void,
        nbytes: *const usize,
        count: usize,
    ) -> bool;
    /// Batched host-to-device byte copies from caller-owned host buffers into
    /// CUDA KV plane arrays on `cuda_alloc_stream()` WITHOUT synchronizing
    /// MLX's default GPU compute stream.
    ///
    /// Safety contract: caller must have already synchronized all GPU streams
    /// that read/write the destination slices and ensure destination slices are
    /// disjoint from any concurrent work on MLX's default GPU compute stream.
    pub fn mlx_cuda_kv_copy_h2d_batch_no_compute_sync(
        dsts: *const *mut mlx_array,
        dst_offsets: *const usize,
        host_srcs: *const *const std::ffi::c_void,
        nbytes: *const usize,
        count: usize,
    ) -> bool;
    /// Total bytes currently retained by the CUDA batched KV transfer staging
    /// buffers (pinned host + device chunk staging + descriptor buffers).
    /// Returns 0 on non-CUDA builds or after `mlx_clear_cache()` /
    /// `mlx_clear_streams()`.
    pub fn mlx_cuda_kv_staging_bytes() -> usize;
    /// Release all process-static CUDA kernel workspaces registered via
    /// `mlx_cuda_register_workspace_cleaner`. Call ONLY after synchronizing
    /// GPU streams (e.g. `mlx_synchronize()` / `mlx_clear_streams()`) and
    /// before `mlx_clear_cache()`. No-op on non-CUDA builds.
    pub fn mlx_cuda_release_static_workspaces();
    /// True iff the active CUDA device supports Virtual Memory Management
    /// (`CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`) and
    /// `MLX_CUDA_KV_VMM` is not set to `"0"`. False on non-CUDA builds.
    pub fn mlx_cuda_kv_vmm_is_supported() -> bool;
    /// Minimum VMM physical allocation granularity in bytes (typically 2 MiB),
    /// or 0 when CUDA VMM is unsupported or on non-CUDA builds.
    pub fn mlx_cuda_kv_vmm_granularity() -> usize;
    /// Maximum physical chunk size in bytes mapped by a single CUDA VMM
    /// `cuMemCreate` handle (`kVmmMaxChunkBytes`), or 0 on non-CUDA builds.
    pub fn mlx_cuda_kv_vmm_max_chunk_bytes() -> usize;
    /// Reserve a CUDA VMM virtual address range for up to `max_bytes`, map and
    /// zero-initialize the initial `shape`/`dtype_code` prefix, and write the
    /// initial owning MLX array view to `*out_view`. Returns null on failure
    /// or non-CUDA builds.
    pub fn mlx_cuda_kv_vmm_plane_create(
        shape: *const i64,
        ndim: usize,
        dtype_code: i32,
        max_bytes: usize,
        out_view: *mut *mut mlx_array,
    ) -> *mut mlx_cuda_vmm_plane;
    /// Grow or shrink a CUDA VMM plane in-place without changing its device
    /// base pointer or copying existing blocks, returning a new owning MLX
    /// array view. Zero-initializes `[min(old_logical, preserved_bytes) .. new_logical)`
    /// whenever `new_logical > min(old_logical, preserved_bytes)` (covering both
    /// fresh growth and regrowth after a partial shrink failure).
    /// On shrink, tail chunks above `max(target_mapped, max_live_view)` are
    /// unmapped once older views drop. Returns null on failure (leaving the
    /// existing plane intact).
    pub fn mlx_cuda_kv_vmm_plane_resize(
        plane: *mut mlx_cuda_vmm_plane,
        new_shape: *const i64,
        ndim: usize,
        dtype_code: i32,
        preserved_bytes: usize,
        out_oom_retries: *mut u32,
    ) -> *mut mlx_array;
    /// Like [`mlx_cuda_kv_vmm_plane_resize`], with an explicit `zero_new_bytes`
    /// flag. When `zero_new_bytes` is `false`, newly mapped tail pages skip
    /// `cudaMemsetAsync` (and avoid marking `cuda_alloc_stream` pending),
    /// eliminating the synchronous memset barrier for readers that strictly
    /// predicate every access on valid written token/block bounds.
    pub fn mlx_cuda_kv_vmm_plane_resize_ex(
        plane: *mut mlx_cuda_vmm_plane,
        new_shape: *const i64,
        ndim: usize,
        dtype_code: i32,
        preserved_bytes: usize,
        out_oom_retries: *mut u32,
        zero_new_bytes: bool,
    ) -> *mut mlx_array;
    /// Current physically mapped bytes of a CUDA VMM plane (including any tail
    /// chunks retained by surviving old views). Returns 0 if null or on
    /// non-CUDA builds.
    pub fn mlx_cuda_kv_vmm_plane_mapped_bytes(plane: *const mlx_cuda_vmm_plane) -> usize;
    /// Exact process-wide sum of physically mapped CUDA VMM KV-pool bytes
    /// (incremented on `cuMemMap`, decremented on `cuMemUnmap` including
    /// deferred view deleters and plane teardown). Returns 0 on non-CUDA builds.
    pub fn mlx_cuda_kv_vmm_live_bytes() -> u64;
    /// Exact process-wide sum of live external legacy (non-VMM) CUDA KV-pool
    /// plane bytes allocated by `mlx_array_alloc_cuda_kv_plane[_zero_from]`
    /// and not yet freed by its final `free_external_kv_plane` deleter
    /// (including buffers retained by surviving cloned views after pool resize
    /// or drop). Returns 0 on non-CUDA builds.
    pub fn mlx_cuda_kv_legacy_live_bytes() -> u64;
    /// Byte offset of the start of the highest unpinned tail chunk on a CUDA
    /// VMM plane (i.e. shrinking logical bytes to `<= cutoff` will unmap at
    /// least one physical chunk once the pool's current view drops). Returns 0
    /// if no tail chunk is reclaimable, if null, or on non-CUDA builds.
    pub fn mlx_cuda_kv_vmm_plane_reclaimable_cutoff_bytes(
        plane: *const mlx_cuda_vmm_plane,
    ) -> usize;
    /// TEST-ONLY: thread-local CUDA VMM fault injection bitmask
    /// (`0` = none, `1` = fail pre-unmap alloc stream sync, `2` = fail
    /// `cuMemUnmap`, `4` = fail `cuMemSetAccess`).
    pub fn mlx_cuda_kv_vmm_set_fault_for_test(fault_mask: i32);
    /// Release the pool's reference to a CUDA VMM plane handle. Any surviving
    /// cloned MLX array views keep the underlying VMM mapping alive until they
    /// are destroyed via `mlx_array_delete`.
    pub fn mlx_cuda_kv_vmm_plane_destroy(plane: *mut mlx_cuda_vmm_plane);
    /// Native Metal allocation with a CPU-visible pointer and a last-array
    /// lease (`mlx_array_alloc.cpp`). Null on unsupported builds or failure;
    /// `release_fn(ctx)` is not invoked on a null return.
    pub fn mlx_array_alloc_purgeable(
        shape: *const i64,
        ndim: usize,
        dtype: i32,
        out_data: *mut *mut std::ffi::c_void,
        release_fn: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
        ctx: *mut std::ffi::c_void,
    ) -> *mut mlx_array;
    /// Zero-copy read-only uint8 `[n_pages, page_size]` array over a
    /// page-aligned `PROT_READ` `MAP_SHARED` mmap slice (`mlx_array_alloc.cpp`).
    /// Bypasses `MetalAllocator::make_buffer` so active memory and residency
    /// sets stay untouched. Null on unsupported builds, invalid alignment,
    /// length > `maxBufferLength`, or allocation failure; `release_fn(ctx)` is
    /// not invoked on a null return.
    pub fn mlx_array_from_mmap_readonly(
        aligned_ptr: *mut std::ffi::c_void,
        aligned_len: usize,
        release_fn: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
        ctx: *mut std::ffi::c_void,
    ) -> *mut mlx_array;
    /// Standing Metal residency set over `arrays[0..count]` (`mlx_array_alloc.cpp`).
    /// Must be destroyed before the backing buffers are freed. Null on failure
    /// or non-Metal builds.
    pub fn mlx_metal_residency_set_create(
        arrays: *const *mut mlx_array,
        count: usize,
    ) -> *mut std::ffi::c_void;
    pub fn mlx_metal_residency_set_request(handle: *mut std::ffi::c_void);
    pub fn mlx_metal_residency_set_destroy(handle: *mut std::ffi::c_void);
    /// Set purgeability on an array's existing Metal allocation. `state` is 2
    /// (non-volatile), 3 (volatile), or 4 (empty); returns the previous state,
    /// or -1 on unsupported builds and invalid handles/states. Never evaluates.
    pub fn mlx_array_set_purgeable_state(handle: *mut mlx_array, state: i32) -> i32;
    // Ops pinned to the CPU device per call (the default device is untouched).
    // Null on error.
    pub fn mlx_array_astype_cpu(handle: *mut mlx_array, dtype: i32) -> *mut mlx_array;
    pub fn mlx_array_log_cpu(handle: *mut mlx_array) -> *mut mlx_array;
    pub fn mlx_array_negative_cpu(handle: *mut mlx_array) -> *mut mlx_array;
    /// Same scalar dtype rule as `mlx_array_mul_scalar`.
    pub fn mlx_array_mul_scalar_cpu(handle: *mut mlx_array, value: f64) -> *mut mlx_array;
    /// MLX `dequantize` (not the K-quant modes); `biases` may be null; the
    /// output dtype follows the scales.
    pub fn mlx_dequantize_cpu(
        w: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        group_size: i32,
        bits: i32,
        mode: *const std::ffi::c_char,
    ) -> *mut mlx_array;
    /// TEST-ONLY: device of an unevaluated array's primitive stream: 0 CPU,
    /// 1 GPU, -1 no primitive.
    pub fn mlx_array_stream_device_type(handle: *mut mlx_array) -> i32;

    // GGUF GPU repack (`mlx_gguf_repack.cpp`). Without Metal `available` is
    // false and `band` returns an error.
    pub fn mlx_gguf_repack_available() -> bool;
    /// Repack rows `[row0, row0 + rows)` (row length `k`) from `staging`
    /// (uint8, band bytes from `src_offset`) into the destination arrays;
    /// `*out_*` are lazy arrays sharing the destination buffers. Kernels
    /// without `.biases` take a null `dst_b` and leave `*out_b` null. 0 on
    /// success, nonzero with a NUL-terminated message in `err`.
    pub fn mlx_gguf_repack_band(
        staging: *mut mlx_array,
        src_offset: u64,
        kernel: i32,
        k: u32,
        row0: u32,
        rows: u32,
        dst_w: *mut mlx_array,
        dst_s: *mut mlx_array,
        dst_b: *mut mlx_array,
        out_w: *mut *mut mlx_array,
        out_s: *mut *mut mlx_array,
        out_b: *mut *mut mlx_array,
        err: *mut std::ffi::c_char,
        err_cap: usize,
    ) -> i32;
    /// TEST-ONLY (gate 2): GPU seconds per dispatch over
    /// `floor(src_bytes / row_bytes)` rows (Tiled64: down to 64 rows);
    /// negative on error.
    pub fn mlx_gguf_repack_bench_gpu_seconds(
        kernel: i32,
        src_bytes: u64,
        k: u32,
        fresh_outputs: bool,
        iters: u32,
    ) -> f64;
    /// TEST-ONLY: kernel table vs the library's `mlx_node_gguf_repack_`
    /// functions; "missing"/"unexpected" lines into `out`. 0 ok, -1 failure.
    pub fn mlx_test_gguf_repack_metallib_check(out: *mut std::ffi::c_char, cap: usize) -> i32;
    /// The kernel table's names, '\n'-joined; returns the length without the
    /// NUL (written only when `cap` exceeds it).
    pub fn mlx_gguf_repack_kernel_names(out: *mut std::ffi::c_char, cap: usize) -> usize;
}

// ============================================
// GGUF planes (`mlx_gguf_planes.cpp`): Splash's GGUF decode kernels on its
// MDGG0001 weight planes. Without Metal the kernel names and the plan law
// still answer; everything that encodes returns null or an error.
// ============================================

/// The one-lane plan of a projection (`mlx_gguf_planes_plan`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GgufPlanesPlan {
    /// 1 when the staged planes kernels take the projection.
    pub staged: u32,
    pub splits: u32,
    /// 1 when a gate/up pair runs in one pass (`mlx_gguf_planes_gate_up`).
    pub one_pass: u32,
    pub spread: u32,
    /// 1 when Splash runs this one-lane step on its 16-row tile (reported
    /// only: the port runs one lane at 8 rows).
    pub sixteen: u32,
}

unsafe extern "C" {
    /// Every kernel name the planes primitives can request, '\n'-joined;
    /// returns the length without the NUL (written only when `cap` exceeds it).
    pub fn mlx_gguf_planes_kernel_names(out: *mut std::ffi::c_char, cap: usize) -> usize;
    /// GGUF_FMT_* id of a GGUF tensor type; 8 when the planes do not store it.
    pub fn mlx_gguf_planes_format_of(ggml_type: u32) -> u32;
    /// Sixteenths of a bit per weight of a format; 0 for an unknown one.
    pub fn mlx_gguf_planes_bits16(fmt: u32) -> u32;
    /// Bytes of the planes of an `[n, k]` tensor (plane0, plane1, meta into
    /// `parts`, may be null); 0 when the format or shape is not taken.
    pub fn mlx_gguf_planes_bytes(fmt: u32, n: u64, k: u64, parts: *mut u64) -> u64;
    /// Sixteenths of a bit per weight of a fused projection's segments.
    pub fn mlx_gguf_planes_fused_bits16(fmts: *const u32, ns: *const u32, count: u32) -> u32;
    /// The one-lane plan of an `[n, k]` projection; a gate/up pair names
    /// both tensors' bits (nonzero) and whether they share one format.
    /// `cores` 0 takes this device's (staged 0 off an Apple10 GPU with
    /// tensor ops).
    pub fn mlx_gguf_planes_plan(
        n: u32,
        k: u32,
        bits16: u32,
        cores: u32,
        one_format: bool,
        gate_bits16: u32,
        up_bits16: u32,
        out: *mut GgufPlanesPlan,
    ) -> bool;
    /// Metal, an Apple10 GPU and tensor ops.
    pub fn mlx_gguf_planes_available() -> bool;
    /// Builds every row tier's pipeline of one planned projection: kind 0
    /// plain, 1 residual, 2 gate, 3 gate|up pair, 4 fused (`count` formats).
    /// False when the OS refuses one.
    pub fn mlx_gguf_planes_prepare(kind: u32, fmts: *const u32, count: u32) -> bool;
    /// Rows `[row0, row0 + rows)` of an `n_total x k` tensor from `staging`
    /// (uint8, the band's native rows from `src_offset`) into `dst` (the
    /// tensor's uint8 planes); `*out` shares dst's buffer. 0, or nonzero with
    /// a message in `err`.
    pub fn mlx_gguf_planes_repack_band(
        staging: *mut mlx_array,
        src_offset: u64,
        fmt: u32,
        k: u32,
        n_total: u32,
        row0: u32,
        rows: u32,
        dst: *mut mlx_array,
        out: *mut *mut mlx_array,
        err: *mut std::ffi::c_char,
        err_cap: usize,
    ) -> i32;
    /// `x [M, k]` bf16 (M = 8, 16, 24, 32) times the planes of `[n, k]`:
    /// epilogue 0 plain, 1 plus residual `aux [M, n]`, 2 swiglu of gate `aux`
    /// and this up projection. Null on invalid operands.
    pub fn mlx_gguf_planes_matmul(
        x: *mut mlx_array,
        planes: *mut mlx_array,
        aux: *mut mlx_array,
        fmt: u32,
        n: u32,
        k: u32,
        epilogue: u32,
        splits: u32,
        spread: u32,
    ) -> *mut mlx_array;
    /// Swiglu of a merged gate|up tensor (planes of `2n` rows, gate first)
    /// in one pass: `[M, n]`.
    pub fn mlx_gguf_planes_gate_up(
        x: *mut mlx_array,
        planes: *mut mlx_array,
        fmt: u32,
        n: u32,
        k: u32,
        splits: u32,
        spread: u32,
    ) -> *mut mlx_array;
    /// 1 to 3 segments of any formats in one dispatch: `[M, sum n]`.
    pub fn mlx_gguf_planes_fused(
        x: *mut mlx_array,
        planes: *const *mut mlx_array,
        fmts: *const u32,
        ns: *const u32,
        segments: u32,
        k: u32,
        splits: u32,
        spread: u32,
    ) -> *mut mlx_array;
    /// TEST-ONLY: the planes decoded to half `[n, k]` by the tiles' decode,
    /// compiled in the fast-math build (`build` 0) or the epilogue build (1).
    pub fn mlx_test_gguf_planes_dequant(
        planes: *mut mlx_array,
        fmt: u32,
        n: u32,
        k: u32,
        build: u32,
    ) -> *mut mlx_array;
    /// TEST-ONLY: the GPU seconds of each of `n` arrays evaluated alone, in
    /// order, each in one command buffer. False without Metal, on error, or
    /// unless MLX_MAX_OPS_PER_BUFFER and MLX_MAX_MB_PER_BUFFER are 1000000 or
    /// more.
    pub fn mlx_test_gguf_planes_gpu_seconds(
        outs: *const *mut mlx_array,
        n: usize,
        seconds: *mut f64,
    ) -> bool;
    /// TEST-ONLY: this thread's planes fault, 0 = none.
    pub fn mlx_test_gguf_planes_mutation(mutation: i32);
    /// TEST-ONLY: the metallib the decode primitives built next on this
    /// thread take their kernels from; null for the prebuilt one.
    pub fn mlx_test_gguf_planes_library(path: *const std::ffi::c_char);
    /// TEST-ONLY: the path of `gguf_planes_test.metallib` for every thread
    /// (see [`gguf_planes_use_test_library`]).
    pub fn mlx_test_gguf_planes_test_library(path: *const std::ffi::c_char);
    /// TEST-ONLY: `gguf_planes_test.metallib` against the test-only kernel
    /// names: "missing"/"unexpected" lines into `report`, its function count
    /// into `count`. False without Metal, without the path or on error.
    pub fn mlx_test_gguf_planes_test_metallib_check(
        count: *mut i64,
        report: *mut std::ffi::c_char,
        len: usize,
    ) -> bool;

    // Qwen-Image DiT + Qwen2.5-VL (ViT + LM) + VAE + Metal 4 NAX AOT fused kernels
    /// Fused affine-free LayerNorm + AdaLN modulation (with optional `zero_cond_t`
    /// and optional in-kernel `scale_plus_one`).
    pub fn mlx_qwen_image_ln_mod(
        x: *const mlx_array,
        scale_t: *const mlx_array,
        shift_t: *const mlx_array,
        scale_0: *const mlx_array,
        shift_0: *const mlx_array,
        target_len: i64,
        eps: f32,
        scale_plus_one: bool,
    ) -> *mut mlx_array;
    /// Fused `D == 3072` BF16 affine-free LayerNorm + AdaLN modulation + Splash Tiled64
    /// INT8 `(xq, x_sa)` emission (`out_m` may be null to skip BF16 output).
    pub fn mlx_qwen_image_ln_mod_i8(
        x: *const mlx_array,
        scale_t: *const mlx_array,
        shift_t: *const mlx_array,
        scale_0: *const mlx_array,
        shift_0: *const mlx_array,
        target_len: i64,
        eps: f32,
        scale_plus_one: bool,
        out_m: *mut *mut mlx_array,
        out_xq: *mut *mut mlx_array,
        out_x_sa: *mut *mut mlx_array,
    ) -> bool;
    /// Fused gated residual add (with optional bias, `zero_cond_t`, and nullable `out_h`)
    /// + optional affine-free LayerNorm + AdaLN modulation (`scale_plus_one`).
    pub fn mlx_qwen_image_gated_add_ln_mod(
        x: *const mlx_array,
        delta: *const mlx_array,
        bias: *const mlx_array,
        gate_t: *const mlx_array,
        gate_0: *const mlx_array,
        scale_t: *const mlx_array,
        shift_t: *const mlx_array,
        scale_0: *const mlx_array,
        shift_0: *const mlx_array,
        target_len: i64,
        eps: f32,
        scale_plus_one: bool,
        out_h: *mut *mut mlx_array,
        out_norm: *mut *mut mlx_array,
    ) -> bool;
    /// Fused `D == 3072` BF16 gated residual add + affine-free LayerNorm + AdaLN modulation
    /// + Splash Tiled64 INT8 `(xq, x_sa)` emission (`out_h` and `out_m` are nullable).
    pub fn mlx_qwen_image_gated_add_ln_mod_i8(
        x: *const mlx_array,
        delta: *const mlx_array,
        bias: *const mlx_array,
        gate_t: *const mlx_array,
        gate_0: *const mlx_array,
        scale_t: *const mlx_array,
        shift_t: *const mlx_array,
        scale_0: *const mlx_array,
        shift_0: *const mlx_array,
        target_len: i64,
        eps: f32,
        scale_plus_one: bool,
        out_h: *mut *mut mlx_array,
        out_m: *mut *mut mlx_array,
        out_xq: *mut *mut mlx_array,
        out_x_sa: *mut *mut mlx_array,
    ) -> bool;
    /// Fused dual-stream `[txt, img]` QK RMSNorm + interleaved FP32 3D RoPE + transpose
    /// to contiguous `[B, H, S_txt + S_img, D]`.
    pub fn mlx_qwen_image_joint_qkv_norm_rope(
        img_q: *const mlx_array,
        img_k: *const mlx_array,
        img_v: *const mlx_array,
        txt_q: *const mlx_array,
        txt_k: *const mlx_array,
        txt_v: *const mlx_array,
        norm_q_w: *const mlx_array,
        norm_k_w: *const mlx_array,
        norm_added_q_w: *const mlx_array,
        norm_added_k_w: *const mlx_array,
        img_cos: *const mlx_array,
        img_sin: *const mlx_array,
        txt_cos: *const mlx_array,
        txt_sin: *const mlx_array,
        num_heads: i32,
        eps: f32,
        out_q: *mut *mut mlx_array,
        out_k: *mut *mut mlx_array,
        out_v: *mut *mut mlx_array,
    ) -> bool;
    /// Fused optional bias + tanh GELU approximation (`gelu_approx(x + opt_bias)`).
    pub fn mlx_qwen_image_bias_gelu_approx(
        x: *const mlx_array,
        bias: *const mlx_array,
    ) -> *mut mlx_array;
    /// Fused Metal 2D Vision RoPE + QKV split + layout transpose to `[K, H, L, D]`.
    pub fn mlx_qwen_image_vision_qkv_rope_split(
        qkv: *const mlx_array,
        cos: *const mlx_array,
        sin: *const mlx_array,
        num_heads: i32,
        head_dim: i32,
        batch_segments: i32,
        out_q: *mut *mut mlx_array,
        out_k: *mut *mut mlx_array,
        out_v: *mut *mut mlx_array,
    ) -> bool;
    /// Returns `true` only on Metal NAX (Apple10+) when all 4 LoRA addmm NAX
    /// pipelines (`bm64` and `m32`, plain and GELU) are available in the active metallib.
    pub fn mlx_qwen_image_lora_addmm_nax_supported() -> bool;
    /// Returns `true` only on Metal NAX (Apple10+) when `qwen_image_int8_lora_down_nax_bf16`
    /// is available in the active metallib.
    pub fn mlx_qwen_image_int8_lora_down_nax_supported() -> bool;
    /// Metal 4 NAX (Apple10+) fused BF16 LoRA `epilogue(base + h @ up_scaled^T)`
    /// (`epilogue`: 0 = add, 1 = add + gelu_approx).
    pub fn mlx_qwen_image_lora_addmm_nax(
        h: *const mlx_array,
        up_scaled: *const mlx_array,
        base: *const mlx_array,
        epilogue: i32,
    ) -> *mut mlx_array;
    /// Metal 4 NAX (Apple10+) native `int8 x bf16 -> f32` LoRA down-projection
    /// `h = (x_q * x_sa) @ down_t` directly from pre-quantized Splash Tiled64 `(x_q, x_sa)`.
    pub fn mlx_qwen_image_int8_lora_down_nax(
        x_q: *const mlx_array,
        x_sa: *const mlx_array,
        down_t: *const mlx_array,
        orig_m: i32,
        out_ndim: i32,
        out_shape: *const i32,
    ) -> *mut mlx_array;
    /// Metal 4 NAX (Apple10+) bidirectional BF16 FlashAttention for `D in {384, 768, 1152}` (VAE MidBlock).
    pub fn mlx_qwen_image_sdpa_nax(
        q: *const mlx_array,
        k: *const mlx_array,
        v: *const mlx_array,
        scale: f32,
        out_bshd: bool,
    ) -> *mut mlx_array;
    /// Metal 4 NAX (Apple10+) NHWC BF16 3x3 Conv2d (stride=1, pad=1) with optional bias & residual.
    pub fn mlx_qwen_image_conv2d_3x3_nax(
        x: *const mlx_array,
        w: *const mlx_array,
        bias: *const mlx_array,
        residual: *const mlx_array,
    ) -> *mut mlx_array;
    /// Metal 4 NAX (Apple10+) fused 2x nearest-neighbor upsample + 3x3 Conv2d using
    /// pre-folded 4-phase `[4, C_out, 2, 2, C_in]` BF16 weights and optional bias.
    pub fn mlx_qwen_image_upsample2x_conv2d_3x3_nax(
        x_nhwc: *const mlx_array,
        w_phases: *const mlx_array,
        bias_opt: *const mlx_array,
    ) -> *mut mlx_array;
    /// Metal 4 NAX (Apple10+) NHWC BF16 3x3 Conv2d for small `1 <= C_out <= 32`
    /// (`C_in >= 16, C_in % 16 == 0`, e.g. VAE `conv_out` 96->3 or 144->4)
    /// with optional bias and optional `clamp(-1, 1)`.
    pub fn mlx_qwen_image_conv2d_3x3_small_out_nax(
        x_nhwc: *const mlx_array,
        w_ohwi: *const mlx_array,
        bias_opt: *const mlx_array,
        clamp_unit: bool,
    ) -> *mut mlx_array;
    /// Universal VAE fused optional bias + optional residual + RMSNorm + optional SiLU.
    pub fn mlx_qwen_image_vae_rmsnorm_silu(
        x: *const mlx_array,
        gamma: *const mlx_array,
        bias: *const mlx_array,
        residual: *const mlx_array,
        eps: f32,
        apply_silu: bool,
        out_h: *mut *mut mlx_array,
        out_norm: *mut *mut mlx_array,
    ) -> bool;
    /// Universal BF16/F16/F32 `[-1, 1]` -> `[0, 255]` uint8 RGB conversion.
    pub fn mlx_qwen_image_to_rgb_u8(x: *const mlx_array) -> *mut mlx_array;
    /// Universal Qwen2.5-VL LM fused QKV split + half-split FP32 M-RoPE -> BHSD.
    pub fn mlx_qwen_image_lm_qkv_mrope_split(
        qkv: *const mlx_array,
        cos: *const mlx_array,
        sin: *const mlx_array,
        h_q: i32,
        h_kv: i32,
        head_dim: i32,
        out_q: *mut *mut mlx_array,
        out_k: *mut *mut mlx_array,
        out_v: *mut *mut mlx_array,
    ) -> bool;
    /// Universal Qwen-Image-2.1 scale-only AdaLN + LayerNorm (`LayerNorm(x, eps) * (1 + scale)`).
    pub fn mlx_qwen_image_21_ln_mod(
        x: *const mlx_array,
        scale_t: *const mlx_array,
        scale_0: *const mlx_array,
        prefix_len: i64,
        eps: f32,
    ) -> *mut mlx_array;
    /// Universal Qwen-Image-2.1 `C == 4096` BF16 scale-only AdaLN + LayerNorm + per-64 symmetric
    /// INT8 activation quantization `(optional out_m, xq, x_sa)`.
    ///
    /// Backend output layouts (callers must pair each backend's quantized outputs with that
    /// backend's Q8 prefill entrypoint):
    /// - Metal NAX: 32-row-padded `xq [M_pad, 4096]` (`M_pad = ceil(M / 32) * 32`) + group-major `x_sa [64, M_pad]`
    /// - CUDA IMMA: unpadded `xq [M, 4096]` + row-major `x_sa [M, 64]`
    pub fn mlx_qwen_image_21_ln_mod_4096_i8(
        x: *const mlx_array,
        scale_t: *const mlx_array,
        scale_0: *const mlx_array,
        prefix_len: i64,
        eps: f32,
        out_m: *mut *mut mlx_array,
        out_xq: *mut *mut mlx_array,
        out_x_sa: *mut *mut mlx_array,
    ) -> bool;
    /// Universal Qwen-Image-2.1 tanh-gated residual add (`x + tanh(gate) * delta`) +
    /// optional scale-only AdaLN + LayerNorm.
    pub fn mlx_qwen_image_21_tanh_gated_add_ln_mod(
        x: *const mlx_array,
        delta: *const mlx_array,
        gate_t: *const mlx_array,
        gate_0: *const mlx_array,
        scale_t: *const mlx_array,
        scale_0: *const mlx_array,
        prefix_len: i64,
        eps: f32,
        out_h: *mut *mut mlx_array,
        out_norm: *mut *mut mlx_array,
    ) -> bool;
    /// Universal Qwen-Image-2.1 `C == 4096` BF16 tanh-gated residual add + scale-only AdaLN +
    /// LayerNorm + per-64 symmetric INT8 quantization `(optional out_h, optional out_m, xq, x_sa)`.
    ///
    /// Backend output layouts (callers must pair each backend's quantized outputs with that
    /// backend's Q8 prefill entrypoint):
    /// - Metal NAX: 32-row-padded `xq [M_pad, 4096]` (`M_pad = ceil(M / 32) * 32`) + group-major `x_sa [64, M_pad]`
    /// - CUDA IMMA: unpadded `xq [M, 4096]` + row-major `x_sa [M, 64]`
    pub fn mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8(
        x: *const mlx_array,
        delta: *const mlx_array,
        gate_t: *const mlx_array,
        gate_0: *const mlx_array,
        scale_t: *const mlx_array,
        scale_0: *const mlx_array,
        prefix_len: i64,
        eps: f32,
        out_h: *mut *mut mlx_array,
        out_m: *mut *mut mlx_array,
        out_xq: *mut *mut mlx_array,
        out_x_sa: *mut *mut mlx_array,
    ) -> bool;
    /// Universal Qwen-Image-2.1 0-barrier single-stream QKV split + QK RMSNorm +
    /// interleaved FP32 3D RoPE + BHSD + optional prefix KV splice.
    pub fn mlx_qwen_image_21_qkv_norm_rope(
        qkv: *const mlx_array,
        norm_q_w: *const mlx_array,
        norm_k_w: *const mlx_array,
        cos: *const mlx_array,
        sin: *const mlx_array,
        prefix_k: *const mlx_array,
        prefix_v: *const mlx_array,
        num_heads: i32,
        eps: f32,
        out_q: *mut *mut mlx_array,
        out_k: *mut *mut mlx_array,
        out_v: *mut *mut mlx_array,
    ) -> bool;
    /// Universal Qwen-Image-2.1 0-barrier SDPA BHSD `[B, H, S, 128]` BF16 -> per-64 symmetric
    /// INT8 `(xq, x_sa)` (`M = B * S`, `C = H * 128`).
    ///
    /// Backend output layouts (callers must pair each backend's quantized outputs with that
    /// backend's Q8 prefill entrypoint):
    /// - Metal NAX: 32-row-padded `xq [M_pad, C]` (`M_pad = ceil(M / 32) * 32`) + group-major `x_sa [C/64, M_pad]` (`[H*2, M_pad]`)
    /// - CUDA IMMA: unpadded `xq [M, C]` + row-major `x_sa [M, C/64]` (`[M, H*2]`)
    pub fn mlx_qwen_image_21_bhsd_to_i8(
        x: *const mlx_array,
        out_xq: *mut *mut mlx_array,
        out_x_sa: *mut *mut mlx_array,
    ) -> bool;
    /// Universal Qwen3-VL LM split Q/K/V + per-head QK-RMSNorm + half-split FP32 M-RoPE -> BHSD.
    pub fn mlx_qwen_image_21_lm_qk_norm_mrope(
        q: *const mlx_array,
        k: *const mlx_array,
        v: *const mlx_array,
        q_norm_w: *const mlx_array,
        k_norm_w: *const mlx_array,
        cos: *const mlx_array,
        sin: *const mlx_array,
        h_q: i32,
        h_kv: i32,
        head_dim: i32,
        eps: f32,
        out_q: *mut *mut mlx_array,
        out_k: *mut *mut mlx_array,
        out_v: *mut *mut mlx_array,
    ) -> bool;
    /// Universal non-NAX `simdgroup_matrix` BF16 symmetric `Q8_0` GEMM (+ optional SwiGLU).
    pub fn mlx_qwen_image_21_q8_gemm_simd(
        x: *const mlx_array,
        w_u32: *const mlx_array,
        scales: *const mlx_array,
        gate_opt: *const mlx_array,
    ) -> *mut mlx_array;
    /// Qwen-Image-2.1 scale-only AdaLN + LayerNorm with precomputed FP32 `(scale + 1.0)`.
    pub fn mlx_qwen_image_21_ln_mod_precomputed(
        x: *const mlx_array,
        scale_t_plus_one: *const mlx_array,
        scale_0_plus_one: *const mlx_array,
        prefix_len: i64,
        eps: f32,
    ) -> *mut mlx_array;
    /// Qwen-Image-2.1 `B >= 1`, `C == 4096`, BF16 scale-only AdaLN + LayerNorm + per-64 symmetric
    /// INT8 quant with precomputed FP32 `(scale + 1.0)`.
    ///
    /// Backend output layouts (callers must pair each backend's quantized outputs with that
    /// backend's Q8 prefill entrypoint):
    /// - Metal NAX: 32-row-padded `xq [M_pad, 4096]` (`M_pad = ceil(M / 32) * 32`) + group-major `x_sa [64, M_pad]`
    /// - CUDA IMMA: unpadded `xq [M, 4096]` + row-major `x_sa [M, 64]`
    pub fn mlx_qwen_image_21_ln_mod_4096_i8_precomputed(
        x: *const mlx_array,
        scale_t_plus_one: *const mlx_array,
        scale_0_plus_one: *const mlx_array,
        prefix_len: i64,
        eps: f32,
        out_m: *mut *mut mlx_array,
        out_xq: *mut *mut mlx_array,
        out_x_sa: *mut *mut mlx_array,
    ) -> bool;
    /// Qwen-Image-2.1 tanh-gated residual add + optional LayerNorm with precomputed FP32
    /// `tanh(gate)` and `(scale + 1.0)`.
    pub fn mlx_qwen_image_21_tanh_gated_add_ln_mod_precomputed(
        x: *const mlx_array,
        delta: *const mlx_array,
        tanh_gate_t: *const mlx_array,
        tanh_gate_0: *const mlx_array,
        scale_t_plus_one: *const mlx_array,
        scale_0_plus_one: *const mlx_array,
        prefix_len: i64,
        eps: f32,
        out_h: *mut *mut mlx_array,
        out_norm: *mut *mut mlx_array,
    ) -> bool;
    /// Qwen-Image-2.1 `B >= 1`, `C == 4096`, BF16 tanh-gated residual add + LayerNorm + per-64
    /// symmetric INT8 quant with precomputed FP32 `tanh(gate)` and `(scale + 1.0)`.
    ///
    /// Backend output layouts (callers must pair each backend's quantized outputs with that
    /// backend's Q8 prefill entrypoint):
    /// - Metal NAX: 32-row-padded `xq [M_pad, 4096]` (`M_pad = ceil(M / 32) * 32`) + group-major `x_sa [64, M_pad]`
    /// - CUDA IMMA: unpadded `xq [M, 4096]` + row-major `x_sa [M, 64]`
    pub fn mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed(
        x: *const mlx_array,
        delta: *const mlx_array,
        tanh_gate_t: *const mlx_array,
        tanh_gate_0: *const mlx_array,
        scale_t_plus_one: *const mlx_array,
        scale_0_plus_one: *const mlx_array,
        prefix_len: i64,
        eps: f32,
        out_h: *mut *mut mlx_array,
        out_m: *mut *mut mlx_array,
        out_xq: *mut *mut mlx_array,
        out_x_sa: *mut *mut mlx_array,
    ) -> bool;
    /// Zero-copy pair mode for batched `B = 2` CFG: quantizes two `[1, H, S, 128]` SDPA outputs
    /// directly into per-64 symmetric INT8 `(xq, x_sa)` (`M = 2 * S`, `C = H * 128`).
    ///
    /// Backend output layouts (callers must pair each backend's quantized outputs with that
    /// backend's Q8 prefill entrypoint):
    /// - Metal NAX: 32-row-padded `xq [M_pad, C]` (`M_pad = ceil(M / 32) * 32`) + group-major `x_sa [C/64, M_pad]` (`[H*2, M_pad]`)
    /// - CUDA IMMA: unpadded `xq [M, C]` + row-major `x_sa [M, C/64]` (`[M, H*2]`)
    pub fn mlx_qwen_image_21_bhsd_pair_to_i8(
        x0: *const mlx_array,
        x1: *const mlx_array,
        out_xq: *mut *mut mlx_array,
        out_x_sa: *mut *mut mlx_array,
    ) -> bool;
    /// True iff the active CUDA stream is on an SM >= 8.0 GPU with sufficient opt-in dynamic
    /// shared memory (`>= 81920` bytes) for the Qwen-Image-2.1 INT8 TC prefill/SwiGLU chain.
    /// Returns `false` on non-CUDA builds, CPU stream overrides, or grad tracing.
    pub fn mlx_qwen_image_21_cuda_i8_chain_supported() -> bool;
    /// CUDA SM80+ direct symmetric `Q8_0` prefill GEMM (`use_int8`: per-64 INT8 TC MMA vs exact BF16 TC MMA).
    pub fn mlx_qwen_image_21_q8_prefill_cuda(
        x: *const mlx_array,
        w_u32: *const mlx_array,
        scales_f16: *const mlx_array,
        use_int8: bool,
    ) -> *mut mlx_array;
    /// CUDA SM80+ direct symmetric `Q8_0` prefill GEMM from pre-quantized row-major per-64 INT8 `(xq, x_sc)`.
    pub fn mlx_qwen_image_21_q8_prefill_int8_cuda(
        xq: *const mlx_array,
        x_sc: *const mlx_array,
        w_u32: *const mlx_array,
        scales_f16: *const mlx_array,
        out_ndim: i32,
        out_shape: *const i32,
    ) -> *mut mlx_array;
    /// CUDA SM80+ fused symmetric `Q8_0` INT8 Gate+Up + SwiGLU (`emit_i8`: emits `(out_xq, out_x_sc)` or `out_bf16`).
    pub fn mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_cuda(
        xq: *const mlx_array,
        x_sc: *const mlx_array,
        w_gate: *const mlx_array,
        ws_gate: *const mlx_array,
        w_up: *const mlx_array,
        ws_up: *const mlx_array,
        emit_i8: bool,
        out_ndim: i32,
        out_shape: *const i32,
        out_xq: *mut *mut mlx_array,
        out_x_sc: *mut *mut mlx_array,
        out_bf16: *mut *mut mlx_array,
    ) -> bool;
    /// CUDA SM80+ fused symmetric `Q8_0` BF16 TC Gate+Up + SwiGLU -> BF16 (zero X quantization).
    pub fn mlx_qwen_image_21_q8_prefill_bf16_gate_up_swiglu_cuda(
        x: *const mlx_array,
        w_gate: *const mlx_array,
        ws_gate: *const mlx_array,
        w_up: *const mlx_array,
        ws_up: *const mlx_array,
    ) -> *mut mlx_array;
    /// CUDA SM80+ BF16 Tensor-Core FlashAttention for VAE MidBlock (`D in {384, 768, 1152}`).
    pub fn mlx_qwen_image_vae_sdpa_cuda(
        q: *const mlx_array,
        k: *const mlx_array,
        v: *const mlx_array,
        scale: f32,
        out_bshd: bool,
    ) -> *mut mlx_array;
    /// CUDA SM80+ vectorized `Q8_0` biased <-> signed INT8 XOR (`^ 0x80808080u`), returning a new `uint32` array.
    pub fn mlx_qwen_image_21_q8_xor_sign_cuda(w_u32: *const mlx_array) -> *mut mlx_array;
    /// CUDA SM80+ direct symmetric `Q8_0` prefill GEMM from pre-quantized per-64 INT8 `(xq, x_sc)` with optional pre-signed weights (`w_is_signed`).
    pub fn mlx_qwen_image_21_q8_prefill_int8_signed_cuda(
        xq: *const mlx_array,
        x_sc: *const mlx_array,
        w_u32: *const mlx_array,
        scales_f16: *const mlx_array,
        out_shape: *const i32,
        out_ndim: i32,
        w_is_signed: bool,
    ) -> *mut mlx_array;
    /// CUDA SM80+ direct symmetric `Q8_0` INT8 prefill GEMM with fused tanh-gated residual add (`residual + tanh_gate * gemm_out`).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_qwen_image_21_q8_prefill_int8_gated_add_cuda(
        xq: *const mlx_array,
        x_sc: *const mlx_array,
        w_u32: *const mlx_array,
        scales_f16: *const mlx_array,
        residual: *const mlx_array,
        tanh_gate_t: *const mlx_array,
        tanh_gate_0_opt: *const mlx_array,
        prefix_len: i64,
        seq_len: i32,
        out_shape: *const i32,
        out_ndim: i32,
        w_is_signed: bool,
    ) -> *mut mlx_array;
    /// CUDA SM80+ fused symmetric `Q8_0` INT8 Gate+Up + SwiGLU with optional pre-signed weights (`w_is_signed`).
    /// When `emit_i8 == true`, writes `(out_xq, out_x_sc)` to `(out_a, out_b)`; when `false`, writes `out_bf16` to `out_a`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_signed_cuda(
        xq: *const mlx_array,
        x_sc: *const mlx_array,
        w_gate_u32: *const mlx_array,
        scales_gate_f16: *const mlx_array,
        w_up_u32: *const mlx_array,
        scales_up_f16: *const mlx_array,
        emit_i8: bool,
        w_is_signed: bool,
        out_shape: *const i32,
        out_ndim: i32,
        out_a: *mut *mut mlx_array,
        out_b: *mut *mut mlx_array,
    ) -> bool;
    /// CUDA SM80+ fused symmetric `Q8_0` BF16 TC Gate+Up + SwiGLU -> BF16 with optional pre-signed weights (`w_is_signed`).
    pub fn mlx_qwen_image_21_q8_prefill_bf16_gate_up_swiglu_signed_cuda(
        x: *const mlx_array,
        w_gate_u32: *const mlx_array,
        scales_gate_f16: *const mlx_array,
        w_up_u32: *const mlx_array,
        scales_up_f16: *const mlx_array,
        w_is_signed: bool,
    ) -> *mut mlx_array;
    /// True iff the active CUDA stream is on a Blackwell+ GPU (`compute_capability_major >= 10`) for native MXFP8 (`cuBLASLt VEC32_UE8M0`).
    pub fn mlx_qwen_image_21_cuda_mxfp8_supported() -> bool;
    /// CUDA SM80+ symmetric `Q8_0` -> Blackwell MXFP8 (`E4M3` packed `uint32` + `F8_128x4` swizzled `UE8M0` `uint8`) repack.
    pub fn mlx_qwen_image_21_q8_to_mxfp8_repack_cuda(
        w_u32: *const mlx_array,
        w_sc_f16: *const mlx_array,
        w_is_signed: bool,
        out_w_u32: *mut *mut mlx_array,
        out_s_swz_u8: *mut *mut mlx_array,
    ) -> bool;
    /// CUDA SM80+ paired symmetric `Q8_0` (`N0 % 128 == 0`, `K0 == K1`) -> concatenated `[N0 + N1, K/4]` MXFP8 repack.
    pub fn mlx_qwen_image_21_q8_pair_to_mxfp8_repack_cuda(
        w0_u32: *const mlx_array,
        w0_sc_f16: *const mlx_array,
        w1_u32: *const mlx_array,
        w1_sc_f16: *const mlx_array,
        w_is_signed: bool,
        out_w_u32: *mut *mut mlx_array,
        out_s_swz_u8: *mut *mut mlx_array,
    ) -> bool;
    /// Blackwell (`SM >= 10`) cuBLASLt MXFP8 (`VEC32_UE8M0`) pre-quantized GEMM -> BF16.
    pub fn mlx_qwen_image_21_mxfp8_prefill_cuda(
        x_q_u32: *const mlx_array,
        x_s_swz_u8: *const mlx_array,
        w_u32: *const mlx_array,
        w_s_swz_u8: *const mlx_array,
        out_shape: *const i32,
        out_ndim: i32,
    ) -> *mut mlx_array;
    /// CUDA SM80+ `C == 4096` BF16 scale-only AdaLN + LayerNorm + MXFP8 quantize with precomputed FP32 `(scale + 1.0)`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_qwen_image_21_ln_mod_4096_mxfp8_precomputed_cuda(
        x: *const mlx_array,
        scale_t_plus_one: *const mlx_array,
        scale_0_plus_one_opt: *const mlx_array,
        prefix_len: i64,
        eps: f32,
        out_m_opt: *mut *mut mlx_array,
        out_xq_u32: *mut *mut mlx_array,
        out_xs_swz_u8: *mut *mut mlx_array,
    ) -> bool;
    /// CUDA SM80+ `C == 4096` BF16 tanh-gated residual add + AdaLN + LayerNorm + MXFP8 quantize with precomputed FP32 params.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_mxfp8_precomputed_cuda(
        x: *const mlx_array,
        delta: *const mlx_array,
        tanh_gate_t: *const mlx_array,
        tanh_gate_0_opt: *const mlx_array,
        scale_t_plus_one: *const mlx_array,
        scale_0_plus_one_opt: *const mlx_array,
        prefix_len: i64,
        eps: f32,
        out_h_opt: *mut *mut mlx_array,
        out_m_opt: *mut *mut mlx_array,
        out_xq_u32: *mut *mut mlx_array,
        out_xs_swz_u8: *mut *mut mlx_array,
    ) -> bool;
    /// CUDA SM80+ SDPA BHSD/BSHD `[B, H, S, 128]` BF16 -> MXFP8 `(out_xq_u32 [M, H*32], out_xs_swz_u8 [pad_128(M), H*4])`.
    pub fn mlx_qwen_image_21_bhsd_to_mxfp8_cuda(
        x: *const mlx_array,
        out_xq_u32: *mut *mut mlx_array,
        out_xs_swz_u8: *mut *mut mlx_array,
    ) -> bool;
    /// CUDA SM80+ paired `[1, H, S, 128]` BF16 -> MXFP8 `(out_xq_u32 [2*S, H*32], out_xs_swz_u8 [pad_128(2*S), H*4])`.
    pub fn mlx_qwen_image_21_bhsd_pair_to_mxfp8_cuda(
        x0: *const mlx_array,
        x1: *const mlx_array,
        out_xq_u32: *mut *mut mlx_array,
        out_xs_swz_u8: *mut *mut mlx_array,
    ) -> bool;
    /// CUDA SM80+ fused SwiGLU (`[..., 2*N]` BF16, `N % 128 == 0`) -> MXFP8 `(out_xq_u32 [M, N/4], out_xs_swz_u8 [pad_128(M), pad_4(N/32)])`.
    pub fn mlx_qwen_image_21_swiglu_to_mxfp8_cuda(
        gu_bf16: *const mlx_array,
        out_xq_u32: *mut *mut mlx_array,
        out_xs_swz_u8: *mut *mut mlx_array,
    ) -> bool;
    /// True iff the active CUDA stream is on an Ada/Blackwell+ GPU (`SM >= 8.9`) supporting hardware FP8 SageAttention2.
    pub fn mlx_qwen_image_21_cuda_sage2_supported() -> bool;
    /// CUDA batched Split-KV QKV split + QK RMSNorm + interleaved FP32 3D RoPE (`[B, S, 3*H*D]` -> `(Q, K, V)` `[B, H, S, D]`).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_qwen_image_21_qkv_norm_rope_split_cuda(
        qkv: *const mlx_array,
        norm_q_w: *const mlx_array,
        norm_k_w: *const mlx_array,
        cos: *const mlx_array,
        sin: *const mlx_array,
        num_heads: i32,
        eps: f32,
        out_q: *mut *mut mlx_array,
        out_k: *mut *mut mlx_array,
        out_v: *mut *mut mlx_array,
    ) -> bool;
    /// CUDA SM80+ fused Split-KV QKV split + QK RMSNorm + RoPE + SageAttention1 (`sage_mode=1`) / SageAttention2 (`sage_mode=2`) quantization.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_qwen_image_21_qkv_norm_rope_sage_cuda(
        qkv: *const mlx_array,
        norm_q_w: *const mlx_array,
        norm_k_w: *const mlx_array,
        cos: *const mlx_array,
        sin: *const mlx_array,
        num_heads: i32,
        eps: f32,
        sage_mode: i32,
        out_q_i8: *mut *mut mlx_array,
        out_q_sc: *mut *mut mlx_array,
        out_k_i8: *mut *mut mlx_array,
        out_k_sc: *mut *mut mlx_array,
        out_k_mean: *mut *mut mlx_array,
        out_v: *mut *mut mlx_array,
        out_v_sc_opt: *mut *mut mlx_array,
    ) -> bool;
    /// CUDA SM80+ one-shot cached prefix KV `[1, H, S_pre, 128]` BF16 -> Sage1 / Sage2 quantized prefix buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_qwen_image_21_kv_prefix_to_sage_cuda(
        prefix_k: *const mlx_array,
        prefix_v: *const mlx_array,
        sage_mode: i32,
        out_k_i8: *mut *mut mlx_array,
        out_k_sc: *mut *mut mlx_array,
        out_k_mean: *mut *mut mlx_array,
        out_v: *mut *mut mlx_array,
        out_v_sc_opt: *mut *mut mlx_array,
    ) -> bool;
    /// CUDA SM80+ DiT21 Split-KV BF16 FlashAttention-2 (`out_mode`: `0=BF16`, `1=INT8`, `2=MXFP8`).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_qwen_image_21_dit_sdpa_bf16_cuda(
        q: *const mlx_array,
        cur_k: *const mlx_array,
        cur_v: *const mlx_array,
        pre_k0_opt: *const mlx_array,
        pre_v0_opt: *const mlx_array,
        pre_k1_opt: *const mlx_array,
        pre_v1_opt: *const mlx_array,
        scale: f32,
        out_mode: i32,
        out_a: *mut *mut mlx_array,
        out_b_opt: *mut *mut mlx_array,
    ) -> bool;
    /// CUDA DiT21 Split-KV SageAttention1 (`sage_mode=1`, SM80+) / SageAttention2 (`sage_mode=2`, SM89+) (`out_mode`: `0=BF16`, `1=INT8`, `2=MXFP8`).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_qwen_image_21_dit_sdpa_sage_cuda(
        sage_mode: i32,
        q_i8: *const mlx_array,
        q_sc: *const mlx_array,
        cur_k_i8: *const mlx_array,
        cur_k_sc: *const mlx_array,
        cur_k_mean_opt: *const mlx_array,
        cur_v: *const mlx_array,
        cur_v_sc_opt: *const mlx_array,
        pre_k0_i8_opt: *const mlx_array,
        pre_k0_sc_opt: *const mlx_array,
        pre_k0_mean_opt: *const mlx_array,
        pre_v0_opt: *const mlx_array,
        pre_v0_sc_opt: *const mlx_array,
        s_pre0: i64,
        pre_k1_i8_opt: *const mlx_array,
        pre_k1_sc_opt: *const mlx_array,
        pre_k1_mean_opt: *const mlx_array,
        pre_v1_opt: *const mlx_array,
        pre_v1_sc_opt: *const mlx_array,
        s_pre1: i64,
        scale: f32,
        out_mode: i32,
        out_a: *mut *mut mlx_array,
        out_b_opt: *mut *mut mlx_array,
    ) -> bool;
    /// CUDA SM80+ NHWC BF16 3x3 stride-1 pad-1 Tensor-Core Conv2d with optional bias and residual add.
    pub fn mlx_qwen_image_vae_conv2d_3x3_cuda(
        x: *const mlx_array,
        w: *const mlx_array,
        bias_opt: *const mlx_array,
        residual_opt: *const mlx_array,
    ) -> *mut mlx_array;
    /// CUDA SM80+ fused 2x nearest-neighbor upsample + NHWC BF16 3x3 stride-1 pad-1 Conv2d (on-the-fly 4-phase folding).
    pub fn mlx_qwen_image_vae_upsample2x_conv2d_3x3_cuda(
        x: *const mlx_array,
        w: *const mlx_array,
        bias_opt: *const mlx_array,
    ) -> *mut mlx_array;
    /// CUDA SM80+ NHWC BF16 3x3 stride-1 pad-1 Conv2d for small `1 <= C_out <= 16` (`C_in % 8 == 0`) with optional bias and `clamp(-1, 1)`.
    pub fn mlx_qwen_image_vae_conv2d_3x3_small_out_cuda(
        x: *const mlx_array,
        w: *const mlx_array,
        bias_opt: *const mlx_array,
        clamp_unit: bool,
    ) -> *mut mlx_array;

    // =========================================================================
    // Mistral 5 / NemoChonk AOT Metal Kernels (`mlx_nemochonk_ops.cpp`)
    // =========================================================================

    /// True when the NemoChonk AOT Metal kernels are available on the active GPU.
    pub fn mlx_nemochonk_metal_available() -> bool;

    /// True when the NemoChonk CUDA kernels are available on the active GPU.
    pub fn mlx_nemochonk_cuda_available() -> bool;

    /// Fused wide-residual read + RMSNorm: `R [T, S, D]` -> `out [T, D]` BF16.
    pub fn mlx_nemochonk_wide_read_norm(
        r: *mut mlx_array,
        read_logit: *mut mlx_array,
        norm_w: *mut mlx_array,
        eps: f32,
    ) -> *mut mlx_array;

    /// Fused dual wide-residual read + RMSNorm (single pass over `R [T, S, D]`) -> `(out_a, out_b)`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_wide_dual_read_norm(
        r: *mut mlx_array,
        read_logit_a: *mut mlx_array,
        norm_w_a: *mut mlx_array,
        read_logit_b: *mut mlx_array,
        norm_w_b: *mut mlx_array,
        eps: f32,
        out_a: *mut *mut mlx_array,
        out_b: *mut *mut mlx_array,
    ) -> bool;

    /// Fused wide-residual write: `R_out = rho * R + beta * (u_a + opt u_b)`.
    pub fn mlx_nemochonk_wide_write(
        r: *mut mlx_array,
        u_a: *mut mlx_array,
        u_b: *mut mlx_array,
        write_logit: *mut mlx_array,
        retention_logit: *mut mlx_array,
        max_forget: f32,
    ) -> *mut mlx_array;

    /// Single-dispatch fused Gated DeltaProduct decode/verify batch (`B >= 1, K >= 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_gdp_decode_batch(
        qkv_gate: *mut mlx_array,
        decay_beta: *mut mlx_array,
        conv_w: *mut mlx_array,
        a_log: *mut mlx_array,
        dt_bias: *mut mlx_array,
        o_norm_w: *mut mlx_array,
        conv_state_in: *mut mlx_array,
        rec_state_in: *mut mlx_array,
        num_householder: u32,
        decay_lower_bound: f32,
        norm_eps: f32,
        save_tape: bool,
        out_y: *mut *mut mlx_array,
        out_conv_state: *mut *mut mlx_array,
        out_rec_state: *mut *mut mlx_array,
        out_rec_tape: *mut *mut mlx_array,
        out_conv_tape: *mut *mut mlx_array,
    ) -> bool;

    /// Zero-copy multi-lane Gated DeltaProduct decode (`K == 1`, standalone per-lane states).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_gdp_decode_lanes(
        qkv_gate: *mut mlx_array,
        decay_beta: *mut mlx_array,
        conv_w: *mut mlx_array,
        a_log: *mut mlx_array,
        dt_bias: *mut mlx_array,
        o_norm_w: *mut mlx_array,
        conv_states_in: *const *mut mlx_array,
        rec_states_in: *const *mut mlx_array,
        b: usize,
        num_householder: u32,
        decay_lower_bound: f32,
        norm_eps: f32,
        out_y: *mut *mut mlx_array,
        out_conv_states: *mut *mut mlx_array,
        out_rec_states: *mut *mut mlx_array,
    ) -> bool;

    /// Multi-dispatch fused Gated DeltaProduct prefill (zero CPU sync).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_gdp_prefill(
        qkv_gate: *mut mlx_array,
        decay_beta: *mut mlx_array,
        conv_w: *mut mlx_array,
        a_log: *mut mlx_array,
        dt_bias: *mut mlx_array,
        o_norm_w: *mut mlx_array,
        conv_state_in: *mut mlx_array,
        rec_state_in: *mut mlx_array,
        num_householder: u32,
        decay_lower_bound: f32,
        norm_eps: f32,
        out_y: *mut *mut mlx_array,
        out_conv_state: *mut *mut mlx_array,
        out_rec_state: *mut *mut mlx_array,
    ) -> bool;

    /// Single-dispatch fused DSA paged KV (BF16/INT8/FP8_UE8M0) + indexer key store.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_dsa_kv_index_store(
        k: *mut mlx_array,
        v: *mut mlx_array,
        k_idx: *mut mlx_array,
        slot_mapping: *mut mlx_array,
        key_cache: *mut mlx_array,
        value_cache: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        index_cache: *mut mlx_array,
        index_scales: *mut mlx_array,
        kv_fmt: u32,
        fp8_round_idx: bool,
        out_key_cache: *mut *mut mlx_array,
        out_value_cache: *mut *mut mlx_array,
        out_k_scales: *mut *mut mlx_array,
        out_v_scales: *mut *mut mlx_array,
        out_index_cache: *mut *mut mlx_array,
        out_index_scales: *mut *mut mlx_array,
    ) -> bool;

    /// Decoupled in-place CUDA store for SSD-KV: writes KV to hot paged planes via
    /// `kv_slot_mapping` and optionally writes linear indexer keys (`k_idx != null`)
    /// to linear VRAM planes via `idx_slot_mapping`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_dsa_kv_index_store_decoupled_cuda(
        k: *mut mlx_array,
        v: *mut mlx_array,
        k_idx: *mut mlx_array,
        kv_slot_mapping: *mut mlx_array,
        idx_slot_mapping: *mut mlx_array,
        key_cache: *mut mlx_array,
        value_cache: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        index_cache: *mut mlx_array,
        index_scales: *mut mlx_array,
        kv_fmt: u32,
        fp8_round_idx: bool,
        out_key_cache: *mut *mut mlx_array,
        out_value_cache: *mut *mut mlx_array,
        out_k_scales: *mut *mut mlx_array,
        out_v_scales: *mut *mut mlx_array,
        out_index_cache: *mut *mut mlx_array,
        out_index_scales: *mut *mut mlx_array,
    ) -> bool;

    /// Fused DSA paged Lightning Indexer score + GPU 11-bit radix top-k -> `[Q, topk]` Int32.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_dsa_indexer_topk(
        q_idx: *mut mlx_array,
        weights: *mut mlx_array,
        index_cache: *mut mlx_array,
        index_scales: *mut mlx_array,
        block_tables: *mut mlx_array,
        q_seq_ids: *mut mlx_array,
        q_positions: *mut mlx_array,
        topk: u32,
        scale: f32,
        fp8_round_q: bool,
        max_seq_len_hint: u32,
    ) -> *mut mlx_array;

    /// Fused DSA linear-index Lightning Indexer score + GPU 11-bit radix top-k -> `[Q, topk]` Int32.
    /// Reads linear `index_cache [max_tokens, 128]` (or `[1, max_tokens, 128]`) directly with zero
    /// `block_tables` indirection.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_dsa_indexer_topk_linear_cuda(
        q_idx: *mut mlx_array,
        weights: *mut mlx_array,
        index_cache: *mut mlx_array,
        index_scales: *mut mlx_array,
        q_positions: *mut mlx_array,
        topk: u32,
        scale: f32,
        fp8_round_q: bool,
        max_seq_len_hint: u32,
    ) -> *mut mlx_array;

    /// Fused DSA linear-index single-score dual-output 11-bit radix top-k for SSD-KV ReadWave
    /// decode: emits `(sel_res [Q, topk] Int32, sel_next [Q, topk] Int32)`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_dsa_indexer_dual_topk_linear_cuda(
        q_idx: *mut mlx_array,
        weights: *mut mlx_array,
        index_cache: *mut mlx_array,
        index_scales: *mut mlx_array,
        q_positions: *mut mlx_array,
        res_bits: *mut mlx_array,
        block_size: u32,
        max_keys: u32,
        topk: u32,
        scale: f32,
        fp8_round_q: bool,
        residency_bonus: f32,
        out_sel_res: *mut *mut mlx_array,
        out_sel_next: *mut *mut mlx_array,
    ) -> bool;

    /// Fused DSA Lightning Indexer score + GPU 11-bit radix top-k with optional flat overlay
    /// index keys (`[ov_len, 128]` BF16/U8, nullable) -> `[Q, topk]` Int32.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_dsa_indexer_topk_overlay(
        q_idx: *mut mlx_array,
        weights: *mut mlx_array,
        index_cache: *mut mlx_array,
        index_scales: *mut mlx_array,
        overlay_index_keys: *mut mlx_array,
        overlay_index_scales: *mut mlx_array,
        block_tables: *mut mlx_array,
        q_seq_ids: *mut mlx_array,
        q_positions: *mut mlx_array,
        topk: u32,
        scale: f32,
        fp8_round_q: bool,
        max_seq_len_hint: u32,
    ) -> *mut mlx_array;

    /// Fused DSA paged sparse/dense MQA (`H_kv = 1, D = 256`, BF16/INT8/FP8_UE8M0) -> `[Q, H_q, 256]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_dsa_paged_mqa(
        q: *mut mlx_array,
        key_cache: *mut mlx_array,
        value_cache: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        block_tables: *mut mlx_array,
        q_seq_ids: *mut mlx_array,
        q_positions: *mut mlx_array,
        topk_indices: *mut mlx_array,
        sm_scale: f32,
        kv_fmt: u32,
        use_sparse: bool,
        max_seq_len_hint: u32,
    ) -> *mut mlx_array;

    /// Fused DSA paged sparse prefill MQA with exact online-softmax LSE stats:
    /// emits `(out [Q, H_q, 256] F32, out_m [Q, H_q] F32, out_l [Q, H_q] F32)`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_dsa_paged_mqa_prefill_sparse_lse_cuda(
        q: *mut mlx_array,
        key_cache: *mut mlx_array,
        value_cache: *mut mlx_array,
        k_scales: *mut mlx_array,
        v_scales: *mut mlx_array,
        block_tables: *mut mlx_array,
        q_seq_ids: *mut mlx_array,
        q_positions: *mut mlx_array,
        topk_indices: *mut mlx_array,
        sm_scale: f32,
        kv_fmt: u32,
        max_seq_len_hint: u32,
        out: *mut *mut mlx_array,
        out_m: *mut *mut mlx_array,
        out_l: *mut *mut mlx_array,
    ) -> bool;

    /// Vectorized `bf16(max(0, round(scale * tanh(x / scale)))^2)`.
    pub fn mlx_nemochonk_clamped_relu2(
        x: *mut mlx_array,
        scale: f32,
        round_tanh_bf16: bool,
    ) -> *mut mlx_array;

    /// Fused MoE router: sigmoid + score/logit bias + deterministic top-k + unbiased renorm -> `(U32, F32)`.
    pub fn mlx_nemochonk_moe_router(
        logits: *mut mlx_array,
        bias: *mut mlx_array,
        top_k: u32,
        routed_scale: f32,
        bias_in_logit_space: bool,
        out_indices: *mut *mut mlx_array,
        out_weights: *mut *mut mlx_array,
    ) -> bool;

    /// Fused MXFP4 latent MoE decode (`w1 + ClampedReLU2 + w2 + combine + RMSNorm`) -> `[T, D_lat]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_mxfp4_moe_decode(
        z_in: *mut mlx_array,
        w1_q: *mut mlx_array,
        w1_s: *mut mlx_array,
        w2_q: *mut mlx_array,
        w2_s: *mut mlx_array,
        indices: *mut mlx_array,
        weights: *mut mlx_array,
        norm_w: *mut mlx_array,
        clamp_scale: f32,
        norm_eps: f32,
        round_tanh_bf16: bool,
    ) -> *mut mlx_array;

    /// GPU MXFP8 pack with exact power-of-2 `qscale_weight` -> `(w_packed U32, e8m0_scales U8)`.
    pub fn mlx_nemochonk_mxfp8_pack_with_scale(
        w: *mut mlx_array,
        qscale_weight: *mut mlx_array,
        out_packed: *mut *mut mlx_array,
        out_scales: *mut *mut mlx_array,
    ) -> bool;

    /// BF16 x BF16 -> FP32 LM head (M==1 2x unrolled, M==2..3 SIMD, M>=4 Metal 4 NAX).
    pub fn mlx_nemochonk_lm_head_f32(x: *mut mlx_array, w: *mut mlx_array) -> *mut mlx_array;

    /// Fused wide-residual write + next read + RMSNorm -> `(R_out, x_next)`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_wide_write_read_norm(
        r: *mut mlx_array,
        u_a: *mut mlx_array,
        u_b: *mut mlx_array,
        write_logit: *mut mlx_array,
        retention_logit: *mut mlx_array,
        max_forget: f32,
        next_read_logit: *mut mlx_array,
        next_norm_w: *mut mlx_array,
        eps: f32,
        out_r: *mut *mut mlx_array,
        out_x: *mut *mut mlx_array,
    ) -> bool;

    /// Fused wide-residual write + dual read + RMSNorm -> `(R_out, x_a, x_b)`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_wide_write_dual_read_norm(
        r: *mut mlx_array,
        u_a: *mut mlx_array,
        u_b: *mut mlx_array,
        write_logit: *mut mlx_array,
        retention_logit: *mut mlx_array,
        max_forget: f32,
        read_logit_a: *mut mlx_array,
        norm_w_a: *mut mlx_array,
        read_logit_b: *mut mlx_array,
        norm_w_b: *mut mlx_array,
        eps: f32,
        out_r: *mut *mut mlx_array,
        out_a: *mut *mut mlx_array,
        out_b: *mut *mut mlx_array,
    ) -> bool;

    /// Deferred-fold GDP verify (`v_splits=4`, zero FP32 state tape).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_gdp_verify_deferred(
        qkv_gate: *mut mlx_array,
        decay_beta: *mut mlx_array,
        conv_w: *mut mlx_array,
        a_log: *mut mlx_array,
        dt_bias: *mut mlx_array,
        o_norm_w: *mut mlx_array,
        conv_state_in: *mut mlx_array,
        rec_state_in: *mut mlx_array,
        num_householder: u32,
        decay_lower_bound: f32,
        norm_eps: f32,
        out_y: *mut *mut mlx_array,
        out_k_hat_tape: *mut *mut mlx_array,
        out_v_tape: *mut *mut mlx_array,
        out_g_beta_tape: *mut *mut mlx_array,
        out_conv_tape: *mut *mut mlx_array,
    ) -> bool;

    /// Batched deferred GDP replay commit (`keep_steps [B]` Int32 -> `rec_state_out [B, H, 64, 128]`).
    pub fn mlx_nemochonk_gdp_replay_commit(
        rec_state_in: *mut mlx_array,
        k_hat_tape: *mut mlx_array,
        v_tape: *mut mlx_array,
        g_beta_tape: *mut mlx_array,
        keep_steps: *mut mlx_array,
    ) -> *mut mlx_array;

    /// Single-lane deferred GDP replay commit -> `[H, 64, 128]` F32.
    pub fn mlx_nemochonk_gdp_replay_commit_lane(
        rec_state_in: *mut mlx_array,
        k_hat_tape: *mut mlx_array,
        v_tape: *mut mlx_array,
        g_beta_tape: *mut mlx_array,
        lane_idx: u32,
        keep_steps: u32,
    ) -> *mut mlx_array;

    /// Batched multi-lane flat+overlay DSA Lightning Indexer score + GPU 11-bit radix top-k
    /// (`num_lanes` in `1..=8`, `ov_len` in `0..=3`, FP8 uint8 or BF16) -> `[B, topk]` Int32.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_dsa_flat_overlay_indexer_topk_lanes_cuda(
        q_idx: *mut mlx_array,
        weights: *mut mlx_array,
        k_base_ptrs: *const *mut mlx_array,
        ks_base_ptrs: *const *mut mlx_array,
        ov_k_steps: *const *mut mlx_array,
        ov_ks_steps: *const *mut mlx_array,
        base_lens: *const i32,
        ov_len: i32,
        num_lanes: i32,
        topk: i32,
        is_fp8: bool,
        out_indices: *mut *mut mlx_array,
    ) -> bool;

    /// Batched multi-lane flat+overlay Split-K MQA for MTP draft rollout
    /// (`num_lanes` in `1..=8`, `ov_len` in `0..=3`, BF16 base & overlay) -> `[B, H_q, 256]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_dsa_flat_overlay_mqa_lanes_cuda(
        q: *mut mlx_array,
        k_base_ptrs: *const *mut mlx_array,
        v_base_ptrs: *const *mut mlx_array,
        ov_k_steps: *const *mut mlx_array,
        ov_v_steps: *const *mut mlx_array,
        topk_indices: *mut mlx_array,
        base_lens: *const i32,
        ov_len: i32,
        num_lanes: i32,
        topk: i32,
        scale: f32,
        out: *mut *mut mlx_array,
    ) -> bool;

    /// Flat base + overlay split-K MQA for MTP draft steps (`dense` or `sparse`) -> `[Q, H_q, 256]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_dsa_flat_overlay_mqa(
        q: *mut mlx_array,
        k_base: *mut mlx_array,
        v_base: *mut mlx_array,
        k_ov: *mut mlx_array,
        v_ov: *mut mlx_array,
        topk_indices: *mut mlx_array,
        start_pos: u32,
        sm_scale: f32,
        use_sparse: bool,
    ) -> *mut mlx_array;

    /// GPU-grouped MXFP4 latent MoE (`T >= 2` MAX_TILE=4 grouped dedup, `T == 1` 2-dispatch decode) -> `[T, D_lat]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_mxfp4_moe_grouped(
        z_in: *mut mlx_array,
        w1_q: *mut mlx_array,
        w1_s: *mut mlx_array,
        w2_q: *mut mlx_array,
        w2_s: *mut mlx_array,
        indices: *mut mlx_array,
        weights: *mut mlx_array,
        norm_w: *mut mlx_array,
        clamp_scale: f32,
        norm_eps: f32,
        round_tanh_bf16: bool,
    ) -> *mut mlx_array;

    /// Apple10 Metal 4 NAX grouped MXFP4 latent MoE prefill (5 dispatches, 0 CB budget, BM=32/64) -> `[T, D_lat]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_mxfp4_moe_prefill(
        z_in: *mut mlx_array,
        w1_q: *mut mlx_array,
        w1_s: *mut mlx_array,
        w2_q: *mut mlx_array,
        w2_s: *mut mlx_array,
        indices: *mut mlx_array,
        weights: *mut mlx_array,
        norm_w: *mut mlx_array,
        clamp_scale: f32,
        norm_eps: f32,
        round_tanh_bf16: bool,
    ) -> *mut mlx_array;

    /// Single-dispatch GPU MXFP8 quantize (per-32 upward-pow2 UE8M0 + E4M3FN) -> `(w_u32, s_u8)`.
    pub fn mlx_nemochonk_mxfp8_quantize(
        w: *mut mlx_array,
        out_packed: *mut *mut mlx_array,
        out_scales: *mut *mut mlx_array,
    ) -> bool;

    /// AOT resident-budget BF16 linear (`w [N, K]` budget=0) with optional ClampedReLU2 epilogue -> `[..., N]` BF16.
    pub fn mlx_nemochonk_bf16_linear(
        x: *mut mlx_array,
        w: *mut mlx_array,
        clamp_relu2_scale: f32,
    ) -> *mut mlx_array;

    /// 2-stage GPU LM-head argmax (100% bit-exact with `argmax(lm_head_f32(x, w))`) -> `[...]` Int32.
    pub fn mlx_nemochonk_lm_head_argmax(x: *mut mlx_array, w: *mut mlx_array) -> *mut mlx_array;

    /// 2-stage GPU MXFP8 LM-head argmax for MTP draft steps -> `[...]` Int32.
    pub fn mlx_nemochonk_mxfp8_lm_head_argmax(
        x: *mut mlx_array,
        w_u32: *mut mlx_array,
        s_u8: *mut mlx_array,
    ) -> *mut mlx_array;

    /// AOT resident-budget MXFP8 linear (`w_u32 [N, K/4]`, `s_u8 [N, K/32]` budget=0) with optional ClampedReLU2 epilogue -> `[..., N]` BF16.
    pub fn mlx_nemochonk_mxfp8_linear(
        x: *mut mlx_array,
        w_u32: *mut mlx_array,
        s_u8: *mut mlx_array,
        clamp_relu2_scale: f32,
    ) -> *mut mlx_array;

    /// Single-dispatch AOT per-128 E4M3FN + upward-pow2 UE8M0 round-trip (`[..., 128]` BF16 -> `[..., 128]` BF16).
    pub fn mlx_nemochonk_fp8_roundtrip_128(x: *mut mlx_array) -> *mut mlx_array;

    /// Single-dispatch per-128 E4M3FN + upward-pow2 UE8M0 quantize (`[..., 128]` BF16 -> `(out_q [..., 128] U8, out_scales [..., 1] U8)`).
    pub fn mlx_nemochonk_fp8_quantize_128(
        x: *mut mlx_array,
        out_q: *mut *mut mlx_array,
        out_scales: *mut *mut mlx_array,
    ) -> bool;

    /// Single-dispatch GPU OCP MXFP4 quantize (`[..., K]` BF16/F32 -> `(w_q [..., K/2] U8, w_s [..., K/32] U8)`).
    pub fn mlx_nemochonk_mxfp4_quantize(
        w: *mut mlx_array,
        out_packed: *mut *mut mlx_array,
        out_scales: *mut *mut mlx_array,
    ) -> bool;

    /// 2-stage GPU MXFP4 LM-head argmax (`x [..., K]` BF16, `w_q [V, K/2]` U8, `w_s [V, K/32]` U8 -> `[...]` Int32).
    pub fn mlx_nemochonk_mxfp4_lm_head_argmax(
        x: *mut mlx_array,
        w_q: *mut mlx_array,
        w_s: *mut mlx_array,
    ) -> *mut mlx_array;

    /// 2-stage fused GPU MXFP4 LM-head top-16 + NaN check -> `(top16_ids [..., 16] I32, top16_vals [..., 16] F32, no_nan [...] Bool)` ascending.
    pub fn mlx_nemochonk_mxfp4_lm_head_topk16(
        x: *mut mlx_array,
        w_q: *mut mlx_array,
        w_s: *mut mlx_array,
        out_ids: *mut *mut mlx_array,
        out_vals: *mut *mut mlx_array,
        out_no_nan: *mut *mut mlx_array,
    ) -> bool;

    /// Single-SG GPU sparse top-16 sampler (`[M, 16]` -> `(sampled_ids [M] I32, sparse_ids [M, eff_k] I32, sparse_probs [M, eff_k] F32)`).
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_sparse_topk16_sample(
        top16_ids: *mut mlx_array,
        top16_vals: *mut mlx_array,
        no_nan: *mut mlx_array,
        uniforms: *mut mlx_array,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        vocab_size: i32,
        temperature_first: bool,
        out_sampled: *mut *mut mlx_array,
        out_sparse_ids: *mut *mut mlx_array,
        out_sparse_probs: *mut *mut mlx_array,
    ) -> bool;

    /// Zero-copy multi-lane deferred-fold GDP verify (`B >= 1, K >= 1`, chunked by 8 lanes).
    /// `conv_states_in` / `rec_states_in` may be null for zero-initialized state.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_gdp_verify_deferred_lanes(
        qkv_gate: *mut mlx_array,
        decay_beta: *mut mlx_array,
        conv_w: *mut mlx_array,
        a_log: *mut mlx_array,
        dt_bias: *mut mlx_array,
        o_norm_w: *mut mlx_array,
        conv_states_in: *const *mut mlx_array,
        rec_states_in: *const *mut mlx_array,
        b: usize,
        num_householder: u32,
        decay_lower_bound: f32,
        norm_eps: f32,
        out_y: *mut *mut mlx_array,
        out_k_hat_tape: *mut *mut mlx_array,
        out_v_tape: *mut *mut mlx_array,
        out_g_beta_tape: *mut *mut mlx_array,
    ) -> bool;

    /// Zero-copy multi-lane deferred GDP replay commit (`B >= 1`, chunked by 4/8 lanes):
    /// rebuilds `B` standalone `[3, C_conv]` BF16 conv states from `(conv_states_in, qkv_gate)`
    /// and replays `B` standalone `[H, 64, 128]` F32 rec states.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_nemochonk_gdp_replay_commit_lanes(
        rec_states_in: *const *mut mlx_array,
        conv_states_in: *const *mut mlx_array,
        k_hat_tape: *mut mlx_array,
        v_tape: *mut mlx_array,
        g_beta_tape: *mut mlx_array,
        qkv_gate: *mut mlx_array,
        keep_steps: *const u32,
        b: usize,
        out_conv_states: *mut *mut mlx_array,
        out_rec_states: *mut *mut mlx_array,
    ) -> bool;

    /// Single-dispatch fused split-output BF16 linear (`w [N, K]` -> `(out0 [..., split_n], out1 [..., N - split_n])`).
    pub fn mlx_nemochonk_bf16_linear_split2(
        x: *mut mlx_array,
        w: *mut mlx_array,
        split_n: u32,
        out0: *mut *mut mlx_array,
        out1: *mut *mut mlx_array,
    ) -> bool;

    /// Parallel cold NVRTC precompile for all 5 NemoChonk CUDA kernel modules
    /// (DSA, LM head, MoE, GDP, wide residual) on SM >= 80; no-op off CUDA.
    pub fn mlx_nemochonk_cuda_precompile();

    /// Parallel cold NVRTC precompile for Muse-Glimmer CUDA kernel modules
    /// (KQuantFew, KQuantPrefill, Hy4 NVFP4, PagedOps, Inkling2 path commit,
    /// DFlash2 tree, FusedOps) on SM >= 80; no-op off CUDA.
    pub fn mlx_muse_glimmer_cuda_precompile();

    /// Parallel cold NVRTC precompile for NVFP4 Muse-Glimmer checkpoints
    /// (Hy4 NVFP4 few/prefill/fp4tc + PagedOps + DFlash2 + FusedOps, skipping K-quant).
    pub fn mlx_muse_glimmer_cuda_precompile_nvfp4();

    /// Parallel cold NVRTC precompile for K-quant Muse-Glimmer checkpoints
    /// (KQuantFew/Prefill + PagedOps + DFlash2 + FusedOps, skipping NVFP4).
    pub fn mlx_muse_glimmer_cuda_precompile_kquant();
}

/// Path to the prebuilt `paged_attn.metallib` compiled by `mlx-sys/build.rs`.
pub const PAGED_ATTN_METALLIB_PATH: &str = concat!(env!("OUT_DIR"), "/paged_attn.metallib");

/// `mlx_kquant_matmul_q4k_topk64` `flags` bit: skip full-vocab online-softmax
/// mass reduction and emit deterministic zero `[M, 3]` masses.
pub const MLX_KQUANT_TOPK64_FLAG_SKIP_MASS: u32 = 1 << 0;

/// `mlx_kquant_matmul_q4k_topk64` `flags` bit: emit `(out_ids, out_vals)` in
/// ascending `(val ASC, id DESC)` order (max / smallest-id tie at `top_k - 1`).
pub const MLX_KQUANT_TOPK64_FLAG_ASCENDING: u32 = 1 << 1;

/// TEST-ONLY: the planes' test-only kernels (the decode checks and the fp32
/// epilogue fault kernels), linked by build.rs beside `paged_attn.metallib`
/// and never shipped.
pub const GGUF_PLANES_TEST_METALLIB: &std::ffi::CStr = match std::ffi::CStr::from_bytes_with_nul(
    concat!(env!("OUT_DIR"), "/gguf_planes_test.metallib\0").as_bytes(),
) {
    Ok(path) => path,
    Err(_) => panic!("the test metallib path has an inner NUL"),
};

/// TEST-ONLY: points the planes' test kernels at
/// [`GGUF_PLANES_TEST_METALLIB`], for every thread of this process.
pub fn gguf_planes_use_test_library() {
    // Match `mlx.metallib` / `paged_attn.metallib`: prefer a test metallib
    // colocated beside the running test binary (for artifact-sharded CI runs
    // where `OUT_DIR` does not exist), falling back to the build-time path.
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let colocated = dir.join("gguf_planes_test.metallib");
        if colocated.is_file()
            && let Ok(cstr) = std::ffi::CString::new(colocated.as_os_str().as_encoded_bytes())
        {
            // SAFETY: `cstr` is a valid NUL-terminated path; the bridge copies it.
            unsafe { mlx_test_gguf_planes_test_library(cstr.as_ptr()) };
            return;
        }
    }
    // SAFETY: a NUL-terminated path; the bridge copies it.
    unsafe { mlx_test_gguf_planes_test_library(GGUF_PLANES_TEST_METALLIB.as_ptr()) }
}

#[cfg(all(test, target_os = "macos"))]
mod nocache_reader_tests {
    use super::*;

    #[test]
    fn nocache_reader_parallel_exception_drains_all_workers() {
        let path = std::env::temp_dir().join(format!(
            "mlx_nocache_parallel_drain_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        {
            let file = std::fs::File::create(&path).expect("create sparse 32 MiB test file");
            file.set_len(32 * 1024 * 1024)
                .expect("set_len 32 MiB sparse file");
        }
        let c_path = std::ffi::CString::new(path.to_str().expect("utf-8 temp path")).unwrap();
        let ok = unsafe { mlx_nocache_reader_test_parallel_exception_drain(c_path.as_ptr()) };
        let _ = std::fs::remove_file(&path);
        assert!(
            ok,
            "NocacheFdReader::read_range_parallel must wait for all worker futures to complete before unwinding on exception"
        );
    }
}
