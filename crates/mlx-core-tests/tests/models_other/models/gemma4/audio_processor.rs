mod tests {
    use mlx_core::array::{DType, MxArray};
    use mlx_core::models::gemma4::audio_processor::*;

    fn dims(arr: &MxArray) -> Vec<i64> {
        let nd = arr.ndim().unwrap();
        (0..nd).map(|i| arr.shape_at(i).unwrap()).collect()
    }

    fn read_frames(arr: &MxArray, n_frames: i64, s: i64) -> Vec<f32> {
        let a = arr.astype(DType::Float32).unwrap();
        a.eval();
        (0..(n_frames * s))
            .map(|i| a.item_at_float32(i as usize).unwrap())
            .collect()
    }

    #[test]
    fn frames_exact_multiple_one_frame() {
        let pcm: Vec<f32> = (0..640).map(|i| i as f32).collect();
        let frames = frames_from_pcm(&pcm, 640).unwrap();
        assert_eq!(dims(&frames), vec![1, 640]);
        let flat = read_frames(&frames, 1, 640);
        // No scaling: sample x reads back as x.
        assert_eq!(flat[0], 0.0);
        assert_eq!(flat[639], 639.0);
    }

    #[test]
    fn frames_pads_partial_tail_with_zeros() {
        // N=641 → pad to 1280 → 2 frames; tail (positions 641..1279) zero-filled.
        let pcm: Vec<f32> = (0..641).map(|i| (i + 1) as f32).collect();
        let frames = frames_from_pcm(&pcm, 640).unwrap();
        assert_eq!(dims(&frames), vec![2, 640]);
        let flat = read_frames(&frames, 2, 640);
        // Real samples pass through unscaled.
        assert_eq!(flat[0], 1.0);
        assert_eq!(flat[640], 641.0); // first sample of row 2 = the 641st sample
        // Everything after the real samples is zero-padding.
        for &v in &flat[641..] {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn frames_two_full_frames() {
        let pcm: Vec<f32> = vec![0.5; 1280];
        let frames = frames_from_pcm(&pcm, 640).unwrap();
        assert_eq!(dims(&frames), vec![2, 640]);
        let flat = read_frames(&frames, 2, 640);
        assert!(flat.iter().all(|&v| v == 0.5), "no scaling applied");
    }

    #[test]
    fn frames_empty_waveform_zero_frames() {
        let frames = frames_from_pcm(&[], 640).unwrap();
        assert_eq!(dims(&frames), vec![0, 640]);
    }

    #[test]
    fn expand_audio_one_placeholder() {
        // [..., AUDIO, ...] with n=3 → [..., BOA, A, A, A, EOA, ...].
        let tokens: Vec<u32> = vec![10, 258881, 11];
        let out = expand_audio_tokens(&tokens, &[3], 258881, 256000, 258883).unwrap();
        assert_eq!(out, vec![10, 256000, 258881, 258881, 258881, 258883, 11]);
        // Exactly n audio tokens between the markers.
        let audio_count = out.iter().filter(|&&t| t == 258881).count();
        assert_eq!(audio_count, 3);
    }

    #[test]
    fn expand_audio_two_placeholders() {
        let tokens: Vec<u32> = vec![258881, 7, 258881];
        let out = expand_audio_tokens(&tokens, &[1, 2], 258881, 256000, 258883).unwrap();
        assert_eq!(
            out,
            vec![256000, 258881, 258883, 7, 256000, 258881, 258881, 258883]
        );
    }

    #[test]
    fn expand_audio_count_mismatch_errors() {
        let tokens: Vec<u32> = vec![258881];
        // 1 placeholder but 2 frame counts → error.
        assert!(expand_audio_tokens(&tokens, &[1, 2], 258881, 256000, 258883).is_err());
    }

    #[test]
    fn expand_audio_no_placeholder_passthrough() {
        let tokens: Vec<u32> = vec![1, 2, 3];
        let out = expand_audio_tokens(&tokens, &[], 258881, 256000, 258883).unwrap();
        assert_eq!(out, tokens);
    }

    #[test]
    fn expand_audio_no_placeholder_with_clip_errors() {
        let tokens: Vec<u32> = vec![2, 10, 11];
        let error = expand_audio_tokens(&tokens, &[3], 258881, 256000, 258883)
            .expect_err("missing checkpoint-template audio placeholder must fail");
        assert!(error.to_string().contains("0 audio placeholder(s)"));
    }

    /// Build a minimal RIFF/WAVE byte stream for testing.
    fn build_wav(
        audio_format: u16,
        num_channels: u16,
        sample_rate: u32,
        bits_per_sample: u16,
        data: &[u8],
    ) -> Vec<u8> {
        let block_align = num_channels * (bits_per_sample / 8);
        let byte_rate = sample_rate * block_align as u32;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36u32 + data.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&audio_format.to_le_bytes());
        out.extend_from_slice(&num_channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits_per_sample.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn decode_wav_pcm16_mono_roundtrip() {
        // i16 samples → f32 / 32768.0.
        let samples: [i16; 4] = [0, 16384, -32768, 32767];
        let mut data = Vec::new();
        for s in samples {
            data.extend_from_slice(&s.to_le_bytes());
        }
        let wav = build_wav(1, 1, 16_000, 16, &data);
        let pcm = decode_wav_to_pcm(&wav).unwrap();
        assert_eq!(pcm.len(), 4);
        assert_eq!(pcm[0], 0.0);
        assert_eq!(pcm[1], 0.5);
        assert_eq!(pcm[2], -1.0);
        assert!((pcm[3] - 32767.0 / 32768.0).abs() < 1e-9);
    }

    #[test]
    fn decode_wav_stereo_downmix_to_mono() {
        // 2 frames, 2 channels: frame0 = (0, 32768→0.5*2?), use simple values.
        // frame0 L=1.0(32767≈), R=0.0 → mean ≈ 0.5; frame1 L=-1.0, R=1.0 → mean ≈ 0.
        let interleaved: [i16; 4] = [16384, 0, -32768, 16384];
        let mut data = Vec::new();
        for s in interleaved {
            data.extend_from_slice(&s.to_le_bytes());
        }
        let wav = build_wav(1, 2, 16_000, 16, &data);
        let pcm = decode_wav_to_pcm(&wav).unwrap();
        assert_eq!(pcm.len(), 2, "2 stereo frames downmix to 2 mono samples");
        // frame0: (0.5 + 0.0)/2 = 0.25
        assert!((pcm[0] - 0.25).abs() < 1e-6);
        // frame1: (-1.0 + 0.5)/2 = -0.25
        assert!((pcm[1] - (-0.25)).abs() < 1e-6);
    }

    #[test]
    fn decode_wav_float32_mono() {
        let samples: [f32; 3] = [0.0, 0.5, -0.75];
        let mut data = Vec::new();
        for s in samples {
            data.extend_from_slice(&s.to_le_bytes());
        }
        let wav = build_wav(3, 1, 16_000, 32, &data);
        let pcm = decode_wav_to_pcm(&wav).unwrap();
        assert_eq!(pcm, vec![0.0, 0.5, -0.75]);
    }

    #[test]
    fn decode_wav_rejects_non_16khz() {
        let data: [u8; 4] = [0, 0, 0, 0];
        let wav = build_wav(1, 1, 44_100, 16, &data);
        let err = decode_wav_to_pcm(&wav).unwrap_err();
        assert!(
            err.reason.contains("16 kHz"),
            "error should mention 16 kHz: {}",
            err.reason
        );
    }

    #[test]
    fn decode_wav_rejects_truncated_and_garbage() {
        // Not RIFF.
        assert!(decode_wav_to_pcm(b"not a wav file at all").is_err());
        // Too short.
        assert!(decode_wav_to_pcm(&[0u8; 4]).is_err());
        // RIFF/WAVE header but a data chunk claiming more bytes than present.
        let mut wav = build_wav(1, 1, 16_000, 16, &[0u8; 8]);
        // Corrupt the data chunk size to claim a huge length.
        let len = wav.len();
        wav[len - 8 - 4..len - 8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        assert!(decode_wav_to_pcm(&wav).is_err());
    }

    #[test]
    fn decode_wav_skips_unknown_chunks() {
        // Insert a "LIST" chunk between fmt and data; it must be skipped.
        let samples: [i16; 2] = [16384, -16384];
        let mut data = Vec::new();
        for s in samples {
            data.extend_from_slice(&s.to_le_bytes());
        }
        let mut wav = build_wav(1, 1, 16_000, 16, &data);
        // Rebuild with an extra LIST chunk after fmt (offset 36 = after fmt).
        let mut with_list = Vec::new();
        with_list.extend_from_slice(&wav[0..36]); // RIFF/WAVE + fmt
        let list_body = b"INFOtest";
        with_list.extend_from_slice(b"LIST");
        with_list.extend_from_slice(&(list_body.len() as u32).to_le_bytes());
        with_list.extend_from_slice(list_body);
        with_list.extend_from_slice(&wav[36..]); // data chunk
        // Fix RIFF size.
        let riff_size = (with_list.len() - 8) as u32;
        with_list[4..8].copy_from_slice(&riff_size.to_le_bytes());
        wav = with_list;
        let pcm = decode_wav_to_pcm(&wav).unwrap();
        assert_eq!(pcm.len(), 2);
        assert!((pcm[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn expand_audio_zero_frames_placeholder() {
        // Empty audio (0 frames) expands to BOA+EOA with NO audio-token positions.
        // Paired with `frames_empty_waveform_zero_frames` (features [0,640]), this
        // gives mask_count == feature_count == 0, which `build_gemma4_audio_embeds`
        // short-circuits before the (modulo-zero) masked_scatter.
        let tokens: Vec<u32> = vec![10, 258881, 11];
        let out = expand_audio_tokens(&tokens, &[0], 258881, 256000, 258883).unwrap();
        assert_eq!(out, vec![10, 256000, 258883, 11]);
        assert_eq!(
            out.iter().filter(|&&t| t == 258881).count(),
            0,
            "zero-frame audio yields no audio-token positions"
        );
    }
}
