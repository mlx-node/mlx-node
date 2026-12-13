mod clef2;
mod encoding;
mod head;

/// Run the public model-thread path on either a raw checkpoint or a bundle.
#[tokio::test]
#[ignore = "set MLX_CLEF2_PATH to a BF16 directory or converted GGUF"]
async fn clef2_checkpoint() {
    use mlx_core::models::clef::{ClefCancellation, ClefModel};
    use serde_json::{Value, json};
    let model = ClefModel::load(std::env::var("MLX_CLEF2_PATH").unwrap())
        .await
        .unwrap();
    let text = json!({"state":"2+2=4","questions":{"correct":{"type":"noul"}}});
    let cancel = ClefCancellation::new();
    cancel.cancel();
    let err = model
        .decide_json(text.to_string(), Some(&cancel))
        .await
        .unwrap_err();
    assert!(err.reason.contains("cancelled"));
    let mut cases = vec![text];
    if std::env::var_os("MLX_CLEF2_IMAGES").is_some() {
        let rgb = image::RgbImage::from_pixel(256, 256, image::Rgb([255, 0, 0]));
        let mut encoded = std::io::Cursor::new(Vec::new());
        rgb.write_to(&mut encoded, image::ImageFormat::Png).unwrap();
        let png = base64_simd::STANDARD.encode_to_string(encoded.get_ref());
        cases.push(json!({"state":"What color is the image?","images":[{"content_type":"image/png","base64":png}],
            "questions":{"color":{"type":"choice","criteria":{"blue":"Blue","red":"Red"}}}}));
    }
    for (i, case) in cases.iter().enumerate() {
        let raw = model.decide_json(case.to_string(), None).await.unwrap();
        eprintln!("{raw}");
        let result: Value = serde_json::from_str(&raw).unwrap();
        let probs = result["questions"][0]["probabilities"].as_array().unwrap();
        assert_eq!(probs.len(), 2);
        assert!((probs.iter().map(|v| v.as_f64().unwrap()).sum::<f64>() - 1.0).abs() < 1e-4);
        assert!(probs[i].as_f64().unwrap() > 0.5);
        if i == 0 {
            assert_eq!(result["input_tokens"], 142);
        }
    }
    model.dispose().await.unwrap();
    model.dispose().await.unwrap();
}
