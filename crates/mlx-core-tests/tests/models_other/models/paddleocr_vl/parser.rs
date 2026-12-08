use mlx_core::models::paddleocr_vl::parser::{
    ElementType, OutputFormat, ParserConfig, escape_html, format_document_internal,
    parse_paddle_response, parse_table_row, parse_vlm_output_internal,
};

mod tests {
    use super::*;

    #[test]
    fn test_parse_simple_text() {
        let doc = parse_vlm_output_internal("Hello World");
        assert_eq!(doc.elements.len(), 1);
        assert_eq!(doc.elements[0].element_type, ElementType::Paragraph);
        assert_eq!(
            doc.elements[0].paragraph.as_ref().unwrap().content,
            "Hello World"
        );
    }

    #[test]
    fn test_parse_text_with_newlines() {
        let doc = parse_vlm_output_internal("Line 1<nl>Line 2<nl>Line 3");
        assert_eq!(doc.elements.len(), 1);
        assert_eq!(doc.elements[0].element_type, ElementType::Paragraph);
        assert_eq!(
            doc.elements[0].paragraph.as_ref().unwrap().content,
            "Line 1\nLine 2\nLine 3"
        );
    }

    #[test]
    fn test_parse_table_with_cells() {
        let doc =
            parse_vlm_output_internal("<fcel>Header 1<ecel><ecel><nl><fcel>Row 1<ecel><ecel>");
        assert_eq!(doc.elements.len(), 1);
        assert_eq!(doc.elements[0].element_type, ElementType::Table);

        let table = doc.elements[0].table.as_ref().unwrap();
        assert_eq!(table.rows.len(), 2);
    }

    #[test]
    fn test_format_markdown() {
        let doc = parse_vlm_output_internal("<fcel>Name<ecel><ecel><nl><fcel>Alice<ecel><ecel>");
        let cfg = ParserConfig {
            format: Some(OutputFormat::Markdown),
            ..Default::default()
        };
        let formatted = format_document_internal(&doc, &cfg);

        assert!(formatted.contains("|"));
        assert!(formatted.contains("Name"));
        assert!(formatted.contains("Alice"));
        assert!(formatted.contains("---"));
    }

    #[test]
    fn test_format_html() {
        let doc = parse_vlm_output_internal("<fcel>Name<ecel><ecel><nl><fcel>Alice<ecel><ecel>");
        let cfg = ParserConfig {
            format: Some(OutputFormat::Html),
            ..Default::default()
        };
        let formatted = format_document_internal(&doc, &cfg);

        assert!(formatted.contains("<table>"));
        assert!(formatted.contains("<th>"));
        assert!(formatted.contains("<td>"));
        assert!(formatted.contains("</table>"));
    }

    #[test]
    fn test_format_plain() {
        let doc = parse_vlm_output_internal("<fcel>Name<ecel><ecel><nl><fcel>Alice<ecel><ecel>");
        let cfg = ParserConfig {
            format: Some(OutputFormat::Plain),
            ..Default::default()
        };
        let formatted = format_document_internal(&doc, &cfg);

        assert!(!formatted.contains("|"));
        assert!(formatted.contains("Name"));
        assert!(formatted.contains("Alice"));
    }

    #[test]
    fn test_parse_paddle_response() {
        let text = "<fcel>Header<ecel><ecel><nl><fcel>Data<ecel><ecel>";
        let result = parse_paddle_response(
            text.to_string(),
            Some(ParserConfig {
                format: Some(OutputFormat::Markdown),
                ..Default::default()
            }),
        );

        assert!(result.contains("|"));
        assert!(result.contains("Header"));
        assert!(result.contains("Data"));
    }

    #[test]
    fn test_escape_html() {
        assert_eq!(escape_html("<script>"), "&lt;script&gt;");
        assert_eq!(escape_html("a & b"), "a &amp; b");
        assert_eq!(escape_html("\"quote\""), "&quot;quote&quot;");
    }

    #[test]
    fn test_handle_mixed_content() {
        let doc = parse_vlm_output_internal("Title<nl><fcel>Cell 1<ecel><ecel><nl>Footer text");
        // Should have at least 2 elements (paragraph before table, table, possibly paragraph after)
        assert!(doc.elements.len() >= 2);
    }

    #[test]
    fn test_format_raw() {
        let doc = parse_vlm_output_internal("Simple text<nl>More text");
        let cfg = ParserConfig {
            format: Some(OutputFormat::Raw),
            ..Default::default()
        };
        let formatted = format_document_internal(&doc, &cfg);

        assert!(formatted.contains("Simple text"));
        assert!(formatted.contains("More text"));
    }

    #[test]
    fn test_parse_and_format_default_markdown() {
        let text = "<fcel>A<ecel><ecel>";
        // Default config should use markdown
        let result = parse_paddle_response(text.to_string(), None);
        assert!(result.contains("|"));
    }

    #[test]
    fn test_real_world_ocr_output() {
        let text = "Trunch Parish Council<lcel><nl><ecel><ecel><nl>\
            <fcel>BANK RECONCILIATION AS AT 31ST OCTOBER 2019<lcel><nl>\
            <fcel>Account:<ecel><nl>\
            <fcel>BANK STATEMENT BALANCE £14,389.43<ecel>";

        let doc = parse_vlm_output_internal(text);

        // Should have at least one element
        assert!(!doc.elements.is_empty());

        // When formatted as markdown, should contain key text
        let cfg = ParserConfig {
            format: Some(OutputFormat::Markdown),
            ..Default::default()
        };
        let md = format_document_internal(&doc, &cfg);
        assert!(md.contains("Trunch Parish Council"));
        assert!(md.contains("BANK RECONCILIATION"));
    }

    #[test]
    fn test_utf8_multibyte_characters() {
        // Test with Chinese characters (3 bytes each in UTF-8)
        // This was the original bug: using byte indices with .chars().nth(i) corrupted text
        let text = "你好<fcel>中文<ecel><fcel>测试<rcel>";
        let row = parse_table_row(text);

        // Cells created:
        // 1. "你好" (content before <fcel>)
        // 2. "中文" (content before <ecel>)
        // 3. empty (from <ecel>)
        // 4. "测试" (content before <rcel>)
        assert_eq!(row.cells.len(), 4);
        assert_eq!(row.cells[0].content, "你好");
        assert!(!row.cells[0].is_empty);
        assert_eq!(row.cells[1].content, "中文");
        assert!(!row.cells[1].is_empty);
        assert!(row.cells[2].is_empty); // <ecel> creates empty cell
        assert_eq!(row.cells[3].content, "测试");
        assert!(!row.cells[3].is_empty);

        // Test full document parsing with UTF-8
        let doc_text = "<fcel>名前<ecel><nl><fcel>田中<ecel>";
        let doc = parse_vlm_output_internal(doc_text);

        assert_eq!(doc.elements.len(), 1);
        assert_eq!(doc.elements[0].element_type, ElementType::Table);

        let table = doc.elements[0].table.as_ref().unwrap();
        assert_eq!(table.rows.len(), 2);
        assert_eq!(table.rows[0].cells[0].content, "名前");
        assert_eq!(table.rows[1].cells[0].content, "田中");

        // Test markdown formatting preserves UTF-8
        let cfg = ParserConfig {
            format: Some(OutputFormat::Markdown),
            ..Default::default()
        };
        let md = format_document_internal(&doc, &cfg);
        assert!(md.contains("名前"));
        assert!(md.contains("田中"));
    }

    #[test]
    fn test_utf8_mixed_scripts() {
        // Test with mixed scripts: Japanese, emoji, and ASCII
        let text = "<fcel>こんにちは🌸<ecel><fcel>Hello世界<rcel>";
        let row = parse_table_row(text);

        // Cells created:
        // 1. "こんにちは🌸" (content before <ecel>)
        // 2. empty (from <ecel>)
        // 3. "Hello世界" (content before <rcel>)
        assert_eq!(row.cells.len(), 3);
        assert_eq!(row.cells[0].content, "こんにちは🌸");
        assert!(!row.cells[0].is_empty);
        assert!(row.cells[1].is_empty); // <ecel> creates empty cell
        assert_eq!(row.cells[2].content, "Hello世界");
        assert!(!row.cells[2].is_empty);
    }

    #[test]
    fn test_format_json_simple_table() {
        let doc = parse_vlm_output_internal("<fcel>Name<ecel><ecel><nl><fcel>Alice<ecel><ecel>");
        let cfg = ParserConfig {
            format: Some(OutputFormat::Json),
            ..Default::default()
        };
        let json_str = format_document_internal(&doc, &cfg);
        let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        let elements = parsed["elements"].as_array().unwrap();
        assert_eq!(elements.len(), 1);
        assert_eq!(elements[0]["elementType"], "Table");

        let rows = elements[0]["table"]["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["cells"][0]["content"], "Name");
        assert_eq!(rows[0]["cells"][0]["isEmpty"], false);
        assert_eq!(rows[1]["cells"][0]["content"], "Alice");
    }

    #[test]
    fn test_format_json_mixed_content() {
        let doc =
            parse_vlm_output_internal("Title text<nl><fcel>Cell 1<ecel><ecel><nl>Footer text");
        let cfg = ParserConfig {
            format: Some(OutputFormat::Json),
            ..Default::default()
        };
        let json_str = format_document_internal(&doc, &cfg);
        let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        let elements = parsed["elements"].as_array().unwrap();
        assert!(elements.len() >= 2);

        // Find paragraph and table elements
        let has_paragraph = elements.iter().any(|e| e["elementType"] == "Paragraph");
        let has_table = elements.iter().any(|e| e["elementType"] == "Table");
        assert!(has_paragraph);
        assert!(has_table);
    }

    #[test]
    fn test_format_json_roundtrip() {
        // Use <lcel> between cells (left-cell boundary) to avoid empty cells from <ecel>
        let doc = parse_vlm_output_internal(
            "<fcel>Header A<lcel>Header B<ecel><nl><fcel>Val 1<lcel>Val 2<ecel>",
        );
        let cfg = ParserConfig {
            format: Some(OutputFormat::Json),
            ..Default::default()
        };
        let json_str = format_document_internal(&doc, &cfg);

        // Parse back and verify structure
        let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        let elements = parsed["elements"].as_array().unwrap();
        assert_eq!(elements.len(), 1);

        let rows = elements[0]["table"]["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 2);

        // Verify header row
        let header_cells = rows[0]["cells"].as_array().unwrap();
        assert_eq!(header_cells[0]["content"], "Header A");
        assert_eq!(header_cells[1]["content"], "Header B");

        // Verify data row
        let data_cells = rows[1]["cells"].as_array().unwrap();
        assert_eq!(data_cells[0]["content"], "Val 1");
        assert_eq!(data_cells[1]["content"], "Val 2");
    }
}
