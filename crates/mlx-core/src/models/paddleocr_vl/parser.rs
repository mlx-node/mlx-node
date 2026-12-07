/**
 * PaddleOCR-VL Output Parser
 *
 * Parses structured table tokens from VLM output into a document structure,
 * then formats it according to user preferences (plain text, markdown, etc.)
 *
 * Table tokens used by PaddleOCR-VL:
 * - <nl>   : newline / row separator
 * - <lcel> : left cell boundary
 * - <ecel> : empty cell / cell end
 * - <fcel> : first cell in row
 * - <bcel> : blank/bottom cell
 * - <rcel> : right cell boundary
 */
use napi::bindgen_prelude::Buffer;
use napi_derive::napi;
use rust_xlsxwriter::{Format, Workbook};
use serde_json::{Value, json};
use unicode_width::UnicodeWidthStr;

/// A single cell in a table
#[napi(object)]
#[derive(Debug, Clone)]
pub struct TableCell {
    pub content: String,
    pub is_empty: bool,
}

/// A row in a table
#[napi(object)]
#[derive(Debug, Clone)]
pub struct TableRow {
    pub cells: Vec<TableCell>,
}

/// A table structure
#[napi(object)]
#[derive(Debug, Clone)]
pub struct Table {
    pub rows: Vec<TableRow>,
}

/// A text paragraph
#[napi(object)]
#[derive(Debug, Clone)]
pub struct Paragraph {
    pub content: String,
}

/// Document element type
#[napi(string_enum)]
#[derive(Debug, Clone, PartialEq)]
pub enum ElementType {
    Table,
    Paragraph,
}

/// Document element - either a table or paragraph
#[napi(object)]
#[derive(Debug, Clone)]
pub struct DocumentElement {
    pub element_type: ElementType,
    /// Table data (only present if element_type is Table)
    pub table: Option<Table>,
    /// Paragraph data (only present if element_type is Paragraph)
    pub paragraph: Option<Paragraph>,
}

/// Parsed document structure
#[napi(object)]
#[derive(Debug, Clone)]
pub struct ParsedDocument {
    pub elements: Vec<DocumentElement>,
}

/// Output format options
#[napi(string_enum)]
#[derive(Debug, Clone, PartialEq, Default)]
pub enum OutputFormat {
    /// Raw output with minimal processing
    Raw,
    /// Plain text with aligned columns
    Plain,
    /// Markdown tables
    #[default]
    Markdown,
    /// HTML tables
    Html,
    /// JSON structured output
    Json,
}

/// Parser configuration
#[napi(object)]
#[derive(Debug, Clone)]
pub struct ParserConfig {
    /// Output format (default: 'markdown')
    pub format: Option<OutputFormat>,
    /// Whether to trim whitespace from cells (default: true)
    pub trim_cells: Option<bool>,
    /// Whether to collapse empty rows (default: true)
    pub collapse_empty_rows: Option<bool>,
}

impl Default for ParserConfig {
    fn default() -> Self {
        Self {
            format: Some(OutputFormat::Markdown),
            trim_cells: Some(true),
            collapse_empty_rows: Some(true),
        }
    }
}

/// Parse VLM output into structured document
#[cfg(not(feature = "test-hooks"))]
fn parse_vlm_output_internal(text: &str) -> ParsedDocument {
    parse_vlm_output_internal_impl(text)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn parse_vlm_output_internal(text: &str) -> ParsedDocument {
    parse_vlm_output_internal_impl(text)
}

fn parse_vlm_output_internal_impl(text: &str) -> ParsedDocument {
    let mut elements: Vec<DocumentElement> = Vec::new();

    // Split by <nl> to get rows/lines
    let parts: Vec<&str> = text.split("<nl>").collect();

    let mut current_table: Option<Table> = None;
    let mut current_paragraph = String::new();

    for part in parts {
        // Check if this part contains table cell markers
        let has_table_tokens = part.contains("<lcel>")
            || part.contains("<fcel>")
            || part.contains("<ecel>")
            || part.contains("<rcel>")
            || part.contains("<bcel>");

        if has_table_tokens {
            // If we have pending paragraph text, save it
            let trimmed = current_paragraph.trim();
            if !trimmed.is_empty() {
                elements.push(DocumentElement {
                    element_type: ElementType::Paragraph,
                    table: None,
                    paragraph: Some(Paragraph {
                        content: trimmed.to_string(),
                    }),
                });
                current_paragraph.clear();
            }

            // Start a new table if needed
            if current_table.is_none() {
                current_table = Some(Table { rows: Vec::new() });
            }

            // Parse this row
            let row = parse_table_row(part);
            if let Some(ref mut table) = current_table {
                table.rows.push(row);
            }
        } else {
            // This is regular text
            // If we have a table in progress, save it
            if let Some(table) = current_table.take() {
                elements.push(DocumentElement {
                    element_type: ElementType::Table,
                    table: Some(table),
                    paragraph: None,
                });
            }

            // Add to current paragraph
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                if !current_paragraph.is_empty() {
                    current_paragraph.push('\n');
                }
                current_paragraph.push_str(trimmed);
            }
        }
    }

    // Save any remaining content
    if let Some(table) = current_table {
        elements.push(DocumentElement {
            element_type: ElementType::Table,
            table: Some(table),
            paragraph: None,
        });
    }
    let trimmed = current_paragraph.trim();
    if !trimmed.is_empty() {
        elements.push(DocumentElement {
            element_type: ElementType::Paragraph,
            table: None,
            paragraph: Some(Paragraph {
                content: trimmed.to_string(),
            }),
        });
    }

    ParsedDocument { elements }
}

/// All recognized cell marker tags
const CELL_MARKERS: [&str; 5] = ["<fcel>", "<ecel>", "<lcel>", "<rcel>", "<bcel>"];

/// Check if the string at given byte position starts with a cell marker
/// Returns the marker if found, None otherwise
fn find_marker_at(text: &str, pos: usize) -> Option<&'static str> {
    let remaining = &text[pos..];
    CELL_MARKERS
        .into_iter()
        .find(|&marker| remaining.starts_with(marker))
        .map(|v| v as _)
}

/// Parse a single table row from text with cell markers
#[cfg(not(feature = "test-hooks"))]
fn parse_table_row(text: &str) -> TableRow {
    parse_table_row_inner(text)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn parse_table_row(text: &str) -> TableRow {
    parse_table_row_inner(text)
}

fn parse_table_row_inner(text: &str) -> TableRow {
    let mut cells: Vec<TableCell> = Vec::new();
    let mut pending_content = String::new();
    let mut byte_pos = 0;

    while byte_pos < text.len() {
        // Check for cell markers at current byte position
        if let Some(marker) = find_marker_at(text, byte_pos) {
            match marker {
                "<fcel>" | "<lcel>" => {
                    // First cell or left cell - start new cell, save pending if any
                    if !pending_content.trim().is_empty() {
                        cells.push(TableCell {
                            content: pending_content.clone(),
                            is_empty: false,
                        });
                    }
                    pending_content.clear();
                }
                "<ecel>" => {
                    // Empty cell - save pending and add empty cell
                    if !pending_content.trim().is_empty() {
                        cells.push(TableCell {
                            content: pending_content.clone(),
                            is_empty: false,
                        });
                    }
                    pending_content.clear();
                    cells.push(TableCell {
                        content: String::new(),
                        is_empty: true,
                    });
                }
                "<rcel>" => {
                    // Right cell - end of cell, save content
                    if !pending_content.trim().is_empty() {
                        cells.push(TableCell {
                            content: pending_content.clone(),
                            is_empty: false,
                        });
                    }
                    pending_content.clear();
                }
                "<bcel>" => {
                    // Blank cell
                    if !pending_content.trim().is_empty() {
                        cells.push(TableCell {
                            content: pending_content.clone(),
                            is_empty: false,
                        });
                    }
                    pending_content.clear();
                    cells.push(TableCell {
                        content: String::new(),
                        is_empty: true,
                    });
                }
                _ => unreachable!(),
            }
            byte_pos += marker.len();
            continue;
        }

        // Regular character - get the next UTF-8 character and advance by its byte length
        // Safety: byte_pos is always at a valid UTF-8 character boundary because:
        // 1. We start at 0 (valid)
        // 2. We only advance by marker.len() (ASCII markers, always valid boundaries)
        // 3. We advance by char.len_utf8() (always lands on next char boundary)
        let remaining = &text[byte_pos..];
        if let Some(ch) = remaining.chars().next() {
            pending_content.push(ch);
            byte_pos += ch.len_utf8();
        } else {
            // Should not happen with valid UTF-8, but handle gracefully
            break;
        }
    }

    // Handle any remaining content
    if !pending_content.trim().is_empty() {
        cells.push(TableCell {
            content: pending_content.clone(),
            is_empty: false,
        });
    }

    TableRow { cells }
}

/// Format parsed document according to config
#[cfg(not(feature = "test-hooks"))]
fn format_document_internal(doc: &ParsedDocument, config: &ParserConfig) -> String {
    format_document_internal_impl(doc, config)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn format_document_internal(doc: &ParsedDocument, config: &ParserConfig) -> String {
    format_document_internal_impl(doc, config)
}

fn format_document_internal_impl(doc: &ParsedDocument, config: &ParserConfig) -> String {
    let format = config.format.clone().unwrap_or(OutputFormat::Markdown);
    let trim_cells = config.trim_cells.unwrap_or(true);
    let collapse_empty_rows = config.collapse_empty_rows.unwrap_or(true);

    match format {
        OutputFormat::Raw => format_raw(doc),
        OutputFormat::Plain => format_plain(doc, trim_cells, collapse_empty_rows),
        OutputFormat::Markdown => format_markdown(doc, trim_cells, collapse_empty_rows),
        OutputFormat::Html => format_html(doc, trim_cells, collapse_empty_rows),
        OutputFormat::Json => format_json(doc, trim_cells, collapse_empty_rows),
    }
}

/// Raw format - just join elements
fn format_raw(doc: &ParsedDocument) -> String {
    doc.elements
        .iter()
        .map(|el| {
            if el.element_type == ElementType::Paragraph {
                el.paragraph
                    .as_ref()
                    .map(|p| p.content.clone())
                    .unwrap_or_default()
            } else {
                el.table
                    .as_ref()
                    .map(|t| {
                        t.rows
                            .iter()
                            .map(|row| {
                                row.cells
                                    .iter()
                                    .map(|c| c.content.as_str())
                                    .collect::<Vec<_>>()
                                    .join("\t")
                            })
                            .collect::<Vec<_>>()
                            .join("\n")
                    })
                    .unwrap_or_default()
            }
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Plain text format
fn format_plain(doc: &ParsedDocument, trim_cells: bool, collapse_empty_rows: bool) -> String {
    let mut parts: Vec<String> = Vec::new();

    for el in &doc.elements {
        if el.element_type == ElementType::Paragraph {
            if let Some(p) = &el.paragraph {
                parts.push(p.content.clone());
            }
        } else if let Some(table) = &el.table {
            // Filter rows if needed
            let rows: Vec<&TableRow> = if collapse_empty_rows {
                table
                    .rows
                    .iter()
                    .filter(|r| r.cells.iter().any(|c| !c.is_empty))
                    .collect()
            } else {
                table.rows.iter().collect()
            };

            if rows.is_empty() {
                continue;
            }

            // Calculate column widths
            let col_count = rows.iter().map(|r| r.cells.len()).max().unwrap_or(0);
            let mut col_widths: Vec<usize> = vec![0; col_count];

            for row in &rows {
                for (i, cell) in row.cells.iter().enumerate() {
                    let content = if trim_cells {
                        cell.content.trim()
                    } else {
                        &cell.content
                    };
                    if i < col_widths.len() {
                        col_widths[i] = col_widths[i].max(UnicodeWidthStr::width(content));
                    }
                }
            }

            // Format rows
            for row in rows {
                let cells: Vec<String> = row
                    .cells
                    .iter()
                    .enumerate()
                    .map(|(i, c)| {
                        let content = if trim_cells {
                            c.content.trim()
                        } else {
                            &c.content
                        };
                        let width = col_widths.get(i).copied().unwrap_or(0);
                        format!("{:width$}", content, width = width)
                    })
                    .collect();
                parts.push(cells.join("  "));
            }
        }
    }

    parts.join("\n\n")
}

/// Markdown format
fn format_markdown(doc: &ParsedDocument, trim_cells: bool, collapse_empty_rows: bool) -> String {
    let mut parts: Vec<String> = Vec::new();

    for el in &doc.elements {
        if el.element_type == ElementType::Paragraph {
            if let Some(p) = &el.paragraph {
                parts.push(p.content.clone());
            }
        } else if let Some(table) = &el.table {
            // Filter rows if needed
            let rows: Vec<&TableRow> = if collapse_empty_rows {
                table
                    .rows
                    .iter()
                    .filter(|r| r.cells.iter().any(|c| !c.is_empty))
                    .collect()
            } else {
                table.rows.iter().collect()
            };

            if rows.is_empty() {
                continue;
            }

            let col_count = rows.iter().map(|r| r.cells.len()).max().unwrap_or(0);

            // Build markdown table
            let mut table_lines: Vec<String> = Vec::new();

            for (row_idx, row) in rows.iter().enumerate() {
                let mut cells: Vec<String> = Vec::new();

                for i in 0..col_count {
                    let cell = row.cells.get(i);
                    let content = cell
                        .map(|c| {
                            if trim_cells {
                                c.content.trim()
                            } else {
                                &c.content
                            }
                        })
                        .unwrap_or("");
                    // Escape pipe characters in content
                    cells.push(content.replace('|', "\\|"));
                }

                table_lines.push(format!("| {} |", cells.join(" | ")));

                // Add header separator after first row
                if row_idx == 0 {
                    let separator = vec!["---"; col_count].join(" | ");
                    table_lines.push(format!("| {} |", separator));
                }
            }

            parts.push(table_lines.join("\n"));
        }
    }

    parts.join("\n\n")
}

/// HTML format
fn format_html(doc: &ParsedDocument, trim_cells: bool, collapse_empty_rows: bool) -> String {
    let mut parts: Vec<String> = Vec::new();

    for el in &doc.elements {
        if el.element_type == ElementType::Paragraph {
            if let Some(p) = &el.paragraph {
                parts.push(format!("<p>{}</p>", escape_html(&p.content)));
            }
        } else if let Some(table) = &el.table {
            let rows: Vec<&TableRow> = if collapse_empty_rows {
                table
                    .rows
                    .iter()
                    .filter(|r| r.cells.iter().any(|c| !c.is_empty))
                    .collect()
            } else {
                table.rows.iter().collect()
            };

            if rows.is_empty() {
                continue;
            }

            let mut table_lines: Vec<String> = vec!["<table>".to_string()];

            for (row_idx, row) in rows.iter().enumerate() {
                let tag = if row_idx == 0 { "th" } else { "td" };

                table_lines.push("  <tr>".to_string());
                for cell in &row.cells {
                    let content = if trim_cells {
                        cell.content.trim()
                    } else {
                        &cell.content
                    };
                    table_lines.push(format!("    <{tag}>{}</{tag}>", escape_html(content)));
                }
                table_lines.push("  </tr>".to_string());
            }

            table_lines.push("</table>".to_string());
            parts.push(table_lines.join("\n"));
        }
    }

    parts.join("\n\n")
}

/// JSON format - structured output using serde_json
fn format_json(doc: &ParsedDocument, trim_cells: bool, collapse_empty_rows: bool) -> String {
    let elements: Vec<Value> = doc
        .elements
        .iter()
        .filter_map(|el| {
            if el.element_type == ElementType::Paragraph {
                el.paragraph.as_ref().map(|p| {
                    json!({
                        "elementType": "Paragraph",
                        "paragraph": { "content": p.content }
                    })
                })
            } else {
                el.table.as_ref().map(|table| {
                    let rows: Vec<&TableRow> = if collapse_empty_rows {
                        table
                            .rows
                            .iter()
                            .filter(|r| r.cells.iter().any(|c| !c.is_empty))
                            .collect()
                    } else {
                        table.rows.iter().collect()
                    };

                    let json_rows: Vec<Value> = rows
                        .iter()
                        .map(|row| {
                            let cells: Vec<Value> = row
                                .cells
                                .iter()
                                .map(|c| {
                                    let content = if trim_cells {
                                        c.content.trim().to_string()
                                    } else {
                                        c.content.clone()
                                    };
                                    json!({
                                        "content": content,
                                        "isEmpty": c.is_empty
                                    })
                                })
                                .collect();
                            json!({ "cells": cells })
                        })
                        .collect();

                    json!({
                        "elementType": "Table",
                        "table": { "rows": json_rows }
                    })
                })
            }
        })
        .collect();

    let doc_json = json!({ "elements": elements });
    serde_json::to_string_pretty(&doc_json).unwrap_or_else(|_| "{}".to_string())
}

#[cfg(not(feature = "test-hooks"))]
fn escape_html(text: &str) -> String {
    escape_html_inner(text)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn escape_html(text: &str) -> String {
    escape_html_inner(text)
}

fn escape_html_inner(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

// ============== NAPI Exports ==============

/// Parse VLM output into structured document
#[napi]
pub fn parse_vlm_output(text: String) -> ParsedDocument {
    parse_vlm_output_internal(&text)
}

/// Format parsed document according to config
#[napi]
pub fn format_document(doc: ParsedDocument, config: Option<ParserConfig>) -> String {
    let cfg = config.unwrap_or_default();
    format_document_internal(&doc, &cfg)
}

/// Parse and format PaddleOCR-VL response in one step
///
/// Convenience function that parses the VLM output and formats it
/// according to the specified configuration.
///
/// # Arguments
/// * `text` - Raw VLM output containing table tokens
/// * `config` - Optional parser configuration (format, trim_cells, etc.)
///
/// # Returns
/// * Formatted string in the requested format (markdown, plain, html, raw)
///
/// # Example
/// ```typescript
/// import { parsePaddleResponse } from '@mlx-node/core';
///
/// // Parse and format as markdown (default)
/// const markdown = parsePaddleResponse(vlmResult.text);
///
/// // Parse and format as HTML
/// const html = parsePaddleResponse(vlmResult.text, { format: 'html' });
///
/// // Parse and format as plain text
/// const plain = parsePaddleResponse(vlmResult.text, { format: 'plain' });
/// ```
#[napi]
pub fn parse_paddle_response(text: String, config: Option<ParserConfig>) -> String {
    let cfg = config.unwrap_or_default();
    let doc = parse_vlm_output_internal(&text);
    format_document_internal(&doc, &cfg)
}

/// Convert a ParsedDocument to XLSX bytes.
///
/// Each Table element becomes a separate worksheet. Paragraphs are collected
/// into a "Text" worksheet if any exist.
fn document_to_xlsx_internal(doc: &ParsedDocument) -> napi::Result<Vec<u8>> {
    let mut workbook = Workbook::new();
    let bold = Format::new().set_bold();

    let table_count = doc
        .elements
        .iter()
        .filter(|e| e.element_type == ElementType::Table)
        .count();
    let mut table_index = 0;
    let mut paragraphs: Vec<&str> = Vec::new();

    for element in &doc.elements {
        if element.element_type == ElementType::Table {
            if let Some(table) = &element.table {
                table_index += 1;
                let sheet_name = if table_count == 1 {
                    "Table".to_string()
                } else {
                    format!("Table {table_index}")
                };
                let worksheet = workbook.add_worksheet();
                worksheet
                    .set_name(&sheet_name)
                    .map_err(|e| napi::Error::from_reason(e.to_string()))?;

                for (row_idx, row) in table.rows.iter().enumerate() {
                    for (col_idx, cell) in row.cells.iter().enumerate() {
                        let r = row_idx as u32;
                        let c = col_idx as u16;
                        if row_idx == 0 {
                            worksheet
                                .write_string_with_format(r, c, &cell.content, &bold)
                                .map_err(|e| napi::Error::from_reason(e.to_string()))?;
                        } else {
                            worksheet
                                .write_string(r, c, &cell.content)
                                .map_err(|e| napi::Error::from_reason(e.to_string()))?;
                        }
                    }
                }

                // Auto-fit column widths
                worksheet.autofit();
            }
        } else if let Some(p) = &element.paragraph {
            paragraphs.push(&p.content);
        }
    }

    if !paragraphs.is_empty() {
        let worksheet = workbook.add_worksheet();
        worksheet
            .set_name("Text")
            .map_err(|e| napi::Error::from_reason(e.to_string()))?;
        for (i, text) in paragraphs.iter().enumerate() {
            worksheet
                .write_string(i as u32, 0, *text)
                .map_err(|e| napi::Error::from_reason(e.to_string()))?;
        }
        worksheet.autofit();
    }

    let buf = workbook
        .save_to_buffer()
        .map_err(|e| napi::Error::from_reason(e.to_string()))?;
    Ok(buf)
}

/// Convert a ParsedDocument to an XLSX buffer.
///
/// Each Table element becomes a separate worksheet with bold headers.
/// Paragraph elements are collected into a "Text" worksheet.
///
/// # Example
/// ```typescript
/// import { parseVlmOutput, documentToXlsx } from '@mlx-node/core';
/// import { writeFileSync } from 'fs';
///
/// const doc = parseVlmOutput(vlmResult.text);
/// const buffer = documentToXlsx(doc);
/// writeFileSync('output.xlsx', buffer);
/// ```
#[napi]
pub fn document_to_xlsx(doc: ParsedDocument) -> napi::Result<Buffer> {
    let bytes = document_to_xlsx_internal(&doc)?;
    Ok(Buffer::from(bytes))
}

/// Parse VLM output and save directly as XLSX file.
///
/// Convenience function that parses VLM output and writes it to an XLSX file.
///
/// # Example
/// ```typescript
/// import { saveToXlsx } from '@mlx-node/core';
///
/// saveToXlsx(vlmResult.text, 'output.xlsx');
/// ```
#[napi]
pub fn save_to_xlsx(text: String, file_path: String) -> napi::Result<()> {
    let doc = parse_vlm_output_internal(&text);
    let bytes = document_to_xlsx_internal(&doc)?;
    std::fs::write(&file_path, &bytes)
        .map_err(|e| napi::Error::from_reason(format!("Failed to write file: {e}")))?;
    Ok(())
}
