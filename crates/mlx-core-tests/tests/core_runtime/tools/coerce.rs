use std::collections::HashMap;
use std::sync::Arc;

use mlx_core::engine::types::{ChatConfig, ChatResult, ChatStreamChunk};
use mlx_core::tokenizer::{FunctionDefinition, FunctionParameters, ToolDefinition};
use mlx_core::tools::ToolCallResult;
use mlx_core::tools::coerce::*;
use serde_json::{Value, json};
fn tool(name: &str, properties: Option<&str>) -> ToolDefinition {
    ToolDefinition {
        r#type: "function".to_string(),
        function: FunctionDefinition {
            name: name.to_string(),
            description: None,
            parameters: Some(FunctionParameters {
                r#type: "object".to_string(),
                properties: properties.map(str::to_string),
                required: None,
            }),
        },
    }
}

fn schemas(tools: &[ToolDefinition]) -> Arc<ToolArgSchemas> {
    ToolArgSchemas::from_config(&ChatConfig {
        tools: Some(tools.to_vec()),
        ..Default::default()
    })
    .expect("schemas")
}

fn types(schema: Value) -> TypeSet {
    schema_types(&schema).expect("typed schema")
}

#[test]
fn coerce_str_follows_vllm_priority() {
    let int = types(json!({"type": "integer"}));
    assert_eq!(coerce_str("300000", int), json!(300000));
    assert_eq!(coerce_str(" 700\n", int), json!(700));
    assert_eq!(coerce_str("+5", int), json!(5));
    assert_eq!(
        coerce_str("18446744073709551615", int),
        json!("18446744073709551615")
    );
    assert_eq!(coerce_str("abc", int), json!("abc"));
    assert_eq!(coerce_str("1.5", int), json!(1.5));
    assert_eq!(
        coerce_str("123456789012345678901234567890", int),
        json!("123456789012345678901234567890")
    );

    let int_or_null = types(json!({"type": ["integer", "null"]}));
    assert_eq!(coerce_str("700", int_or_null), json!(700));
    assert_eq!(coerce_str("null", int_or_null), Value::Null);
    assert_eq!(coerce_str("NULL", int_or_null), Value::Null);
    let str_or_null = types(json!({"type": ["string", "null"]}));
    assert_eq!(coerce_str("null", str_or_null), Value::Null);
    assert_eq!(coerce_str("700", str_or_null), json!("700"));

    let num = types(json!({"type": "number"}));
    assert_eq!(coerce_str("1.5", num), json!(1.5));
    assert_eq!(coerce_str("1.0", num), json!(1));
    assert_eq!(coerce_str("42", num), json!(42));
    assert_eq!(coerce_str("inf", num), json!("inf"));
    assert_eq!(coerce_str("NaN", num), json!("NaN"));

    let boolean = types(json!({"type": "boolean"}));
    assert_eq!(coerce_str("true", boolean), json!(true));
    assert_eq!(coerce_str("True", boolean), json!(true));
    assert_eq!(coerce_str("1", boolean), json!(true));
    assert_eq!(coerce_str("FALSE", boolean), json!(false));
    assert_eq!(coerce_str("0", boolean), json!(false));
    assert_eq!(coerce_str("maybe", boolean), json!("maybe"));

    let string = types(json!({"type": "string"}));
    assert_eq!(coerce_str("700", string), json!("700"));
    assert_eq!(coerce_str("{\"a\": 1}", string), json!("{\"a\": 1}"));

    let object = types(json!({"type": "object"}));
    assert_eq!(coerce_str("{\"a\": 1}", object), json!({"a": 1}));
    assert_eq!(coerce_str("[1]", object), json!([1]));
    assert_eq!(coerce_str("not json", object), json!("not json"));
    let array = types(json!({"type": "array"}));
    assert_eq!(coerce_str("[1, \"x\"]", array), json!([1, "x"]));
    let array_or_string = types(json!({"type": ["array", "string"]}));
    assert_eq!(coerce_str("5", array_or_string), json!("5"));
}

#[test]
fn coerce_str_never_produces_an_integer_outside_js_safe_range() {
    let int = types(json!({"type": "integer"}));
    let num = types(json!({"type": "number"}));
    let enum_int = types(json!({"enum": [1, 2]}));
    let boolean = types(json!({"type": "boolean"}));
    let object = types(json!({"type": "object"}));
    let int_or_string = types(json!({"type": ["integer", "string"]}));
    for set in [int, num, enum_int] {
        assert_eq!(
            coerce_str("9007199254740991", set),
            json!(9007199254740991_i64)
        );
        assert_eq!(
            coerce_str("-9007199254740991", set),
            json!(-9007199254740991_i64)
        );
    }
    for raw in [
        "9007199254740992",
        "9007199254740993",
        "-9007199254740992",
        "-9223372036854775808",
        "18446744073709551615",
        "+9007199254740993",
    ] {
        for set in [int, num, enum_int, boolean, object, int_or_string] {
            assert_eq!(coerce_str(raw, set), json!(raw), "{raw}");
        }
    }
    let big_float = coerce_str("1e17", num);
    assert!(big_float.as_f64() == Some(1e17) && !big_float.is_i64());
    assert_eq!(
        coerce_str("9007199254740990.0", num),
        json!(9007199254740990_i64)
    );
}

#[test]
fn coerce_value_keeps_a_parser_produced_unsafe_integer() {
    let mut v = json!(9007199254740993_u64);
    coerce_value(&mut v, &json!({"type": "integer"}));
    assert_eq!(v, json!(9007199254740993_u64));
    let mut v = json!(9007199254740993_u64);
    coerce_value(&mut v, &json!({"type": "string"}));
    assert_eq!(v, json!("9007199254740993"));
    let mut v = json!(9007199254740993_u64);
    coerce_value(&mut v, &json!({"type": ["integer", "string"]}));
    assert_eq!(v, json!(9007199254740993_u64));
}

#[test]
fn schema_types_reads_aliases_enum_and_combinators() {
    let int = types(json!({"type": "integer"}));
    assert_eq!(types(json!({"type": "int"})), int);
    assert_eq!(types(json!({"type": " Int64 "})), int);
    assert_eq!(
        types(json!({"type": "bool"})),
        types(json!({"type": "boolean"}))
    );
    assert_eq!(types(json!({"enum": [1, 2]})), int);
    assert_eq!(
        types(json!({"enum": ["a", null]})),
        types(json!({"type": ["string", "null"]}))
    );
    assert_eq!(
        types(json!({"anyOf": [{"type": "integer"}, {"type": "null"}]})),
        types(json!({"type": ["integer", "null"]}))
    );
    assert_eq!(
        coerce_str("true", types(json!({"type": "bool"}))),
        json!(true)
    );
    assert_eq!(coerce_str("9", types(json!({"type": "int"}))), json!(9));

    assert_eq!(schema_types(&json!({"$ref": "#/$defs/x"})), None);
    assert_eq!(
        schema_types(&json!({"allOf": [{"$ref": "#/$defs/x"}]})),
        None
    );
    assert_eq!(schema_types(&json!({"description": "untyped"})), None);
    assert_eq!(schema_types(&json!({"type": "mystery"})), None);
    assert_eq!(schema_types(&json!("integer")), None);
}

#[test]
fn coerce_value_handles_typed_parser_output() {
    let mut v = json!("700");
    coerce_value(&mut v, &json!({"type": "integer"}));
    assert_eq!(v, json!(700));

    let mut v = json!(5);
    coerce_value(&mut v, &json!({"type": "string"}));
    assert_eq!(v, json!("5"));

    let mut v = json!(true);
    coerce_value(&mut v, &json!({"type": "string"}));
    assert_eq!(v, json!("true"));

    let mut v = json!(1);
    coerce_value(&mut v, &json!({"type": "boolean"}));
    assert_eq!(v, json!(true));

    let mut v = json!(1.5);
    coerce_value(&mut v, &json!({"type": "integer"}));
    assert_eq!(v, json!(1.5));

    let mut v = json!(1.0);
    coerce_value(&mut v, &json!({"type": "number"}));
    assert_eq!(v, json!(1.0));

    let mut v = Value::Null;
    coerce_value(&mut v, &json!({"type": "string"}));
    assert_eq!(v, Value::Null);

    let mut v = json!("42");
    coerce_value(&mut v, &json!({"$ref": "#/$defs/x"}));
    assert_eq!(v, json!("42"));
    let mut v = json!(42);
    coerce_value(&mut v, &json!({"description": "untyped"}));
    assert_eq!(v, json!(42));
}

#[test]
fn coerce_value_recurses_into_properties_and_items() {
    let schema = json!({
        "type": "object",
        "properties": {
            "limit": {"type": "integer"},
            "opts": {
                "type": "object",
                "properties": {"verbose": {"type": "boolean"}, "name": {"type": "string"}}
            },
            "ids": {"type": "array", "items": {"type": "integer"}},
            "edits": {
                "type": "array",
                "items": {"type": "object", "properties": {"line": {"type": "integer"}}}
            }
        }
    });
    let mut v = json!({
        "limit": "10",
        "opts": {"verbose": "true", "name": 7},
        "ids": ["1", "2", "x"],
        "edits": [{"line": "3", "text": "keep"}],
        "extra": "5"
    });
    coerce_value(&mut v, &schema);
    assert_eq!(
        v,
        json!({
            "limit": 10,
            "opts": {"verbose": true, "name": "7"},
            "ids": [1, 2, "x"],
            "edits": [{"line": 3, "text": "keep"}],
            "extra": "5"
        })
    );
}

fn raw_call(name: &str, args: Value, raw: &[(&str, &str)]) -> ToolCallResult {
    ToolCallResult::ok(name.to_string(), args, String::new()).with_raw_argument_text(
        raw.iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect::<HashMap<_, _>>(),
    )
}

#[test]
fn coerce_calls_uses_raw_text_for_bare_text_formats() {
    let s = schemas(&[tool(
        "write",
        Some(
            r#"{"content": {"type": "string"}, "meta": {"type": "object", "properties": {"n": {"type": "integer"}}},
                "n": {"type": ["integer", "null"]}, "free": {"description": "untyped"}}"#,
        ),
    )]);
    let mut calls = vec![raw_call(
        "write",
        json!({"content": {"a": 1}, "meta": "{\"n\": \"2\"}", "n": "null", "free": "9"}),
        &[
            ("content", "{\"a\": 1}"),
            ("meta", "{\"n\": \"2\"}"),
            ("n", "null"),
            ("free", "9"),
        ],
    )];
    s.coerce_calls(&mut calls);
    assert_eq!(
        calls[0].arguments,
        json!({"content": "{\"a\": 1}", "meta": {"n": 2}, "n": null, "free": "9"})
    );
}

#[test]
fn coerce_str_unquotes_a_one_token_literal() {
    let string = types(json!({"type": "string"}));
    let str_or_null = types(json!({"type": ["string", "null"]}));
    for (raw, want) in [
        (" \"mlx_web__web_search\"", json!("mlx_web__web_search")),
        ("\"src/main.rs\"\n", json!("src/main.rs")),
        (
            "\"https://example.com/a?b=1\"",
            json!("https://example.com/a?b=1"),
        ),
        ("\"caf\\u00e9\"", json!("café")),
        ("\"exact phrase\"", json!("\"exact phrase\"")),
        ("\"\"", json!("\"\"")),
        ("\"a\\\"b\"", json!("\"a\\\"b\"")),
        ("\"a\\tb\"", json!("\"a\\tb\"")),
        ("\"a\" \"b\"", json!("\"a\" \"b\"")),
        ("\"open", json!("\"open")),
        ("name", json!("name")),
    ] {
        assert_eq!(coerce_str(raw, string), want, "{raw}");
    }
    assert_eq!(coerce_str("\"name\"", str_or_null), json!("name"));
    assert_eq!(coerce_str("\"null\"", str_or_null), json!("null"));
}

#[test]
fn coerce_calls_unquotes_a_one_token_tool_name() {
    let s = schemas(&[tool(
        "use_tool",
        Some(
            r#"{"tool_name": {"type": "string"}, "tool_input": {"type": "object"},
                "query": {"type": "string"}, "free": {"description": "untyped"}}"#,
        ),
    )]);
    let mut calls = vec![raw_call(
        "use_tool",
        json!({"tool_name": " \"mlx_web__web_search\"", "tool_input": {"query": "Metal 4"},
               "query": "\"exact phrase\"", "free": "\"kept\""}),
        &[
            ("tool_name", " \"mlx_web__web_search\""),
            ("tool_input", "{\"query\": \"Metal 4\"}"),
            ("query", "\"exact phrase\""),
            ("free", "\"kept\""),
        ],
    )];
    s.coerce_calls(&mut calls);
    assert_eq!(
        calls[0].arguments,
        json!({"tool_name": "mlx_web__web_search", "tool_input": {"query": "Metal 4"},
               "query": "\"exact phrase\"", "free": "\"kept\""})
    );
}

#[test]
fn coerce_calls_skips_unknown_and_non_ok_calls() {
    let s = schemas(&[tool("read_file", Some(r#"{"limit": {"type": "integer"}}"#))]);
    let mut calls = vec![
        raw_call("other_tool", json!({"limit": "1"}), &[("limit", "1")]),
        raw_call("read_file", json!({"unlisted": "1"}), &[("unlisted", "1")]),
        ToolCallResult::parse_error(
            "read_file".to_string(),
            "{\"limit\": \"1\"".to_string(),
            "bad".to_string(),
            String::new(),
        ),
    ];
    let before: Vec<Value> = calls.iter().map(|c| c.arguments.clone()).collect();
    s.coerce_calls(&mut calls);
    let after: Vec<Value> = calls.iter().map(|c| c.arguments.clone()).collect();
    assert_eq!(before, after);
}

#[test]
fn from_config_needs_a_usable_schema() {
    assert!(ToolArgSchemas::from_config(&ChatConfig::default()).is_none());
    let none = |tools: Vec<ToolDefinition>| {
        ToolArgSchemas::from_config(&ChatConfig {
            tools: Some(tools),
            ..Default::default()
        })
        .is_none()
    };
    assert!(none(vec![]));
    assert!(none(vec![tool("a", None)]));
    assert!(none(vec![tool("a", Some("{not json"))]));
    assert!(none(vec![tool("a", Some("{}"))]));

    let s = schemas(&[
        tool("broken", Some("{not json")),
        tool("dup", Some(r#"{"x": {"type": "integer"}}"#)),
        tool("dup", Some(r#"{"x": {"type": "string"}}"#)),
    ]);
    let mut calls = vec![raw_call("dup", json!({"x": "3"}), &[("x", "3")])];
    s.coerce_calls(&mut calls);
    assert_eq!(calls[0].arguments, json!({"x": 3}));
}

#[test]
fn coerce_chunk_touches_only_ok_tool_call_chunks() {
    let s = schemas(&[tool("t", Some(r#"{"n": {"type": "integer"}}"#))]);
    let chunk = |tool_calls: Option<Vec<ToolCallResult>>| ChatStreamChunk {
        text: "x".to_string(),
        done: tool_calls.is_some(),
        finish_reason: None,
        tool_calls,
        thinking: None,
        thinking_enabled: None,
        num_tokens: None,
        prompt_tokens: None,
        reasoning_tokens: None,
        reasoning_close: None,
        reasoning_cut_at: None,
        reasoning_cycle_period: None,
        reasoning_stray_closes: None,
        raw_text: None,
        public_raw_text: None,
        text_authoritative: None,
        cached_tokens: None,
        performance: None,
        is_reasoning: None,
        prompt_parts: None,
    };

    let mut done = Ok(chunk(Some(vec![raw_call(
        "t",
        json!({"n": "4"}),
        &[("n", "4")],
    )])));
    coerce_chunk(Some(&s), &mut done);
    assert_eq!(
        done.unwrap().tool_calls.unwrap()[0].arguments,
        json!({"n": 4})
    );

    let mut text = Ok(chunk(None));
    coerce_chunk(Some(&s), &mut text);
    assert!(text.unwrap().tool_calls.is_none());

    let mut err: napi::Result<ChatStreamChunk> = Err(napi::Error::from_reason("boom"));
    coerce_chunk(Some(&s), &mut err);
    assert_eq!(err.unwrap_err().reason, "boom");

    let mut untouched = Ok(chunk(Some(vec![raw_call(
        "t",
        json!({"n": "4"}),
        &[("n", "4")],
    )])));
    coerce_chunk(None, &mut untouched);
    assert_eq!(
        untouched.unwrap().tool_calls.unwrap()[0].arguments,
        json!({"n": "4"})
    );
}

#[test]
fn chat_session_call_result_coerces_tool_calls() {
    let s = schemas(&[tool(
        "get_command_or_subagent_output",
        Some(r#"{"timeout_ms": {"type": "integer"}}"#),
    )]);
    let (tx, rx) = tokio::sync::oneshot::channel();
    let call = chat_session_call_for_test(rx, Some(s));
    let result = ChatResult {
        text: String::new(),
        tool_calls: vec![raw_call(
            "get_command_or_subagent_output",
            json!({"timeout_ms": "300000"}),
            &[("timeout_ms", "300000")],
        )],
        thinking: None,
        thinking_enabled: false,
        num_tokens: 0,
        prompt_tokens: 0,
        reasoning_tokens: 0,
        reasoning_close: None,
        reasoning_cut_at: None,
        reasoning_cycle_period: None,
        reasoning_stray_closes: None,
        finish_reason: "tool_calls".to_string(),
        raw_text: String::new(),
        public_raw_text: None,
        cached_tokens: 0,
        performance: None,
        prompt_parts: None,
    };
    tx.send(Ok(result)).unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let out = runtime.block_on(call.result()).unwrap();
    assert_eq!(out.tool_calls[0].arguments, json!({"timeout_ms": 300000}));
}

#[test]
fn schema_types_intersects_all_of() {
    let string = types(json!({"type": "string"}));
    assert_eq!(
        types(json!({"allOf": [{"type": ["string", "integer"]}, {"type": "string"}]})),
        string
    );
    assert_eq!(
        types(json!({"type": ["string", "integer"], "allOf": [{"type": "string"}]})),
        string
    );
    assert_eq!(
        types(json!({"allOf": [{"type": "number"}, {"type": "integer"}]})),
        types(json!({"type": "integer"}))
    );
    assert_eq!(
        types(json!({"allOf": [{"$ref": "#/$defs/x"}, {"type": "string"}]})),
        string
    );
    assert_eq!(
        schema_types(&json!({"allOf": [{"type": "integer"}, {"type": "string"}]})),
        None
    );
    assert_eq!(
        schema_types(&json!({"type": "integer", "allOf": [{"type": "string"}]})),
        None
    );
}

#[test]
fn sibling_type_intersects_any_of_and_one_of() {
    let string = types(json!({"type": "string"}));
    assert_eq!(
        types(json!({"type": "string", "anyOf": [{"type": "string"}, {"type": "integer"}]})),
        string
    );
    assert_eq!(
        types(
            json!({"type": ["string", "integer"], "oneOf": [{"type": "string"}, {"type": "null"}]})
        ),
        string
    );
    assert_eq!(
        types(json!({"type": "string", "anyOf": [{"$ref": "#/$defs/x"}, {"type": "null"}]})),
        string
    );
    let props = r#"{"id": {"type": "string", "anyOf": [{"type": "string"}, {"type": "integer"}]}}"#;
    assert_eq!(
        parse_and_coerce(
            props,
            "<tool_call>\n<function=t>\n<parameter=id>\n00042\n</parameter>\n</function>\n</tool_call>"
        ),
        json!({"id": "00042"})
    );
}

#[test]
fn enum_kinds_intersect_the_explicit_type() {
    assert_eq!(
        types(json!({"type": "string", "enum": ["00042", 42]})),
        types(json!({"type": "string"}))
    );
    let props = r#"{"id": {"type": "string", "enum": ["00042", 42]}}"#;
    assert_eq!(
        parse_and_coerce(
            props,
            "<tool_call>\n<function=t>\n<parameter=id>\n00042\n</parameter>\n</function>\n</tool_call>"
        ),
        json!({"id": "00042"})
    );
}

#[test]
fn bare_text_that_is_an_enum_string_stays_a_string() {
    let props = r#"{"id": {"enum": ["00042", 7]}}"#;
    let call = |v: &str| {
        format!(
            "<tool_call>\n<function=t>\n<parameter=id>\n{v}\n</parameter>\n</function>\n</tool_call>"
        )
    };
    assert_eq!(
        parse_and_coerce(props, &call("00042")),
        json!({"id": "00042"})
    );
    assert_eq!(parse_and_coerce(props, &call("7")), json!({"id": 7}));
    let typed = r#"{"id": {"type": "integer", "enum": ["7", 7]}}"#;
    assert_eq!(parse_and_coerce(typed, &call("7")), json!({"id": 7}));
    for key in ["anyOf", "oneOf"] {
        let props = format!(
            r#"{{"id": {{"{key}": [{{"enum": ["00042"]}}, {{"type": "integer", "enum": [7]}}]}}}}"#
        );
        assert_eq!(
            parse_and_coerce(&props, &call("00042")),
            json!({"id": "00042"}),
            "{key}"
        );
    }
}

#[test]
fn untyped_choice_makes_container_branch_ambiguous() {
    let props = r#"{"o": {"anyOf": [{"type": "object", "properties": {"id": {"type": "integer"}}},
        {"properties": {"id": {"type": "string"}}}]}}"#;
    assert_eq!(
        parse_and_coerce(
            props,
            "<tool_call>\n<function=t>\n<parameter=o>\n{\"id\": \"00042\"}\n</parameter>\n</function>\n</tool_call>"
        ),
        json!({"o": {"id": "00042"}})
    );
}

#[test]
fn containers_inside_combinators_coerce_their_children() {
    let props = r#"{"opts": {"anyOf": [{"type": "object", "properties": {"limit": {"type": "integer"}}}, {"type": "null"}]},
        "ids": {"oneOf": [{"type": "array", "items": {"type": "integer"}}, {"type": "null"}]},
        "both": {"allOf": [{"type": "object", "properties": {"a": {"type": "integer"}}},
                           {"properties": {"b": {"type": "boolean"}}}]},
        "ambiguous": {"anyOf": [{"type": "object", "properties": {"n": {"type": "integer"}}},
                                {"type": "object", "properties": {"n": {"type": "string"}}}]}}"#;
    assert_eq!(
        parse_and_coerce(
            props,
            concat!(
                "<tool_call>\n<function=t>\n",
                "<parameter=opts>\n{\"limit\": \"7\"}\n</parameter>\n",
                "<parameter=ids>\n[\"1\", \"2\"]\n</parameter>\n",
                "<parameter=both>\n{\"a\": \"3\", \"b\": \"true\"}\n</parameter>\n",
                "<parameter=ambiguous>\n{\"n\": \"5\"}\n</parameter>\n",
                "</function>\n</tool_call>"
            )
        ),
        json!({"opts": {"limit": 7}, "ids": [1, 2], "both": {"a": 3, "b": true}, "ambiguous": {"n": "5"}})
    );
}

#[test]
fn stringified_containers_in_typed_args_coerce_their_children() {
    let props = r#"{"opts": {"type": "object", "properties": {"limit": {"type": "integer"}}},
        "ids": {"type": "array", "items": {"type": "integer"}}}"#;
    assert_eq!(
        parse_and_coerce(
            props,
            r#"<tool_call>{"name":"t","arguments":{"opts":"{\"limit\":\"7\"}","ids":"[\"1\",\"2\"]"}}</tool_call>"#
        ),
        json!({"opts": {"limit": 7}, "ids": [1, 2]})
    );
}

#[test]
fn stringified_containers_with_unsafe_integers_stay_strings() {
    let props = r#"{"ids": {"type": "array", "items": {"type": "integer"}},
        "opts": {"type": "object"}, "any": {}}"#;
    let ids = r#"[9007199254740993]"#;
    let opts = r#"{"n":[-9223372036854775808]}"#;
    assert_eq!(
        parse_and_coerce(
            props,
            &format!(
                r#"<tool_call>{{"name":"t","arguments":{{"ids":{},"opts":{}}}}}</tool_call>"#,
                serde_json::to_string(ids).unwrap(),
                serde_json::to_string(opts).unwrap()
            )
        ),
        json!({"ids": ids, "opts": opts})
    );
    let set = types(json!({"type": "boolean"}));
    assert_eq!(coerce_str(ids, set), json!(ids));
    assert_eq!(
        coerce_str("[9007199254740991]", set),
        json!([9007199254740991_i64])
    );
}

#[test]
fn untyped_any_of_choice_leaves_values_as_parsed() {
    let option_enum = json!({"anyOf": [{"$ref": "#/$defs/Mode"}, {"type": "null"}]});
    assert_eq!(schema_types(&option_enum), None);
    assert_eq!(
        schema_types(&json!({"oneOf": [{}, {"type": "integer"}]})),
        None
    );
    let props = r##"{"mode": {"anyOf": [{"$ref": "#/$defs/Mode"}, {"type": "null"}]}}"##;
    assert_eq!(
        parse_and_coerce(
            props,
            r#"<tool_call>{"name":"t","arguments":{"mode":"true"}}</tool_call>"#
        ),
        json!({"mode": "true"})
    );
    assert_eq!(
        parse_and_coerce(
            props,
            "<tool_call>\n<function=t>\n<parameter=mode>\n1\n</parameter>\n</function>\n</tool_call>"
        ),
        json!({"mode": "1"})
    );
}

const UNION_PROPS: &str =
    r#"{"content": {"type": ["string", "null"]}, "id": {"type": ["string", "integer"]}}"#;
const ALL_OF_PROPS: &str = r#"{"id": {"allOf": [{"type": ["string", "integer"]}, {"type": "string"}]},
    "n": {"allOf": [{"type": "integer"}, {"type": "string"}]}}"#;

fn parse_and_coerce(props: &str, text: &str) -> Value {
    let s = schemas(&[tool("t", Some(props))]);
    let (_, mut calls) = mlx_core::tools::parse_tool_calls(text);
    assert_eq!(calls.len(), 1, "{text}");
    s.coerce_calls(&mut calls);
    calls.remove(0).arguments
}

#[test]
fn typed_json_and_lfm2_values_the_schema_admits_are_kept() {
    let json_call = "<tool_call>\n{\"name\": \"t\", \"arguments\": {\"content\": \"null\", \"id\": \"00042\"}}\n</tool_call>";
    assert_eq!(
        parse_and_coerce(UNION_PROPS, json_call),
        json!({"content": "null", "id": "00042"})
    );
    let lfm2_call = "<|tool_call_start|>[t(content=\"null\", id=\"00042\")]<|tool_call_end|>";
    assert_eq!(
        parse_and_coerce(UNION_PROPS, lfm2_call),
        json!({"content": "null", "id": "00042"})
    );
}

#[test]
fn bare_text_parameters_still_follow_schema_priority() {
    let chatml = "<tool_call>\n<function=t>\n<parameter=content>\nnull\n</parameter>\n<parameter=id>\n00042\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(
        parse_and_coerce(UNION_PROPS, chatml),
        json!({"content": null, "id": 42})
    );
}

#[test]
fn all_of_parameters_coerce_to_the_intersection() {
    let chatml = "<tool_call>\n<function=t>\n<parameter=id>\n00042\n</parameter>\n<parameter=n>\n7\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(
        parse_and_coerce(ALL_OF_PROPS, chatml),
        json!({"id": "00042", "n": "7"})
    );
    let json_string =
        "<tool_call>\n{\"name\": \"t\", \"arguments\": {\"id\": \"00042\"}}\n</tool_call>";
    assert_eq!(
        parse_and_coerce(ALL_OF_PROPS, json_string),
        json!({"id": "00042"})
    );
    let json_int =
        "<tool_call>\n{\"name\": \"t\", \"arguments\": {\"id\": 42, \"n\": 7}}\n</tool_call>";
    assert_eq!(
        parse_and_coerce(ALL_OF_PROPS, json_int),
        json!({"id": "42", "n": 7})
    );
}
