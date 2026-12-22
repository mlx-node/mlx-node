//! The budgets of docs/intelligent-ui.md 7.3 (p99 on an M-series machine):
//!   update with appends of one 32 KB answer, per 33 ms flush  1 ms
//!   update with a whole text of 32 KB, 4 fences               3 ms
//!   snapshot of 50 entries, 100 fences                        5 ms
//!   input with 2,000 nodes, all reading the changed name      2 ms
//! `cargo bench -p mlx-genui` prints the p99 of each first, then runs criterion.

use std::hint::black_box;
use std::time::{Duration, Instant};

use criterion::{BatchSize, Criterion, criterion_group};
use mlx_genui::docs::Docs;
use mlx_genui::wire::{UiInput, UiTextChange};
use serde_json::json;

fn clock() -> f64 {
    0.0
}

fn docs() -> Docs {
    let mut d = Docs::new(None).unwrap();
    d.clock = clock;
    d
}

fn fence(i: usize, rows: usize) -> String {
    let mut s = format!(
        "```ui\n<State n{i}={{3}}/>\n<Card title=\"Section {i}: a fairly long title for the head\">\n  <Columns>\n    <Stat label=\"High\" value={{14}} unit=\"°C\"/>\n    <Stat label=\"Rain\" value=\"10%\" tone=\"info\"/>\n  </Columns>\n  <Table columns={{[\"Day\", \"Sky\", {{label: \"High\", unit: \"°C\"}}, \"Note\"]}}>\n"
    );
    for r in 0..rows {
        s.push_str(&format!(
            "    <Row cells={{[\"Day {r}\", \"Clear\", {}, \"Some words about day {r}\"]}}/>\n",
            10 + r % 9
        ));
    }
    s.push_str(&format!(
        "  </Table>\n  <Slider bind=\"n{i}\" min={{1}} max={{14}} label=\"Nights\"/>\n  <Text>About **{{format(n{i} * 120, \"currency\", \"USD\")}}** for the hotel, and a [link](https://example.com).</Text>\n  <Button tone=\"info\" send={{\"Book \" + n{i} + \" nights\"}}>Book</Button>\n</Card>\n```\n"
    ));
    s
}

/// About 32 KB: prose with four view fences of about 6 KB each.
fn answer() -> String {
    let prose = "This paragraph explains the plan in plain words, so the reader knows what the view below shows. ";
    let mut s = String::new();
    let mut i = 0;
    while s.len() < 32 * 1024 {
        for _ in 0..20 {
            s.push_str(prose);
        }
        s.push_str("\n\n");
        if i < 4 {
            s.push_str(&fence(i, 60));
            i += 1;
        }
    }
    s
}

fn change(entry: u32, text: Option<&str>, append: Option<&str>, done: bool) -> UiTextChange {
    UiTextChange {
        entry,
        text: text.map(str::to_string),
        append: append.map(str::to_string),
        done,
    }
}

/// 40 bytes a flush: about 300 tokens a second at 33 ms.
const FLUSH: usize = 40;

fn flush_ends(s: &str) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut at = 0;
    while at < s.len() {
        let mut end = (at + FLUSH).min(s.len());
        while !s.is_char_boundary(end) {
            end += 1;
        }
        ends.push(end);
        at = end;
    }
    ends
}

fn stream(d: &mut Docs, s: &str, mut each: impl FnMut(Duration)) {
    let mut at = 0;
    for end in flush_ends(s) {
        let ch = if at == 0 {
            change(0, Some(&s[..end]), None, false)
        } else {
            change(0, None, Some(&s[at..end]), false)
        };
        let t = Instant::now();
        black_box(d.update(&[ch]).unwrap());
        each(t.elapsed());
        at = end;
    }
    let t = Instant::now();
    black_box(d.update(&[change(0, None, None, true)]).unwrap());
    each(t.elapsed());
}

fn snapshot_docs() -> Docs {
    let mut d = docs();
    for e in 0..50 {
        let s = format!(
            "Intro {e}.\n\n{}\nMore text.\n\n{}",
            fence(0, 8),
            fence(1, 8)
        );
        d.update(&[change(e, Some(&s), None, true)]).unwrap();
    }
    d
}

fn input_docs() -> (Docs, String) {
    let mut body =
        String::from("```ui\n<State x={1}/>\n<Slider bind=\"x\" min={0} max={1000000}/>\n");
    for _ in 0..1998 {
        body.push_str("<Text>x is {x}</Text>\n");
    }
    body.push_str("```\n");
    let mut d = docs();
    d.update(&[change(0, Some(&body), None, true)]).unwrap();
    let snap = serde_json::to_value(d.snapshot()).unwrap();
    assert_eq!(
        snap[0]["fences"][0]["nodes"].as_array().unwrap().len(),
        1999
    );
    let key = snap[0]["fences"][0]["meta"]["key"]
        .as_str()
        .unwrap()
        .to_string();
    (d, key)
}

fn input(key: &str, n: u64) -> UiInput {
    UiInput {
        entry: 0,
        ordinal: 0,
        key: key.to_string(),
        name: "x".into(),
        value: json!(n % 1000 + 2),
        client: "bench".into(),
        n: n as f64,
    }
}

fn p99(mut v: Vec<Duration>) -> (Duration, Duration, Duration) {
    v.sort();
    let at = |q: f64| v[((v.len() as f64 * q) as usize).min(v.len() - 1)];
    (at(0.5), at(0.99), v[v.len() - 1])
}

fn report(name: &str, budget_ms: f64, v: Vec<Duration>) {
    let n = v.len();
    let (p50, p99, max) = p99(v);
    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
    println!(
        "{name:<44} n={n:<6} p50 {:>7.3} ms  p99 {:>7.3} ms  max {:>7.3} ms  budget {budget_ms} ms  {}",
        ms(p50),
        ms(p99),
        ms(max),
        if ms(p99) <= budget_ms { "ok" } else { "OVER" }
    );
}

fn p99_report() {
    let s = answer();
    let mut flushes = Vec::new();
    for _ in 0..30 {
        let mut d = docs();
        stream(&mut d, &s, |t| flushes.push(t));
    }
    report(
        &format!("update append ({} B answer, {FLUSH} B flushes)", s.len()),
        1.0,
        flushes,
    );

    let mut whole = Vec::new();
    let edited = s.replacen("Section 3", "Section three", 1);
    let mut base = docs();
    base.update(&[change(0, Some(&s), None, true)]).unwrap();
    for i in 0..200 {
        let mut d = base.clone();
        let text = if i % 2 == 0 { &edited } else { &s };
        let t = Instant::now();
        black_box(d.update(&[change(0, Some(text), None, true)]).unwrap());
        whole.push(t.elapsed());
    }
    report("update whole text replace (32 KB, 4 fences)", 3.0, whole);

    let mut first = Vec::new();
    for _ in 0..200 {
        let mut d = docs();
        let t = Instant::now();
        black_box(d.update(&[change(0, Some(&s), None, true)]).unwrap());
        first.push(t.elapsed());
    }
    report("update whole text, first sight (32 KB)", 3.0, first);

    let d = snapshot_docs();
    let mut snaps = Vec::new();
    for _ in 0..300 {
        let t = Instant::now();
        black_box(d.snapshot());
        snaps.push(t.elapsed());
    }
    report("snapshot (50 entries, 100 fences)", 5.0, snaps);

    let (mut d, key) = input_docs();
    let mut inputs = Vec::new();
    for n in 1..=300u64 {
        let i = input(&key, n);
        let t = Instant::now();
        let r = black_box(d.input(&i));
        inputs.push(t.elapsed());
        assert!(r.refused.is_none());
        assert!(r.ops.len() >= 1998, "every Text changes");
    }
    report("input (2,000 nodes read the name)", 2.0, inputs);
}

fn benches_impl(c: &mut Criterion) {
    let s = answer();
    c.bench_function("stream_32k_answer_whole", |b| {
        b.iter(|| {
            let mut d = docs();
            stream(&mut d, &s, |_| {});
        })
    });
    let mut base = docs();
    base.update(&[change(0, Some(&s), None, true)]).unwrap();
    let edited = s.replacen("Section 3", "Section three", 1);
    c.bench_function("whole_text_replace_32k", |b| {
        b.iter_batched(
            || base.clone(),
            |mut d| black_box(d.update(&[change(0, Some(&edited), None, true)]).unwrap()),
            BatchSize::LargeInput,
        )
    });
    let d = snapshot_docs();
    c.bench_function("snapshot_50_entries", |b| {
        b.iter(|| black_box(d.snapshot()))
    });
    let (mut d, key) = input_docs();
    let mut n = 0u64;
    c.bench_function("input_2000_nodes", |b| {
        b.iter(|| {
            n += 1;
            black_box(d.input(&input(&key, n)))
        })
    });
}

criterion_group!(benches, benches_impl);

fn main() {
    p99_report();
    benches();
    Criterion::default().configure_from_args().final_summary();
}
