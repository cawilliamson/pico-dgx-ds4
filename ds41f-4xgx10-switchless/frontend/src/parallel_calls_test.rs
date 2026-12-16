//! Parallel tool calls on the three routes, whole and streamed, against the real router and the mock engine.
//! Goldens come from the model's own encoder and parser (tools/gen_parallel_cases.py, gen_parse_cases.py).

use super::*;
use crate::mock::MockConfig;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

// the rig, copied from server_recipe_test.rs (its helpers are private)

struct Rig {
    seen: Arc<Mutex<Vec<crate::mock::Seen>>>,
    addr: std::net::SocketAddr,
    path: std::path::PathBuf,
    dumps: Option<std::path::PathBuf>,
    server: tokio::task::JoinHandle<()>,
    mock: tokio::task::JoinHandle<std::io::Result<()>>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.server.abort();
        self.mock.abort();
        let _ = std::fs::remove_file(&self.path);
        if let Some(d) = &self.dumps {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

async fn rig(tag: &str, dump: bool, guard: bool) -> Rig {
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let path = std::env::temp_dir().join(format!("dsfront-parcalls-{}-{tag}.sock", std::process::id()));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let cfg = MockConfig {
        socket: path.clone(),
        tok: tok.clone(),
        delay: Duration::ZERO,
        prefill_tok_per_s: 0.0,
        max_context: 1 << 20,
        version: crate::protocol::VERSION_PREFIX,
        seen: Some(seen.clone()),
        lease_max: crate::mock::MOCK_LEASES,
    };
    let mock = tokio::spawn(crate::mock::run(cfg));
    let engine = EngineClient::start_with(path.clone(), true);
    assert!(engine.wait_connected(Duration::from_secs(10)).await.is_some(), "the front-end did not connect to the mock engine");
    let mut c = crate::server::tests::cfg();
    c.default_thinking = true;
    if guard {
        c.loop_guard = Some(Default::default()); // the served setting (main.rs)
    }
    let dumps = dump.then(|| std::env::temp_dir().join(format!("dsfront-parcalls-dumps-{}-{tag}", std::process::id())));
    if let Some(d) = &dumps {
        std::fs::create_dir_all(d).unwrap();
        c.dump_dir = Some(d.clone());
    }
    let app = App::new(c, tok, engine);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = crate::server::router(app.clone());
    let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
    Rig { seen, addr, path, dumps, server, mock }
}

async fn post(addr: std::net::SocketAddr, path: &str, body: &Value) -> (u16, String) {
    let body = body.to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST {path} HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    let mut got = Vec::new();
    tokio::time::timeout(Duration::from_secs(60), s.read_to_end(&mut got)).await.expect("no answer within 60 s").unwrap();
    let text = String::from_utf8_lossy(&got).to_string();
    let status = text.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    let body = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") { dechunk(body) } else { body.to_string() };
    (status, body)
}

fn dechunk(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((size, rest)) = s.split_once("\r\n") {
        let n = usize::from_str_radix(size.trim(), 16).unwrap_or(0);
        if n == 0 {
            break;
        }
        out.push_str(&rest[..n]);
        s = rest[n..].trim_start_matches("\r\n");
    }
    out
}

async fn whole(addr: std::net::SocketAddr, path: &str, body: &Value) -> Value {
    let (status, text) = post(addr, path, body).await;
    assert_eq!(status, 200, "{text}");
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"))
}

async fn events(addr: std::net::SocketAddr, path: &str, body: &Value) -> Vec<(String, Value)> {
    let (status, text) = post(addr, path, body).await;
    assert_eq!(status, 200, "{text}");
    let mut out = Vec::new();
    let mut name = String::new();
    for line in text.lines() {
        if let Some(n) = line.strip_prefix("event: ") {
            name = n.to_string();
        } else if let Some(d) = line.strip_prefix("data: ") {
            if d == "[DONE]" {
                continue;
            }
            out.push((std::mem::take(&mut name), serde_json::from_str(d).unwrap_or_else(|e| panic!("{e}: {d}"))));
        }
    }
    out
}


#[derive(Clone, Copy, PartialEq, Debug)]
enum Route {
    Chat,
    Messages,
    Responses,
}
const ROUTES: [Route; 3] = [Route::Chat, Route::Messages, Route::Responses];

impl Route {
    fn path(self) -> &'static str {
        match self {
            Route::Chat => "/v1/chat/completions",
            Route::Messages => "/v1/messages",
            Route::Responses => "/v1/responses",
        }
    }

    fn ask(self, user: &str, thinking: bool, stream: bool, extra: Value) -> Value {
        let mut b = match self {
            Route::Chat => json!({"model": "m", "max_tokens": 4000, "thinking": {"type": if thinking { "enabled" } else { "disabled" }},
                "tools": [{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}],
                "messages": [{"role": "user", "content": user}]}),
            Route::Messages => json!({"model": "m", "max_tokens": 4000, "thinking": if thinking { json!({"type": "enabled", "budget_tokens": 1024}) } else { json!({"type": "disabled"}) },
                "tools": [{"name": "write", "description": "Write", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}],
                "messages": [{"role": "user", "content": user}]}),
            Route::Responses => json!({"model": "m", "max_output_tokens": 4000, "reasoning": {"effort": if thinking { "high" } else { "none" }},
                "tools": [{"type": "function", "name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}],
                "input": [{"role": "user", "content": user}]}),
        };
        if stream {
            b["stream"] = json!(true);
            if self == Route::Chat {
                b["stream_options"] = json!({"include_usage": true});
            }
        }
        for (k, v) in extra.as_object().into_iter().flatten() {
            b[k] = v.clone();
        }
        b
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Reading {
    calls: Vec<(String, String, String)>,
    finish: String,
}

fn read_whole(route: Route, v: &Value) -> Reading {
    match route {
        Route::Chat => Reading {
            calls: v["choices"][0]["message"]["tool_calls"].as_array().into_iter().flatten()
                .map(|c| (c["id"].as_str().unwrap().into(), c["function"]["name"].as_str().unwrap().into(), c["function"]["arguments"].as_str().unwrap().into()))
                .collect(),
            finish: v["choices"][0]["finish_reason"].as_str().unwrap_or("?").into(),
        },
        Route::Messages => Reading {
            calls: v["content"].as_array().into_iter().flatten().filter(|b| b["type"] == "tool_use")
                .map(|b| (b["id"].as_str().unwrap().into(), b["name"].as_str().unwrap().into(), b["input"].to_string())).collect(),
            finish: v["stop_reason"].as_str().unwrap_or("?").into(),
        },
        Route::Responses => Reading {
            calls: v["output"].as_array().into_iter().flatten().filter(|o| o["type"] == "function_call")
                .map(|o| (o["call_id"].as_str().unwrap().into(), o["name"].as_str().unwrap().into(), o["arguments"].as_str().unwrap().into())).collect(),
            finish: format!("{}{}", v["status"].as_str().unwrap_or("?"), v["incomplete_details"]["reason"].as_str().map(|r| format!("/{r}")).unwrap_or_default()),
        },
    }
}

fn read_stream(route: Route, ev: &[(String, Value)]) -> Reading {
    let mut calls: Vec<(String, String, String)> = Vec::new();
    let mut finish = "?".to_string();
    match route {
        Route::Chat => {
            for (_, d) in ev {
                for ch in d["choices"].as_array().into_iter().flatten() {
                    for t in ch["delta"]["tool_calls"].as_array().into_iter().flatten() {
                        let i = t["index"].as_u64().unwrap() as usize;
                        if t["id"].is_string() {
                            assert_eq!(i, calls.len(), "a call begins at the next index: {d}");
                            calls.push((t["id"].as_str().unwrap().into(), t["function"]["name"].as_str().unwrap_or("").into(), String::new()));
                        } else {
                            assert!(i < calls.len(), "a piece of a call that has not begun: {d}");
                            assert_eq!(i, calls.len() - 1, "a piece belongs to the call last begun (calls do not interleave): {d}");
                        }
                        calls[i].2.push_str(t["function"]["arguments"].as_str().unwrap_or(""));
                    }
                    if let Some(f) = ch["finish_reason"].as_str() {
                        finish = f.into();
                    }
                }
            }
        }
        Route::Messages => {
            let mut open: Option<(u64, usize)> = None;
            let mut last_stopped: Option<u64> = None;
            for (n, d) in ev {
                match n.as_str() {
                    "content_block_start" if d["content_block"]["type"] == "tool_use" => {
                        let b = &d["content_block"];
                        calls.push((b["id"].as_str().unwrap().into(), b["name"].as_str().unwrap().into(), String::new()));
                        open = Some((d["index"].as_u64().unwrap(), calls.len() - 1));
                    }
                    "content_block_delta" if d["delta"]["type"] == "input_json_delta" => {
                        let (i, c) = open.expect("a delta with no open tool_use block");
                        assert_eq!(d["index"].as_u64().unwrap(), i, "{d}");
                        calls[c].2.push_str(d["delta"]["partial_json"].as_str().unwrap());
                    }
                    "content_block_stop" => {
                        assert!(last_stopped.is_none_or(|l| d["index"].as_u64().unwrap() > l), "content block indexes increase: {d}");
                        last_stopped = d["index"].as_u64();
                        open = None;
                    }
                    "message_delta" => finish = d["delta"]["stop_reason"].as_str().unwrap_or("?").into(),
                    _ => {}
                }
            }
        }
        Route::Responses => {
            let mut items: Vec<(u64, usize)> = Vec::new();
            for (n, d) in ev {
                match n.as_str() {
                    "response.output_item.added" if d["item"]["type"] == "function_call" => {
                        calls.push((d["item"]["call_id"].as_str().unwrap().into(), d["item"]["name"].as_str().unwrap().into(), String::new()));
                        items.push((d["output_index"].as_u64().unwrap(), calls.len() - 1));
                    }
                    "response.function_call_arguments.delta" => {
                        let oi = d["output_index"].as_u64().unwrap();
                        let c = items.iter().find(|x| x.0 == oi).unwrap_or_else(|| panic!("a delta of an item that was not added: {d}")).1;
                        calls[c].2.push_str(d["delta"].as_str().unwrap());
                    }
                    "response.completed" | "response.incomplete" | "response.failed" => {
                        finish = format!("{}{}", d["response"]["status"].as_str().unwrap_or("?"),
                            d["response"]["incomplete_details"]["reason"].as_str().map(|r| format!("/{r}")).unwrap_or_default());
                    }
                    _ => {}
                }
            }
        }
    }
    Reading { calls, finish }
}

fn mock_calls(n: usize) -> String {
    (0..n).map(|i| format!("MOCK_TOOL write {{\"path\": \"f{i}\"}} ")).collect()
}

fn expect_n_calls(label: &str, route: Route, r: &Reading, n: usize) {
    assert_eq!(r.calls.len(), n, "{label}: {r:?}");
    let mut ids = std::collections::HashSet::new();
    for (i, (id, name, args)) in r.calls.iter().enumerate() {
        assert_eq!(name, "write", "{label}: call {i}");
        let a: Value = serde_json::from_str(args).unwrap_or_else(|e| panic!("{label}: call {i} arguments {args:?}: {e}"));
        assert_eq!(a, json!({"path": format!("f{i}")}), "{label}: call {i} is in the order written");
        assert!(ids.insert(id.clone()), "{label}: ids are distinct: {r:?}");
        assert!(id.starts_with(&format!("call_{i:02}_")), "{label}: call {i}'s id carries its index: {id}");
    }
    let finish = match route {
        Route::Chat => "tool_calls",
        Route::Messages => "tool_use",
        Route::Responses => "completed",
    };
    assert_eq!(r.finish, finish, "{label}");
}


#[tokio::test]
async fn n_calls_in_one_reply_are_n_calls_on_every_route() {
    let r = rig("ncalls", false, true).await;
    for n in [1usize, 3, 30] {
        for thinking in [false, true] {
            for route in ROUTES {
                let label = format!("{route:?} n={n} thinking={thinking}");
                let user = mock_calls(n);
                let w = whole(r.addr, route.path(), &route.ask(&user, thinking, false, json!({}))).await;
                let whole_reading = read_whole(route, &w);
                expect_n_calls(&format!("{label} whole"), route, &whole_reading, n);
                let s = events(r.addr, route.path(), &route.ask(&user, thinking, true, json!({}))).await;
                let streamed = read_stream(route, &s);
                expect_n_calls(&format!("{label} streamed"), route, &streamed, n);
                let strip = |x: &Reading| x.calls.iter().map(|c| (c.1.clone(), serde_json::from_str::<Value>(&c.2).unwrap())).collect::<Vec<_>>();
                assert_eq!(strip(&whole_reading), strip(&streamed), "{label}");
            }
        }
    }
}

#[tokio::test]
async fn the_empty_thinking_mark_is_the_same_for_every_call_of_a_reply() {
    let r = rig("etmark", false, false).await;
    for route in ROUTES {
        let w = whole(r.addr, route.path(), &route.ask(&mock_calls(4), true, false, json!({}))).await;
        let ids: Vec<String> = read_whole(route, &w).calls.into_iter().map(|c| c.0).collect();
        assert_eq!(ids.len(), 4, "{route:?}");
        let marked: Vec<bool> = ids.iter().map(|i| i[8..].starts_with("ET_")).collect();
        assert!(marked.iter().all(|m| *m == marked[0]), "{route:?}: {ids:?}");
    }
}

#[tokio::test]
async fn a_cut_inside_one_call_among_several() {
    let r = rig("cutamong", false, false).await;
    for route in ROUTES {
        let user = mock_calls(5);
        let full = {
            let w = whole(r.addr, route.path(), &route.ask(&user, false, false, json!({}))).await;
            match route {
                Route::Chat => w["usage"]["completion_tokens"].as_u64().unwrap(),
                Route::Messages => w["usage"]["output_tokens"].as_u64().unwrap(),
                Route::Responses => w["usage"]["output_tokens"].as_u64().unwrap(),
            }
        };
        let cap_key = if route == Route::Responses { "max_output_tokens" } else { "max_tokens" };
        let cut = json!({ cap_key: full * 55 / 100 });
        let w = whole(r.addr, route.path(), &route.ask(&user, false, false, cut.clone())).await;
        let whole_reading = read_whole(route, &w);
        let s = events(r.addr, route.path(), &route.ask(&user, false, true, cut)).await;
        let streamed = read_stream(route, &s);
        for (how, x) in [("whole", &whole_reading), ("streamed", &streamed)] {
            let label = format!("{route:?} {how}: {x:?}");
            assert_eq!(x.calls.len(), 3, "{label}");
            for i in 0..2 {
                assert!(serde_json::from_str::<Value>(&x.calls[i].2).is_ok(), "call {i} before the cut is whole: {label}");
            }
            let finish_is_cut = match route {
                Route::Chat => x.finish == "length",
                Route::Messages => x.finish == "max_tokens",
                Route::Responses => x.finish.starts_with("incomplete"),
            };
            assert!(finish_is_cut, "{label}");
        }
    }
}

#[tokio::test]
async fn an_unreadable_call_among_three() {
    let r = rig("unreadable3", false, false).await;
    let good = |n: &str, v: &str| format!("<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"{n}\" string=\"true\">{v}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n");
    let bad = "<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"path\" string=\"yes\"/>\n</｜DSML｜ invoke>\n";
    let block = format!("<｜DSML｜ calls>\n{}{bad}{}</｜DSML｜ calls>", good("path", "a"), good("path", "c"));
    let user = format!("MOCK_RAW Calling.\n\n{block}");
    for route in ROUTES {
        let (status, text) = post(r.addr, route.path(), &route.ask(&user, false, false, json!({}))).await;
        if route == Route::Chat {
            assert_eq!(status, 200, "{text}");
            let calls = read_whole(route, &serde_json::from_str(&text).unwrap()).calls;
            assert_eq!(calls.len(), 3, "{text}");
            assert!(serde_json::from_str::<Value>(&calls[0].2).is_ok() && serde_json::from_str::<Value>(&calls[1].2).is_err() && serde_json::from_str::<Value>(&calls[2].2).is_ok(), "{calls:?}");
        } else {
            assert_eq!(status, 500, "{route:?}: {text}");
        }
        let (status, text) = post(r.addr, route.path(), &route.ask(&user, false, true, json!({}))).await;
        assert_eq!(status, 200, "{text}");
        let events: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("event: ")).collect();
        let reached: std::collections::BTreeSet<&str> = text.match_indices("call_0").map(|(i, _)| &text[i..i + 7]).collect();
        if route == Route::Chat {
            assert_eq!(reached.into_iter().collect::<Vec<_>>(), ["call_00", "call_01", "call_02"], "chat streams all three calls: {text}");
            assert!(events.is_empty() && text.contains("\"finish_reason\":\"tool_calls\""), "chat has no named events and ends as a call: {text}");
        } else {
            assert_eq!(reached.into_iter().collect::<Vec<_>>(), ["call_00", "call_01"], "{route:?}: the first call and the unreadable one's start, not the third: {text}");
            assert_eq!(events.last(), Some(&"error"), "{route:?}: the stream ends with the error event: {events:?}");
            assert_eq!(events.iter().filter(|e| **e == "error").count(), 1, "{route:?}: one error event: {events:?}");
        }
    }
}

#[tokio::test]
async fn forced_choices_with_several_calls() {
    let r = rig("forcedmany", false, false).await;
    let invoke = |p: &str| format!("<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">{p}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n");
    let body = format!("\n{}{}{}</｜DSML｜ calls>", invoke("f0"), invoke("f1"), invoke("f2"));
    for choice in [json!("required"), json!({"type": "function", "function": {"name": "write"}})] {
        let ask = |stream: bool| {
            let mut b = Route::Chat.ask(&format!("MOCK_RAW {body}"), false, stream, json!({"tool_choice": choice.clone()}));
            b["max_tokens"] = json!(600);
            b
        };
        let w = read_whole(Route::Chat, &whole(r.addr, Route::Chat.path(), &ask(false)).await);
        let s = read_stream(Route::Chat, &events(r.addr, Route::Chat.path(), &ask(true)).await);
        for (how, x) in [("whole", &w), ("streamed", &s)] {
            assert_eq!(x.calls.len(), 3, "{choice} {how}: {x:?}");
            assert_eq!(x.finish, "tool_calls", "{choice} {how}: {x:?}");
        }
    }
}


fn switch_off(route: Route) -> Value {
    match route {
        Route::Chat | Route::Responses => json!({"parallel_tool_calls": false}),
        Route::Messages => json!({"tool_choice": {"type": "auto", "disable_parallel_tool_use": true}}),
    }
}

fn finish_of_calls(route: Route) -> &'static str {
    match route {
        Route::Chat => "tool_calls",
        Route::Messages => "tool_use",
        Route::Responses => "completed",
    }
}

fn output_tokens(route: Route, v: &Value) -> u64 {
    match route {
        Route::Chat => v["usage"]["completion_tokens"].as_u64().unwrap(),
        Route::Messages | Route::Responses => v["usage"]["output_tokens"].as_u64().unwrap(),
    }
}

#[tokio::test]
async fn the_switch_keeps_the_first_call_only() {
    let r = rig("switchfirst", false, false).await;
    let mut wrong = Vec::new();
    for route in ROUTES {
        for thinking in [false, true] {
            let full = output_tokens(route, &whole(r.addr, route.path(), &route.ask(&mock_calls(3), thinking, false, json!({}))).await);
            for stream in [false, true] {
                let ask = route.ask(&mock_calls(3), thinking, stream, switch_off(route));
                let x = if stream { read_stream(route, &events(r.addr, route.path(), &ask).await) } else { read_whole(route, &whole(r.addr, route.path(), &ask).await) };
                let one = x.calls.len() == 1 && serde_json::from_str::<Value>(&x.calls[0].2).ok() == Some(json!({"path": "f0"})) && x.calls[0].0.starts_with("call_00_");
                if !(one && x.finish == finish_of_calls(route)) {
                    wrong.push(format!("{route:?} thinking={thinking} stream={stream}: {} calls, finish {}", x.calls.len(), x.finish));
                }
            }
            let kept = output_tokens(route, &whole(r.addr, route.path(), &route.ask(&mock_calls(3), thinking, false, switch_off(route))).await);
            if kept != full {
                wrong.push(format!("{route:?} thinking={thinking}: {kept} output tokens with the switch, {full} without"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[tokio::test]
async fn the_switch_on_or_absent_keeps_every_call() {
    let r = rig("switchon", false, false).await;
    for route in ROUTES {
        let on = match route {
            Route::Chat | Route::Responses => vec![json!({"parallel_tool_calls": true}), json!({"parallel_tool_calls": null}), json!({})],
            Route::Messages => vec![json!({"tool_choice": {"type": "auto", "disable_parallel_tool_use": false}}), json!({"tool_choice": {"type": "auto", "disable_parallel_tool_use": null}}),
                json!({"tool_choice": {"type": "auto"}}), json!({})],
        };
        for extra in on {
            for stream in [false, true] {
                let ask = route.ask(&mock_calls(3), false, stream, extra.clone());
                let x = if stream { read_stream(route, &events(r.addr, route.path(), &ask).await) } else { read_whole(route, &whole(r.addr, route.path(), &ask).await) };
                expect_n_calls(&format!("{route:?} {extra} stream={stream}"), route, &x, 3);
            }
        }
    }
}

#[tokio::test]
async fn the_switch_leaves_zero_or_one_call_alone() {
    let r = rig("switchzero", false, false).await;
    for route in ROUTES {
        for stream in [false, true] {
            let ask = route.ask("hello", false, stream, switch_off(route));
            let x = if stream { read_stream(route, &events(r.addr, route.path(), &ask).await) } else { read_whole(route, &whole(r.addr, route.path(), &ask).await) };
            assert_eq!(x.calls.len(), 0, "{route:?} stream={stream}: {x:?}");
            let finish = match route {
                Route::Chat => "stop",
                Route::Messages => "end_turn",
                Route::Responses => "completed",
            };
            assert_eq!(x.finish, finish, "{route:?} stream={stream}");
            let ask = route.ask(&mock_calls(1), false, stream, switch_off(route));
            let x = if stream { read_stream(route, &events(r.addr, route.path(), &ask).await) } else { read_whole(route, &whole(r.addr, route.path(), &ask).await) };
            expect_n_calls(&format!("{route:?} stream={stream} one call"), route, &x, 1);
        }
    }
}

#[tokio::test]
async fn the_switch_under_any_and_tool_gives_exactly_one_call() {
    let r = rig("switchany", false, false).await;
    let invoke = |p: &str| format!("<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">{p}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n");
    let body = format!("\n{}{}{}</｜DSML｜ calls>", invoke("f0"), invoke("f1"), invoke("f2"));
    for choice in [json!({"type": "any", "disable_parallel_tool_use": true}), json!({"type": "tool", "name": "write", "disable_parallel_tool_use": true})] {
        for stream in [false, true] {
            let ask = Route::Messages.ask(&format!("MOCK_RAW {body}"), false, stream, json!({"tool_choice": choice.clone()}));
            let x = if stream { read_stream(Route::Messages, &events(r.addr, Route::Messages.path(), &ask).await) } else { read_whole(Route::Messages, &whole(r.addr, Route::Messages.path(), &ask).await) };
            assert_eq!(x.calls.len(), 1, "{choice} stream={stream}: {x:?}");
            assert!(x.calls[0].2.contains("f0"), "{choice} stream={stream}: the first call: {x:?}");
            assert_eq!(x.finish, "tool_use", "{choice} stream={stream}");
        }
    }
    for choice in [json!("required"), json!({"type": "function", "function": {"name": "write"}})] {
        let mut ask = Route::Chat.ask(&format!("MOCK_RAW {body}"), false, false, json!({"tool_choice": choice.clone(), "parallel_tool_calls": false}));
        ask["max_tokens"] = json!(600);
        let x = read_whole(Route::Chat, &whole(r.addr, Route::Chat.path(), &ask).await);
        assert_eq!((x.calls.len(), x.finish.as_str()), (1, "tool_calls"), "{choice}: {x:?}");
    }
}

#[tokio::test]
async fn the_switch_and_a_reply_cut_by_the_limit() {
    let r = rig("switchcut", false, false).await;
    for route in ROUTES {
        let full = output_tokens(route, &whole(r.addr, route.path(), &route.ask(&mock_calls(5), false, false, json!({}))).await);
        let cap_key = if route == Route::Responses { "max_output_tokens" } else { "max_tokens" };
        let cut_later = json!({ cap_key: full * 55 / 100 });
        let one_call = output_tokens(route, &whole(r.addr, route.path(), &route.ask(&mock_calls(1), false, false, json!({}))).await);
        let cut_first = json!({ cap_key: one_call - 40 });
        let mut extra = switch_off(route);
        extra[cap_key] = cut_later[cap_key].clone();
        for stream in [false, true] {
            let ask = route.ask(&mock_calls(5), false, stream, extra.clone());
            let x = if stream { read_stream(route, &events(r.addr, route.path(), &ask).await) } else { read_whole(route, &whole(r.addr, route.path(), &ask).await) };
            assert_eq!(x.calls.len(), 1, "{route:?} stream={stream} cut later: {x:?}");
            assert!(serde_json::from_str::<Value>(&x.calls[0].2).is_ok(), "{route:?} stream={stream}: the first call is whole: {x:?}");
            assert_eq!(x.finish, finish_of_calls(route), "{route:?} stream={stream} cut inside a dropped call: {x:?}");
            let mut extra = switch_off(route);
            extra[cap_key] = cut_first[cap_key].clone();
            let ask = route.ask(&mock_calls(5), false, stream, extra);
            let x = if stream { read_stream(route, &events(r.addr, route.path(), &ask).await) } else { read_whole(route, &whole(r.addr, route.path(), &ask).await) };
            assert_eq!(x.calls.len(), 1, "{route:?} stream={stream} cut first: {x:?}");
            let cut = match route {
                Route::Chat => x.finish == "length",
                Route::Messages => x.finish == "max_tokens",
                Route::Responses => x.finish.starts_with("incomplete"),
            };
            assert!(cut, "{route:?} stream={stream}: a cut first call says it was cut: {x:?}");
        }
    }
}

fn says_cut(route: Route, finish: &str) -> bool {
    match route {
        Route::Chat => finish == "length",
        Route::Messages => finish == "max_tokens",
        Route::Responses => finish.starts_with("incomplete"),
    }
}

#[tokio::test]
async fn the_switch_and_a_reply_cut_at_every_token_up_to_the_third_call() {
    let r = rig("switchevery", false, false).await;
    let mut all = Vec::new();
    for route in ROUTES {
        let full = output_tokens(route, &whole(r.addr, route.path(), &route.ask(&mock_calls(5), false, false, json!({}))).await);
        let cap_key = if route == Route::Responses { "max_output_tokens" } else { "max_tokens" };
        let ask = |cap: u64, stream: bool| {
            let mut extra = switch_off(route);
            extra[cap_key] = json!(cap);
            route.ask(&mock_calls(5), false, stream, extra)
        };
        let first_is_whole = |x: &Reading| x.calls.len() == 1 && serde_json::from_str::<Value>(&x.calls[0].2).ok() == Some(json!({"path": "f0"}));
        let (mut wrong, mut first_whole_at) = (Vec::new(), None);
        for cap in 1..=full * 55 / 100 {
            let x = read_whole(route, &whole(r.addr, route.path(), &ask(cap, false)).await);
            let whole_first = first_is_whole(&x);
            first_whole_at = first_whole_at.or(whole_first.then_some(cap));
            let cut = says_cut(route, &x.finish);
            if cut == whole_first || x.calls.len() > 1 {
                wrong.push(format!("cap {cap}: {} calls, whole first call {whole_first}, finish {}", x.calls.len(), x.finish));
            }
        }
        if !wrong.is_empty() {
            all.push(format!("{route:?}: {} caps of {} read wrong, whole: {}", wrong.len(), full * 55 / 100, wrong.join("; ")));
        }
        let at = first_whole_at.unwrap_or_else(|| panic!("{route:?}: no cap gives a whole first call"));
        for cap in at.saturating_sub(2)..at + 14 {
            let x = read_stream(route, &events(r.addr, route.path(), &ask(cap, true)).await);
            let whole_first = first_is_whole(&x);
            if x.calls.len() > 1 || says_cut(route, &x.finish) == whole_first {
                all.push(format!("{route:?} streamed, cap {cap}: {} calls, whole first call {whole_first}, finish {}", x.calls.len(), x.finish));
            }
        }
    }
    assert!(all.is_empty(), "{}", all.join("\n"));
}

#[tokio::test]
async fn the_switch_and_an_unreadable_call() {
    let r = rig("switchbad", false, false).await;
    let good = |v: &str| format!("<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">{v}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n");
    let bad = "<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"path\" string=\"yes\"/>\n</｜DSML｜ invoke>\n";
    let later = format!("MOCK_RAW Calling.\n\n<｜DSML｜ calls>\n{}{bad}{}</｜DSML｜ calls>", good("a"), good("c"));
    let first = format!("MOCK_RAW Calling.\n\n<｜DSML｜ calls>\n{bad}{}</｜DSML｜ calls>", good("c"));
    for route in ROUTES {
        for stream in [false, true] {
            let x = {
                let ask = route.ask(&later, false, stream, switch_off(route));
                if stream { read_stream(route, &events(r.addr, route.path(), &ask).await) } else { read_whole(route, &whole(r.addr, route.path(), &ask).await) }
            };
            assert_eq!(x.calls.len(), 1, "{route:?} stream={stream}: an unreadable later call is dropped: {x:?}");
            assert!(serde_json::from_str::<Value>(&x.calls[0].2).is_ok(), "{route:?} stream={stream}: {x:?}");
        }
        let (status, text) = post(r.addr, route.path(), &route.ask(&first, false, false, switch_off(route))).await;
        if route == Route::Chat {
            assert_eq!(status, 200, "{text}");
            let calls = read_whole(route, &serde_json::from_str(&text).unwrap()).calls;
            assert_eq!(calls.len(), 1, "{text}");
            assert!(serde_json::from_str::<Value>(&calls[0].2).is_err(), "chat sends the first call as written: {text}");
        } else {
            assert_eq!(status, 500, "{route:?}: {text}");
        }
    }
}

#[tokio::test]
async fn the_responses_object_echoes_the_switch() {
    let r = rig("switchecho", false, false).await;
    for (extra, want) in [(json!({"parallel_tool_calls": false}), false), (json!({"parallel_tool_calls": true}), true), (json!({}), true)] {
        let w = whole(r.addr, "/v1/responses", &Route::Responses.ask(&mock_calls(2), false, false, extra.clone())).await;
        assert_eq!(w["parallel_tool_calls"], json!(want), "whole, {extra}: {w}");
        let ev = events(r.addr, "/v1/responses", &Route::Responses.ask(&mock_calls(2), false, true, extra.clone())).await;
        let carrying: Vec<&(String, Value)> = ev.iter().filter(|(_, d)| d["response"].is_object()).collect();
        assert!(carrying.len() >= 2, "{extra}: created and completed at least");
        for (n, d) in carrying {
            assert_eq!(d["response"]["parallel_tool_calls"], json!(want), "{n}, {extra}");
        }
    }
}

#[tokio::test]
async fn a_history_that_keeps_only_the_first_of_three_calls_continues_up_to_it() {
    let r = rig("trimprefix", false, false).await;
    let submitted = |r: &Rig| -> Vec<(Option<(u64, u32)>, usize)> {
        r.seen.lock().unwrap().iter().filter_map(|s| if let crate::mock::Seen::Submit { prefix, n_prompt, .. } = s { Some((*prefix, *n_prompt)) } else { None }).collect()
    };
    let ask = Route::Chat.ask(&mock_calls(3), false, false, json!({}));
    let w1 = whole(r.addr, Route::Chat.path(), &ask).await;
    let n1 = submitted(&r).last().map(|(p, n)| p.map_or(0, |(_, k)| k as usize) + n).unwrap() as u64;
    let c1 = w1["usage"]["completion_tokens"].as_u64().unwrap();
    let calls = w1["choices"][0]["message"]["tool_calls"].as_array().unwrap().clone();
    tokio::time::sleep(Duration::from_millis(200)).await;
    let back = |keep: usize| -> Value {
        let mut b = ask.clone();
        let kept: Vec<Value> = calls[..keep].to_vec();
        let mut msgs = vec![ask["messages"][0].clone(), json!({"role": "assistant", "content": w1["choices"][0]["message"]["content"].clone(), "tool_calls": kept.clone()})];
        for c in &kept {
            msgs.push(json!({"role": "tool", "tool_call_id": c["id"], "content": "ok"}));
        }
        b["messages"] = json!(msgs);
        b
    };
    whole(r.addr, Route::Chat.path(), &back(3)).await;
    let all = submitted(&r).last().and_then(|(p, _)| *p).map(|(_, n)| n as u64);
    assert_eq!(all, Some(n1 + c1 - 1), "all three calls back: the whole reply is the prefix");
    tokio::time::sleep(Duration::from_millis(200)).await;
    whole(r.addr, Route::Chat.path(), &back(1)).await;
    let one = submitted(&r).last().and_then(|(p, _)| *p).map(|(_, n)| n as u64);
    eprintln!("prefix reused after a 3-call reply: all calls back {all:?}, first call only back {one:?} (the reply ran {n1} + {c1} ids)");
    assert!(one.is_some_and(|n| n > n1 && n < n1 + c1 - 1), "the first call's tokens are still reused, the other two calls' are not: {one:?}");
}


fn golden() -> Vec<Value> {
    serde_json::from_str(include_str!("parallel_calls_golden.json")).expect("the golden file is JSON")
}

#[test]
fn the_chat_route_renders_parallel_calls_and_results_as_1214s_encoder_does() {
    let mut wrong = Vec::new();
    let cases = golden();
    for c in &cases {
        let name = c["name"].as_str().unwrap();
        let a = match answer(&crate::server::tests::cfg(), &c["request"]) {
            Ok(a) => a,
            Err(e) => {
                wrong.push(format!("{name}: refused: {e}"));
                continue;
            }
        };
        let want = c["prompt"].as_str().unwrap();
        if a.prompt != want {
            let at = a.prompt.chars().zip(want.chars()).position(|(x, y)| x != y).unwrap_or(0);
            wrong.push(format!("{name}: the prompts differ at char {at}\n  ours: {:?}\n  ref:  {:?}", a.prompt.chars().skip(at.saturating_sub(40)).take(120).collect::<String>(),
                want.chars().skip(at.saturating_sub(40)).take(120).collect::<String>()));
            continue;
        }
        let spans: Vec<(usize, usize)> = c["spans"].as_array().unwrap().iter().map(|s| (s[0].as_u64().unwrap() as usize, s[1].as_u64().unwrap() as usize)).collect();
        let at = |b: usize| a.prompt[..b].chars().count();
        let ours: Vec<(usize, usize)> = a.ranges.iter().map(|r| (at(r.start), at(r.end))).collect();
        if ours != spans {
            wrong.push(format!("{name}: spans differ: ours {} ref {}", ours.len(), spans.len()));
        }
    }
    assert!(wrong.is_empty(), "{} of {} differ:\n{}", wrong.len(), cases.len(), wrong.join("\n"));
}

#[tokio::test]
async fn messages_and_responses_render_a_parallel_conversation_as_chat_does() {
    let r = rig("parity", true, false).await;
    let dir = r.dumps.clone().unwrap();
    let prompt_of = |id: u64| -> String {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{id:06}.json"))).unwrap()).unwrap();
        v["prompt"].as_str().unwrap().to_string()
    };
    let mut id = 0;
    let mut wrong = Vec::new();
    for c in golden().iter().filter(|c| c["thinking_mode"] == "chat") {
        let name = c["name"].as_str().unwrap();
        let req = &c["request"];
        let (messages, responses) = (to_messages(req, false), to_responses(req));
        for (route, body) in [(Route::Messages, messages), (Route::Responses, responses)] {
            let (status, text) = post(r.addr, route.path(), &body).await;
            id += 1;
            if status != 200 {
                wrong.push(format!("{name} {route:?}: {status} {}", &text[..text.len().min(200)]));
                continue;
            }
            let (got, want) = (prompt_of(id), c["prompt"].as_str().unwrap());
            if got != want {
                let at = got.chars().zip(want.chars()).position(|(x, y)| x != y).unwrap_or(0);
                wrong.push(format!("{name} {route:?}: prompts differ at char {at}: ours {:?} ref {:?}", got.chars().skip(at.saturating_sub(30)).take(90).collect::<String>(),
                    want.chars().skip(at.saturating_sub(30)).take(90).collect::<String>()));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

fn to_messages(req: &Value, split: bool) -> Value {
    to_messages_with(req, split, false)
}

fn to_messages_with(req: &Value, split: bool, split_assistant: bool) -> Value {
    let mut msgs: Vec<Value> = Vec::new();
    let mut results: Vec<Value> = Vec::new();
    let flush = |msgs: &mut Vec<Value>, results: &mut Vec<Value>| {
        if !results.is_empty() {
            if split {
                for r in results.drain(..) {
                    msgs.push(json!({"role": "user", "content": [r]}));
                }
            } else {
                msgs.push(json!({"role": "user", "content": std::mem::take(results)}));
            }
        }
    };
    for m in req["messages"].as_array().unwrap() {
        match m["role"].as_str().unwrap() {
            "tool" => {
                let content = if m["content"].is_array() { m["content"].clone() } else { json!(m["content"]) };
                results.push(json!({"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": content}));
                continue;
            }
            "assistant" => {
                flush(&mut msgs, &mut results);
                let mut blocks = Vec::new();
                if m["content"].as_str().is_some_and(|s| !s.is_empty()) {
                    blocks.push(json!({"type": "text", "text": m["content"]}));
                }
                for c in m["tool_calls"].as_array().into_iter().flatten() {
                    let input: Value = serde_json::from_str(c["function"]["arguments"].as_str().unwrap()).unwrap();
                    blocks.push(json!({"type": "tool_use", "id": c["id"], "name": c["function"]["name"], "input": input}));
                }
                if split_assistant && blocks.len() > 1 {
                    for b in blocks {
                        msgs.push(json!({"role": "assistant", "content": [b]}));
                    }
                } else {
                    msgs.push(json!({"role": "assistant", "content": if blocks.is_empty() { json!(m["content"]) } else { json!(blocks) }}));
                }
            }
            _ => {
                flush(&mut msgs, &mut results);
                msgs.push(m.clone());
            }
        }
    }
    flush(&mut msgs, &mut results);
    let tools: Vec<Value> = req["tools"].as_array().unwrap().iter()
        .map(|t| json!({"name": t["function"]["name"], "description": t["function"]["description"], "input_schema": t["function"]["parameters"]})).collect();
    json!({"model": "m", "max_tokens": 200, "thinking": {"type": "disabled"}, "tools": tools, "messages": msgs})
}

fn to_responses(req: &Value) -> Value {
    let mut input: Vec<Value> = Vec::new();
    for m in req["messages"].as_array().unwrap() {
        match m["role"].as_str().unwrap() {
            "tool" => {
                let out = if m["content"].is_array() { m["content"].as_array().unwrap().iter().filter_map(|b| b["text"].as_str()).collect::<Vec<_>>().join("\n\n") } else { m["content"].as_str().unwrap().to_string() };
                input.push(json!({"type": "function_call_output", "call_id": m["tool_call_id"], "output": out}));
            }
            "assistant" => {
                if m["content"].as_str().is_some_and(|s| !s.is_empty()) {
                    input.push(json!({"role": "assistant", "content": m["content"]}));
                }
                for c in m["tool_calls"].as_array().into_iter().flatten() {
                    input.push(json!({"type": "function_call", "call_id": c["id"], "name": c["function"]["name"], "arguments": c["function"]["arguments"]}));
                }
            }
            _ => input.push(m.clone()),
        }
    }
    let tools: Vec<Value> = req["tools"].as_array().unwrap().iter()
        .map(|t| json!({"type": "function", "name": t["function"]["name"], "description": t["function"]["description"], "parameters": t["function"]["parameters"]})).collect();
    json!({"model": "m", "max_output_tokens": 200, "reasoning": {"effort": "none"}, "tools": tools, "input": input})
}

#[tokio::test]
async fn numbers_are_written_as_python_writes_them_on_every_route() {
    let r = rig("numbers", true, false).await;
    let dir = r.dumps.clone().unwrap();
    let cases: Vec<Value> = serde_json::from_str::<Vec<Value>>(include_str!("recipe_prompt_ids_golden.json")).unwrap()
        .into_iter().filter(|c| c["name"].as_str().unwrap().starts_with("numbers_")).collect();
    assert_eq!(cases.len(), 2);
    let mut n = 0;
    for c in &cases {
        let name = c["name"].as_str().unwrap();
        let mut req = c["request"].clone();
        let system = req["messages"].as_array_mut().unwrap().remove(0);
        for (route, mut body) in [(Route::Messages, to_messages(&req, false)), (Route::Responses, to_responses(&req))] {
            body[if route == Route::Messages { "system" } else { "instructions" }] = system["content"].clone();
            let (status, text) = post(r.addr, route.path(), &body).await;
            n += 1;
            assert_eq!(status, 200, "{name} {route:?}: {text}");
            let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{n:06}.json"))).unwrap()).unwrap();
            assert_eq!(v["prompt"].as_str(), c["prompt"].as_str(), "{name} {route:?}: the prompt is the reference's");
        }
    }
}

#[tokio::test]
async fn results_and_calls_split_over_consecutive_messages_are_one_turn() {
    let r = rig("split", true, false).await;
    let dir = r.dumps.clone().unwrap();
    let mut wrong = Vec::new();
    let mut n = 0;
    for (what, split_results, split_assistant) in [("results split", true, false), ("calls split", false, true)] {
        for c in golden().iter().filter(|c| c["thinking_mode"] == "chat" && c["request"]["messages"].to_string().contains("tool_calls")) {
            let name = c["name"].as_str().unwrap();
            let (status, text) = post(r.addr, "/v1/messages", &to_messages_with(&c["request"], split_results, split_assistant)).await;
            n += 1;
            if status != 200 {
                wrong.push(format!("{what}: {name}: {status} {}", &text[..text.len().min(150)]));
                continue;
            }
            let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{n:06}.json"))).unwrap()).unwrap();
            if v["prompt"].as_str() != c["prompt"].as_str() {
                wrong.push(format!("{what}: {name}: the prompt differs from the reference's"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} cases: {wrong:#?}", wrong.len());
}

#[tokio::test]
async fn split_results_are_still_checked() {
    let r = rig("splitbad", false, false).await;
    let base = golden().into_iter().find(|c| c["name"] == "three_calls_results_in_call_order").unwrap()["request"].clone();
    let msgs = base["messages"].as_array().unwrap().clone();
    let without_results = |ids: &[&str]| -> Vec<Value> { msgs.iter().filter(|m| !ids.contains(&m["tool_call_id"].as_str().unwrap_or(""))).cloned().collect() };
    let mut variants: Vec<(&str, Vec<Value>, &str)> = vec![
        ("a result missing", without_results(&["c01"]), "`tool_use` ids were found without `tool_result` blocks immediately after: c01"),
        ("a result twice", { let mut v = msgs.clone(); v.push(msgs[2].clone()); v }, "each tool_use must have a single result"),
        ("a result of no call", { let mut v = msgs.clone(); v.push(json!({"role": "tool", "tool_call_id": "zzz", "content": "x"})); v }, "found in `tool_result` blocks: zzz"),
    ];
    for (what, m, says) in variants.drain(..) {
        let mut req = base.clone();
        req["messages"] = json!(m);
        for (split, calls) in [(true, false), (false, true), (true, true)] {
            let (status, text) = post(r.addr, "/v1/messages", &to_messages_with(&req, split, calls)).await;
            assert_eq!(status, 400, "{what} (results split {split}, calls split {calls}): {status} {}", &text[..text.len().min(200)]);
            assert!(text.contains(says), "{what} (results split {split}, calls split {calls}): {text}");
        }
    }
    let body = to_messages_with(&base, true, true);
    let first_result = body["messages"].as_array().unwrap().iter().position(|m| m["content"][0]["type"] == "tool_result").unwrap();
    let mut interrupted = body.clone();
    interrupted["messages"].as_array_mut().unwrap().insert(first_result + 1, json!({"role": "assistant", "content": "wait"}));
    let mut empty = body.clone();
    empty["messages"].as_array_mut().unwrap().push(json!({"role": "user", "content": []}));
    for (what, body, says) in [
        ("results interrupted by an assistant message", interrupted, "`tool_use` ids were found without `tool_result` blocks immediately after"),
        ("an empty block list", empty, "all messages must have non-empty content"),
    ] {
        let (status, text) = post(r.addr, "/v1/messages", &body).await;
        assert_eq!(status, 400, "{what}: {status} {}", &text[..text.len().min(200)]);
        assert!(text.contains(says), "{what}: {text}");
    }
    let (status, text) = post(r.addr, "/v1/messages", &to_messages_with(&base, true, true)).await;
    assert_eq!(status, 200, "{text}");
}

#[tokio::test]
async fn broken_result_sets_are_a_400_not_a_500() {
    let r = rig("broken", false, false).await;
    let base = golden().into_iter().find(|c| c["name"] == "three_calls_results_in_call_order").unwrap()["request"].clone();
    let msgs = base["messages"].as_array().unwrap().clone();
    let variants: Vec<(&str, Vec<Value>)> = vec![
        ("missing result", msgs.iter().filter(|m| m["tool_call_id"] != "c01").cloned().collect()),
        ("result twice", { let mut v = msgs.clone(); v.push(msgs[2].clone()); v }),
        ("result of no call", { let mut v = msgs.clone(); v.push(json!({"role": "tool", "tool_call_id": "zzz", "content": "x"})); v }),
    ];
    assert_eq!(msgs.iter().filter(|m| m["role"] == "tool").count(), 3, "the base conversation has three results, c00 to c02");
    let says = |what: &str, route: Route| -> &'static str {
        match (what, route) {
            ("missing result", Route::Chat) => "must be followed by tool messages responding to each 'tool_call_id'",
            ("missing result", Route::Messages) => "`tool_use` ids were found without `tool_result` blocks immediately after: c01",
            ("missing result", Route::Responses) => "No tool output found for tool call c01",
            ("result twice", Route::Chat) | ("result of no call", Route::Chat) => "must be a response to a preceding message with 'tool_calls'",
            ("result twice", Route::Messages) => "each tool_use must have a single result",
            ("result twice", Route::Responses) => "Duplicate tool output for call_id: c00",
            ("result of no call", Route::Messages) => "found in `tool_result` blocks: zzz",
            ("result of no call", Route::Responses) => "No tool call found for tool output with call_id zzz",
            _ => unreachable!(),
        }
    };
    for (what, m) in variants {
        let mut req = base.clone();
        req["messages"] = json!(m);
        for (route, body) in [(Route::Chat, json!({"model": "m", "max_tokens": 50, "thinking": {"type": "disabled"}, "tools": req["tools"], "messages": req["messages"]})),
            (Route::Messages, to_messages(&req, false)), (Route::Responses, to_responses(&req))] {
            let (status, text) = post(r.addr, route.path(), &body).await;
            let msg = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["error"]["message"].as_str().map(str::to_string)).unwrap_or_default();
            assert_eq!(status, 400, "{what} / {route:?}: {status} {text}");
            assert!(msg.contains(says(what, route)), "{what} / {route:?}: the message names the fault ({:?}): {msg}", says(what, route));
        }
    }
}

fn foreign_id_conversation() -> Value {
    let tools = golden()[0]["request"]["tools"].clone();
    let call = |id: &str, name: &str, q: &str| json!({"id": id, "type": "function", "function": {"name": name, "arguments": json!({"q": q}).to_string()}});
    json!({"model": "m", "tools": tools, "messages": [{"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [call("call_zz", "alpha", "v0"), call("call_aa", "beta", "v1"), call("call_mm", "gamma", "v2")]},
        {"role": "tool", "tool_call_id": "call_zz", "content": "r0"}, {"role": "tool", "tool_call_id": "call_aa", "content": "r1"},
        {"role": "tool", "tool_call_id": "call_mm", "content": "r2"}]})
}

fn invoke_order(prompt: &str) -> Vec<String> {
    let prompt = prompt.rsplit_once("<｜User｜>go").map_or(prompt, |(_, after)| after);
    prompt.match_indices("invoke name=\"").map(|(i, m)| prompt[i + m.len()..].split('"').next().unwrap().to_string()).collect()
}

#[tokio::test]
async fn chat_and_messages_keep_the_order_of_calls_with_foreign_ids() {
    let r = rig("foreignok", true, false).await;
    let dir = r.dumps.clone().unwrap();
    let req = foreign_id_conversation();
    let chat = json!({"model": "m", "max_tokens": 50, "thinking": {"type": "disabled"}, "tools": req["tools"], "messages": req["messages"]});
    for (i, (route, body)) in [(Route::Chat, chat), (Route::Messages, to_messages(&req, false))].into_iter().enumerate() {
        let (status, text) = post(r.addr, route.path(), &body).await;
        assert_eq!(status, 200, "{route:?}: {text}");
        let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{:06}.json", i + 1))).unwrap()).unwrap();
        assert_eq!(invoke_order(v["prompt"].as_str().unwrap()), ["alpha", "beta", "gamma"], "{route:?}");
        assert!(v["prompt"].as_str().unwrap().contains("<tool_result>r0</tool_result>\n\n<tool_result>r1</tool_result>\n\n<tool_result>r2</tool_result>"), "{route:?}: the results follow the calls' order");
    }
}

#[tokio::test]
async fn responses_keeps_the_order_of_calls_with_foreign_ids() {
    let r = rig("foreignred", true, false).await;
    let dir = r.dumps.clone().unwrap();
    let (status, text) = post(r.addr, "/v1/responses", &to_responses(&foreign_id_conversation())).await;
    assert_eq!(status, 200, "{text}");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("000001.json")).unwrap()).unwrap();
    assert_eq!(invoke_order(v["prompt"].as_str().unwrap()), ["alpha", "beta", "gamma"]);
    let mut req = foreign_id_conversation();
    let m = req["messages"].as_array_mut().unwrap();
    m[2..].reverse();
    let (status, text) = post(r.addr, "/v1/responses", &to_responses(&req)).await;
    assert_eq!(status, 200, "{text}");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("000002.json")).unwrap()).unwrap();
    let prompt = v["prompt"].as_str().unwrap();
    assert_eq!(invoke_order(prompt), ["alpha", "beta", "gamma"]);
    assert!(prompt.contains("<tool_result>r0</tool_result>\n\n<tool_result>r1</tool_result>\n\n<tool_result>r2</tool_result>"), "{prompt}");
}


#[tokio::test]
async fn a_hundred_and_ten_calls() {
    let r = rig("many", false, false).await;
    let mut ask = Route::Chat.ask(&mock_calls(110), false, false, json!({}));
    ask["max_tokens"] = json!(200_000);
    let w = read_whole(Route::Chat, &whole(r.addr, Route::Chat.path(), &ask).await);
    assert_eq!(w.calls.len(), 110, "{}", w.finish);
    assert!(w.calls[100].0.starts_with("call_100_"), "{}", w.calls[100].0);
    assert_eq!(w.finish, "tool_calls");
    ask["stream"] = json!(true);
    let s = read_stream(Route::Chat, &events(r.addr, Route::Chat.path(), &ask).await);
    assert_eq!(s.calls.len(), 110);
}

#[tokio::test]
async fn the_loop_guard_and_parallel_calls() {
    let r = rig("guard", false, true).await;
    let near: String = (0..30).map(|i| format!("MOCK_TOOL write {{\"path\": \"/src/module/file_{i:02}.rs\", \"note\": \"read the whole file and report\"}} ")).collect();
    let ask = Route::Chat.ask(&near, false, false, json!({"max_tokens": 20000}));
    let w = read_whole(Route::Chat, &whole(r.addr, Route::Chat.path(), &ask).await);
    assert_eq!((w.calls.len(), w.finish.as_str()), (30, "tool_calls"), "30 near-identical calls are not a loop");
    let same: String = (0..6).map(|_| "MOCK_TOOL write {\"path\": \"/src/module/file_same.rs\", \"note\": \"read the whole file and report\"} ").collect();
    let w = read_whole(Route::Chat, &whole(r.addr, Route::Chat.path(), &Route::Chat.ask(&same, false, false, json!({"max_tokens": 20000}))).await);
    assert_eq!((w.calls.len(), w.finish.as_str()), (4, "length"), "six identical calls are a loop: the reply is cut after the fourth, as a cut, not a clean end");
}


#[tokio::test]
async fn n_call_blocks_are_read_as_1214s_reference_parser_reads_them() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("parallel_calls_parse_golden.json")).unwrap();
    let r = rig("refparse", false, false).await;
    let mut wrong = Vec::new();
    for c in &cases {
        let name = c["name"].as_str().unwrap();
        let want: Vec<(String, Value)> = c["expected"].as_array().unwrap().iter()
            .map(|e| (e[0].as_str().unwrap().to_string(), serde_json::from_str(e[1].as_str().unwrap()).unwrap())).collect();
        let user = format!("MOCK_RAW {}", c["text"].as_str().unwrap());
        for route in ROUTES {
            let mut tools = Vec::new();
            for t in ["read", "bash", "edit", "grep"] {
                tools.push(match route {
                    Route::Chat => json!({"type": "function", "function": {"name": t, "parameters": {"type": "object", "properties": {}}}}),
                    Route::Messages => json!({"name": t, "description": t, "input_schema": {"type": "object", "properties": {}}}),
                    Route::Responses => json!({"type": "function", "name": t, "parameters": {"type": "object", "properties": {}}}),
                });
            }
            for stream in [false, true] {
                if stream && route != Route::Chat {
                    continue;
                }
                let mut ask = route.ask(&user, false, stream, json!({"tools": tools.clone()}));
                if let Some(k) = ["max_tokens", "max_output_tokens"].iter().find(|k| ask.get(**k).is_some()) {
                    ask[*k] = json!(20000);
                }
                let (status, text) = post(r.addr, route.path(), &ask).await;
                if status != 200 {
                    wrong.push(format!("{name} {route:?} stream={stream}: {status} {}", &text[..text.len().min(160)]));
                    continue;
                }
                let got = if stream {
                    let ev: Vec<(String, Value)> = text.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]").map(|d| (String::new(), serde_json::from_str(d).unwrap())).collect();
                    read_stream(route, &ev)
                } else {
                    read_whole(route, &serde_json::from_str(&text).unwrap())
                };
                let got_calls: Vec<(String, Value)> = got.calls.iter().map(|c| (c.1.clone(), serde_json::from_str(&c.2).unwrap_or(Value::String(format!("UNREADABLE {}", c.2))))).collect();
                if got_calls != want {
                    let first = got_calls.iter().zip(&want).position(|(a, b)| a != b);
                    wrong.push(format!("{name} {route:?} stream={stream}: {} calls of {}; first difference at {first:?}: {:?} vs {:?}", got_calls.len(), want.len(),
                        first.map(|i| &got_calls[i]), first.map(|i| &want[i])));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} differ:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn the_loop_guard_on_real_tokens_and_parallel_calls() {
    let Some(path) = crate::tokenizer::checkpoint_tokenizer("loop guard on real tokens") else { return };
    let tok = crate::tokenizer::Tokenizer::from_file(&path).unwrap_or_else(|e| panic!("DSFRONT_TOKENIZER {path}: {e}"));
    let guard = crate::guard::LoopGuard::default();
    let invoke = |name: &str, params: &[(&str, bool, String)]| -> String {
        let mut s = format!("<｜DSML｜ invoke name=\"{name}\">\n");
        for (k, is_str, v) in params {
            s.push_str(&format!("<｜DSML｜ parameter name=\"{k}\" string=\"{is_str}\">{v}</｜DSML｜ parameter>\n"));
        }
        s.push_str("</｜DSML｜ invoke>\n");
        s
    };
    let block = |calls: Vec<String>| format!("Reading the files.\n\n<｜DSML｜ calls>\n{}</｜DSML｜ calls>", calls.concat());
    let scenarios: Vec<(&str, String, bool)> = vec![
        ("8 reads of different files", block((0..8).map(|i| invoke("Read", &[("file_path", true, format!("/home/user/project/src/module_{i}/handler_{i}.rs"))])).collect()), false),
        ("30 reads, offset and limit", block((0..30).map(|i| invoke("Read", &[("file_path", true, format!("/repo/crates/core/src/part{i}.rs")), ("offset", false, format!("{}", i * 100)), ("limit", false, "100".into())])).collect()), false),
        ("30 greps, one pattern, 30 directories", block((0..30).map(|i| invoke("Grep", &[("pattern", true, "TODO|FIXME".into()), ("path", true, format!("/repo/pkg{i}"))])).collect()), false),
        ("30 bash calls, short", block((0..30).map(|i| invoke("Bash", &[("command", true, format!("ls /var/log/app_{i}"))])).collect()), false),
        ("30 calls, one number apart", block((0..30).map(|i| invoke("get", &[("id", false, format!("{i}"))])).collect()), false),
        ("6 identical calls (a loop)", block((0..6).map(|_| invoke("Read", &[("file_path", true, "/repo/crates/core/src/lib.rs".into())])).collect()), true),
    ];
    let mut report = Vec::new();
    for (name, text, should_fire) in &scenarios {
        let ids = tok.encode(text);
        let mut fired = None;
        let mut k = 1;
        while k <= ids.len() {
            let from = k.saturating_sub(crate::guard::LINE_WINDOW_TOKENS);
            let tail = tok.decode(&ids[from..k]);
            if guard.check(&ids[..k], &tail).is_some() {
                fired = Some(k);
                break;
            }
            k += 1;
        }
        report.push(format!("{name}: {} ids, guard fires at {fired:?}", ids.len()));
        assert_eq!(fired.is_some(), *should_fire, "{name}: {} ids, fired at {fired:?}", ids.len());
    }
    eprintln!("{}", report.join("\n"));
}

#[tokio::test]
async fn a_second_block_and_text_after_the_block() {
    let r = rig("twoblocks", false, false).await;
    let inv = |p: &str| format!("<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">{p}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n");
    let block = |ps: &[&str]| format!("<｜DSML｜ calls>\n{}</｜DSML｜ calls>", ps.iter().map(|p| inv(p)).collect::<String>());
    let cases = [
        ("two blocks", format!("Go.\n\n{}\n\n{}", block(&["f0", "f1"]), block(&["f2"]))),
        ("text after the block", format!("Go.\n\n{}\nAnd that is all.", block(&["f0", "f1"]))),
    ];
    let mut report = Vec::new();
    for (what, text) in cases {
        for route in ROUTES {
            let ask = route.ask(&format!("MOCK_RAW {text}"), false, false, json!({}));
            let (status, body) = post(r.addr, route.path(), &ask).await;
            if status == 200 {
                let x = read_whole(route, &serde_json::from_str(&body).unwrap());
                let paths: Vec<&str> = x.calls.iter().map(|c| c.2.as_str()).collect();
                report.push(format!("{what} / {route:?}: {} calls {paths:?}, finish {}", x.calls.len(), x.finish));
                assert!(x.calls.len() >= 2 && x.calls[0].2.contains("f0") && x.calls[1].2.contains("f1"), "{what} / {route:?}: {x:?}");
            } else {
                report.push(format!("{what} / {route:?}: HTTP {status} {}", &body[..body.len().min(100)]));
            }
        }
    }
    eprintln!("{}", report.join("\n"));
}

#[tokio::test]
async fn tool_choice_none_and_a_reply_with_calls() {
    let r = rig("choicenone", false, false).await;
    let inv = |p: &str| format!("<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">{p}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n");
    let text = format!("MOCK_RAW Go.\n\n<｜DSML｜ calls>\n{}{}</｜DSML｜ calls>", inv("f0"), inv("f1"));
    for route in ROUTES {
        let none = match route {
            Route::Messages => json!({"tool_choice": {"type": "none"}}),
            _ => json!({"tool_choice": "none"}),
        };
        let finish = match route {
            Route::Chat => "stop",
            Route::Messages => "end_turn",
            Route::Responses => "completed",
        };
        for stream in [false, true] {
            let ask = route.ask(&text, false, stream, none.clone());
            let (body, x) = if stream {
                let ev = events(r.addr, route.path(), &ask).await;
                (serde_json::to_string(&ev.iter().map(|(_, d)| d).collect::<Vec<_>>()).unwrap(), read_stream(route, &ev))
            } else {
                let v = whole(r.addr, route.path(), &ask).await;
                (v.to_string(), read_whole(route, &v))
            };
            assert!(body.contains("DSML"), "{route:?} stream={stream}: the block is in the reply as text: {body}");
            assert_eq!((x.calls.len(), x.finish.as_str()), (0, finish), "{route:?} stream={stream}: no call is read, the finish is the ordinary one: {x:?}");
        }
    }
}
