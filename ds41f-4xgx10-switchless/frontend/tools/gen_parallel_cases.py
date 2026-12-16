#!/usr/bin/env python3
"""Reference prompts for parallel tool calls: the model's `encode_messages` over conversations whose assistant
turns hold several tool calls and whose results come back in any order.
    python3 -I gen_parallel_cases.py <1214>/encoding/encoding.py out.json
"""
import copy, importlib.util, json, sys

spec = importlib.util.spec_from_file_location("encoding", sys.argv[1])
enc = importlib.util.module_from_spec(spec)
sys.modules["encoding"] = enc
spec.loader.exec_module(enc)


def dumps(v):
    return json.dumps(v, ensure_ascii=False)


def tool(name):
    return {"type": "function", "function": {"name": name, "description": name, "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}


TOOLS = [tool("alpha"), tool("beta"), tool("gamma")]


def call(i, name, args):
    return {"id": f"c{i:02}", "type": "function", "function": {"name": name, "arguments": dumps(args)}}


def calls(n, first=0):
    names = ["alpha", "beta", "gamma"]
    return [call(first + i, names[i % 3], {"q": f"v{first + i}"}) for i in range(n)]


def results(order, first=0, blocks=False):
    out = []
    for i in order:
        content = [{"type": "text", "text": f"r{first + i} a"}, {"type": "text", "text": f"r{first + i} b"}] if blocks else f"r{first + i}"
        out.append({"role": "tool", "tool_call_id": f"c{first + i:02}", "content": content})
    return out


CASES = []


def case(name, messages, thinking=False):
    CASES.append({"name": name, "request": {"model": "m", "messages": messages, "tools": TOOLS, **({"thinking": {"type": "enabled"}} if thinking else {})},
                  "thinking_mode": "thinking" if thinking else "chat"})


U = {"role": "user", "content": "do three things"}
A3 = {"role": "assistant", "content": "", "tool_calls": calls(3)}
case("three_calls_results_in_call_order", [U, A3] + results([0, 1, 2]))
case("three_calls_results_reversed", [U, A3] + results([2, 1, 0]))
case("three_calls_results_shuffled", [U, A3] + results([1, 2, 0]))
case("three_calls_result_blocks_reversed", [U, A3] + results([2, 1, 0], blocks=True))
case("three_calls_then_user_text_after_results", [U, A3] + results([2, 0, 1]) + [{"role": "user", "content": "thanks, now summarise"}])
case("three_calls_with_text_before_them", [U, {"role": "assistant", "content": "I will run three tools.", "tool_calls": calls(3)}] + results([0, 1, 2]))
case("two_rounds_second_reversed",
     [U, A3] + results([0, 1, 2]) + [{"role": "assistant", "content": "", "tool_calls": calls(2, first=3)}] + results([1, 0], first=3))
case("three_calls_thinking", [U, {"role": "assistant", "content": "", "reasoning_content": "plan: three lookups", "tool_calls": calls(3)}] + results([2, 0, 1]), thinking=True)
case("three_calls_thinking_final_answer",
     [U, {"role": "assistant", "content": "", "reasoning_content": "plan", "tool_calls": calls(3)}] + results([0, 1, 2]) +
     [{"role": "assistant", "content": "all done", "reasoning_content": "wrap up"}, {"role": "user", "content": "again"}], thinking=True)
case("twenty_calls_results_reversed", [U, {"role": "assistant", "content": "", "tool_calls": calls(20)}] + results(list(range(19, -1, -1))))
case("a_call_without_arguments_among_three",
     [U, {"role": "assistant", "content": "", "tool_calls": [call(0, "alpha", {"q": "x"}), {"id": "c01", "type": "function", "function": {"name": "beta", "arguments": "{}"}}, call(2, "gamma", {"q": "z"})]}] + results([2, 1, 0]))

out = []
for c in CASES:
    req = c["request"]
    messages = copy.deepcopy(req["messages"])
    messages.insert(0, {"role": "system", "content": "", "tools": copy.deepcopy(req["tools"])})
    prompt = enc.encode_messages(messages, thinking_mode=c["thinking_mode"])
    out.append({"name": c["name"], "request": req, "thinking_mode": c["thinking_mode"], "prompt": str(prompt), "spans": [list(s) for s in prompt.special_spans]})
with open(sys.argv[2], "w", encoding="utf-8") as f:
    f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n]\n")
for r in out:
    print(r["name"], len(r["prompt"]), "chars,", len(r["spans"]), "spans")
