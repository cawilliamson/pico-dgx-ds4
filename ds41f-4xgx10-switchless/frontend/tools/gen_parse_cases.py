#!/usr/bin/env python3
"""Several-tool-call completions and what the model's parse_message_from_completion_text makes of them.
    python3 -I gen_parse_cases.py <encoding.py> out.json
Each case: {"name", "text" (the reply without its end token), "expected": [[name, arguments JSON text]...]}.
The block is written by the reference's own encoder, so it is what the model is trained to write.
"""
import copy, importlib.util, json, random, sys

spec = importlib.util.spec_from_file_location("encoding", sys.argv[1])
enc = importlib.util.module_from_spec(spec)
sys.modules["encoding"] = enc
spec.loader.exec_module(enc)
R = random.Random(1214)

STRINGS = ["a.txt", "/home/user/src/main.rs", "line1\nline2\n\ttabbed", "quote \" and \\ backslash", "<b>html</b> & <｜ref｜>", "", " leading and trailing ",
           "人工智能 🎉", "{\"looks\": \"like json\"}"]
VALUES = [1, -7, 0.5, True, False, None, [1, 2, {"k": "v"}], {"a": {"b": [True, None]}}, "plain", 12345678901234]


def args():
    out = {}
    for i in range(R.randint(0, 4)):
        out[f"p{i}"] = R.choice(STRINGS) if R.random() < 0.6 else R.choice(VALUES)
    return out


def case(name, n):
    calls = [{"id": f"c{i:02}", "type": "function", "function": {"name": R.choice(["read", "bash", "edit", "grep"]), "arguments": json.dumps(args(), ensure_ascii=False)}} for i in range(n)]
    msgs = [{"role": "system", "content": "", "tools": [{"type": "function", "function": {"name": t, "description": t, "parameters": {"type": "object", "properties": {}}}} for t in ["read", "bash", "edit", "grep"]]},
            {"role": "user", "content": "go"}, {"role": "assistant", "content": "Fetching.", "tool_calls": calls}]
    prompt = str(enc.encode_messages(msgs, thinking_mode="chat"))
    start = prompt.index("Fetching.")
    eos = enc.eos_token
    text = prompt[start:]
    assert text.endswith(eos)
    parsed = enc.parse_message_from_completion_text(text, thinking_mode="chat")
    assert parsed["content"] == "Fetching."
    expected = [[c["function"]["name"], c["function"]["arguments"]] for c in parsed["tool_calls"]]
    assert len(expected) == n
    return {"name": name, "text": text[:-len(eos)], "expected": expected}


out = [case("one_call", 1), case("two_calls", 2), case("five_calls", 5), case("twelve_calls", 12), case("twenty_five_calls", 25), case("thirty_calls", 30)]
with open(sys.argv[2], "w", encoding="utf-8") as f:
    f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n]\n")
for r in out:
    print(r["name"], len(r["text"]), "chars,", len(r["expected"]), "calls")
