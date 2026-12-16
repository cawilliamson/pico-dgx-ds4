#!/usr/bin/env python3
"""Reference prompts, special spans and token ids for the prompt-encoding parity test (recipe_routes_test.rs).
The reference is the checkpoint's own encoding.py with its tokenizer.json.

    python3 -I tools/gen_prompt_ids_cases.py --encoding <encoding.py> --tokenizer <tokenizer.json> \\
        --out src/recipe_prompt_ids_golden.json
"""
import argparse
import copy
import importlib.util
import json
import sys
from types import SimpleNamespace

from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--encoding", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

spec = importlib.util.spec_from_file_location("encoding", args.encoding)
enc = importlib.util.module_from_spec(spec)
sys.modules["encoding"] = enc
spec.loader.exec_module(enc)
tokenizer = SimpleNamespace(backend_tokenizer=Tokenizer.from_file(args.tokenizer))

GROUNDING = ["<｜ref｜>", "<｜/ref｜>", "<｜box｜>", "<｜/box｜>", "<｜point｜>", "<｜/point｜>", "<｜polygon｜>", "<｜/polygon｜>"]
OTHER_CONTROL = ["<｜User｜>", "<｜Assistant｜>", "<｜System｜>", "</think>", "<think>", "｜DSML｜", "<｜end▁of▁sentence｜>",
                 "<｜begin▁of▁sentence｜>", "<｜latest_reminder｜>", "<｜deepseek_image｜>"]


def call(cid, name, arguments):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}


def dumps(v):
    return json.dumps(v, ensure_ascii=False)


TOOL = {"type": "function", "function": {"name": "lookup", "description": "Look up a value",
                                         "parameters": {"type": "object", "properties": {"target": {"type": "string"}}}}}
TOOL_QUOTING = {"type": "function", "function": {"name": "lookup", "description": "quotes <｜ref｜>x<｜/ref｜> and <｜box｜>",
                                                 "parameters": {"type": "object", "properties": {"target": {"type": "string"}}}}}

TEXT = "<｜ref｜>item<｜/ref｜> <think> ｜DSML｜"
PREVIOUS = enc.encode_messages([{"role": "user", "content": "hello"}], thinking_mode="chat")

CASES = []


def case(name, messages, thinking=False, tools=None, tool_choice=None):
    req = {"model": "m", "messages": messages}
    if thinking:
        req["thinking"] = {"type": "enabled"}
    if tools:
        req["tools"] = tools
    if tool_choice:
        req["tool_choice"] = tool_choice
    CASES.append({"name": name, "request": req, "thinking_mode": "thinking" if thinking else "chat"})


case("literal_user_tokens_keep_template_boundaries",
     [{"role": "user", "content": "Explain <think>, ｜DSML｜ and <｜ref｜>."}])
case("plain_text_is_whole_whatever_the_backends_padding_and_truncation",
     [{"role": "user", "content": "one two three four five six"}])
# recipe asks for a tool message id: the assistant message makes a call that the tool answers
case("a_previous_prompt_is_literal_input",
     [{"role": "user", "content": str(PREVIOUS)},
      {"role": "assistant", "content": "acknowledged", "tool_calls": [call("c", "lookup", dumps({"target": "x"}))]},
      {"role": "tool", "tool_call_id": "c", "content": str(PREVIOUS)}], tools=[TOOL])
case("grounding_tokens_are_preserved_only_in_assistant_content",
     [{"role": "user", "content": TEXT},
      {"role": "assistant", "content": "<｜box｜>1,2<｜/box｜>", "tool_calls": [call("call_1", "lookup", dumps({"target": TEXT}))]},
      {"role": "tool", "tool_call_id": "call_1", "content": TEXT}])
IMG = ["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"]
# recipe refuses an image in an assistant message: here the user message holds the two images
CASES.append({"name": "real_image_placeholders_stay_control_tokens", "thinking_mode": "chat", "request": {"model": "m", "messages": [
    {"role": "user", "content": [{"type": "text", "text": "Compare <think> and <｜ref｜>:"},
                                 {"type": "image_url", "image_url": {"url": IMG[0]}},
                                 {"type": "image_url", "image_url": {"url": IMG[1]}}]},
    {"role": "assistant", "content": "the second <｜box｜>1,2<｜/box｜>"},
    {"role": "user", "content": "thanks"}]}})

case("the_same_without_tool_calls_in_thinking_mode",
     [{"role": "user", "content": TEXT},
      {"role": "assistant", "content": "<｜box｜>1,2<｜/box｜>", "reasoning_content": "think <｜point｜>1<｜/point｜> </think>"},
      {"role": "user", "content": TEXT}], thinking=True)
case("a_tool_arguments_string_value_keeps_its_grounding_tokens",
     [{"role": "system", "content": "S <｜ref｜>"}, {"role": "user", "content": "go"},
      {"role": "assistant", "content": "", "tool_calls": [call("c1", "lookup", dumps({"target": "<｜ref｜>x<｜/ref｜>"}))]},
      {"role": "tool", "tool_call_id": "c1", "content": "ok <｜ref｜>"}], tools=[TOOL])
case("all_eight_grounding_spellings_in_a_value",
     [{"role": "system", "content": "S"}, {"role": "user", "content": "go"},
      {"role": "assistant", "content": "", "tool_calls": [call("c1", "lookup", dumps({"target": "".join(GROUNDING)}))]},
      {"role": "tool", "tool_call_id": "c1", "content": "ok"}], tools=[TOOL])
case("other_control_spellings_in_arguments_stay_text",
     [{"role": "system", "content": "S"}, {"role": "user", "content": "go"},
      {"role": "assistant", "content": "", "tool_calls": [call("c1", "lookup", dumps({"target": " ".join(OTHER_CONTROL)}))]},
      {"role": "tool", "tool_call_id": "c1", "content": "ok"}], tools=[TOOL])
case("a_grounding_spelling_in_an_arguments_key",
     [{"role": "system", "content": "S"}, {"role": "user", "content": "go"},
      {"role": "assistant", "content": "", "tool_calls": [call("c1", "lookup", dumps({"<｜ref｜>k<｜/ref｜>": "v", "n": 1}))]},
      {"role": "tool", "tool_call_id": "c1", "content": "ok"}], tools=[TOOL])
case("a_grounding_spelling_in_a_value_that_is_not_a_string",
     [{"role": "system", "content": "S"}, {"role": "user", "content": "go"},
      {"role": "assistant", "content": "", "tool_calls": [call("c1", "lookup", dumps({"list": ["<｜box｜>a<｜/box｜>", 2], "obj": {"k": "<｜point｜>"}, "n": 3}))]},
      {"role": "tool", "tool_call_id": "c1", "content": "ok"}], tools=[TOOL])
case("arguments_that_are_no_object_become_one_value",
     [{"role": "system", "content": "S"}, {"role": "user", "content": "go"},
      {"role": "assistant", "content": "", "tool_calls": [call("c1", "lookup", "see <｜ref｜>x<｜/ref｜> and <｜User｜>")]},
      {"role": "tool", "tool_call_id": "c1", "content": "ok"}], tools=[TOOL])
case("several_calls_each_with_grounding_in_thinking_mode",
     [{"role": "system", "content": "S"}, {"role": "user", "content": "go"},
      {"role": "assistant", "content": "<｜ref｜>a<｜/ref｜>", "reasoning_content": "r <｜polygon｜>",
       "tool_calls": [call("c1", "lookup", dumps({"target": "<｜ref｜>1"})), call("c2", "lookup", dumps({"target": "2<｜/ref｜><｜box｜>"}))]},
      {"role": "tool", "tool_call_id": "c1", "content": "r1 <｜ref｜> <｜/box｜>"},
      {"role": "tool", "tool_call_id": "c2", "content": "r2 <｜point｜>"},
      {"role": "assistant", "content": "done <｜/polygon｜>"},
      {"role": "user", "content": "again <｜box｜>"}], thinking=True, tools=[TOOL])
case("tool_definitions_and_system_text_quote_grounding_as_text",
     [{"role": "system", "content": "S <｜ref｜>x<｜/ref｜> <｜User｜>"}, {"role": "user", "content": "go"}], tools=[TOOL_QUOTING])
case("no_system_message_and_a_tool_call",
     [{"role": "user", "content": "go"},
      {"role": "assistant", "content": None, "tool_calls": [call("c1", "lookup", dumps({"target": "<｜ref｜>x"}))]},
      {"role": "tool", "tool_call_id": "c1", "content": "ok"}], tools=[TOOL], thinking=True)

# --- reasoning kept or dropped without a tool prompt (dropped only before the last user message) ---
LOOP = [{"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "", "reasoning_content": "r2 <｜ref｜>x<｜/ref｜>", "tool_calls": [call("c1", "lookup", "{}")]},
        {"role": "tool", "tool_call_id": "c1", "content": "value"}]
case("the_current_tool_loops_reasoning_is_kept_with_no_tools_declared", LOOP, thinking=True)
case("the_current_tool_loops_reasoning_is_kept_under_tool_choice_none", LOOP, thinking=True, tools=[TOOL], tool_choice="none")
case("a_finished_turns_reasoning_is_dropped_with_no_tools", LOOP + [{"role": "user", "content": "q3"}], thinking=True)
case("every_round_of_the_current_loop_keeps_its_reasoning_with_no_tools",
     [{"role": "user", "content": "q1"},
      {"role": "assistant", "content": "", "reasoning_content": "r1", "tool_calls": [call("c1", "lookup", dumps({"a": 1})), call("c2", "lookup", "{}")]},
      {"role": "tool", "tool_call_id": "c2", "content": "v2"}, {"role": "tool", "tool_call_id": "c1", "content": "v1"},
      {"role": "assistant", "content": "between", "reasoning_content": "r2", "tool_calls": [call("c3", "lookup", "{}")]},
      {"role": "tool", "tool_call_id": "c3", "content": "v3"}], thinking=True)

# --- arguments the reference reads twice (a JSON string that holds a JSON object) ---
def with_arguments(name, arguments):
    case(name,
         [{"role": "system", "content": "S"}, {"role": "user", "content": "go"},
          {"role": "assistant", "content": "", "tool_calls": [call("c1", "lookup", arguments)]},
          {"role": "tool", "tool_call_id": "c1", "content": "ok"}], tools=[TOOL])


with_arguments("arguments_encoded_twice_are_the_object", dumps(dumps({"target": "x <｜ref｜>y<｜/ref｜>", "n": 2})))
with_arguments("arguments_encoded_three_times_are_one_value", dumps(dumps(dumps({"target": "x"}))))
with_arguments("arguments_that_are_a_json_string_are_one_value", dumps("plain <｜box｜>text"))
with_arguments("arguments_that_are_a_json_array_are_one_value", dumps([1, "<｜point｜>"]))

GROUND_IDS = {tokenizer.backend_tokenizer.token_to_id(t) for t in GROUNDING}
print("grounding ids:", {t: tokenizer.backend_tokenizer.token_to_id(t) for t in GROUNDING})
out = []
for c in CASES:
    req = c["request"]
    messages = copy.deepcopy(req["messages"])
    if req.get("tools") and req.get("tool_choice") != "none":
        if messages[0]["role"] == "system":
            messages[0]["tools"] = copy.deepcopy(req["tools"])
        else:
            messages.insert(0, {"role": "system", "content": "", "tools": copy.deepcopy(req["tools"])})
    images = None
    if c["name"] == "real_image_placeholders_stay_control_tokens":
        py_messages = copy.deepcopy(messages)
        prompt, images = enc.encode_case({"messages": py_messages}, thinking_mode=c["thinking_mode"])
        images = [i["url"] for i in images]
    else:
        prompt = enc.encode_messages(messages, thinking_mode=c["thinking_mode"])
    ids = enc.tokenize_prompt(prompt, tokenizer)
    assert tokenizer.backend_tokenizer.decode(ids, skip_special_tokens=False) == str(prompt), c["name"]
    rec = {"name": c["name"], "request": req, "thinking_mode": c["thinking_mode"], "prompt": str(prompt),
           "spans": [list(s) for s in prompt.special_spans], "ids": ids}
    if images is not None:
        rec["images"] = images
    out.append(rec)

with open(args.out, "w", encoding="utf-8") as f:
    f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n]\n")
for r in out:
    g = [i for i in r["ids"] if i in GROUND_IDS]
    print(f'{r["name"]}: {len(r["ids"])} ids, {len(r["spans"])} spans, grounding ids {g}')
