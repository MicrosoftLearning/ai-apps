import assert from "node:assert/strict";
import { test } from "node:test";
import { CodingModel } from "./llm.js";
import { buildExecutionCode } from "./python.js";

function readyModel({ finish = "stop", response = "```python\nprint('Hello')\n```", tokens = () => [] } = {}) {
    const model = new CodingModel(() => {});
    model.ready = true;
    model.requests = [];
    model.engine = {
        tokenize: async (text) => tokens(text),
        createChatCompletion: async (options) => {
            model.requests.push(options);
            options.onData({ choices: [{ delta: { content: response }, finish_reason: null }] });
            options.onData({ choices: [{ delta: {}, finish_reason: finish }] });
        }
    };
    return model;
}

test("generation sends the exact current editor code and records a complete turn", async () => {
    const model = readyModel();
    const code = 'name = input("Name? ")\nprint(f"Hello, {name}!")';
    const updates = [];
    const result = await model.generate("Explain this", code, (text) => updates.push(text));
    assert.equal(result.truncated, false);
    assert.ok(model.requests[0].messages.at(-1).content.includes(code));
    assert.equal(model.requests[0].messages.at(-1).role, "user");
    assert.equal(model.history.length, 2);
    assert.equal(updates.at(-1), result.text);
    assert.equal(model.controller, null);
});

test("old conversation turns are dropped before current code is rejected", async () => {
    const model = readyModel({ tokens: (text) => text.includes("long-history") ? Array(3100).fill(1) : [] });
    model.history = [{ role: "user", content: "long-history" }, { role: "assistant", content: "Old reply" }];
    await model.generate("Explain", "print(42)", () => {});
    assert.equal(model.requests[0].messages.length, 2);
    assert.ok(model.requests[0].messages[1].content.includes("print(42)"));
});

test("oversized current input is rejected rather than truncated", async () => {
    const model = readyModel({ tokens: () => Array(3009).fill(1) });
    await assert.rejects(model.generate("Explain", "print(42)", () => {}), /too long/);
    assert.equal(model.requests.length, 0);
    assert.equal(model.controller, null);
});

test("input at the token budget boundary still generates", async () => {
    const model = readyModel({ tokens: () => Array(3008).fill(1) });
    await model.generate("Explain", "print(42)", () => {});
    assert.equal(model.requests.length, 1);
});

test("token-limited replies are marked incomplete and excluded from history", async () => {
    const model = readyModel({ finish: "length" });
    const result = await model.generate("Create a script", "", () => {});
    assert.equal(result.truncated, true);
    assert.deepEqual(model.history, []);
});

test("stopping during tokenization does not start generation", async () => {
    const model = readyModel();
    model.engine.tokenize = async () => {
        model.stop();
        return [];
    };
    await assert.rejects(model.generate("Explain", "", () => {}), { name: "AbortError" });
    assert.equal(model.requests.length, 0);
    assert.equal(model.controller, null);
});

test("stopping streamed output never records an incomplete turn", async () => {
    const model = readyModel();
    await assert.rejects(model.generate("Explain", "", () => model.stop()), { name: "AbortError" });
    assert.deepEqual(model.history, []);
    assert.equal(model.controller, null);
});

test("new chat removes previous turns without unloading the model", async () => {
    const model = readyModel();
    await model.generate("Old question", "print(1)", () => {});
    const engine = model.engine;
    model.resetConversation();
    await model.generate("New question", "print(2)", () => {});
    const messages = model.requests.at(-1).messages;
    assert.equal(messages.length, 2);
    assert.ok(messages[1].content.includes("New question"));
    assert.ok(!messages.some((message) => message.content.includes("Old question")));
    assert.equal(model.engine, engine);
    assert.equal(model.ready, true);
});

test("new chat aborts active generation and prevents old history from returning", async () => {
    const model = readyModel();
    await model.generate("Old question", "", () => {});
    await assert.rejects(model.generate("Pending question", "", () => model.resetConversation()), { name: "AbortError" });
    assert.deepEqual(model.history, []);
    assert.equal(model.controller, null);
    await model.generate("Fresh question", "", () => {});
    assert.equal(model.requests.at(-1).messages.length, 2);
});

test("moderated prompts and empty replies surface errors", async () => {
    const model = readyModel({ response: "" });
    model.patterns = [/\bblocked\b/i];
    await assert.rejects(model.generate("Blocked request", "", () => {}), /content filter/);
    assert.equal(model.requests.length, 0);
    await assert.rejects(model.generate("Explain", "", () => {}), /empty response/);
    assert.equal(model.controller, null);
});

test("execution embeds Python code as data, preserving quotes and line breaks", () => {
    const code = 'print("café")\nprint(\'quoted \\\\ path\')';
    const wrapper = buildExecutionCode(code, 1);
    const serialized = wrapper.match(/compile\((.*), "script.py"/)[1];
    assert.equal(JSON.parse(serialized), code);
});
