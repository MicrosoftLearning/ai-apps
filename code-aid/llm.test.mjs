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

function crashingGPUModel() {
    const model = readyModel();
    const cpu = readyModel();
    const crash = new Error("(ABORT)");
    crash.name = "RuntimeError";
    model.usingGPU = true;
    model.reloads = 0;
    model.exits = 0;
    model.statuses = [];
    model.onStatus = (status) => model.statuses.push(status);
    model.engine.createChatCompletion = async (options) => {
        model.requests.push(options);
        options.onData({ choices: [{ delta: { content: "Incomplete GPU output" } }] });
        throw crash;
    };
    model.engine.exit = async () => { model.exits++; };
    model.load = async () => {
        model.reloads++;
        assert.equal(model.gpuDisabled, true);
        assert.equal(model.ready, false);
        assert.equal(model.engine, null);
        model.engine = cpu.engine;
        model.ready = true;
    };
    return { model, cpu, crash };
}

test("GPU inference crashes reload on CPU and replace partial output without duplicating history", async () => {
    const { model, cpu } = crashingGPUModel();
    model.history = [{ role: "user", content: "Old question" }, { role: "assistant", content: "Old answer" }];
    const updates = [];
    const result = await model.generate("Explain", "print(42)", (text) => updates.push(text));
    assert.equal(model.exits, 1);
    assert.equal(model.reloads, 1);
    assert.equal(cpu.requests.length, 1);
    assert.deepEqual(cpu.requests[0].messages, model.requests[0].messages);
    assert.equal(updates[0], "Incomplete GPU output");
    assert.equal(updates[1], "");
    assert.equal(updates.at(-1), result.text);
    assert.equal(result.truncated, false);
    assert.equal(model.history.length, 4);
    assert.equal(model.history.at(-1).content, result.text);
    assert.equal(model.history.some((turn) => turn.content.includes("Incomplete GPU output")), false);
    assert.equal(model.usingGPU, false);
    assert.equal(model.ready, true);
    assert.equal(model.controller, null);
    assert.ok(model.statuses.some((status) => status.includes("Reloading on CPU")));
});

test("stopping while a GPU crash is being released prevents CPU reload", async () => {
    const { model } = crashingGPUModel();
    model.engine.exit = async () => { model.stop(); };
    await assert.rejects(model.generate("Explain", "", () => {}), { name: "AbortError" });
    assert.equal(model.reloads, 0);
    assert.equal(model.ready, false);
    assert.equal(model.gpuDisabled, true);
    assert.deepEqual(model.history, []);
    assert.equal(model.controller, null);
});

test("new chat during CPU recovery prevents retry and history restoration", async () => {
    const { model, cpu } = crashingGPUModel();
    const load = model.load;
    model.load = async () => {
        model.resetConversation();
        await load();
    };
    await assert.rejects(model.generate("Explain", "", () => {}), { name: "AbortError" });
    assert.equal(cpu.requests.length, 0);
    assert.deepEqual(model.history, []);
    assert.equal(model.ready, true);
    assert.equal(model.controller, null);
});

test("failed CPU recovery surfaces the load error and leaves the model reloadable", async () => {
    const { model } = crashingGPUModel();
    const loadError = new Error("Insufficient memory");
    model.load = async () => { throw loadError; };
    await assert.rejects(model.generate("Explain", "", () => {}), (error) => error === loadError);
    assert.equal(model.ready, false);
    assert.equal(model.engine, null);
    assert.equal(model.controller, null);
    assert.match(model.statuses.at(-1), /CPU recovery failed/);
});

test("a CPU runtime crash after GPU fallback is surfaced without another retry", async () => {
    const { model, cpu } = crashingGPUModel();
    const cpuCrash = new Error("wllama has crashed, please reload the module");
    cpu.engine.createChatCompletion = async () => { throw cpuCrash; };
    let cpuExits = 0;
    cpu.engine.exit = async () => { cpuExits++; };
    await assert.rejects(model.generate("Explain", "", () => {}), (error) => error === cpuCrash);
    assert.equal(model.reloads, 1);
    assert.equal(cpuExits, 1);
    assert.equal(model.ready, false);
    assert.equal(model.engine, null);
    assert.equal(model.controller, null);
    assert.deepEqual(model.history, []);
});

test("ordinary generation errors do not unload a healthy GPU runtime", async () => {
    const model = readyModel({ response: "" });
    model.usingGPU = true;
    const engine = model.engine;
    await assert.rejects(model.generate("Explain", "", () => {}), /empty response/);
    assert.equal(model.engine, engine);
    assert.equal(model.ready, true);
    assert.equal(model.gpuDisabled, false);
    assert.equal(model.controller, null);
});

test("execution embeds Python code as data, preserving quotes and line breaks", () => {
    const code = 'print("café")\nprint(\'quoted \\\\ path\')';
    const wrapper = buildExecutionCode(code, 1);
    const serialized = wrapper.match(/compile\((.*), "script.py"/)[1];
    assert.equal(JSON.parse(serialized), code);
});
