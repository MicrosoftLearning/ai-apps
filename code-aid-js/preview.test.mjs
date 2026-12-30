import assert from "node:assert/strict";
import { test } from "node:test";
import { CodingModel } from "../code-aid/llm.js";
import { buildPreviewDocument, isApplicableBlock } from "./preview.js";

test("console bridge runs before page scripts without shifting line numbers", () => {
    for (const code of [
        "<!DOCTYPE html>\n<html>\n<head>\n<script>start()</script>\n</head></html>",
        "<!DOCTYPE html>\n<header>Title</header>\n<script>start()</script>",
        "<script>start()</script>"
    ]) {
        const page = buildPreviewDocument(code);
        const bridge = page.match(/<script>\(function bridge.*?<\/script>/)[0];
        assert.equal(page.replace(bridge, ""), code);
        assert.ok(page.indexOf(bridge) < page.indexOf("<script>start()"));
        assert.equal(page.startsWith("<!DOCTYPE"), code.startsWith("<!DOCTYPE"));
        assert.doesNotThrow(() => new Function(bridge.slice("<script>".length, -"</script>".length)));
    }
});

test("only complete HTML blocks can be applied", () => {
    const block = (lang, text, closing = "\n```") => ({ lang, text, raw: `\`\`\`${lang}\n${text}${closing}` });
    assert.equal(isApplicableBlock(block("html", "<p>Hi</p>")), true);
    assert.equal(isApplicableBlock(block("", "<!DOCTYPE html>")), true);
    assert.equal(isApplicableBlock(block("javascript", "alert(1)")), false);
    assert.equal(isApplicableBlock(block("", "npm start")), false);
    assert.equal(isApplicableBlock(block("html", "<p>Hi", "")), false);
});

test("the shared model sends HTML context with this app's prompt and output limit", async () => {
    const model = new CodingModel(() => {}, { systemPrompt: "Web teacher", language: "HTML", fence: "html", maxOutputTokens: 2048 });
    let request;
    model.ready = true;
    model.engine = {
        tokenize: async () => [],
        createChatCompletion: async (options) => {
            request = options;
            options.onData({ choices: [{ delta: { content: "Done" }, finish_reason: "stop" }] });
        }
    };
    await model.generate("Explain", "<p>Hi</p>", () => {});
    assert.equal(request.max_tokens, 2048);
    assert.equal(request.messages[0].content, "Web teacher");
    assert.ok(request.messages[1].content.endsWith("Current HTML editor code (may be empty):\n```html\n<p>Hi</p>\n```"));
});
