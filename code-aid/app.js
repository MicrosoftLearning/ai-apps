import { CodingModel } from "./llm.js";
import { PythonTerminal } from "./python.js";

const byId = (id) => document.getElementById(id);
const editor = byId("code-editor");
const promptInput = byId("prompt-input");
const messages = byId("chat-messages");
const welcomeMessage = messages.querySelector(".welcome").cloneNode(true);
const appStatus = byId("app-status");
let filename = "script.py";
let generating = false;
let opening = false;
let loadingModel = false;
let markdown = null;
let sanitize = null;

function showError(error) {
    console.error("Code AId:", error);
    appStatus.textContent = error.message || String(error);
    appStatus.classList.add("error");
}

function notify(text) {
    appStatus.textContent = text;
    appStatus.classList.remove("error");
}

function updateControls() {
    byId("run-btn").disabled = !python.ready || python.running;
    byId("clear-btn").disabled = !python.ready;
    byId("send-btn").disabled = !model.ready || generating;
    promptInput.disabled = !model.ready || generating;
    byId("stop-btn").hidden = !generating;
    byId("send-btn").hidden = generating;
    byId("load-model-btn").disabled = loadingModel || model.loading;
    byId("load-model-btn").hidden = model.ready || generating;
    byId("model-progress").hidden = !model.loading;
    byId("open-btn").disabled = opening;
}

const python = new PythonTerminal(byId("terminal-container"), (status) => {
    byId("python-status").textContent = status;
    updateControls();
});
const model = new CodingModel((status, progress) => {
    byId("model-status").textContent = status;
    const bar = byId("model-progress");
    bar.hidden = !model.loading;
    if (progress === undefined) bar.removeAttribute("value");
    else bar.value = progress;
    updateControls();
});

byId("new-chat-btn").addEventListener("click", () => {
    model.resetConversation();
    messages.replaceChildren(welcomeMessage.cloneNode(true));
    promptInput.value = "";
    notify("New chat started. Editor code and terminal are unchanged.");
    updateControls();
    if (!promptInput.disabled) promptInput.focus();
});

function setCode(code, name = filename) {
    editor.value = code;
    filename = name;
    byId("filename").textContent = name;
    editor.focus();
}

byId("new-btn").addEventListener("click", () => {
    if (editor.value.trim() && !window.confirm("Clear the editor and terminal? Save your code first if you want to keep it.")) return;
    if (python.ready) python.clear();
    setCode("", "script.py");
    notify("New script created.");
});
byId("open-btn").addEventListener("click", () => byId("file-input").click());
byId("file-input").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    opening = true;
    updateControls();
    try {
        if (!/\.py$/i.test(file.name)) throw new Error("Choose a .py Python file.");
        if (editor.value.trim() && !window.confirm("Replace the current editor code?")) return;
        const code = await file.text();
        if (python.ready) python.clear();
        setCode(code, file.name);
        notify(`Opened ${file.name}.`);
    } catch (error) {
        showError(error);
    } finally {
        event.target.value = "";
        opening = false;
        updateControls();
    }
});
byId("save-btn").addEventListener("click", () => {
    const blob = new Blob([editor.value], { type: "text/x-python;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    notify(`Download requested: ${filename}.`);
});
async function runCode() {
    try {
        await python.run(editor.value);
        notify("Script finished. Review the terminal output.");
    } catch (error) {
        if (error.name === "AbortError") notify("Script stopped.");
        else showError(error);
    } finally {
        updateControls();
    }
}
byId("run-btn").addEventListener("click", runCode);
byId("clear-btn").addEventListener("click", () => {
    python.clear();
    notify("Terminal cleared. Any running Python worker was stopped.");
});
byId("theme-btn").addEventListener("click", () => {
    const light = document.documentElement.dataset.theme !== "light";
    document.documentElement.dataset.theme = light ? "light" : "dark";
    const label = `Switch to ${light ? "dark" : "light"} mode`;
    byId("theme-btn").title = label;
    byId("theme-btn").setAttribute("aria-label", label);
    byId("theme-btn").setAttribute("aria-pressed", String(light));
    python.fit();
});
const chatPanel = byId("chat-panel");
const chatSplitter = byId("vertical-splitter");
const collapseChatButton = byId("collapse-chat-btn");
const expandChatButton = byId("expand-chat-btn");
function setChatCollapsed(collapsed) {
    byId("workspace").classList.toggle("chat-collapsed", collapsed);
    chatPanel.hidden = collapsed;
    chatSplitter.hidden = collapsed;
    expandChatButton.hidden = !collapsed;
    collapseChatButton.setAttribute("aria-expanded", String(!collapsed));
    expandChatButton.setAttribute("aria-expanded", String(!collapsed));
    (collapsed ? expandChatButton : collapseChatButton).focus();
}
collapseChatButton.addEventListener("click", () => setChatCollapsed(true));
expandChatButton.addEventListener("click", () => setChatCollapsed(false));
editor.addEventListener("keydown", (event) => {
    if (event.key === "Tab") {
        event.preventDefault();
        editor.setRangeText("    ", editor.selectionStart, editor.selectionEnd, "end");
        editor.dispatchEvent(new Event("input", { bubbles: true }));
    } else if (event.key === "Escape") {
        event.preventDefault();
        byId("horizontal-splitter").focus();
    }
});
document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !byId("run-btn").disabled) {
        event.preventDefault();
        void runCode();
    }
});

function initializeSplitter(splitter, container, property, vertical, min, max) {
    let dragging = false;
    const isHorizontal = () => !vertical || window.matchMedia("(max-width: 700px)").matches;
    const apply = (percent) => {
        const value = Math.min(max, Math.max(min, percent));
        if (vertical && isHorizontal()) {
            container.style.setProperty("--mobile-workspace-rows", `${value * 11}px 10px ${1100 - value * 11}px`);
        } else {
            container.style.setProperty(property, `${value}%`);
        }
        splitter.setAttribute("aria-valuenow", String(Math.round(value)));
    };
    const move = (event) => {
        const rect = container.getBoundingClientRect();
        const horizontal = isHorizontal();
        apply((horizontal ? (event.clientY - rect.top) / rect.height : (event.clientX - rect.left) / rect.width) * 100);
    };
    splitter.addEventListener("pointerdown", (event) => {
        if (event.button !== 0) return;
        event.preventDefault();
        dragging = true;
        splitter.classList.add("dragging");
        splitter.setPointerCapture(event.pointerId);
        move(event);
    });
    splitter.addEventListener("pointermove", (event) => { if (dragging) move(event); });
    const finish = () => { dragging = false; splitter.classList.remove("dragging"); };
    splitter.addEventListener("pointerup", finish);
    splitter.addEventListener("pointercancel", finish);
    splitter.addEventListener("lostpointercapture", finish);
    splitter.addEventListener("keydown", (event) => {
        const horizontal = isHorizontal();
        const less = horizontal ? "ArrowUp" : "ArrowLeft";
        const more = horizontal ? "ArrowDown" : "ArrowRight";
        if (![less, more, "Home", "End"].includes(event.key)) return;
        event.preventDefault();
        const current = Number(splitter.getAttribute("aria-valuenow"));
        apply(event.key === "Home" ? min : event.key === "End" ? max : current + (event.key === less ? -1 : 1) * (event.shiftKey ? 10 : 2));
    });
    const syncOrientation = () => {
        splitter.setAttribute("aria-orientation", isHorizontal() ? "horizontal" : "vertical");
        if (vertical && !isHorizontal()) container.style.removeProperty("--mobile-workspace-rows");
    };
    window.addEventListener("resize", syncOrientation);
    syncOrientation();
}
initializeSplitter(byId("horizontal-splitter"), byId("code-panes"), "--editor-size", false, 20, 80);
initializeSplitter(byId("vertical-splitter"), byId("workspace"), "--code-size", true, 25, 75);

byId("load-model-btn").addEventListener("click", async () => {
    if (loadingModel) return;
    loadingModel = true;
    updateControls();
    try {
        const [{ marked }, { default: DOMPurify }] = await Promise.all([
            import("https://cdn.jsdelivr.net/npm/marked@15.0.12/lib/marked.esm.js"),
            import("https://cdn.jsdelivr.net/npm/dompurify@3.2.6/dist/purify.es.mjs")
        ]);
        markdown = marked;
        sanitize = (html) => DOMPurify.sanitize(html, { USE_PROFILES: { html: true }, FORBID_TAGS: ["img", "video", "audio", "iframe"] });
        await model.load();
        byId("load-model-btn").hidden = true;
        promptInput.focus();
    } catch (error) {
        byId("model-status").textContent = "Model could not load. Check your connection and available memory, then retry.";
        showError(error);
    } finally {
        loadingModel = false;
        byId("model-progress").hidden = true;
        updateControls();
    }
});

function addMessage(role, text) {
    const article = document.createElement("article");
    article.className = `message ${role}`;
    const heading = document.createElement("h3");
    heading.textContent = role === "user" ? "You" : "Code AId";
    const body = document.createElement("div");
    body.textContent = text;
    article.append(heading, body);
    messages.appendChild(article);
    messages.scrollTop = messages.scrollHeight;
    return { article, body };
}

function renderMarkdown(body, text) {
    body.innerHTML = sanitize(markdown.parse(text));
    for (const link of body.querySelectorAll("a")) {
        link.setAttribute("rel", "noopener noreferrer");
        link.setAttribute("target", "_blank");
    }
}

function addApplyButtons(body, text) {
    const tokens = markdown.lexer(text);
    const blocks = [];
    markdown.walkTokens(tokens, (token) => {
        if (token.type === "code") blocks.push(token);
    });
    const rendered = body.querySelectorAll("pre > code");
    blocks.forEach((block, index) => {
        if (!rendered[index] || (block.lang && !/^(python|py|python3)\b/i.test(block.lang))) return;
        // Only complete fenced blocks are safe to offer as replacements.
        const lines = block.raw.trimEnd().split("\n");
        const opener = lines[0].match(/^ {0,3}(`{3,}|~{3,})/);
        if (!opener || lines.length < 2) return;
        const closing = new RegExp(`^ {0,3}${opener[1][0]}{${opener[1].length},}\\s*$`);
        if (!closing.test(lines[lines.length - 1])) return;
        const button = document.createElement("button");
        button.className = "apply-btn";
        button.textContent = "Apply";
        button.title = "Replace the editor with this Python code";
        button.addEventListener("click", () => {
            if (editor.value.trim() && !window.confirm("Replace the current editor code with this generated code?")) return;
            setCode(block.text);
            notify("Generated code applied. Review it before running.");
        });
        rendered[index].parentElement.after(button);
    });
}

byId("chat-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const prompt = promptInput.value.trim();
    if (!prompt || generating || !model.ready) return;
    const code = editor.value;
    generating = true;
    updateControls();
    addMessage("user", prompt);
    promptInput.value = "";
    const reply = addMessage("assistant", "Thinking... This may take a while on CPU.");
    let text = "";
    let frame = null;
    try {
        const result = await model.generate(prompt, code, (next) => {
            if (!reply.article.isConnected) return;
            text = next;
            if (frame === null) {
                frame = requestAnimationFrame(() => {
                    if (reply.article.isConnected) {
                        renderMarkdown(reply.body, text);
                        messages.scrollTop = messages.scrollHeight;
                    }
                    frame = null;
                });
            }
        });
        if (frame !== null) cancelAnimationFrame(frame);
        frame = null;
        if (!reply.article.isConnected) return;
        renderMarkdown(reply.body, result.text);
        if (result.truncated) {
            const note = document.createElement("p");
            note.className = "error";
            note.textContent = "Response reached the token limit. Ask for a shorter complete script; Apply is disabled for this response.";
            reply.article.appendChild(note);
        } else {
            addApplyButtons(reply.body, result.text);
        }
    } catch (error) {
        if (frame !== null) cancelAnimationFrame(frame);
        if (!reply.article.isConnected) return;
        if (text) renderMarkdown(reply.body, text);
        else reply.body.textContent = "";
        const note = document.createElement("p");
        note.className = "error";
        note.textContent = error.name === "AbortError" ? "Response stopped. Partial code cannot be applied." : error.message;
        reply.article.appendChild(note);
        if (error.name !== "AbortError") showError(error);
    } finally {
        generating = false;
        updateControls();
        promptInput.focus();
        messages.scrollTop = messages.scrollHeight;
    }
});
promptInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.ctrlKey && !event.metaKey && !event.isComposing) {
        event.preventDefault();
        byId("chat-form").requestSubmit();
    }
});
byId("stop-btn").addEventListener("click", () => model.stop());

async function initializePython() {
    try {
        await python.initialize();
    } catch (error) {
        if (error.name === "AbortError") return;
        byId("python-status").textContent = "Python unavailable";
        showError(error);
    } finally {
        updateControls();
    }
}
updateControls();
void initializePython();
