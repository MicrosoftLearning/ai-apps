const CORE_URL = "https://pyscript.net/releases/2026.3.1/core.js";

export function buildExecutionCode(code, runId) {
    return `import traceback
from pyscript import window
try:
    exec(compile(${JSON.stringify(code)}, "script.py", "exec"), {"__name__": "__main__"})
except BaseException as error:
    traceback.print_exc()
    window.codeAidPythonFailed(${runId}, str(error))
`;
}

export class PythonTerminal {
    constructor(container, onStatus) {
        this.container = container;
        this.onStatus = onStatus;
        this.ready = false;
        this.running = false;
        this.runner = null;
        this.runId = 0;
        this.executionError = null;
        window.codeAidPythonFailed = (runId, message) => {
            if (Number(runId) === this.runId) {
                this.executionError = new Error(`Python error: ${message}. Check the terminal traceback.`);
            }
        };
        this.resizeObserver = new ResizeObserver(() => this.fit());
        this.resizeObserver.observe(container);
    }

    async initialize() {
        if (!window.crossOriginIsolated) {
            throw new Error("Interactive Python requires cross-origin isolation. Serve over HTTPS or localhost, allow service workers, and reload.");
        }
        await import(CORE_URL);
        await this.launch('print("Python is ready. Run your script above.")');
        this.ready = true;
        this.onStatus("Python ready");
    }

    async run(code) {
        if (!this.ready || this.running) {
            throw new Error("Python is not ready or a script is already running.");
        }
        if (!code.trim()) {
            throw new Error("Write some Python code before running.");
        }
        await this.launch(buildExecutionCode(code, this.runId + 1));
    }

    launch(code) {
        this.disposeRunner();
        this.container.replaceChildren();
        const target = document.createElement("div");
        target.id = `code-aid-terminal-${++this.runId}`;
        this.container.appendChild(target);
        const runner = document.createElement("script");
        runner.type = "py";
        runner.setAttribute("terminal", "");
        runner.setAttribute("worker", "");
        runner.setAttribute("target", target.id);
        runner.textContent = code;
        this.runner = runner;
        this.executionError = null;
        this.running = true;
        this.onStatus("Running (enter input in the terminal when prompted)");

        return new Promise((resolve, reject) => {
            let settled = false;
            let started = false;
            const finish = (error) => {
                if (settled) return;
                settled = true;
                clearTimeout(startupTimer);
                runner.removeEventListener("py:ready", markStarted);
                runner.removeEventListener("py:done", onDone);
                runner.removeEventListener("py:error", onError);
                runner.removeEventListener("error", onError);
                this.cancelRun = null;
                this.running = false;
                this.fit();
                if (error) {
                    this.onStatus("Python error");
                    reject(error);
                } else {
                    this.onStatus("Finished");
                    resolve();
                }
            };
            const markStarted = () => {
                started = true;
                clearTimeout(startupTimer);
                this.fit();
            };
            const onDone = () => finish(this.executionError);
            const onError = () => finish(new Error("Python execution failed. Check the terminal for details."));
            const startupTimer = setTimeout(() => {
                if (!started) {
                    finish(new Error("Python did not start. Check your connection, browser support, and reload."));
                    this.disposeRunner();
                }
            }, 120000);
            this.cancelRun = () => finish(new DOMException("Script stopped.", "AbortError"));
            runner.addEventListener("py:ready", markStarted);
            runner.addEventListener("py:done", onDone);
            runner.addEventListener("py:error", onError);
            runner.addEventListener("error", onError);
            document.body.appendChild(runner);
        });
    }

    disposeRunner() {
        if (this.runner) {
            // Removing a script alone does not terminate its worker.
            const worker = this.runner.xworker;
            if (worker && typeof worker.terminate === "function") {
                worker.terminate();
            }
            this.runner.remove();
            this.runner = null;
        }
        if (this.cancelRun) this.cancelRun();
    }

    clear() {
        this.disposeRunner();
        this.container.replaceChildren();
        this.running = false;
        this.onStatus(this.ready ? "Python ready" : "Loading Python...");
    }

    fit() {
        const terminal = this.runner?.terminal;
        if (!terminal) return;
        const styles = getComputedStyle(document.documentElement);
        terminal.options.theme = {
            background: styles.getPropertyValue("--editor").trim(),
            foreground: styles.getPropertyValue("--text").trim(),
            cursor: styles.getPropertyValue("--text").trim(),
            selectionBackground: styles.getPropertyValue("--selection").trim()
        };
        terminal.options.fontSize = 14;
        const dimensions = terminal._core?._renderService?.dimensions?.css?.cell;
        if (dimensions?.width > 0 && dimensions?.height > 0) {
            terminal.resize(
                Math.max(2, Math.floor((this.container.clientWidth - 24) / dimensions.width)),
                Math.max(2, Math.floor((this.container.clientHeight - 16) / dimensions.height))
            );
        }
    }
}
