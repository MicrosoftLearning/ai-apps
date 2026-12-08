/* SharedArrayBuffer support for worker terminals and wllama on static hosting. */
if (typeof window === "undefined") {
    self.addEventListener("install", () => self.skipWaiting());
    self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));
    self.addEventListener("fetch", (event) => {
        if (event.request.cache === "only-if-cached" && event.request.mode !== "same-origin") {
            return;
        }
        event.respondWith(fetch(event.request).then((response) => {
            if (response.status === 0) {
                return response;
            }
            const headers = new Headers(response.headers);
            headers.set("Cross-Origin-Embedder-Policy", "require-corp");
            headers.set("Cross-Origin-Opener-Policy", "same-origin");
            headers.set("Cross-Origin-Resource-Policy", "cross-origin");
            return new Response(response.body, {
                status: response.status, statusText: response.statusText, headers
            });
        }).catch((error) => {
            console.error("Code AId service worker fetch failed:", error);
            return new Response(String(error), { status: 502 });
        }));
    });
} else if (window.isSecureContext && "serviceWorker" in navigator) {
    let reloading = false;
    navigator.serviceWorker.addEventListener("controllerchange", () => {
        if (!reloading) {
            reloading = true;
            window.location.reload();
        }
    });
    navigator.serviceWorker.register(new URL("coi-serviceworker.js", window.location.href))
        .catch((error) => console.error("Unable to enable cross-origin isolation:", error));
}
