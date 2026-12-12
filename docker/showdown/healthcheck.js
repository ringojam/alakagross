'use strict';
// Health check: open the real battle websocket and wait for `|challstr|`.
// Exits 0 only if the Showdown protocol handshake works.
const url = process.env.HEALTHCHECK_URL || 'ws://127.0.0.1:8000/showdown/websocket';
const timeoutMs = Number(process.env.HEALTHCHECK_TIMEOUT_MS || 4000);

const ws = new WebSocket(url);
const timer = setTimeout(() => {
	console.error(`healthcheck: timeout after ${timeoutMs}ms`);
	process.exit(1);
}, timeoutMs);

ws.addEventListener('message', event => {
	if (String(event.data).includes('|challstr|')) {
		clearTimeout(timer);
		ws.close();
		process.exit(0);
	}
});
ws.addEventListener('error', () => {
	console.error('healthcheck: websocket error');
	process.exit(1);
});
