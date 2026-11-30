"""Small Render relay. Model weights and inference stay on the owner's Mac."""
import hmac
import json
import os
from pathlib import Path
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


class Relay:
    def __init__(self, token, timeout=150):
        if len(token) < 32:
            raise ValueError('Set a strong MULIMI_WORKER_TOKEN (at least 32 characters).')
        self.token, self.timeout = token, timeout
        self.lock = threading.Lock()
        self.last_seen = 0
        self.model_status = {}
        self.job = None

    def status(self):
        with self.lock:
            online = time.monotonic() - self.last_seen < 25
            result = dict(self.model_status)
            result.update(state='ready' if online and result.get('state') == 'ready' else 'loading', busy=self.job is not None)
            result.setdefault('model', 'Qwen2.5-1.5B-Instruct + SALT LoRA')
            result.setdefault('reference_count', 775)
            return result


def handler(relay):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Do not persist prompts, responses or credentials in HTTP logs.

        def send(self, code, body, mime='application/json; charset=utf-8'):
            data = json.dumps(body, ensure_ascii=False).encode() if isinstance(body, dict) else body
            self.send_response(code)
            for key, value in [('Content-Type', mime), ('Content-Length', str(len(data))), ('Cache-Control', 'no-store'), ('X-Content-Type-Options', 'nosniff'), ('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")]:
                self.send_header(key, value)
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            route = urlsplit(self.path).path
            if route == '/health':
                return self.send(200, {'ok': True})
            if route == '/api/status':
                return self.send(200, relay.status())
            files = {'/': ('index.html', 'text/html; charset=utf-8'), '/app.js': ('app.js', 'text/javascript; charset=utf-8'), '/style.css': ('style.css', 'text/css; charset=utf-8'), '/favicon.svg': ('favicon.svg', 'image/svg+xml')}
            if route not in files:
                return self.send(404, {'error': 'Not found'})
            name, mime = files[route]
            self.send(200, (ROOT / 'web' / name).read_bytes(), mime)

        def do_POST(self):
            worker = self.path.startswith('/worker/')
            if worker and not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + relay.token):
                return self.send(401, {'error': 'Unauthorized'})
            origin = self.headers.get('Origin')
            if not worker and origin and urlsplit(origin).netloc != self.headers.get('Host'):
                return self.send(403, {'error': 'Use the mulimiAI page.'})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 24000:
                    return self.send(413, {'error': 'Request is too large.'})
                if self.headers.get_content_type() != 'application/json':
                    return self.send(415, {'error': 'Send JSON.'})
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError('Send a JSON object.')
                if worker:
                    return self.worker(payload)
                if self.path != '/api/chat':
                    return self.send(404, {'error': 'Not found'})
                # Importing this lightweight module does not load torch or model weights.
                from mulimi import validate_request
                question, history = validate_request(payload)
            except (ValueError, TypeError):
                return self.send(400, {'error': 'Invalid question or conversation history.'})
            if relay.status()['state'] != 'ready':
                return self.send(503, {'error': 'The demo computer is offline. Please try again later.'})
            with relay.lock:
                if relay.job is not None:
                    return self.send(409, {'error': 'The model is answering another question. Please try again shortly.'})
                job = {'id': secrets.token_urlsafe(24), 'message': question, 'history': history,
                       'claimed': False, 'event': threading.Event(), 'result': None}
                relay.job = job
            try:
                if not job['event'].wait(relay.timeout):
                    return self.send(504, {'error': 'The demo computer did not answer in time. Please try again.'})
                self.send(job['result']['status'], job['result']['body'])
            finally:
                with relay.lock:
                    if relay.job is job:
                        relay.job = None

        def worker(self, payload):
            with relay.lock:
                if self.path == '/worker/heartbeat':
                    status = payload.get('status', {})
                    if not isinstance(status, dict):
                        return self.send(400, {'error': 'Invalid status'})
                    relay.model_status = {k: status[k] for k in ('state', 'model', 'reference_count', 'epochs', 'validation_loss') if k in status}
                    relay.last_seen = time.monotonic()
                    return self.send(200, {'ok': True})
                job = relay.job
                if self.path == '/worker/next':
                    if job is None or job['claimed']:
                        return self.send(200, {})
                    job['claimed'] = True
                    return self.send(200, {k: job[k] for k in ('id', 'message', 'history')})
                if self.path == '/worker/result':
                    if job is None or payload.get('id') != job['id'] or not job['claimed'] or job['event'].is_set():
                        return self.send(409, {'error': 'Expired or unknown job'})
                    answer = payload.get('answer')
                    if isinstance(answer, str) and 0 < len(answer) <= 12000:
                        job['result'] = {'status': 200, 'body': {'answer': answer}}
                    else:
                        job['result'] = {'status': 502, 'body': {'error': 'The model could not finish this answer. Please try again.'}}
                    job['event'].set()
                    return self.send(200, {'ok': True})
                self.send(404, {'error': 'Not found'})
    return Handler


if __name__ == '__main__':
    relay = Relay(os.environ.get('MULIMI_WORKER_TOKEN', ''))
    server = ThreadingHTTPServer(('0.0.0.0', int(os.environ.get('PORT', '10000'))), handler(relay))
    server.daemon_threads = True
    print('mulimiAI relay listening', flush=True)
    server.serve_forever()
