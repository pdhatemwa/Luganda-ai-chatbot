"""Relay contract tests: no model downloads or training."""
import concurrent.futures
import json
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from hosting.relay import Relay, handler


class RelayTests(unittest.TestCase):
    def setUp(self):
        self.relay = Relay('x' * 48, timeout=.3)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), handler(self.relay))
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = 'http://127.0.0.1:' + str(self.server.server_port)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def call(self, path, payload=None, token=None, origin=None):
        headers = {'Content-Type': 'application/json'}
        if token:
            headers['Authorization'] = 'Bearer ' + token
        if origin:
            headers['Origin'] = origin
        req = Request(self.url + path, data=json.dumps(payload).encode() if payload is not None else None, headers=headers)
        try:
            response = urlopen(req, timeout=3)
        except HTTPError as exc:
            response = exc
        with response:
            data = response.read()
            return response.code, json.loads(data) if response.headers.get_content_type() == 'application/json' else data

    def ready(self):
        self.call('/worker/heartbeat', {'status': {'state': 'ready', 'model': 'test', 'worker_token': 'must not leak'}}, self.relay.token)

    def test_auth_offline_and_health(self):
        self.assertEqual(self.call('/worker/next', {})[0], 401)
        self.assertEqual(self.call('/health'), (200, {'ok': True}))
        self.assertEqual(self.call('/api/status')[1]['state'], 'loading')
        self.assertEqual(self.call('/api/chat', {'message': 'Hello'})[0], 503)
        self.ready()
        status = self.call('/api/status')[1]
        self.assertEqual(status['state'], 'ready')
        self.assertNotIn('worker_token', status)
        self.relay.last_seen -= 30
        self.assertEqual(self.call('/api/status')[1]['state'], 'loading')

    def test_real_http_job_handoff_and_busy(self):
        self.ready()
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(self.call, '/api/chat', {'message': 'How does manure help?', 'history': []})
            for _ in range(100):
                if self.relay.job:
                    break
                time.sleep(.001)
            self.assertEqual(self.call('/api/chat', {'message': 'Second'})[0], 409)
            job = self.call('/worker/next', {}, self.relay.token)[1]
            self.assertEqual(job['message'], 'How does manure help?')
            self.assertEqual(self.call('/worker/next', {}, self.relay.token)[1], {})
            self.assertEqual(self.call('/worker/result', {'id': 'wrong', 'answer': 'No'}, self.relay.token)[0], 409)
            self.assertEqual(self.call('/worker/result', {'id': job['id'], 'answer': 'Model output'}, self.relay.token)[0], 200)
            self.assertEqual(future.result(), (200, {'answer': 'Model output'}))
        self.assertIsNone(self.relay.job)

    def test_timeout_clears_job_and_rejects_late_result(self):
        self.ready()
        self.assertEqual(self.call('/api/chat', {'message': 'Hello'})[0], 504)
        self.assertIsNone(self.relay.job)
        self.assertEqual(self.call('/worker/result', {'id': 'expired', 'answer': 'late'}, self.relay.token)[0], 409)

    def test_input_origin_and_static_routes(self):
        self.assertEqual(self.call('/api/chat', {'message': ''})[0], 400)
        self.assertEqual(self.call('/api/chat', {'message': 'Hello'}, origin='https://unrelated.example')[0], 403)
        self.assertEqual(self.call('/model.safetensors')[0], 404)
        page = self.call('/')[1]
        self.assertIn(b'mulimiAI', page)
        self.assertNotIn(b'Generated locally', self.call('/app.js')[1])


if __name__ == '__main__':
    unittest.main()
