"""Outbound-only bridge from the free Render demo to existing localhost inference."""
import argparse
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(url, payload=None, token=None, timeout=20):
    headers = {'Content-Type': 'application/json'}
    if token:
        headers['Authorization'] = 'Bearer ' + token
    req = Request(url, data=json.dumps(payload).encode() if payload is not None else None, headers=headers)
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('.env.mulimi-worker.json'))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    remote = config['relay_url'].rstrip('/')
    if not remote.startswith('https://'):
        parser.error('The relay must use HTTPS.')
    local = 'http://127.0.0.1:8765'
    token = config['worker_token']
    stop = threading.Event()

    def heartbeat():
        while not stop.is_set():
            try:
                status = request(local + '/api/status', timeout=5)
                request(remote + '/worker/heartbeat', {'status': status}, token)
            except Exception:
                print('Waiting for the local model or relay connection…', flush=True)
            stop.wait(8)

    threading.Thread(target=heartbeat, daemon=True).start()
    print('mulimiAI demo worker connecting; keep this process and the local model running.', flush=True)
    try:
        while True:
            try:
                job = request(remote + '/worker/next', {}, token)
                if job:
                    try:
                        result = request(local + '/api/chat', {'message': job['message'], 'history': job['history']}, timeout=140)
                        answer = result.get('answer')
                    except Exception:
                        answer = None
                    # Retry delivery without running model inference twice.
                    for attempt in range(3):
                        try:
                            request(remote + '/worker/result', {'id': job['id'], 'answer': answer}, token)
                            break
                        except HTTPError as exc:
                            if exc.code == 409:
                                break
                            time.sleep(2)
                        except Exception:
                            time.sleep(2)
                time.sleep(2)
            except Exception:
                print('Relay unavailable; reconnecting…', flush=True)
                time.sleep(10)
    except KeyboardInterrupt:
        stop.set()


if __name__ == '__main__':
    main()
