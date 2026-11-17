#!/usr/bin/env python3
"""CPU-only GGUF + optional GGUF LoRA. No training/GPU framework imports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
MODEL_ID = 'zeus-local'
SYSTEM = ('You are Zeus, a concise business consultant. Lead with the useful signal, '
          'then an insight and a helpful follow-up. Never invent numbers or pretend to '
          'have queried business systems. Only the Coinz Admin integration supplies live facts.')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_artifacts(model, adapter, manifest):
    for path in [model, *([adapter] if adapter else [])]:
        with Path(path).open('rb') as file:
            if file.read(4) != b'GGUF':
                raise ValueError(f'{path.name} is not a GGUF file')
    if adapter:
        if not manifest:
            raise ValueError('A LoRA requires --manifest from the Colab export')
        info = json.loads(Path(manifest).read_text())
        if info.get('base_sha256') != sha256(model) or info.get('adapter_sha256') != sha256(adapter):
            raise ValueError('Base/adapter hashes do not match the Colab manifest')
        if info.get('quantization') != 'Q4_K_M' or not 0 < info.get('parameters', 0) <= 8_000_000_000:
            raise ValueError('Use a Q4_K_M base of at most 8B parameters')


def response_format(raw):
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError('Invalid response format')
    if raw.get('type') == 'json_schema':
        return {'type': 'json_object', 'schema': raw['json_schema']['schema']}
    if raw.get('type') == 'json_object':
        return raw
    raise ValueError('Unsupported response format')


def make_handler(llm, lock, context_size):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *_args):
            pass  # Questions and model payloads never enter access logs.

        def reply(self, status, payload, content_type='application/json'):
            data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/':
                return self.reply(200, (ROOT / 'chat.html').read_bytes(), 'text/html; charset=utf-8')
            if self.path == '/health':
                return self.reply(200, {'model': MODEL_ID, 'backend': 'cpu', 'ready': True})
            if self.path == '/v1/models':
                return self.reply(200, {'data': [{'id': MODEL_ID, 'object': 'model'}]})
            self.reply(404, {'error': 'Not found'})

        def do_POST(self):
            if self.path != '/v1/chat/completions':
                return self.reply(404, {'error': 'Not found'})
            # Loopback only; reject browser requests from foreign origins.
            origin = self.headers.get('Origin')
            if origin and origin not in [f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}']:
                return self.reply(403, {'error': 'Origin refused'})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 32768:
                    return self.reply(413, {'error': 'Request too large'})
                raw = json.loads(self.rfile.read(length))
                if not isinstance(raw, dict):
                    raise ValueError('Expected an object')
                if raw.get('model') != MODEL_ID:
                    raise ValueError('Unknown model')
                messages = raw['messages']
                if not isinstance(messages, list) or not 1 <= len(messages) <= 12:
                    raise ValueError('Use at most twelve messages')
                for item in messages:
                    if not isinstance(item, dict) or item.get('role') not in ['system', 'user', 'assistant'] or not isinstance(item.get('content'), str) or len(item['content']) > 16000:
                        raise ValueError('Invalid message')
                if not any(item['role'] == 'system' for item in messages):
                    messages = [{'role': 'system', 'content': SYSTEM}, *messages]
                # Bound actual tokens; fail clearly rather than silently dropping evidence.
                tokens = sum(len(llm.tokenize(item['content'].encode())) + 8 for item in messages) + 16
                maximum = min(int(raw.get('max_tokens', 384)), 512)
                if maximum < 1 or tokens + maximum > context_size:
                    raise ValueError('Context is full. Start a new conversation or shorten the question.')
                fmt = response_format(raw.get('response_format'))
            except (ValueError, TypeError, KeyError):
                return self.reply(400, {'error': 'Invalid request or context full. Start a new conversation.'})
            if not lock.acquire(blocking=False):
                return self.reply(429, {'error': 'Zeus is answering another question. Retry shortly.'})
            generation = None
            try:
                generation = llm.create_chat_completion(messages=messages, max_tokens=maximum,
                    temperature=0.1, stream=True, response_format=fmt)
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Connection', 'close')
                self.end_headers()
                self.close_connection = True
                for chunk in generation:
                    try:
                        peek = self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                        if peek == b'':
                            break
                    except BlockingIOError:
                        pass
                    chunk['model'] = MODEL_ID
                    self.wfile.write(b'data: ' + json.dumps(chunk).encode() + b'\n\n')
                    self.wfile.flush()
                self.wfile.write(b'data: [DONE]\n\n')
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass  # Client Stop closes generation after the in-flight CPU token.
            finally:
                if generation is not None:
                    generation.close()
                lock.release()
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--lora', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--threads', type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)))
    parser.add_argument('--context', type=int, default=4096)
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    if not 512 <= args.context <= 4096 or not 1 <= args.threads <= (os.cpu_count() or 8):
        parser.error('Use context 512–4096 and no more than your available CPU threads')
    if args.model.stat().st_size > 6 * 1024**3:
        parser.error('Use a Q4_K_M model of at most 8B parameters (under 6 GiB)')
    check_artifacts(args.model, args.lora, args.manifest)
    from llama_cpp import Llama, llama_model_n_params
    llm = Llama(model_path=str(args.model), lora_path=str(args.lora) if args.lora else None,
        n_gpu_layers=0, n_ctx=args.context, n_threads=args.threads, n_batch=128,
        use_mmap=True, use_mlock=False, verbose=False)
    if llama_model_n_params(llm._model.model) > 8_000_000_000:
        raise ValueError('Base model exceeds 8B parameters')
    if str(llm.metadata.get('general.file_type')) not in ['2', '3', '15']:
        raise ValueError('Use a 4-bit GGUF base (Q4_0, Q4_1, or Q4_K_M)')
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(llm, threading.Lock(), args.context))
    print(f'Zeus CPU chat: http://127.0.0.1:{args.port} | LoRA: {bool(args.lora)}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        llm.close()


if __name__ == '__main__':
    main()
