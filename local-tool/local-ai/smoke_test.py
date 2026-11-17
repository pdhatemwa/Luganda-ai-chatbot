"""Exercise actual CPU inference, JSON grammar, client stop and server recovery."""
import json
import time
import urllib.error
import urllib.request

URL = 'http://127.0.0.1:8000'


def request(payload):
    return urllib.request.urlopen(urllib.request.Request(URL + '/v1/chat/completions',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'}), timeout=120)


def main():
    with urllib.request.urlopen(URL + '/health', timeout=10) as response:
        print('health:', response.read().decode())
    payload = {'model': 'zeus-local', 'messages': [
        {'role': 'system', 'content': 'Classify the question into JSON with tool paid-orders and period null. Do not explain.'},
        {'role': 'user', 'content': 'How many paid orders were recorded?'}],
        'max_tokens': 48, 'stream': True, 'response_format': {'type': 'json_schema', 'json_schema': {
            'schema': {'type': 'object', 'properties': {'tool': {'const': 'paid-orders'}, 'period': {'type': 'null'}},
                'required': ['tool', 'period'], 'additionalProperties': False}}}}
    started = time.monotonic()
    output = ''
    done = False
    with request(payload) as response:
        for line in response:
            if line.startswith(b'data: [DONE]'):
                done = True
            elif line.startswith(b'data: '):
                output += json.loads(line[6:])['choices'][0].get('delta', {}).get('content', '')
    assert done and json.loads(output) == {'tool': 'paid-orders', 'period': None}, output
    print(json.dumps({'cpu_inference': True, 'structured_output': json.loads(output), 'seconds': round(time.monotonic() - started, 2)}))
    payload['messages'] = [{'role': 'user', 'content': 'Write a long detailed explanation of how a small business can improve customer experience.'}]
    payload.pop('response_format')
    payload['max_tokens'] = 512
    response = request(payload)
    response.readline()
    response.close()  # Same connection close used by the UI Stop button.
    # The decoder may finish its in-flight token before releasing its lock.
    payload['messages'] = [{'role': 'user', 'content': 'Say hello briefly.'}]
    payload['max_tokens'] = 8
    for attempt in range(20):
        try:
            with request(payload) as recovered:
                recovered.read()
            print('cancellation_recovery: passed')
            return
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            time.sleep(0.25)
    raise RuntimeError('Generation lock was not released after cancellation')


if __name__ == '__main__':
    main()
