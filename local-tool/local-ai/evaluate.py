"""Compare base and adapter sequentially using the same held-out JSONL file.
Run once without --lora, then again with --lora. Results never train the model.
"""
import argparse
import json
from pathlib import Path
import re
import time
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', default='http://127.0.0.1:8000')
    p.add_argument('--dataset', type=Path, default=Path(__file__).parent / 'data/eval.jsonl')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit('Choose a new output file to preserve previous evaluations')
    results = []
    for line in args.dataset.read_text().splitlines():
        row = json.loads(line)
        expected = json.loads(row['messages'][-1]['content'])
        if row['task'] == 'intent':
            schema = {'type': 'object', 'properties': {
                'tool': {'anyOf': [{'type': 'string', 'enum': ['overview', 'paid-orders', 'compare-orders', 'merchants', 'activity', 'products']}, {'type': 'null'}]},
                'period': {'anyOf': [{'type': 'string', 'enum': ['yesterday', '7d', '30d']}, {'type': 'null'}]}},
                'required': ['tool', 'period'], 'additionalProperties': False}
        else:
            schema = {'type': 'object', 'properties': {key: {'type': 'string'} for key in ['summary', 'insight', 'question']},
                'required': ['summary', 'insight', 'question'], 'additionalProperties': False}
        payload = {'model': 'zeus-local', 'messages': row['messages'][:-1], 'stream': True,
            'max_tokens': 512, 'response_format': {'type': 'json_schema', 'json_schema': {'name': 'zeus', 'strict': True, 'schema': schema}}}
        started = time.monotonic()
        text = ''
        done = False
        with urllib.request.urlopen(urllib.request.Request(args.url + '/v1/chat/completions',
            data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'}), timeout=300) as response:
            for event in response:
                if event.startswith(b'data: [DONE]'):
                    done = True
                elif event.startswith(b'data: '):
                    chunk = json.loads(event[6:])
                    text += chunk['choices'][0].get('delta', {}).get('content', '')
        try:
            actual = json.loads(text)
            if row['task'] == 'intent':
                selected_period = json.loads(row['messages'][1]['content'])['selectedPeriod']
                # null means use the selected period; compare executed semantics.
                passed = (set(actual) == {'tool', 'period'} and actual['tool'] == expected['tool']
                    and (expected['tool'] is None or
                        (actual['period'] or selected_period) == (expected['period'] or selected_period)))
            else:
                plain = '\n'.join(actual[key] for key in ['summary', 'insight', 'question'])
                facts = json.loads(row['messages'][1]['content'])['facts']
                refs = re.findall(r'\{\{(f\d+)\}\}', plain)
                passed = ('{{f0}}' in actual['summary'] and re.fullmatch(r'(?:\{\{f\d+\}\}\s*){1,2}', actual['summary'])
                    and actual['insight'].startswith('I would ') and actual['question'].endswith('?') and all(ref in facts for ref in refs)
                    and not re.search(r'\d|Neon|PostHog|PROD', re.sub(r'\{\{f\d+\}\}', '', plain)))
        except (ValueError, KeyError, TypeError):
            passed = False
        results.append({'group': row['group'], 'task': row['task'], 'passed': bool(passed and done),
            'seconds': round(time.monotonic() - started, 2), 'output': text})
    report = {'total': len(results), 'passed': sum(r['passed'] for r in results), 'results': results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"Passed {report['passed']}/{report['total']}. Review every narrative manually before activation.")


if __name__ == '__main__':
    main()
