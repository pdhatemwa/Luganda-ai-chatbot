"""Download one official 1.5B Q4_K_M GGUF, verify its published SHA-256."""
import hashlib
import json
from pathlib import Path
import urllib.request

REPO = 'Qwen/Qwen2.5-1.5B-Instruct-GGUF'
FILENAME = 'qwen2.5-1.5b-instruct-q4_k_m.gguf'


def main():
    root = Path(__file__).resolve().parent / 'models'
    root.mkdir(exist_ok=True)
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}?blobs=true', timeout=30) as response:
        metadata = json.load(response)
    entry = next(item for item in metadata['siblings'] if item['rfilename'] == FILENAME)
    expected = entry['lfs']['sha256']
    destination = root / FILENAME
    if destination.exists():
        raise SystemExit('Model already exists; not overwriting it')
    temporary = destination.with_suffix('.gguf.part')
    digest = hashlib.sha256()
    url = f'https://huggingface.co/{REPO}/resolve/{metadata["sha"]}/{FILENAME}'
    with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as output:
        for block in iter(lambda: response.read(1024 * 1024), b''):
            output.write(block)
            digest.update(block)
    if digest.hexdigest() != expected:
        raise SystemExit('Checksum mismatch: partial download retained, model not activated')
    temporary.rename(destination)
    (root / 'baseline.json').write_text(json.dumps({'repo': REPO, 'revision': metadata['sha'],
        'file': FILENAME, 'sha256': expected, 'quantization': 'Q4_K_M'}, indent=2))
    print(destination)


if __name__ == '__main__':
    main()
