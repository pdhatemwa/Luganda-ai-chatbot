import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('zeus_server', Path(__file__).parents[1] / 'server.py')
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


class ArtifactsTest(unittest.TestCase):
    def test_rejects_mismatched_base_adapter_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model, adapter, manifest = root/'base.gguf', root/'adapter.gguf', root/'manifest.json'
            model.write_bytes(b'GGUFbase')
            adapter.write_bytes(b'GGUFadapter')
            manifest.write_text(json.dumps({'base_sha256': 'wrong', 'adapter_sha256': server.sha256(adapter),
                'parameters': 1_500_000_000, 'quantization': 'Q4_K_M'}))
            with self.assertRaisesRegex(ValueError, 'hashes'):
                server.check_artifacts(model, adapter, manifest)
            info = json.loads(manifest.read_text())
            info['base_sha256'] = server.sha256(model)
            manifest.write_text(json.dumps(info))
            server.check_artifacts(model, adapter, manifest)

    def test_converts_openai_schema_to_llama_json_grammar(self):
        self.assertEqual(server.response_format({'type': 'json_schema', 'json_schema': {'schema': {'type': 'object'}}}),
            {'type': 'json_object', 'schema': {'type': 'object'}})


if __name__ == '__main__':
    unittest.main()
