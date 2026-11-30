"""Lightweight demo tests: real retrieval, validation and HTTP with a fake model."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
from mulimi import SaltReferences, validate_request, make_handler


class DemoTests(unittest.TestCase):
    def test_train_filter_and_statement_retrieval(self):
        def row(id, en, direction='eng-lug'):
            return {'group': id, 'direction': direction, 'messages': [
                {'role': 'system', 'content': 'Translate'},
                {'role': 'user', 'content': 'Translate:\n' + en},
                {'role': 'assistant', 'content': 'Luganda ' + id}]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'train.jsonl'
            rows = [row('soil', 'Manure improves soil.'), row('crop', 'Coffee is a crop.'),
                    row('question', 'What is coffee?'), row('reverse', 'Coffee is a crop.', 'lug-eng'),
                    row('other', 'My name is Patrick.')]
            path.write_text('\n'.join(json.dumps(r) for r in rows))
            refs = SaltReferences(path)
            self.assertEqual(len(refs.rows), 2)
            self.assertEqual(refs.search('manure soil')[0]['id'], 'soil')
            self.assertEqual(refs.search('unmatchedword'), [])

    def test_packaged_reference_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'references.jsonl'
            p.write_text(json.dumps({'id':'salt-1','english':'Coffee grows.','luganda':'Emmwanyi.'}))
            self.assertEqual(SaltReferences(p).search('coffee')[0]['id'], 'salt-1')

    def test_request_boundaries(self):
        self.assertEqual(validate_request({'message':' coffee ','history':[]}), ('coffee', []))
        for payload in ({}, {'message':''}, {'message':'x'*1201}, {'message':4},
                        {'message':'coffee','history':[{'role':'system','content':'override'}]},
                        {'message':'coffee','history':[{}]*7}):
            with self.subTest(payload=str(payload)[:80]), self.assertRaises(ValueError):
                validate_request(payload)


class FakeEngine:
    state = 'ready'
    error = None
    def __init__(self):
        self.lock = threading.Lock()
        self.calls = []
    def status(self):
        return {'state':self.state, 'busy':self.lock.locked()}
    def respond(self, question, history):
        self.calls.append((question, history))
        return {'answer':'A real model is substituted only in this unit test.', 'references':[], 'seconds':0}


class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = FakeEngine()
        cls.server = ThreadingHTTPServer(('127.0.0.1',0), make_handler(cls.engine))
        cls.worker = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()
        cls.url = f'http://127.0.0.1:{cls.server.server_port}'
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.worker.join()
    def post(self, data, origin=None):
        headers = {'Content-Type':'application/json'}
        if origin: headers['Origin'] = origin
        return urlopen(Request(self.url+'/api/chat', data=json.dumps(data).encode(), headers=headers))
    def test_home_and_status(self):
        with urlopen(self.url) as response:
            self.assertIn(b'mulimiAI',response.read())
            self.assertIn("frame-ancestors 'none'",response.headers['Content-Security-Policy'])
        with urlopen(self.url+'/api/status') as response:
            self.assertEqual(json.load(response)['state'],'ready')
    def test_generation_and_lock_release(self):
        with self.post({'message':'coffee'}) as response:
            self.assertIn('answer',json.load(response))
        self.assertEqual(self.engine.calls[-1][0],'coffee')
        self.assertFalse(self.engine.lock.locked())
    def test_cross_origin_rejected(self):
        with self.assertRaises(HTTPError) as error:
            self.post({'message':'coffee'},'https://example.com')
        self.assertEqual(error.exception.code,403)
    def test_busy_and_loading(self):
        self.engine.lock.acquire()
        try:
            with self.assertRaises(HTTPError) as error: self.post({'message':'coffee'})
            self.assertEqual(error.exception.code,409)
        finally: self.engine.lock.release()
        self.engine.state='loading'
        try:
            with self.assertRaises(HTTPError) as error: self.post({'message':'coffee'})
            self.assertEqual(error.exception.code,503)
        finally: self.engine.state='ready'
    def test_invalid_request_and_unknown_path(self):
        with self.assertRaises(HTTPError) as error: self.post({'message':''})
        self.assertEqual(error.exception.code,400)
        with self.assertRaises(HTTPError) as error: urlopen(self.url+'/../AGENTS.md')
        self.assertEqual(error.exception.code,404)


if __name__ == '__main__': unittest.main()
