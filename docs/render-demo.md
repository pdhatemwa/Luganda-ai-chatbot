# Free Render demo with Mac-based inference

The separate `mulimiai-demo` Render web service serves the existing interface and
an in-memory relay. It uses the **free** compute plan and Python standard library;
it does not download Qwen, install PyTorch, or run inference on Render.

The model still runs locally using the completed SALT LoRA adapter. The Mac worker
polls Render over authenticated HTTPS, forwards one question to localhost, and
returns the actual generated answer. No inbound tunnel or router port is opened.
The worker secret is stored in Render environment variables and the ignored,
owner-readable `.env.mulimi-worker.json` file. Never commit or share that file.

## Start on the Mac

In the project folder, run the local model if it is not already running:

```sh
.venv/bin/python -u mulimi.py --port 8765
```

In a second terminal:

```sh
python3 -u -m hosting.mac_worker --config .env.mulimi-worker.json
```

Keep both processes running and the Mac awake and online during the demonstration.
A temporary sleep-prevention command, if needed, is `caffeinate -i` in another
terminal; stop it with Ctrl+C after the demonstration. Restart the worker after a
Mac restart. The config contains the public relay URL and private worker token.

## Render configuration

- Repository: `pdhatemwa/Luganda-ai-chatbot`, branch `main`
- Separate service: `mulimiai-demo`
- Runtime: Python; compute plan: `free`
- Build: `pip install -r hosting/requirements.txt`
- Start: `python -u -m hosting.relay`
- Environment: `MULIMI_WORKER_TOKEN` (random secret, at least 32 characters)
- Health endpoint: `/health`; binds `0.0.0.0:$PORT`

The free plan has shared workspace quotas and may sleep after inactivity. See
[Render free instance limits](https://render.com/docs/free). The worker makes
regular requests while running, consuming shared free instance hours. Stop it
when the demonstration is over. No paid compute plan is configured.

Only one question is processed at a time. The relay rejects concurrent requests
and caps request/history sizes. It retains the active request in memory only,
then removes it on completion or timeout. Restarts lose in-flight requests;
there is no chat database or prompt logging. Render necessarily handles the demo
traffic; do not enter confidential information. The public link permits visitors
to send questions to the model while the worker is online.

Training weights, datasets, checkpoint selection and the local interface remain
unchanged. SALT context is still limited to the training split. This deployment
is not another training experiment and does not establish answer quality.

## Verification

```sh
python3 -m unittest test_mulimi_relay -v
node --check web/app.js
```

Tests exercise authenticated worker access, job handoff, busy rejection, timeout
cleanup, late-result rejection, offline detection, input bounds, origin checks,
and static asset routes. A live demo must additionally be checked with a real
question through the public URL while the Mac worker and local model run.
