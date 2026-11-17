"""Standalone Colab T4 training/export template. NEVER run on the Intel Mac.

In Colab, upload data/train.jsonl and data/eval.jsonl, then install:
  %pip install 'transformers==4.57.6' 'peft==0.18.1' 'accelerate==1.12.0' safetensors sentencepiece
  !python train_lora.py --train train.jsonl --eval eval.jsonl --llama-cpp /content/llama.cpp

Use the llama.cpp revision recorded by the local llama-cpp-python source build.
No bitsandbytes, Unsloth, or quantized training is needed for the 1.5B base on T4.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

BASE_MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('Empty dataset')
    for row in rows:
        if not row.get('group') or [m['role'] for m in row['messages']] != ['system', 'user', 'assistant']:
            raise ValueError('Expected group + system/user/assistant messages')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--eval', type=Path, required=True)
    p.add_argument('--llama-cpp', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('/content/zeus-export'))
    p.add_argument('--epochs', type=int, default=2)
    args = p.parse_args()
    if not Path('/content').is_dir():
        raise SystemExit('Training belongs on Colab, not the Intel Mac.')
    train, evaluation = load_rows(args.train), load_rows(args.eval)
    if {r['group'] for r in train} & {r['group'] for r in evaluation}:
        raise ValueError('Train/eval scenario groups overlap')
    if not 1 <= args.epochs <= 3:
        raise ValueError('Use one to three epochs; evaluate before increasing training cost')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, DataCollatorForSeq2Seq
    from peft import LoraConfig, get_peft_model
    from huggingface_hub import snapshot_download, model_info
    if not torch.cuda.is_available():
        raise SystemExit('Select a GPU runtime in Colab (T4). No CPU training fallback.')
    revision = model_info(BASE_MODEL).sha
    source = snapshot_download(BASE_MODEL, revision=revision,
        allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.tiktoken'])
    tokenizer = AutoTokenizer.from_pretrained(source)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.float16)
    parameters = model.num_parameters()
    if parameters > 8_000_000_000:
        raise ValueError('Base exceeds the 8B inference ceiling')
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=['q_proj', 'v_proj'], bias='none', task_type='CAUSAL_LM'))
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    def encode(row):
        prompt = tokenizer.apply_chat_template(row['messages'][:-1], tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(row['messages'], tokenize=False, add_generation_prompt=False)
        ids = tokenizer(full, add_special_tokens=False)['input_ids']
        prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
        if not full.startswith(prompt) or ids[:len(prompt_ids)] != prompt_ids or len(ids) > 2048:
            raise ValueError('Chat-template mismatch or example exceeds 2048 tokens; curate rather than truncate')
        labels = [-100] * len(prompt_ids) + ids[len(prompt_ids):]
        if all(value == -100 for value in labels):
            raise ValueError('No assistant tokens in example')
        return {'input_ids': ids, 'attention_mask': [1] * len(ids), 'labels': labels}

    train_encoded = [encode(row) for row in train]
    eval_encoded = [encode(row) for row in evaluation]
    args.output.mkdir(parents=True, exist_ok=True)
    adapter = args.output / 'adapter'
    trainer = Trainer(model=model, train_dataset=train_encoded, eval_dataset=eval_encoded,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
        args=TrainingArguments(output_dir=str(args.output / 'checkpoints'), num_train_epochs=args.epochs,
            per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=8,
            gradient_checkpointing=True, fp16=True, learning_rate=1e-4, optim='adamw_torch',
            eval_strategy='epoch', save_strategy='epoch', save_total_limit=1,
            load_best_model_at_end=True, report_to='none', seed=574, logging_steps=10))
    trainer.train()
    model.save_pretrained(adapter, safe_serialization=True)
    tokenizer.save_pretrained(adapter)
    (args.output / 'eval-metrics.json').write_text(json.dumps(trainer.evaluate(), indent=2))
    # Export the UNMERGED adapter and the exact same base revision separately.
    llama = args.llama_cpp.resolve()
    if not (llama / 'convert_lora_to_gguf.py').exists():
        raise ValueError('Supply an official llama.cpp checkout matching the inference build')
    base_f16 = args.output / 'base-f16.gguf'
    base_q4 = args.output / 'zeus-base-q4_k_m.gguf'
    adapter_gguf = args.output / 'zeus-lora-f16.gguf'
    subprocess.run(['python', str(llama / 'convert_hf_to_gguf.py'), source, '--outfile', str(base_f16), '--outtype', 'f16'], check=True)
    subprocess.run([str(llama / 'build/bin/llama-quantize'), str(base_f16), str(base_q4), 'Q4_K_M'], check=True)
    subprocess.run(['python', str(llama / 'convert_lora_to_gguf.py'), str(adapter), '--base', source,
        '--outfile', str(adapter_gguf), '--outtype', 'f16'], check=True)
    manifest = {'base_model': BASE_MODEL, 'base_revision': revision, 'parameters': parameters,
        'quantization': 'Q4_K_M', 'base_sha256': digest(base_q4), 'adapter_sha256': digest(adapter_gguf),
        'train_sha256': digest(args.train), 'eval_sha256': digest(args.eval),
        'llama_cpp_revision': subprocess.check_output(['git', '-C', str(llama), 'rev-parse', 'HEAD'], text=True).strip(),
        'epochs': args.epochs, 'rank': 8, 'train_rows': len(train), 'eval_rows': len(evaluation)}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Download only base Q4_K_M, adapter GGUF and manifest to your Mac. Evaluate before activation.')


if __name__ == '__main__':
    main()
