# mulimiAI: Luganda agricultural chatbot school demonstration

## Current deliverable

The completed Qwen/SALT training experiment now powers a simple local chat UI,
**mulimiAI**. The user explicitly authorized proceeding with a classroom demo
without requiring a language-accuracy threshold. The purpose is to demonstrate
understanding and implementation of the fine-tuning workflow and allow the
lecturer to try the model. This does not establish fluent Luganda or verified
agricultural advice.

The full run completed at epoch 4.2232908, after 25,250 updates, using early
stopping. Selected checkpoint 24500 has development loss 2.1343496, compared
with the base's 5.5459647. The adapter's weights changed while the base stayed
frozen. NLLB remains a separate smoke-tested translation pipeline.

The chat application uses the selected adapter and a train-only lookup over
775 SALT agricultural statements. These are reference sentence pairs supplied
at inference time, not newly invented questions/answers or a second training
experiment. The test dataset is not used by the UI. See
[mulimiAI demo instructions](mulimiAI-demo.md) for implementation and setup.

The sections below describe the intended future validated assistant. They are
not claims that the classroom demo has already achieved those capabilities.

## Problem and intended users

Smallholder coffee farmers in Masaka need practical agricultural information
they can ask for naturally in Luganda. The project is a conversational assistant
that answers common coffee-growing questions in Luganda, asks follow-up questions
when details such as crop age, symptoms, or season matter, and communicates
uncertainty. Its first scope is coffee-farming education and signposting, not
diagnosis or pesticide prescribing.

## Group and data

Add the two or three group members' names before submitting.

The SALT speech subsets are useful for future voice input or output. The current
SALT `text-all` subset provides English and Luganda sentence pairs; it does not
provide verified question-and-answer advice. `lug` is Luganda; `lgg` is Lugbara.
The preparation script produces parallel translation examples, which may support
language adaptation, but translation alone cannot teach farming knowledge or
responsible conversational advice.

The core advice training set must be created from reviewed, locally relevant
coffee-growing sources and/or interviews with qualified agricultural extension
workers and farmers. Record source, date, rights/permission, and reviewer for each
item. Have a fluent Luganda speaker verify the Luganda phrasing and meaning. Keep
near-duplicate questions and all paraphrases of one scenario in the same split.
Do not invent agronomic guidance to fill the dataset. Ask for expert review of
advice on pests, disease, fertilizer, and pesticide use. The demonstration should
encourage local extension support for uncertain or high-impact cases.

## Base model and adaptation

Use Qwen2.5-1.5B-Instruct as the candidate conversational base. The project
already has the quantized GGUF for local inference. That GGUF is not the input to
the current Hugging Face LoRA training script; download the matching official
Hugging Face base weights and tokenizer for training, then pair the resulting
adapter with the identical model revision for inference. Confirm that the Mac's
RAM and CPU/GPU can handle the training precision before selecting a full run.

Use the model's matching base revision, tokenizer and adapter for evaluation.
A reviewed school-project GPU training workflow may be considered if local
training is too slow; no alternative training environment is assumed to exist.

## Evaluation and demonstration

Create a held-out set of realistic Masaka coffee-farming conversations and have
local subject-matter reviewers assess factual correctness, Luganda naturalness,
relevance, uncertainty, appropriate follow-up questions, and harmful or invented
advice. Compare the unmodified base and fine-tuned adapter on the same examples.
Report per-criterion results, example responses, and failures. Use automatic
language metrics only as supporting evidence; they do not establish agricultural
correctness. The SALT test set remains reserved for the translation/language task.

The demonstration will let a farmer type a coffee question in Luganda, read the
model's Luganda reply, and inspect an English gloss for the project evaluators.
The presentation should cover the Masaka problem, group, source and review of
agricultural advice, base model, fine-tuning, evaluation, live demonstration,
limitations, and future work such as speech input using SALT audio.

## Deliverable map

| Course requirement | Planned artifact |
| --- | --- |
| Project concept | This document, completed with group names |
| Dataset and preparation | SALT preparation artifacts plus documented, reviewed coffee advice examples |
| Model and fine-tuning | Qwen2.5-1.5B base, LoRA training code, adapter, and run manifest |
| Evaluation | Held-out local advice rubric and base-versus-adapter results |
| Demonstration | Luganda coffee advice chat with English evaluator gloss |
| Final presentation | To create after training and evaluation |
