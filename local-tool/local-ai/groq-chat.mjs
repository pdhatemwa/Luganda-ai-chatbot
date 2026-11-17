#!/usr/bin/env node
import { createInterface } from 'node:readline/promises';
import { stdin, stdout } from 'node:process';

const key = process.env.GROQ_API_KEY?.trim();
if (!key) {
  console.error('Set GROQ_API_KEY in your terminal environment first. Never put the key in the command itself.');
  process.exit(1);
}
const model = 'qwen/qwen3.8-27b';
const system = { role: 'system', content: 'You are Zeus, a concise and helpful assistant. This is a standalone model playground with no access to Coinz business systems. Never claim to have queried business data or invent business metrics.' };
const terminal = createInterface({ input: stdin, output: stdout });
let history = [];
console.log(`Groq · ${model}\nType /new to clear, /quit to exit. No conversation is saved to disk.\n`);
try {
  while (true) {
    const question = (await terminal.question('You: ')).trim();
    if (question === '/quit') break;
    if (question === '/new') { history = []; console.log('New conversation.\n'); continue; }
    if (!question) continue;
    if (question.length > 4000) { console.log('Please keep each question under 4,000 characters.'); continue; }
    const context = [system, ...history.slice(-8), { role: 'user', content: question }];
    try {
      const response = await fetch('https://api.groq.com/openai/v1/chat/completions', {
        method: 'POST', redirect: 'error', signal: AbortSignal.timeout(30_000),
        headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ model, messages: context, stream: true, reasoning_effort: 'none', max_completion_tokens: 512 }),
      });
      if (!response.ok || !response.body) {
        console.log(response.status === 429 ? 'Free-tier limit reached. Wait and try again.' : `Groq request failed (HTTP ${response.status}). Check your key and model access.`);
        continue;
      }
      stdout.write('\nZeus: ');
      const decoder = new TextDecoder();
      let buffer = '', answer = '', complete = false;
      for await (const chunk of response.body) {
        buffer += decoder.decode(chunk, { stream: true });
        let end;
        while ((end = buffer.indexOf('\n')) >= 0) {
          const line = buffer.slice(0, end).trim();
          buffer = buffer.slice(end + 1);
          if (!line.startsWith('data: ')) continue;
          if (line === 'data: [DONE]') { complete = true; continue; }
          const content = JSON.parse(line.slice(6)).choices?.[0]?.delta?.content ?? '';
          answer += content;
          stdout.write(content);
        }
      }
      console.log('\n');
      if (complete) history = [...context.slice(1), { role: 'assistant', content: answer }].slice(-8);
      else console.log('Response interrupted; this turn was not added to history.');
    } catch {
      console.log('\nRequest interrupted or unavailable. Try again.\n');
    }
  }
} finally {
  terminal.close();
}
