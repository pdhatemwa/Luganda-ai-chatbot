const $ = (id) => document.getElementById(id);
const state = { ready: false, busy: false, history: [] };
const question = $('question'), send = $('send'), notice = $('notice');
function setNotice(text, error = false) { notice.textContent = text; notice.classList.toggle('error', error); }
function controls() { question.disabled = !state.ready || state.busy; send.disabled = !state.ready || state.busy || !question.value.trim(); $('new-chat').disabled = state.busy; }
function scroll() { $('conversation').scrollTop = $('conversation').scrollHeight; }
function message(role, content, pending = false) {
  $('welcome').classList.add('hidden');
  const box = document.createElement('article'); box.className = `message ${role}`;
  const label = document.createElement('div'); label.className = 'message-label';
  if (role === 'assistant') { const icon = document.createElement('img'); icon.src = '/favicon.svg'; icon.alt = ''; label.append(icon); }
  label.append(document.createTextNode(role === 'user' ? 'You' : 'mulimiAI'));
  const bubble = document.createElement('div'); bubble.className = 'bubble';
  if (pending) { const dots = document.createElement('span'); dots.className = 'typing'; dots.setAttribute('aria-label', 'Generating an answer'); for (let i=0; i<3; i++) dots.append(document.createElement('i')); bubble.append(dots); }
  else bubble.textContent = content;
  box.append(label, bubble); $('messages').append(box); scroll(); return { box, bubble };
}
async function status() {
  try {
    const response = await fetch('/api/status'); if (!response.ok) throw Error('Unavailable');
    const data = await response.json();
    state.ready = data.state === 'ready';
    if (data.state === 'error') { setNotice(data.error || 'Could not load the model.', true); }
    else if (!state.busy) { setNotice(state.ready ? 'Ready when you are.' : 'Loading the local model. This can take a minute…'); }
    $('model-details').textContent = `${data.model}. ${data.reference_count} SALT training statements available.${data.epochs ? ` Training completed: ${data.epochs.toFixed(3)} epochs. Development loss: ${data.validation_loss.toFixed(3)}.` : ''}`;
    controls();
    if (data.state === 'loading') setTimeout(status, 2500);
  } catch { state.ready = false; controls(); setNotice('Cannot reach the local server. Retrying…', true); setTimeout(status, 5000); }
}
question.addEventListener('input', () => { question.style.height = 'auto'; question.style.height = `${Math.min(question.scrollHeight,132)}px`; controls(); });
question.addEventListener('keydown', event => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); if (!send.disabled) $('chat-form').requestSubmit(); } });
document.querySelectorAll('[data-prompt]').forEach(button => button.addEventListener('click', () => { question.value = button.dataset.prompt; question.dispatchEvent(new Event('input')); question.focus(); }));
$('new-chat').addEventListener('click', () => { if (state.busy) return; state.history = []; $('messages').replaceChildren(); $('welcome').classList.remove('hidden'); question.value = ''; question.style.height = 'auto'; controls(); question.focus(); });
$('chat-form').addEventListener('submit', async event => {
  event.preventDefault(); const content = question.value.trim(); if (!content || state.busy || !state.ready) return;
  const history = state.history.slice(-6); state.busy = true; message('user', content); question.value = ''; question.style.height = 'auto'; controls();
  const pending = message('assistant', '', true); let elapsed = 0;
  setNotice('Thinking about your question…'); const timer = setInterval(() => { elapsed++; setNotice(`Thinking about your question… ${elapsed}s`); }, 1000);
  try {
    const response = await fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ message: content, history }) });
    const data = await response.json(); if (!response.ok) throw Error(data.error || 'The model could not answer.');
    pending.bubble.textContent = data.answer;
    state.history.push({role:'user',content}, {role:'assistant',content:data.answer}); state.history = state.history.slice(-6);
    const meta = document.createElement('div'); meta.className = 'response-meta'; meta.textContent = `Generated locally · ${data.seconds}s${data.truncated ? ' · Response length limit reached' : ''}`; pending.box.append(meta);
    if (data.references?.length) {
      const details = document.createElement('details'), summary = document.createElement('summary'); summary.textContent = `SALT reference snippets (${data.references.length})`; details.append(summary);
      for (const ref of data.references) { const block = document.createElement('div'); block.className = 'reference'; const id = document.createElement('strong'); id.textContent = ref.id; const en = document.createElement('p'); en.textContent = ref.english; const lug = document.createElement('p'); lug.textContent = ref.luganda; block.append(id,en,lug); details.append(block); }
      pending.box.append(details);
    }
    setNotice('Ready for your next question.');
  } catch (error) { pending.box.classList.add('error'); pending.bubble.textContent = error.message; setNotice('Please try again or start a new conversation.', true); }
  finally { clearInterval(timer); state.busy = false; controls(); question.focus(); scroll(); }
});
$('about-open').addEventListener('click', () => $('about').showModal());
$('about-close').addEventListener('click', () => $('about').close());
$('about').addEventListener('click', event => { if (event.target === $('about')) { const r = $('about').getBoundingClientRect(); if (event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom) $('about').close(); } });
status();
