// Battle lab: a playful replay of recorded eval runs (runs_v2.json, built by `python -m eval.export_demo`).
// Answers, tool calls and scores are copied from committed result files; this script only stages them.

const select = { value: '' };
const questionTrigger = document.querySelector('#question-trigger');
const questionTriggerText = document.querySelector('#question-trigger-text');
const questionOptions = document.querySelector('#question-options');
function closeQuestions() { questionOptions.hidden = true; questionTrigger.setAttribute('aria-expanded', 'false'); }
function toggleQuestions() {
  const opening = questionOptions.hidden;
  questionOptions.hidden = !opening;
  questionTrigger.setAttribute('aria-expanded', String(opening));
  if (opening) questionOptions.querySelector('button')?.focus();
}
questionTrigger.addEventListener('click', toggleQuestions);
document.addEventListener('click', (event) => { if (!event.target.closest('.question-menu')) closeQuestions(); });
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && !questionOptions.hidden) { closeQuestions(); questionTrigger.focus(); }
});

const scene = document.querySelector('#scene');
const buttons = [...document.querySelectorAll('.step-button')];
const previous = document.querySelector('#previous');
const next = document.querySelector('#next');
const count = document.querySelector('#step-count');
const railCount = document.querySelector('#rail-count');
const progress = document.querySelector('#progress-fill');
const spriteRoot = 'https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/versions/generation-v/black-white/animated/';
const partners = [{ name: 'Squirtle', id: 7 }, { name: 'Bulbasaur', id: 1 }, { name: 'Charmander', id: 4 }, { name: 'Pikachu', id: 25 }];
const trainerScreen = document.querySelector('#trainer-screen');
const options = document.querySelector('#trainer-options');
const battle = document.querySelector('#battle');
let partner = partners[3];
let questionSelected = false;
let runs = [];
let step = 0;
let unlocked = 0;

const CATEGORY_LABEL = {
  type: 'Type lookup', filter: 'Filter', superlative: 'Highest or lowest', multi_hop: 'Multi-step',
  paraphrase: 'Reworded', unanswerable: 'Not in the data',
};
const labels = ['Watch classic RAG', 'Watch the agent', 'See who got it right', 'Pick another question'];

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === 'class') node.className = value;
    else if (key === 'text') node.textContent = value;
    else if (key === 'html') node.innerHTML = value;
    else node.setAttribute(key, value);
  }
  for (const child of children) if (child != null) node.append(child);
  return node;
}

function verdict(run, pipeline) {
  const result = run[pipeline];
  if (run.category === 'unanswerable') {
    return result.declined ? { right: true, kind: 'right', label: 'Declined correctly' } : { right: false, kind: 'wrong', label: 'Answered anyway' };
  }
  if (result.declined) return { right: false, kind: 'wrong', label: 'Declined' };
  if (result.keyword_hit) return { right: true, kind: 'right', label: 'Right' };
  if ((result.factual_correctness ?? 0) > 0) return { right: false, kind: 'partial', label: 'Partly right' };
  return { right: false, kind: 'wrong', label: 'Wrong' };
}

// Maps the two pipelines' results onto the battle's three endings (CSS: battle-generation/refusal/prompt).
function outcome(run) {
  const classic = verdict(run, 'classic').right;
  const agent = verdict(run, 'agent').right;
  if (agent && classic) return { css: 'generation', clash: 'AI WINS', message: 'AI WINS! Both pipelines got this one right.' };
  if (agent) return { css: 'generation', clash: 'AI WINS', message: "AI WINS! The agent's tools found what classic RAG missed." };
  if (classic) return { css: 'prompt', clash: 'SPLIT', message: "SPLIT! Classic RAG got it, but the agent didn't." };
  return { css: 'refusal', clash: 'YOU WIN', message: 'YOU WIN! Your question beat both pipelines.' };
}

partners.forEach((pokemon) => {
  const button = document.createElement('button');
  button.type = 'button'; button.className = 'trainer-option';
  button.innerHTML = '<span class="choice-ball" aria-hidden="true"><span></span></span><span class="choice-sprite"><img alt=""></span><strong></strong>';
  button.querySelector('img').src = spriteRoot + pokemon.id + '.gif';
  button.querySelector('strong').textContent = pokemon.name;
  button.addEventListener('click', () => { partner = pokemon; trainerScreen.hidden = true; updateBattle(); questionTrigger.focus(); });
  options.append(button);
});
document.querySelector('#ai-sprite').src = './assets/rotom-heat.gif';
document.querySelector('#change-partner').addEventListener('click', () => { trainerScreen.hidden = false; options.querySelector('button').focus(); });

function currentRun() { return runs[Number(select.value) || 0]; }

function updateBattle() {
  document.querySelector('#player-sprite').src = spriteRoot + partner.id + '.gif';
  document.querySelector('#player-sprite').alt = partner.name;
  document.querySelector('#player-name').textContent = partner.name;
  const run = currentRun();
  const end = step === 3 && run && questionSelected ? outcome(run) : null;
  battle.className = 'battle battle-step-' + step + (questionSelected && step < 3 ? ' battle-active' : '') + (end ? ' battle-' + end.css : '');
  const messages = [
    questionSelected ? 'Your question is in! Two pipelines will try to answer it.' : 'Choose a question to start the battle!',
    'Classic RAG searches for the 5 best passages!',
    'The agent picks a tool and digs for evidence!',
    end ? end.message : '',
  ];
  document.querySelector('#battle-message').textContent = messages[step];
  document.querySelector('#clash').textContent = end ? end.clash : '';
}

function setStep(value) { step = value; unlocked = Math.max(unlocked, step); render(); }

function render() {
  const run = currentRun();
  if (!run) return;
  count.textContent = `STEP ${String(step + 1).padStart(2, '0')} OF 04`;
  railCount.textContent = `${String(step + 1).padStart(2, '0')} / 04`;
  progress.style.width = `${(step + 1) * 25}%`;
  buttons.forEach((button, index) => {
    button.disabled = index > unlocked || !questionSelected;
    if (index === step) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
  });
  previous.disabled = step === 0;
  next.disabled = !questionSelected;
  next.innerHTML = `${labels[step]} <span aria-hidden="true">→</span>`;
  [renderQuestion, renderClassic, renderAgent, renderVerdict][step](run);
  updateBattle();
  const visual = document.createElement('div');
  visual.className = 'trace-visual trace-stage-' + step;
  visual.setAttribute('aria-hidden', 'true');
  visual.innerHTML = '<div class="trace-grid"></div><div class="scan-beam"></div><div class="halo halo-a"></div><div class="halo halo-b"></div><div class="trace-orbit orbit-one"></div><div class="trace-orbit orbit-two"></div><div class="orbit-particles"><i></i><i></i><i></i></div><div class="trace-center"><span>CO</span></div><div class="trace-node node-a"><i></i><span>QUESTION</span></div><div class="trace-node node-b"><i></i><span>CLASSIC</span></div><div class="trace-node node-c"><i></i><span>AGENT</span></div><div class="trace-node node-d"><i></i><span>VERDICT</span></div><div class="comic-burst">LET’S<br>TRACE!</div><div class="trace-caption">FIELD NOTES / 0' + (step + 1) + ' <span>●</span> RECORDED RUN</div><div class="trace-index">0' + (step + 1) + '<small> / 04</small></div>';
  scene.querySelector('.scene-content').prepend(visual);
}

function sceneShell(kicker, title, lead) {
  const content = el('div', { class: 'scene-content' },
    el('div', { class: 'scene-kicker', text: kicker }),
    el('h2', { html: title }),
    el('p', { class: 'scene-lead', text: lead }));
  scene.replaceChildren(content);
  return content;
}

function answerCard(run, pipeline) {
  const v = verdict(run, pipeline);
  return el('div', { class: 'answer-card' },
    el('div', { class: 'answer-card-head' }, el('span', { class: 'card-label', text: 'RECORDED ANSWER' })),
    el('p', { class: 'answer-body', text: run[pipeline].answer }),
    step === 3 ? el('span', { class: `stamp stamp-${v.kind}`, text: v.label }) : null);
}

function renderQuestion(run) {
  const content = sceneShell('01 / THE QUESTION', 'It starts with<br>a question.',
    'A real question from ComicOracle’s evaluation runs. Both pipelines answered it once, on the record. Step through to see how each one handled it.');
  const card = el('div', { class: 'sample-card' },
    el('div', { class: 'sample-head' },
      el('span', { class: 'card-label', text: 'QUESTION SENT TO COMICORACLE' }),
      el('span', { class: 'sample-id', text: `QUESTION ${String(Number(select.value) + 1).padStart(2, '0')} / ${String(runs.length).padStart(2, '0')}` })),
    el('div', { class: 'sample-main' },
      el('blockquote', { text: questionSelected ? run.question : 'Choose a question to begin.' }),
      el('span', { class: 'sample-tag', text: questionSelected ? (CATEGORY_LABEL[run.category] ?? run.category) : 'Waiting for your question' })));
  content.append(card, el('p', { class: 'hint', text: 'Use the question menu on the left to try another one.' }));
}

function renderClassic(run) {
  const result = run.classic;
  const best = result.top_rerank_score;
  const content = sceneShell('02 / CLASSIC RAG', 'Search, rerank,<br>then answer.',
    'Classic RAG always takes the same path: find 15 candidate passages with keyword and meaning search, rerank them, keep the best 5, and answer from those.');
  const width = Math.min(49, (Math.abs(best) / 12) * 49);
  const fill = el('span', { class: 'score-fill' + (best < 0 ? ' negative' : '') });
  fill.style.width = `${width}%`;
  fill.style.left = best < 0 ? `${50 - width}%` : '50%';
  const decision = result.declined && best < 0
    ? 'Nothing scored above 0, so it declined without calling the model.'
    : result.declined
      ? 'The passages looked relevant, but the model found no answer in them and declined.'
      : 'The best passage cleared 0, so the model answered from the 5 passages.';
  const scoreCard = el('div', { class: 'score-card battle-score' },
    el('div', { class: 'score-card-head' }, el('strong', { text: 'Best passage relevance' }), el('span', { text: 'ZERO IS THE CUTOFF' })),
    el('div', { class: 'score-item' }, el('span', { class: 'rank', text: '01' }), el('div', { class: 'score-track' }, fill), el('strong', { text: best.toFixed(2) })),
    el('p', { class: 'score-card-note', text: decision }));
  content.append(scoreCard, answerCard(run, 'classic'));
}

function renderAgent(run) {
  const calls = run.agent.tool_calls;
  const content = sceneShell('03 / THE AGENT', 'Pick a tool,<br>then answer.',
    'The agent chooses between Pokédex search and an exact stats table, reads what comes back, and can call again. A separate strict call writes the answer from that evidence only.');
  const list = el('ol', { class: 'tool-list' });
  if (!calls.length) list.append(el('li', { class: 'tool-none', text: 'It decided no tool could help, and declined without searching.' }));
  for (const call of calls) {
    const args = Object.entries(call.args)
      .map(([key, value]) => `${key}=${typeof value === 'string' ? `"${value}"` : JSON.stringify(value)}`).join(', ');
    list.append(el('li', {},
      el('code', {}, el('b', { text: call.name }), `(${args})`),
      el('span', { class: call.has_data ? 'tool-found' : 'tool-empty', text: call.has_data ? 'found data' : 'found nothing' })));
  }
  content.append(el('div', { class: 'tool-card' }, el('span', { class: 'card-label', text: 'TOOL CALLS, IN ORDER' }), list), answerCard(run, 'agent'));
}

function renderVerdict(run) {
  const content = sceneShell('04 / THE VERDICT', 'Who got it<br>right?',
    run.category === 'unanswerable'
      ? 'The data doesn’t cover this question, so the right move is to decline.'
      : 'Each answer is checked against the expected answer from the eval set.');
  const expected = run.category === 'unanswerable' ? 'Decline. The data doesn’t cover this.' : run.reference;
  const row = (name, pipeline) => {
    const v = verdict(run, pipeline);
    return el('div', { class: 'verdict-row' }, el('strong', { text: name }), el('span', { class: `stamp stamp-${v.kind}`, text: v.label }));
  };
  content.append(
    el('div', { class: 'gate-card verdict-card' },
      el('div', { class: 'verdict-expected' }, el('span', { class: 'card-label', text: 'EXPECTED ANSWER' }), el('p', { text: expected })),
      row('Classic RAG', 'classic'),
      row('Agent', 'agent'),
      el('p', { class: 'verdict-note', text: run.note })),
    el('p', { class: 'footnote' }, 'Want the passages and scores behind both answers? ',
      el('a', { href: `./replay.html#${run.id}`, text: 'See this question in the eval replay' })));
}

buttons.forEach((button) => button.addEventListener('click', () => setStep(Number(button.dataset.step))));
previous.addEventListener('click', () => setStep(Math.max(0, step - 1)));
next.addEventListener('click', () => {
  if (step === 3) {
    step = 0; unlocked = 0; questionSelected = false; select.value = '';
    questionTriggerText.textContent = 'Choose your question…';
    questionOptions.querySelectorAll('button').forEach((button) => button.removeAttribute('aria-current'));
    render(); questionTrigger.focus();
  } else setStep(step + 1);
});

try {
  const response = await fetch('./runs_v2.json');
  if (!response.ok) throw new Error('Recorded runs unavailable');
  runs = (await response.json()).questions;
  runs.forEach((run, index) => {
    const button = el('button', { type: 'button', class: 'question-option' },
      el('span', { class: 'option-number', text: String(index + 1).padStart(2, '0') }),
      el('span', { text: run.question }));
    button.addEventListener('click', () => {
      select.value = String(index); questionSelected = true; step = 0; unlocked = 0;
      questionTriggerText.textContent = run.question;
      questionOptions.querySelectorAll('button').forEach((option) => option.removeAttribute('aria-current'));
      button.setAttribute('aria-current', 'true');
      closeQuestions();
      battle.classList.remove('battle-active'); void battle.offsetWidth;
      render(); questionTrigger.focus();
    });
    questionOptions.append(button);
  });
  render();
} catch (error) {
  scene.innerHTML = '<div class="scene-content"><h2>The replay could not load.</h2><p class="scene-lead">Serve this folder with a local web server, then refresh the page.</p></div>';
  next.disabled = true;
}
