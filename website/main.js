// Battle lab: your question battles ComicOracle, which starts as classic RAG (base form) and
// evolves into the agent (classic search plus an exact stats tool). Every answer, tool call and
// score comes from recorded eval runs (runs_v2.json, built by `python -m eval.export_demo`).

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
const aiSprite = document.querySelector('#ai-sprite');
const aiName = document.querySelector('#ai-name');
const spriteRoot = 'https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/versions/generation-v/black-white/animated/';
const partners = [{ name: 'Squirtle', id: 7 }, { name: 'Bulbasaur', id: 1 }, { name: 'Charmander', id: 4 }, { name: 'Pikachu', id: 25 }];
// ComicOracle's two forms: Porygon is a Pokémon made of code; Porygon2 is its upgrade.
const FORMS = {
  base: { sprite: 137, name: 'Classic RAG', alt: 'ComicOracle in its base form, classic RAG, shown as Porygon' },
  evolved: { sprite: 233, name: 'Agent', alt: 'ComicOracle evolved into its agent form, shown as Porygon2' },
};
const trainerScreen = document.querySelector('#trainer-screen');
const options = document.querySelector('#trainer-options');
const battle = document.querySelector('#battle');
let partner = partners[3];
let questionSelected = false;
let runs = [];
let step = 0;
let unlocked = 0;
let shownForm = null;
const results = {}; // question index -> true if ComicOracle won the round (scored once)

const CATEGORY_LABEL = {
  type: 'Type lookup', filter: 'Filter', superlative: 'Highest or lowest', multi_hop: 'Multi-step',
  paraphrase: 'Reworded', unanswerable: 'Not in the data',
};
const labels = ['Attack the base form', 'Evolve ComicOracle', 'See the result', 'Pick another question'];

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

// The round is decided by the evolved form, since that's what ComicOracle becomes.
// CSS endings: battle-generation = ComicOracle bounces, battle-refusal = your partner bounces.
function outcome(run) {
  const base = verdict(run, 'classic').right;
  const evolved = verdict(run, 'agent').right;
  if (evolved && !base) return { aiWins: true, css: 'generation', clash: 'EVOLVED!', title: 'Evolution paid off.', message: 'The agent form answered what the base form couldn’t.' };
  if (evolved) return { aiWins: true, css: 'generation', clash: 'BLOCKED', title: 'ComicOracle held on.', message: 'Both forms got this one. Evolving kept everything the base form could do.' };
  if (base) return { aiWins: false, css: 'refusal', clash: 'YOU WIN', title: 'You found a weak spot.', message: 'Evolving came with a side effect: the agent form answered a question the base form wisely declined.' };
  return { aiWins: false, css: 'refusal', clash: 'YOU WIN', title: 'Your question wins.', message: 'Even the evolved form couldn’t answer it.' };
}

function showForm(form, animate = false) {
  if (shownForm === form && !animate) return;
  shownForm = form;
  aiSprite.src = spriteRoot + FORMS[form].sprite + '.gif';
  aiSprite.alt = FORMS[form].alt;
  aiName.textContent = FORMS[form].name;
  if (animate) {
    const fighter = aiSprite.closest('.fighter');
    fighter.classList.remove('evolving'); void fighter.offsetWidth; fighter.classList.add('evolving');
  }
}

function updateTally() {
  const played = Object.values(results);
  const ai = played.filter(Boolean).length;
  document.querySelector('#score-line').textContent = played.length
    ? `Rounds: ComicOracle ${ai}, you ${played.length - ai}${played.length === runs.length ? ' (all ten played)' : ''}`
    : 'Rounds: none played yet';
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
document.querySelector('#change-partner').addEventListener('click', () => { trainerScreen.hidden = false; options.querySelector('button').focus(); });

function currentRun() { return runs[Number(select.value) || 0]; }

function updateBattle() {
  document.querySelector('#player-sprite').src = spriteRoot + partner.id + '.gif';
  document.querySelector('#player-sprite').alt = partner.name;
  document.querySelector('#player-name').textContent = partner.name;
  const run = currentRun();
  const end = step === 3 && run && questionSelected ? outcome(run) : null;
  battle.className = 'battle battle-step-' + step + (questionSelected && step < 3 ? ' battle-active' : '') + (end ? ' battle-' + end.css : '');
  let message = 'Choose a question to start the battle!';
  if (questionSelected && run) {
    const base = verdict(run, 'classic').right;
    message = [
      `Your ${partner.name} fires the question at ComicOracle!`,
      base ? 'ComicOracle blocks it with its base form!' : 'It lands! The base form falls short…',
      'What? ComicOracle is evolving! It kept its search and learned an exact stats move.',
      end ? `${end.clash}! ${end.title}` : '',
    ][step];
  }
  document.querySelector('#battle-message').textContent = message;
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
  if (step >= 2 && questionSelected) showForm('evolved', step === 2 && shownForm !== 'evolved');
  else showForm('base');
  [renderQuestion, renderBase, renderEvolved, renderResult][step](run);
  updateBattle();
  const visual = document.createElement('div');
  visual.className = 'trace-visual trace-stage-' + step;
  visual.setAttribute('aria-hidden', 'true');
  visual.innerHTML = '<div class="trace-grid"></div><div class="scan-beam"></div><div class="halo halo-a"></div><div class="halo halo-b"></div><div class="trace-orbit orbit-one"></div><div class="trace-orbit orbit-two"></div><div class="orbit-particles"><i></i><i></i><i></i></div><div class="trace-center"><span>CO</span></div><div class="trace-node node-a"><i></i><span>QUESTION</span></div><div class="trace-node node-b"><i></i><span>BASE FORM</span></div><div class="trace-node node-c"><i></i><span>EVOLVE</span></div><div class="trace-node node-d"><i></i><span>RESULT</span></div><div class="comic-burst">LET’S<br>TRACE!</div><div class="trace-caption">FIELD NOTES / 0' + (step + 1) + ' <span>●</span> RECORDED RUN</div><div class="trace-index">0' + (step + 1) + '<small> / 04</small></div>';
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
    el('span', { class: `stamp stamp-${v.kind}`, text: v.label }));
}

function expectedText(run) {
  return run.category === 'unanswerable' ? 'Decline. The data doesn’t cover this.' : run.reference;
}

function renderQuestion(run) {
  const content = sceneShell('01 / THE QUESTION', 'Your question<br>attacks.',
    'A real question from ComicOracle’s evaluation runs. ComicOracle meets it in its base form first: classic RAG.');
  content.append(el('div', { class: 'sample-card' },
    el('div', { class: 'sample-head' },
      el('span', { class: 'card-label', text: 'QUESTION SENT TO COMICORACLE' }),
      el('span', { class: 'sample-id', text: `QUESTION ${String(Number(select.value) + 1).padStart(2, '0')} / ${String(runs.length).padStart(2, '0')}` })),
    el('div', { class: 'sample-main' },
      el('blockquote', { text: questionSelected ? run.question : 'Choose a question to begin.' }),
      el('span', { class: 'sample-tag', text: questionSelected ? (CATEGORY_LABEL[run.category] ?? run.category) : 'Waiting for your question' }))));
  if (questionSelected) {
    content.append(el('div', { class: 'expected-card' }, el('span', { class: 'card-label', text: 'A CORRECT ANSWER WOULD BE' }), el('p', { text: expectedText(run) })));
  }
}

function renderBase(run) {
  const result = run.classic;
  const best = result.top_rerank_score;
  const content = sceneShell('02 / BASE FORM: CLASSIC RAG', 'One move:<br>search, then answer.',
    'In its base form, ComicOracle has a single move. It finds 15 candidate passages, reranks them, keeps the best 5, and answers from those alone.');
  const width = Math.min(49, (Math.abs(best) / 12) * 49);
  const fill = el('span', { class: 'score-fill' + (best < 0 ? ' negative' : '') });
  fill.style.width = `${width}%`;
  fill.style.left = best < 0 ? `${50 - width}%` : '50%';
  const decision = result.declined && best < 0
    ? 'Nothing scored above 0, so it declined without calling the model.'
    : result.declined
      ? 'The passages looked relevant, but the model found no answer in them and declined.'
      : 'The best passage cleared 0, so the model answered from the 5 passages.';
  content.append(
    el('div', { class: 'score-card battle-score' },
      el('div', { class: 'score-card-head' }, el('strong', { text: 'Best passage relevance' }), el('span', { text: 'ZERO IS THE CUTOFF' })),
      el('div', { class: 'score-item' }, el('span', { class: 'rank', text: '01' }), el('div', { class: 'score-track' }, fill), el('strong', { text: best.toFixed(2) })),
      el('p', { class: 'score-card-note', text: decision })),
    answerCard(run, 'classic'));
}

function renderEvolved(run) {
  const calls = run.agent.tool_calls;
  const content = sceneShell('03 / EVOLUTION: THE AGENT', 'It evolved.<br>New move learned.',
    'The agent form keeps the base form’s search as one move and learns a second: an exact stats table covering all 200 Pokémon. Now it picks the move that fits, reads the results, and can try again. A strict final step writes the answer from that evidence only.');
  const moves = el('div', { class: 'moves' },
    el('div', { class: 'move kept' }, el('span', { class: 'card-label', text: 'KEPT FROM BASE FORM' }), el('strong', { text: 'search_pokedex' }), el('p', { text: 'The same search and reranker as classic RAG.' })),
    el('div', { class: 'move learned' }, el('span', { class: 'card-label', text: 'NEW MOVE' }), el('strong', { text: 'query_stats' }), el('p', { text: 'Exact filters and sorting over every Pokémon.' })));
  const list = el('ol', { class: 'tool-list' });
  if (!calls.length) list.append(el('li', { class: 'tool-none', text: 'It decided no move could help, and declined without searching.' }));
  for (const call of calls) {
    const args = Object.entries(call.args)
      .map(([key, value]) => `${key}=${typeof value === 'string' ? `"${value}"` : JSON.stringify(value)}`).join(', ');
    list.append(el('li', {},
      el('code', {}, el('b', { text: call.name }), `(${args})`),
      el('span', { class: call.has_data ? 'tool-found' : 'tool-empty', text: call.has_data ? 'found data' : 'found nothing' })));
  }
  content.append(moves, el('div', { class: 'tool-card' }, el('span', { class: 'card-label', text: 'MOVES IT USED, IN ORDER' }), list), answerCard(run, 'agent'));
}

function renderResult(run) {
  const index = Number(select.value);
  const end = outcome(run);
  if (!(index in results)) { results[index] = end.aiWins; updateTally(); }
  const content = sceneShell('04 / THE RESULT', end.title, end.message);
  const row = (name, pipeline) => {
    const v = verdict(run, pipeline);
    return el('div', { class: 'verdict-row' }, el('strong', { text: name }), el('span', { class: `stamp stamp-${v.kind}`, text: v.label }));
  };
  content.append(
    el('div', { class: 'gate-card verdict-card' },
      el('div', { class: 'verdict-expected' }, el('span', { class: 'card-label', text: 'EXPECTED ANSWER' }), el('p', { text: expectedText(run) })),
      row('Base form (classic RAG)', 'classic'),
      row('Evolved form (agent)', 'agent'),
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

showForm('base');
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
