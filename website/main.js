// Battle lab: your question battles ComicOracle in its classic RAG form. If classic RAG falls short
// (wrong, or only partly right), you get one chance to evolve it into Agentic RAG: classic search
// plus an exact stats move. Every answer, tool call and score comes from recorded eval runs
// (runs_v2.json, built by `python -m eval.export_demo`).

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
const evolveDialog = document.querySelector('#evolve-dialog');
const spriteRoot = 'https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/versions/generation-v/black-white/animated/';
const partners = [{ name: 'Squirtle', id: 7 }, { name: 'Bulbasaur', id: 1 }, { name: 'Charmander', id: 4 }, { name: 'Pikachu', id: 25 }];
// ComicOracle's two forms: Porygon is a Pokémon made of code; Porygon2 is its upgrade.
const FORMS = {
  base: { sprite: 137, name: 'Classic RAG', alt: 'ComicOracle as classic RAG, shown as Porygon' },
  evolved: { sprite: 233, name: 'Agentic RAG', alt: 'ComicOracle evolved into Agentic RAG, shown as Porygon2' },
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
const decisions = {}; // question index -> 'evolved' | 'declined' (the one-time evolution choice)
const results = {};   // question index -> 'ai' | 'you' | 'tie' (scored once, the first time)

const CATEGORY_LABEL = {
  type: 'Type lookup', filter: 'Filter', superlative: 'Highest or lowest', multi_hop: 'Multi-step',
  paraphrase: 'Reworded', unanswerable: 'Not in the data',
};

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

// 'right' | 'partial' | 'wrong', plus the stamp shown on the answer.
function verdict(run, pipeline) {
  const result = run[pipeline];
  if (run.category === 'unanswerable') {
    return result.declined ? { grade: 'right', label: 'Declined correctly' } : { grade: 'wrong', label: 'Answered anyway' };
  }
  if (result.declined) return { grade: 'wrong', label: 'Declined' };
  if (result.keyword_hit) return { grade: 'right', label: 'Right' };
  if ((result.factual_correctness ?? 0) > 0) return { grade: 'partial', label: 'Partly right' };
  return { grade: 'wrong', label: 'Wrong' };
}

const ragWins = (run) => verdict(run, 'classic').grade === 'right';
const index = () => Number(select.value);
const evolved = () => decisions[index()] === 'evolved';

// winner: 'ai' (ComicOracle bounces), 'you' (your partner bounces), 'tie'. Partly right is a tie.
function outcome(run) {
  const classic = verdict(run, 'classic').grade;
  if (classic === 'right') return { winner: 'ai', clash: 'BLOCKED', banner: 'Classic RAG blocks it. No evolution needed!', title: 'Classic RAG wins.', message: 'It answered correctly on its own, so there was no need to evolve.' };
  if (!evolved()) {
    return classic === 'partial'
      ? { winner: 'tie', clash: 'TIE', banner: 'It’s a tie!', title: 'It’s a tie.', message: 'Classic RAG was only partly right, and you chose not to evolve it.' }
      : { winner: 'you', clash: 'YOU WIN', banner: 'You win! Classic RAG wasn’t enough.', title: 'You win.', message: 'Classic RAG wasn’t enough, and you chose not to evolve it.' };
  }
  const agent = verdict(run, 'agent').grade;
  if (agent === 'right') return { winner: 'ai', clash: 'EVOLVED', banner: 'Evolution paid off!', title: 'Evolution paid off.', message: 'Agentic RAG answered what classic RAG couldn’t.' };
  if (agent === 'partial') return { winner: 'tie', clash: 'TIE', banner: 'Still a tie!', title: 'Still a tie.', message: 'Even evolved, ComicOracle was only partly right.' };
  return { winner: 'you', clash: 'YOU WIN', banner: 'You’re a tough one! You win!', title: 'You’re a tough one!', message: 'Your question beat ComicOracle even after it evolved.' };
}
const ENDING_CSS = { ai: 'generation', you: 'refusal', tie: 'prompt' };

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
  if (!played.length) { document.querySelector('#score-line').textContent = 'Rounds: none played yet'; return; }
  const n = (who) => played.filter((r) => r === who).length;
  document.querySelector('#score-line').textContent = `Rounds: ComicOracle ${n('ai')}, you ${n('you')}, ties ${n('tie')}`;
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

function currentRun() { return runs[index()] ?? runs[0]; }

function updateBattle() {
  document.querySelector('#player-sprite').src = spriteRoot + partner.id + '.gif';
  document.querySelector('#player-sprite').alt = partner.name;
  document.querySelector('#player-name').textContent = partner.name;
  const run = currentRun();
  const end = step === 3 && run && questionSelected ? outcome(run) : null;
  battle.className = 'battle battle-step-' + step + (questionSelected && step < 3 ? ' battle-active' : '') + (end ? ' battle-' + ENDING_CSS[end.winner] : '');
  let message = 'Choose a question to start the battle!';
  if (questionSelected && run) {
    const classic = verdict(run, 'classic').grade;
    message = [
      `Your ${partner.name} fires the question at ComicOracle!`,
      classic === 'right' ? 'Classic RAG blocks it!' : classic === 'partial' ? 'Classic RAG only half-blocks it. It’s a tie so far!' : 'It lands! Classic RAG isn’t enough…',
      'ComicOracle evolved into Agentic RAG!',
      end ? end.banner : '',
    ][step];
  }
  document.querySelector('#battle-message').textContent = message;
  document.querySelector('#clash').textContent = end ? end.clash : '';
}

function nextLabel(run) {
  if (step === 0) return 'Attack classic RAG';
  if (step === 1) return ragWins(run) || index() in decisions ? 'See the result' : 'Continue';
  if (step === 2) return 'See the result';
  return 'Pick another question';
}

function setStep(value) { step = value; unlocked = Math.max(unlocked, step); render(); }

function render() {
  const run = currentRun();
  if (!run) return;
  count.textContent = `STEP ${String(step + 1).padStart(2, '0')} OF 04`;
  railCount.textContent = `${String(step + 1).padStart(2, '0')} / 04`;
  progress.style.width = `${(step + 1) * 25}%`;
  buttons.forEach((button, i) => {
    const skipped = i === 2 && questionSelected && (ragWins(run) || decisions[index()] === 'declined');
    button.disabled = i > unlocked || !questionSelected || skipped;
    button.classList.toggle('step-skipped', skipped);
    if (i === step) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
  });
  previous.disabled = step === 0;
  next.disabled = !questionSelected;
  next.innerHTML = `${nextLabel(run)} <span aria-hidden="true">→</span>`;
  const evolvedNow = questionSelected && evolved() && step >= 2;
  showForm(evolvedNow ? 'evolved' : 'base', evolvedNow && step === 2 && shownForm !== 'evolved');
  [renderQuestion, renderClassic, renderEvolved, renderResult][step](run);
  updateBattle();
  const visual = document.createElement('div');
  visual.className = 'trace-visual trace-stage-' + step;
  visual.setAttribute('aria-hidden', 'true');
  visual.innerHTML = '<div class="trace-grid"></div><div class="scan-beam"></div><div class="halo halo-a"></div><div class="halo halo-b"></div><div class="trace-orbit orbit-one"></div><div class="trace-orbit orbit-two"></div><div class="orbit-particles"><i></i><i></i><i></i></div><div class="trace-center"><span>CO</span></div><div class="trace-node node-a"><i></i><span>QUESTION</span></div><div class="trace-node node-b"><i></i><span>CLASSIC RAG</span></div><div class="trace-node node-c"><i></i><span>EVOLVE</span></div><div class="trace-node node-d"><i></i><span>RESULT</span></div><div class="comic-burst">LET’S<br>TRACE!</div><div class="trace-caption">FIELD NOTES / 0' + (step + 1) + ' <span>●</span> RECORDED RUN</div><div class="trace-index">0' + (step + 1) + '<small> / 04</small></div>';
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
    el('span', { class: `stamp stamp-${v.grade}`, text: v.label }));
}

const expectedText = (run) => (run.category === 'unanswerable' ? 'Decline. The data doesn’t cover this.' : run.reference);

function renderQuestion(run) {
  const content = sceneShell('01 / THE QUESTION', 'Your question<br>attacks.',
    'A real question from ComicOracle’s evaluation runs. ComicOracle meets it as classic RAG first.');
  content.append(el('div', { class: 'sample-card' },
    el('div', { class: 'sample-head' },
      el('span', { class: 'card-label', text: 'QUESTION SENT TO COMICORACLE' }),
      el('span', { class: 'sample-id', text: `QUESTION ${String(index() + 1).padStart(2, '0')} / ${String(runs.length).padStart(2, '0')}` })),
    el('div', { class: 'sample-main' },
      el('blockquote', { text: questionSelected ? run.question : 'Choose a question to begin.' }),
      el('span', { class: 'sample-tag', text: questionSelected ? (CATEGORY_LABEL[run.category] ?? run.category) : 'Waiting for your question' }))));
  if (questionSelected) {
    content.append(el('div', { class: 'expected-card' }, el('span', { class: 'card-label', text: 'A CORRECT ANSWER WOULD BE' }), el('p', { text: expectedText(run) })));
  }
}

function renderClassic(run) {
  const result = run.classic;
  const best = result.top_rerank_score;
  const content = sceneShell('02 / CLASSIC RAG', 'One move:<br>search, then answer.',
    'Classic RAG has a single move. It finds 15 candidate passages, reranks them, keeps the best 5, and answers from those alone.');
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
  const content = sceneShell('03 / EVOLVED: AGENTIC RAG', 'It evolved.<br>New move learned.',
    'Agentic RAG keeps classic RAG’s search as one move and learns a second: an exact stats table covering all 200 Pokémon. It picks the move that fits, reads the results, and can try again. A strict final step writes the answer from that evidence only.');
  const moves = el('div', { class: 'moves' },
    el('div', { class: 'move kept' }, el('span', { class: 'card-label', text: 'KEPT FROM CLASSIC RAG' }), el('strong', { text: 'search_pokedex' }), el('p', { text: 'The same search and reranker as before.' })),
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
  const end = outcome(run);
  if (!(index() in results)) { results[index()] = end.winner; updateTally(); markPlayed(); }
  const content = sceneShell('04 / THE RESULT', end.title, end.message);
  const row = (name, pipeline) => {
    const v = verdict(run, pipeline);
    return el('div', { class: 'verdict-row' }, el('strong', { text: name }), el('span', { class: `stamp stamp-${v.grade}`, text: v.label }));
  };
  const card = el('div', { class: 'gate-card verdict-card' },
    el('div', { class: 'verdict-expected' }, el('span', { class: 'card-label', text: 'EXPECTED ANSWER' }), el('p', { text: expectedText(run) })),
    row('Classic RAG', 'classic'));
  if (evolved()) card.append(row('Agentic RAG', 'agent'));
  card.append(el('p', { class: 'verdict-note', text: run.note }));
  content.append(card,
    el('p', { class: 'footnote' }, 'Want the passages and scores behind both answers? ',
      el('a', { href: `./replay.html#${run.id}`, text: 'See this question in the eval replay' })));
}

// The one-time evolution offer, shown when classic RAG falls short.
function offerEvolution(run) {
  const partial = verdict(run, 'classic').grade === 'partial';
  evolveDialog.querySelector('#evolve-title').textContent = partial ? 'It’s a tie!' : 'Classic RAG isn’t enough!';
  evolveDialog.querySelector('#evolve-lead').textContent = partial
    ? 'Classic RAG was only partly right. You get one chance to evolve it into Agentic RAG and challenge again.'
    : 'Your question beat classic RAG. You get one chance to evolve it into Agentic RAG and challenge again.';
  evolveDialog.showModal();
}
evolveDialog.querySelector('#evolve-yes').addEventListener('click', () => {
  decisions[index()] = 'evolved'; evolveDialog.close(); setStep(2);
});
evolveDialog.querySelector('#evolve-no').addEventListener('click', () => {
  decisions[index()] = 'declined'; evolveDialog.close(); setStep(3);
});

buttons.forEach((button) => button.addEventListener('click', () => setStep(Number(button.dataset.step))));
previous.addEventListener('click', () => {
  const back = step === 3 && !evolved() ? 1 : step - 1;
  setStep(Math.max(0, back));
});
next.addEventListener('click', () => {
  const run = currentRun();
  if (step === 1) {
    if (ragWins(run) || decisions[index()] === 'declined') setStep(3);
    else if (evolved()) setStep(2);
    else offerEvolution(run);
  } else if (step === 3) {
    step = 0; unlocked = 0; questionSelected = false; select.value = '';
    questionTriggerText.textContent = 'Choose your question…';
    questionOptions.querySelectorAll('button').forEach((button) => button.removeAttribute('aria-current'));
    render(); questionTrigger.focus();
  } else setStep(step + 1);
});

function markPlayed() {
  questionOptions.querySelector(`[data-index="${index()}"]`)?.classList.add('played');
}

showForm('base');
try {
  const response = await fetch('./runs_v2.json');
  if (!response.ok) throw new Error('Recorded runs unavailable');
  runs = (await response.json()).questions;
  // Hard questions first; the ones classic RAG answers alone are greyed out at the end.
  const order = runs.map((run, i) => i).sort((a, b) => Number(ragWins(runs[a])) - Number(ragWins(runs[b])));
  for (const i of order) {
    const run = runs[i];
    const easy = ragWins(run);
    const button = el('button', { type: 'button', class: 'question-option' + (easy ? ' easy' : ''), 'data-index': String(i) },
      el('span', { class: 'option-number', text: String(i + 1).padStart(2, '0') }),
      el('span', { class: 'option-text', text: run.question }),
      el('span', { class: 'option-badge', text: easy ? 'Classic RAG wins' : 'Hard' }));
    button.addEventListener('click', () => {
      select.value = String(i); questionSelected = true; step = 0; unlocked = 0;
      questionTriggerText.textContent = run.question;
      questionOptions.querySelectorAll('button').forEach((option) => option.removeAttribute('aria-current'));
      button.setAttribute('aria-current', 'true');
      closeQuestions();
      battle.classList.remove('battle-active'); void battle.offsetWidth;
      render(); questionTrigger.focus();
    });
    questionOptions.append(button);
  }
  render();
} catch (error) {
  scene.innerHTML = '<div class="scene-content"><h2>The replay could not load.</h2><p class="scene-lead">Serve this folder with a local web server, then refresh the page.</p></div>';
  next.disabled = true;
}
