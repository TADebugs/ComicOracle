const select = {value:''};
const questionTrigger=document.querySelector('#question-trigger');
const questionTriggerText=document.querySelector('#question-trigger-text');
const questionOptions=document.querySelector('#question-options');
function closeQuestions(){questionOptions.hidden=true;questionTrigger.setAttribute('aria-expanded','false')}
function toggleQuestions(){const opening=questionOptions.hidden;questionOptions.hidden=!opening;questionTrigger.setAttribute('aria-expanded',String(opening));if(opening)questionOptions.querySelector('button')?.focus()}
questionTrigger.addEventListener('click',toggleQuestions);
document.addEventListener('click',event=>{if(!event.target.closest('.question-menu'))closeQuestions()});
document.addEventListener('keydown',event=>{if(event.key==='Escape'&&!questionOptions.hidden){closeQuestions();questionTrigger.focus()}});
const scene = document.querySelector('#scene');
const buttons = [...document.querySelectorAll('.step-button')];
const previous = document.querySelector('#previous');
const next = document.querySelector('#next');
const count = document.querySelector('#step-count');
const railCount = document.querySelector('#rail-count');
const progress = document.querySelector('#progress-fill');
const spriteRoot='https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/versions/generation-v/black-white/animated/';
const partners=[{name:'Squirtle',id:7},{name:'Bulbasaur',id:1},{name:'Charmander',id:4},{name:'Pikachu',id:25}];
const trainerScreen=document.querySelector('#trainer-screen');
const options=document.querySelector('#trainer-options');
const battle=document.querySelector('#battle');
let partner=partners[3];
let questionSelected=false;
partners.forEach(pokemon=>{
  const button=document.createElement('button');
  button.type='button';button.className='trainer-option';
  button.innerHTML='<span class="choice-ball" aria-hidden="true"><span></span></span><span class="choice-sprite"><img alt=""></span><strong></strong>';
  button.querySelector('img').src=spriteRoot+pokemon.id+'.gif';
  button.querySelector('strong').textContent=pokemon.name;
  button.addEventListener('click',()=>{partner=pokemon;trainerScreen.hidden=true;updateBattle();questionTrigger.focus()});
  options.append(button);
});
document.querySelector('#ai-sprite').src='./assets/rotom-heat.gif';
document.querySelector('#change-partner').addEventListener('click',()=>{trainerScreen.hidden=false;options.querySelector('button').focus()});
function updateBattle(){
  document.querySelector('#player-sprite').src=spriteRoot+partner.id+'.gif';
  document.querySelector('#player-sprite').alt=partner.name;
  document.querySelector('#player-name').textContent=partner.name;
  const run=currentRun();
  battle.className='battle battle-step-'+step+(questionSelected&&step<3?' battle-active':'')+(step===3&&run?' battle-'+run.outcome:'');
  const messages=[questionSelected?'The question and RAG attacks are battling!':'Choose a question to start the battle!','Your question meets two paths of retrieval!','RAG checks the strongest evidence!',''];
  if(step===3&&run)messages[3]=run.outcome==='refusal'?'YOU WIN! You found its limit! ComicOracle wisely refused.':run.outcome==='prompt'?'DRAW! The evidence looked relevant, but the model said “I don’t know.”':'AI WINS! Evidence passed the gate. The final answer was not recorded.';
  document.querySelector('#battle-message').textContent=messages[step];
  document.querySelector('#clash').textContent=step===3&&run?(run.outcome==='refusal'?'YOU WIN':run.outcome==='prompt'?'DRAW':'AI WINS'):'';
}
let runs = [];
let step = 0;
let unlocked = 0;

const labels = ['Explore retrieval', 'See reranking', 'Check the gate', 'Start another run'];
const result = {
  generation: {title:'Generation is allowed',icon:'✓',summary:'A relevant passage clears the first-pass gate. The final generated answer was not saved with this manual check.'},
  prompt: {title:'The prompt declines',icon:'?',summary:'The relevance gate lets this topical question through. The documented LLM response was “I don’t know” because the corpus lacks relation data.'},
  refusal: {title:'Declined before generation',icon:'×',summary:'Every passage falls below zero. The chain returns a refusal without calling the LLM.'}
};

function currentRun(){return runs[Number(select.value) || 0]}
function setStep(value){step=value;unlocked=Math.max(unlocked,step);render()}
function render(){
  const run=currentRun();
  if(!run)return;
  count.textContent=`STEP ${String(step+1).padStart(2,'0')} OF 04`;
  railCount.textContent=`${String(step+1).padStart(2,'0')} / 04`;
  progress.style.width=`${(step+1)*25}%`;
  buttons.forEach((button,index)=>{
    button.disabled=index>unlocked;
    if(index===step)button.setAttribute('aria-current','step');
    else button.removeAttribute('aria-current');
  });
  previous.disabled=step===0;
  next.disabled=!questionSelected;
  next.innerHTML=`${labels[step]} <span aria-hidden="true">→</span>`;
  if(step===0)renderQuestion(run);
  if(step===1)renderRetrieve();
  if(step===2)renderRerank(run);
  if(step===3)renderDecision(run);
  updateBattle();
  const visual=document.createElement('div');
  visual.className='trace-visual trace-stage-'+step;
  visual.setAttribute('aria-hidden','true');
  visual.innerHTML='<div class="trace-grid"></div><div class="scan-beam"></div><div class="halo halo-a"></div><div class="halo halo-b"></div><div class="trace-orbit orbit-one"></div><div class="trace-orbit orbit-two"></div><div class="orbit-particles"><i></i><i></i><i></i></div><div class="trace-center"><span>CO</span></div><div class="trace-node node-a"><i></i><span>QUESTION</span></div><div class="trace-node node-b"><i></i><span>RETRIEVAL</span></div><div class="trace-node node-c"><i></i><span>RERANK</span></div><div class="trace-node node-d"><i></i><span>DECISION</span></div><div class="comic-burst">LET’S<br>TRACE!</div><div class="trace-caption">FIELD NOTES / 0'+(step+1)+' <span>●</span> RECORDED RUN</div><div class="trace-index">0'+(step+1)+'<small> / 04</small></div>';
  scene.querySelector('.scene-content').prepend(visual);
}
function renderQuestion(run){
  scene.innerHTML=`<div class="scene-content"><div class="scene-kicker">01 / THE INPUT</div><h2>It starts with a question.</h2><p class="scene-lead">This is a replay of a documented manual check, not a live model session. Follow it through the system to see where evidence matters.</p><div class="sample-card"><div class="sample-head"><span class="card-label">QUESTION SENT TO COMICORACLE</span><span class="sample-id">RUN ${String(Number(select.value)+1).padStart(2,'0')} / 05</span></div><div class="sample-main"><blockquote id="sample-question"></blockquote><span class="sample-tag" id="sample-nature"></span></div></div><p class="hint">Use the question menu on the left to compare another run.</p></div>`;
  scene.querySelector('#sample-question').textContent=questionSelected?run.question:'Choose a question to begin.';
  scene.querySelector('#sample-nature').textContent=questionSelected?run.nature:'Waiting for your question';
}
function renderRetrieve(){
  scene.innerHTML=`<div class="scene-content"><div class="scene-kicker">02 / RETRIEVAL</div><h2>Two paths search<br>the same corpus.</h2><p class="scene-lead">ComicOracle looks for exact terms and semantic similarity before combining their candidate lists.</p><div class="retrieval-grid"><div class="retrieval-card"><div class="icon" aria-hidden="true">Aa</div><h3>BM25</h3><p>Lexical retrieval keeps exact names and terms in play.</p></div><div class="retrieval-card"><div class="icon" aria-hidden="true">◌</div><h3>Vector search</h3><p>Chroma retrieval can find related wording in the PokeAPI corpus.</p></div></div><div class="fusion"><div><span class="fusion-label">RECIPROCAL RANK FUSION</span><strong>Equal weight · 0.5 / 0.5</strong></div><div class="fusion-count">15<small>CANDIDATES</small></div></div><p class="footnote">The repository documents this pipeline, but not the individual BM25 or vector rankings for these five runs.</p></div>`;
}
function renderRerank(run){
  scene.innerHTML=`<div class="scene-content"><div class="scene-kicker">03 / RERANKING</div><h2>Now read the<br>question with each passage.</h2><p class="scene-lead">A cross-encoder rescored the shortlist. These are the top five recorded scores for this question.</p><div class="rerank-layout"><div class="model-card"><div><div class="micro-label">SHORTLIST → MODEL → FINAL CONTEXT</div><div class="flow">15<span>→</span>5</div></div><p>Model: ms-marco-MiniLM-L-6-v2. Passage text was not saved in the published check.</p></div><div class="score-card"><div class="score-card-head"><strong>Ranked evidence</strong><span>ZERO IS CENTER</span></div><div id="score-list" class="score-list"></div><p class="score-card-note">These are cross-encoder relevance logits, not probabilities. The 0.0 threshold is applied in the next step.</p></div></div></div>`;
  const list=scene.querySelector('#score-list');
  run.scores.forEach((value,index)=>{
    const row=document.createElement('div');row.className='score-item';
    const rank=document.createElement('span');rank.className='rank';rank.textContent=String(index+1).padStart(2,'0');
    const track=document.createElement('div');track.className='score-track';
    const fill=document.createElement('span');fill.className='score-fill'+(value<0?' negative':'');
    const width=Math.min(49,Math.abs(value)/12*49);
    fill.style.width=`${width}%`;fill.style.left=value<0?`${50-width}%`:'50%';
    track.append(fill);
    const score=document.createElement('strong');score.textContent=value.toFixed(2);
    row.append(rank,track,score);list.append(row);
  });
}
function renderDecision(run){
  const top=Math.max(...run.scores);
  const passes=top>=0;
  const state=result[run.outcome];
  scene.innerHTML=`<div class="scene-content"><div class="scene-kicker">04 / THE EVIDENCE GATE</div><h2>Does this evidence<br>earn an answer?</h2><p class="scene-lead">The first-pass rule checks the strongest reranked passage. A score below zero for every passage stops the chain before generation.</p><div class="gate-card"><div class="gate-math"><div class="math-part"><span>BEST RERANK SCORE</span><strong id="best-score"></strong></div><div class="math-operator" id="operator"></div><div class="math-part"><span>THRESHOLD</span><strong>0.0</strong></div></div><div class="gate-result" id="gate-result"><span class="result-icon" id="result-icon"></span><div><h3 id="result-title"></h3><p id="result-summary"></p><div class="decision-strip"><span id="gate-label"></span><span id="llm-label" class="muted"></span></div></div></div></div><p class="footnote">This is one manually recorded check, not a measured accuracy claim. <a href="https://github.com/TADebugs/ComicOracle/blob/main/docs/phase2-decisions.md" target="_blank" rel="noopener noreferrer">See the source notes ↗</a></p></div>`;
  scene.querySelector('#best-score').textContent=top.toFixed(2);
  scene.querySelector('#operator').textContent=passes?'≥':'<';
  if(run.outcome==='refusal')scene.querySelector('#gate-result').classList.add('refusal');
  scene.querySelector('#result-icon').textContent=state.icon;
  scene.querySelector('#result-title').textContent=state.title;
  scene.querySelector('#result-summary').textContent=state.summary;
  scene.querySelector('#gate-label').textContent=passes?'GATE PASSED':'GATE STOPPED';
  scene.querySelector('#llm-label').textContent=run.outcome==='refusal'?'NO LLM CALL':run.outcome==='prompt'?'LLM SAID “I DON’T KNOW”':'FINAL ANSWER NOT RECORDED';
}
buttons.forEach(button=>button.addEventListener('click',()=>setStep(Number(button.dataset.step))));
previous.addEventListener('click',()=>setStep(Math.max(0,step-1)));
next.addEventListener('click',()=>{if(step===3){step=0;unlocked=0;questionSelected=false;select.value='';questionTriggerText.textContent='Choose your question…';questionOptions.querySelectorAll('button').forEach(button=>button.removeAttribute('aria-current'));render();questionTrigger.focus()}else setStep(step+1)});
try{
  const response=await fetch('./runs.json');
  if(!response.ok)throw new Error('Recorded runs unavailable');
  runs=await response.json();
  runs.forEach((run,index)=>{const button=document.createElement('button');button.type='button';button.className='question-option';const number=document.createElement('span');number.className='option-number';number.textContent=String(index+1).padStart(2,'0');const label=document.createElement('span');label.textContent=run.question;button.append(number,label);button.addEventListener('click',()=>{select.value=String(index);questionSelected=true;step=0;unlocked=0;questionTriggerText.textContent=run.question;questionOptions.querySelectorAll('button').forEach(option=>option.removeAttribute('aria-current'));button.setAttribute('aria-current','true');closeQuestions();battle.classList.remove('battle-active');void battle.offsetWidth;render();questionTrigger.focus()});questionOptions.append(button)});
  render();
}catch(error){
  scene.innerHTML='<div class="scene-content"><h2>The replay could not load.</h2><p class="scene-lead">Serve this folder with a local web server, then refresh the page.</p></div>';
  next.disabled=true;
}
