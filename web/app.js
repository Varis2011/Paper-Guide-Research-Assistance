const $ = (id) => document.getElementById(id);
const STORAGE_KEY = 'research-assistant.qa.v1';
const LEGACY_STORAGE_KEY = 'research-assistant.workspace.v1';
const HISTORY_CONTEXT_TURNS = 3;
const HISTORY_ANSWER_LIMIT = 2000;
const SAVED_TURNS = 8;
const conversations = new Map();
function scrollToView(element, block = 'start') {
  const behavior = window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth';
  element.scrollIntoView({behavior, block});
}
let selectedFiles = [], indexedPapers = [], indexed = null;
let lastAnswer = '', answerDetails = null;
let busy = false, restoring = true, activityTimer = null;
let operation = '', operationStarted = 0, storageWarningShown = false;
let allowSaving = true;

function notice(message, error = false) {
  $('notice').textContent = message;
  $('notice').classList.toggle('error', error);
  $('notice').hidden = !message;
}
function saveWorkspace() {
  if (restoring || !allowSaving) return;
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify({
      papers: indexedPapers, activeDocument: indexed?.id,
      conversations: Object.fromEntries(conversations),
    }));
  } catch {
    if (!storageWarningShown) {
      storageWarningShown = true;
      notice('Browser session storage is unavailable or full. Keep this tab open and download your results before refreshing.', true);
    }
  }
}
function invalidateResults() {
  lastAnswer = ''; answerDetails = null;
  $('results').hidden = true;
}
function showConversation() {
  const turns = conversations.get(indexed?.id) || [];
  if (turns.length) renderAnswer(turns[turns.length - 1]);
  else invalidateResults();
  renderHistory();
}
function renderHistory() {
  const turns = conversations.get(indexed?.id) || [];
  $('conversation-history').hidden = !turns.length;
  $('conversation-turns').replaceChildren(...turns.map(turn => {
    const item = document.createElement('li');
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = turn.question;
    if (turn === answerDetails) button.setAttribute('aria-current', 'true');
    button.addEventListener('click', () => {
      renderAnswer(turn);
      $('conversation-turns').querySelector('[aria-current]')?.removeAttribute('aria-current');
      button.setAttribute('aria-current', 'true');
      scrollToView($('results'));
    });
    item.append(button);
    return item;
  }));
}
function updateActivity() {
  $('activity').textContent = busy ? `${operation} - ${Math.floor((Date.now() - operationStarted) / 1000)}s` : 'Local session';
  $('activity').classList.toggle('working', busy);
}
function startOperation(label) {
  busy = true; operation = label; operationStarted = Date.now();
  activityTimer = setInterval(updateActivity, 1000); updateActivity(); controls();
}
function finishOperation() {
  busy = false; clearInterval(activityTimer); activityTimer = null; updateActivity(); controls(); saveWorkspace();
}
function controls() {
  const disabled = busy || restoring;
  $('index').disabled = disabled || !selectedFiles.length;
  $('index').textContent = busy && operation.startsWith('Index') ? 'Indexing...' : `Index papers${selectedFiles.length ? ` (${selectedFiles.length})` : ''}`;
  $('ask').disabled = disabled || !indexed;
  $('ask').textContent = busy && operation === 'Writing answer' ? 'Researching...' : 'Ask question';
  $('question').disabled = disabled || !indexed;
  $('file').disabled = disabled; $('sample').disabled = disabled; $('clear').disabled = disabled;
  $('qa-document').disabled = disabled || !indexedPapers.length;
  $('open-upload').disabled = disabled;
  $('copy-answer').disabled = disabled || !lastAnswer;
  $('new-chat').disabled = disabled;
  $('conversation-turns').querySelectorAll('button').forEach(button => button.disabled = disabled);
  document.querySelectorAll('[data-question]').forEach(button => button.disabled = disabled || !indexed);
  document.querySelectorAll('.remove-paper, .paper-title').forEach(button => button.disabled = disabled);
  document.body.setAttribute('aria-busy', String(disabled));
}
async function request(url, options = {}) {
  let response;
  try { response = await fetch(url, options); }
  catch { throw new Error('The local server is not responding. Check that it is running, then retry. Your existing results are retained.'); }
  let data;
  try { data = await response.json(); } catch { throw new Error('The server returned an unreadable response. Retry or check the local server.'); }
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'The request could not be completed. Check the document and question.');
  return data;
}
function updateWorkspace() {
  if (!indexedPapers.some(paper => paper.id === indexed?.id)) indexed = indexedPapers[0] || null;
  $('paper-list').replaceChildren();
  const items = [...indexedPapers.map(paper => ({name: paper.filename, id: paper.id, status: `${paper.chunks} passages - indexed`})),
    ...selectedFiles.map(file => ({name: file.name, status: 'Waiting to index'}))];
  items.forEach(item => {
    const li = document.createElement('li'); const content = document.createElement('div');
    const name = document.createElement(item.id ? 'button' : 'strong'); name.textContent = item.name;
    if (item.id) {
      name.type = 'button'; name.className = 'paper-title';
      name.setAttribute('aria-label', `Ask about ${item.name}`);
      li.classList.toggle('is-active', item.id === indexed?.id);
      name.addEventListener('click', () => {
        if (busy) return;
        selectPaper(item.id);
        closePaperDrawer(); $('question').focus();
      });
    }
    const status = document.createElement('small'); status.textContent = item.status;
    const remove = document.createElement('button'); remove.type = 'button'; remove.className = 'remove-paper';
    remove.textContent = 'Remove'; remove.setAttribute('aria-label', `Remove ${item.name}`);
    remove.addEventListener('click', () => removePaper(item));
    content.append(name, status); li.append(content, remove); $('paper-list').append(li);
  });
  $('file-card').hidden = items.length === 0;
  $('filename').textContent = `${items.length} / 5 papers`;
  $('filesize').textContent = `${indexedPapers.length} indexed${selectedFiles.length ? `, ${selectedFiles.length} waiting` : ''}`;
  $('qa-document').replaceChildren();
  if (!indexedPapers.length) {
    const placeholder = document.createElement('option'); placeholder.textContent = 'No indexed papers yet';
    $('qa-document').append(placeholder);
  }
  indexedPapers.forEach(paper => {
    const option = document.createElement('option'); option.value = paper.id; option.textContent = paper.filename;
    $('qa-document').append(option);
  });
  if (indexed) $('qa-document').value = indexed.id;
  $('welcome').hidden = indexedPapers.length > 0;
  $('document-summary').hidden = !indexedPapers.length;
  $('clear').hidden = !items.length;
  $('indexed-name').textContent = indexedPapers.length === 1 ? indexedPapers[0].filename : `${indexedPapers.length} indexed papers`;
  $('chunk-count').textContent = indexedPapers.reduce((sum, paper) => sum + paper.chunks, 0);
  $('page-count').textContent = indexedPapers.reduce((sum, paper) => sum + paper.readable_pages, 0);
  $('question-hint').textContent = indexed ? 'Ask a question or follow up on this paper.' : 'Index a paper to ask questions.';
  controls();
}
function selectPaper(id) {
  if (indexed?.id === id) return;
  indexed = indexedPapers.find(paper => paper.id === id);
  $('question').value = '';
  showConversation(); updateWorkspace(); saveWorkspace();
}
async function removePaper(item) {
  if (busy) return;
  startOperation('Removing paper');
  try {
    if (item.id) {
      await request(`/api/documents/${item.id}`, {method: 'DELETE'});
      indexedPapers = indexedPapers.filter(paper => paper.id !== item.id);
      conversations.delete(item.id);
      if (indexed?.id === item.id) selectPaper(indexedPapers[0]?.id);
    }
    else selectedFiles = selectedFiles.filter(file => file.name !== item.name);
    updateWorkspace(); notice(`${item.name} removed. Other papers are retained.`);
  } catch (error) { notice(error.message, true); }
  finally { finishOperation(); }
}
async function choose(files) {
  const incoming = Array.from(files || []);
  if (busy || restoring || !incoming.length) return;
  if (incoming.some(file => !/\.(pdf|txt)$/i.test(file.name))) return notice('Choose PDF or UTF-8 text files.', true);
  if (incoming.some(file => file.size > 5 * 1024 * 1024)) return notice('Each paper must be no larger than 5 MB.', true);
  const names = new Set([...indexedPapers.map(paper => paper.filename.toLowerCase()), ...selectedFiles.map(file => file.name.toLowerCase())]);
  const additions = [];
  for (const file of incoming) { if (!names.has(file.name.toLowerCase())) { additions.push(file); names.add(file.name.toLowerCase()); } }
  if (names.size > 5) return notice('This workspace supports five papers. Remove a paper before adding another.', true);
  if (!additions.length) return notice('These filenames are already in your workspace. Rename a different version or remove the existing paper first.');
  if (!allowSaving && !confirm('The previous workspace could not be restored. Starting a new one replaces that saved session. Continue?')) return;
  allowSaving = true;
  selectedFiles.push(...additions); updateWorkspace(); saveWorkspace();
  notice(`${additions.length} paper(s) added. Click Index papers. Existing indexed papers and results are retained.`);
  $('file').value = '';
}
$('file').addEventListener('change', event => choose(event.target.files));
$('dropzone').addEventListener('keydown', event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); if (!busy) $('file').click(); } });
['dragenter', 'dragover'].forEach(name => $('dropzone').addEventListener(name, event => { event.preventDefault(); $('dropzone').classList.add('dragging'); }));
['dragleave', 'drop'].forEach(name => $('dropzone').addEventListener(name, event => { event.preventDefault(); $('dropzone').classList.remove('dragging'); }));
$('dropzone').addEventListener('drop', event => choose(event.dataTransfer.files));
$('sample').addEventListener('click', async () => {
  try { const response = await fetch('/api/sample'); if (!response.ok) throw new Error('Sample could not be loaded.'); await choose([new File([await response.blob()], 'research_notes.txt', {type: 'text/plain'})]); }
  catch (error) { notice(error.message, true); }
});
$('qa-document').addEventListener('change', () => selectPaper($('qa-document').value));
$('new-chat').addEventListener('click', () => {
  if (busy || !indexed) return;
  conversations.delete(indexed.id);
  $('question').value = '';
  showConversation(); controls(); saveWorkspace(); $('question').focus();
});
$('index').addEventListener('click', async () => {
  if (!selectedFiles.length || busy) return;
  startOperation('Indexing papers');
  let skipped = 0;
  try {
    const pending = [...selectedFiles];
    for (const [position, file] of pending.entries()) {
      notice(`Indexing ${position + 1} of ${pending.length}: ${file.name}. The first run may take longer while Ollama loads the model.`);
      const form = new FormData(); form.append('file', file);
      const paper = await request('/api/documents', {method: 'POST', body: form});
      indexedPapers.push(paper); selectedFiles = selectedFiles.filter(item => item !== file);
      skipped += paper.total_pages - paper.readable_pages;
      updateWorkspace(); saveWorkspace();
    }
    notice(`Papers indexed. Select a paper and ask a question.${skipped ? ` ${skipped} pages had no readable text and were skipped.` : ''}`);
    closePaperDrawer();
  } catch (error) { notice(`${error.message} Completed indexes are retained. Retry the remaining papers.`, true); }
  finally { updateWorkspace(); finishOperation(); }
});
$('clear').addEventListener('click', async () => {
  if (!confirm('Clear all indexed papers, drafts and results from this workspace? Download anything you want to keep first.')) return;
  startOperation('Clearing workspace');
  try {
    for (const paper of [...indexedPapers]) {
      await request(`/api/documents/${paper.id}`, {method: 'DELETE'});
      indexedPapers = indexedPapers.filter(item => item.id !== paper.id);
      conversations.delete(paper.id);
      saveWorkspace();
    }
    selectedFiles = []; $('question').value = '';
    notice('Workspace cleared. Add papers to start a new session.');
  } catch (error) { notice(error.message, true); }
  finally { updateWorkspace(); showConversation(); finishOperation(); }
});
function sourceDetail(source) {
  const detail = document.createElement('details'); detail.className = 'source-detail';
  const summary = document.createElement('summary'); summary.textContent = `[${source.label}] ${source.source}${source.page ? ` - page ${source.page}` : ''}`;
  const text = document.createElement('p'); text.textContent = source.text;
  detail.append(summary, text); return detail;
}
function renderAnswer(result) {
  answerDetails = result; lastAnswer = result.answer;
  $('answer').textContent = result.answer; $('asked-question').textContent = result.question;
  $('elapsed').textContent = `${result.seconds}s`; $('source-count').textContent = `${result.sources.length} passages`;
  $('sources').replaceChildren(...result.sources.map(source => sourceDetail(source)));
  $('results').hidden = false;
}
function downloadFile(content, filename, type) {
  const url = URL.createObjectURL(new Blob([content], {type})); const link = document.createElement('a');
  link.href = url; link.download = filename; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$('question-form').addEventListener('submit', async event => {
  event.preventDefault(); const question = $('question').value.trim();
  if (!indexed || busy) return; if (!question) return notice('Enter a question first.', true);
  startOperation('Writing answer'); notice('Retrieving evidence and contacting Groq. Your previous answer is retained until the new answer is ready.');
  try {
    const documentId = indexed.id;
    const turns = conversations.get(documentId) || [];
    const history = turns.slice(-HISTORY_CONTEXT_TURNS).map(turn => ({
      question: turn.question,
      answer: Array.from(turn.answer).slice(0, HISTORY_ANSWER_LIMIT).join(''),
    }));
    const result = await request('/api/questions', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({document_id: documentId, question, history})});
    conversations.set(documentId, [...turns, result].slice(-SAVED_TURNS));
    $('question').value = '';
    showConversation(); notice('Answer ready. Inspect the passages to verify its claims.');
    scrollToView($('results'));
  } catch (error) { notice(error.message, true); }
  finally { finishOperation(); }
});
$('download').addEventListener('click', () => downloadFile(lastAnswer, 'research_answer.txt', 'text/plain'));
document.querySelectorAll('[data-question]').forEach(button => button.addEventListener('click', () => { $('question').value = button.dataset.question; $('question').focus(); }));
async function checkServices() {
  $('check-services').disabled = true;
  try {
    const status = await request('/api/status');
    const embedding = status.ollama === 'ready' ? `${status.embedding_model} available locally` : status.ollama === 'model_missing' ? `Download the model: ollama pull ${status.embedding_model}` : 'Ollama is not reachable. Open Ollama and check again.';
    const key = status.groq_key_configured ? 'Groq key configured (access not tested)' : 'Add GROQ_API_KEY to .env';
    $('service-status').textContent = `${embedding}. ${key}.`;
    $('service-status').classList.toggle('service-warning', status.ollama !== 'ready' || !status.groq_key_configured);
  } catch { $('service-status').textContent = 'Local server unavailable. Start the FastAPI server and refresh.'; }
  finally { $('check-services').disabled = false; }
}
$('check-services').addEventListener('click', checkServices);

// Native dialogs provide keyboard focus containment and Escape-to-close behavior.
const sidebarAnchor = document.createComment('paper sidebar location');
$('paper-sidebar').before(sidebarAnchor);
function openPaperDrawer() {
  if (window.matchMedia('(max-width: 720px)').matches) {
    $('mobile-paper-slot').append($('paper-sidebar'));
    if (!$('paper-dialog').open) $('paper-dialog').showModal();
    $('paper-toggle').setAttribute('aria-expanded', 'true');
  } else {
    scrollToView($('dropzone'), 'center');
    $('dropzone').focus();
  }
}
function closePaperDrawer() { if ($('paper-dialog').open) $('paper-dialog').close(); }
$('paper-toggle').addEventListener('click', openPaperDrawer);
$('open-upload').addEventListener('click', () => { openPaperDrawer(); if (!busy) $('file').click(); });
$('close-papers').addEventListener('click', closePaperDrawer);
$('paper-dialog').addEventListener('close', () => {
  sidebarAnchor.after($('paper-sidebar'));
  $('paper-toggle').setAttribute('aria-expanded', 'false');
});
window.matchMedia('(max-width: 720px)').addEventListener('change', event => { if (!event.matches) closePaperDrawer(); });

const paperDialog = $('paper-dialog');
paperDialog.addEventListener('click', event => {
  const rect = paperDialog.getBoundingClientRect();
  if (event.target === paperDialog && (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom)) paperDialog.close();
});
$('question').addEventListener('keydown', event => {
  if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
    event.preventDefault(); if (!$('ask').disabled) $('question-form').requestSubmit();
  }
});
$('copy-answer').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText(lastAnswer); notice('Answer copied to clipboard.'); }
  catch { notice('Clipboard access was blocked by your browser. Use Download answer instead.', true); }
});
async function restoreWorkspace() {
  let saved;
  try { saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY) || sessionStorage.getItem(LEGACY_STORAGE_KEY) || 'null'); } catch { saved = null; }
  try {
    if (Array.isArray(saved?.papers) && saved.papers.length) {
      const status = await request('/api/documents/status', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({document_ids: saved.papers.slice(0, 5).map(paper => paper.id)})});
      indexedPapers = status.documents;
      indexed = indexedPapers.find(paper => paper.id === saved.activeDocument) || indexedPapers[0] || null;
      for (const paper of indexedPapers) {
        const turns = saved.conversations?.[paper.id];
        if (Array.isArray(turns)) conversations.set(paper.id, turns.slice(-SAVED_TURNS));
        else if (saved.answer?.document_id === paper.id) conversations.set(paper.id, [saved.answer]);
      }
      if (!status.missing.length) {
        notice('Your indexed papers and saved work were restored for this tab.');
      } else notice('Some indexes expired, usually after a server restart. Re-upload papers to ask new questions.', true);
    }
  } catch (error) { allowSaving = false; notice(`Workspace could not be restored. Refresh to retry; the saved session has not been overwritten. ${error.message}`, true); }
  finally { restoring = false; showConversation(); updateWorkspace(); saveWorkspace(); }
}
window.addEventListener('beforeunload', event => {
  if (busy || selectedFiles.length) { event.preventDefault(); event.returnValue = ''; }
});
controls();
restoreWorkspace();
checkServices();
