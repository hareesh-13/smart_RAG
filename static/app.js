const $ = selector => document.querySelector(selector);
const file = $('#file'), notice = $('#notice'), drop = $('#drop');
const result = $('#result'), question = $('#question');
let ready = false, busy = false, documents = [];
const selected = new Set();
const historyScopes = new WeakMap();

function add(parent, tag, text = '') {
  const el = document.createElement(tag);
  el.textContent = text;
  parent.append(el);
  return el;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(data.error || 'Request failed.');
    error.status = response.status;
    error.retryAfter = Number(response.headers.get('Retry-After'));
    throw error;
  }
  return data;
}

function lock(value) {
  busy = value;
  file.disabled = busy;
  $('#ask').disabled = busy || !ready;
  document.querySelectorAll('select, #files button, #vision, #attach, #result .action, #selection-lookup').forEach(el => {
    el.disabled = busy || el.hasAttribute("data-cooldown");
  });
  document.querySelectorAll('form input, textarea').forEach(el => el.disabled = busy);
  $('#lookup-submit').disabled = busy || !$('#lookup-query').value.trim();
}

function confirmDelete(name) {
  const dialog = $('#confirm');
  $('#delete-description').textContent = name + ' and all its indexed content will be removed.';
  dialog.returnValue = '';
  $('#cancel').onclick = () => dialog.close('cancel');
  $('#remove').onclick = () => dialog.close('delete');
  return new Promise(resolve => {
    dialog.onclose = () => resolve(dialog.returnValue === 'delete');
    dialog.showModal();
  });
}

function updateScope() {
  const names = documents.filter(d => selected.has(d.document_id)).map(d => d.file);
  $('#scope').textContent = !names.length ? 'All uploaded documents' :
    names.length === 1 ? names[0] : names.length + ' documents';
  $('#scope').title = names.join(', ');
  $('#choices').replaceChildren();
  for (const {document_id, file} of [{document_id:'', file:'All uploaded documents'}, ...documents]) {
    const label = add($('#choices'), 'label');
    const check = add(label, 'input');
    check.type = 'checkbox';
    check.checked = document_id ? selected.has(document_id) : !selected.size;
    add(label, 'span', file);
    const index = $('#choices').childElementCount - 1;
    check.onchange = () => {
      if (!document_id) selected.clear();
      else if (check.checked) selected.add(document_id);
      else selected.delete(document_id);
      updateScope();
      $('#choices').querySelectorAll('input')[index].focus();
    };
  }
}

function showDocuments() {
  const keys = new Set(documents.map(d => d.document_id));
  for (const key of selected) if (!keys.has(key)) selected.delete(key);
  for (const card of [...result.children]) {
    if (historyScopes.get(card).some(key => !keys.has(key))) card.remove();
  }
  $('#welcome').hidden = !!result.childElementCount;
  updateScope();
  $('#files').replaceChildren();
  for (const doc of documents) {
    const row = add($('#files'), 'p');
    add(row, 'b', doc.file);
    const actions = add(row, 'span');
    actions.className = 'actions';
    add(actions, 'span', doc.type).className = 'chip';
    const size = doc.size < 1024 ? doc.size + ' B' : doc.size < 1048576 ?
      Math.ceil(doc.size/1024) + ' KB' : (doc.size/1048576).toFixed(1) + ' MB';
    add(actions, 'span', size).className = 'chip';
    const del = add(actions, 'button', 'Delete');
    del.className = 'danger';
    icon(del, 'Trash2');
    del.onclick = async () => {
      if (!await confirmDelete(doc.file)) return;
      lock(true);
      del.setAttribute('aria-busy', 'true');
      try {
        await api('/documents/' + doc.document_id, {method:'DELETE'});
        documents = documents.filter(d => d.document_id !== doc.document_id);
        ready = ready && documents.length > 0;
        showDocuments();
        notice.textContent = documents.length ? '' : 'Upload a PDF or image to start.';
      } catch (error) {
        notice.textContent = error.message;
      } finally {
        lock(false);
      }
    };
  }
}

async function refresh() {
  const state = await api('/health');
  documents = state.documents;
  $('#status').textContent = state.configured ? 'Key configured' : 'Key required';
  $('#status').classList.toggle('ok', state.configured);
  ready = state.configured && documents.length > 0;
  showDocuments();
  notice.textContent = !state.configured ? 'Set GEMINI_API_KEY in .env and restart the server.' :
    ready ? '' : 'Upload a PDF or image to start.';
  lock(false);
}

async function upload(item) {
  if (!item || busy) return;
  if (item.size > 11 * 1024 * 1024) {
    notice.textContent = 'Choose a file under 11 MB.';
    return;
  }
  lock(true);
  notice.textContent = 'Parsing and indexing ' + item.name + '…';
  try {
    const body = new FormData();
    body.append('file', item);
    body.append('vision', $('#vision').checked);
    await api('/ingest', {method:'POST', body});
    await refresh();
  } catch (error) {
    notice.textContent = error.message;
  } finally {
    lock(false);
  }
}

file.onchange = () => { upload(file.files[0]); file.value = ''; };
drop.ondragover = e => { e.preventDefault(); drop.classList.add('active'); };
drop.ondragleave = () => drop.classList.remove('active');
drop.ondrop = e => {
  e.preventDefault();
  drop.classList.remove('active');
  upload(e.dataTransfer.files[0]);
};

$('#attach').onclick = () => $('#image').click();
$('#image').onchange = e => { upload(e.target.files[0]); e.target.value = ''; };
document.addEventListener('click', e => {
  if (!e.composedPath().includes($('#picker'))) $('#picker').open = false;
});
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') $('#picker').open = false;
});

async function ask(params, keys) {
  if (busy || !ready || !params.question.trim()) return;
  lock(true);
  $('#picker').open = false;
  $('#ask').setAttribute('aria-busy', 'true');
  $('#pending').hidden = false;
  $('#pending').className = 'card loading';
  $('#pending').textContent = 'Checking documents…';
  $('#welcome').hidden = true;
  try {
    const data = await api('/query', {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(params)
    });
    const card = render(data, params, keys);
    historyScopes.set(card, keys);
    result.prepend(card);
    $('#pending').hidden = true;
    card.scrollIntoView({block:'nearest'});
  } catch (error) {
    $('#pending').className = 'card error';
    $('#pending').textContent = error.message;
  } finally {
    $('#ask').removeAttribute('aria-busy');
    lock(false);
  }
}

$('#question-form').onsubmit = e => {
  e.preventDefault();
  const keys = selected.size ? [...selected] : documents.map(d => d.document_id);
  const scope = selected.size ? {document_ids:keys} : {document_id:'all'};
  ask({question:question.value, block_type:$('input[name=kind]:checked').value,
    ...scope, online_search_confirmed:false}, keys);
};

async function lookup(query, context = '', card = null) {
  if (busy) return;
  const exactQuery = query.trim();
  if (!exactQuery) return;
  const lookupCard = card || renderLookupCard(exactQuery);
  if (!card) {
    $('#welcome').hidden = true;
    result.prepend(lookupCard);
  }
  lock(true);
  const submit = $('#lookup-submit');
  const selectionButton = $('#selection-lookup');
  if (submit) submit.setAttribute('aria-busy', 'true');
  try {
    const data = await api('/api/lookup-term', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({query:exactQuery, context})
    });
    fillLookupCard(lookupCard, data);
  } catch (error) {
    failLookupCard(lookupCard, error.message, () => lookup(exactQuery, context, lookupCard));
  } finally {
    if (submit) submit.removeAttribute('aria-busy');
    lock(false);
    if (selectionButton) selectionButton.disabled = false;
  }
}

$('#lookup-query').addEventListener('input', () => {
  $('#lookup-submit').disabled = busy || !$('#lookup-query').value.trim();
});
$('#lookup-form').onsubmit = event => {
  event.preventDefault();
  lookup($('#lookup-query').value);
};

const selectionLookup = $('#selection-lookup');
let capturedSelection = null;
function selectionElement(node) {
  const element = node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
  return element?.closest('.answer-text');
}
function hideSelectionLookup() {
  selectionLookup.classList.remove('visible');
  selectionLookup.setAttribute('aria-hidden', 'true');
  selectionLookup.tabIndex = -1;
  capturedSelection = null;
}
function updateSelectionLookup() {
  const selection = window.getSelection();
  const text = selection?.toString().trim();
  if (!text || text.length > 2000 || !selection.rangeCount) {
    hideSelectionLookup();
    return;
  }
  const range = selection.getRangeAt(0);
  const answer = selectionElement(range.startContainer);
  if (!answer || answer !== selectionElement(range.endContainer)) {
    hideSelectionLookup();
    return;
  }
  capturedSelection = {text, context:answer.textContent.trim().slice(0, 4000)};
  const bounds = range.getBoundingClientRect();
  const buttonBounds = selectionLookup.getBoundingClientRect();
  const left = Math.max(8, Math.min(bounds.left + bounds.width / 2 - buttonBounds.width / 2,
    window.innerWidth - buttonBounds.width - 8));
  const top = bounds.top - buttonBounds.height - 8 >= 8 ?
    bounds.top - buttonBounds.height - 8 : bounds.bottom + 8;
  selectionLookup.style.left = left + 'px';
  selectionLookup.style.top = top + 'px';
  selectionLookup.setAttribute('aria-hidden', 'false');
  selectionLookup.tabIndex = 0;
  selectionLookup.classList.add('visible');
}
document.addEventListener('mouseup', updateSelectionLookup);
document.addEventListener('keyup', updateSelectionLookup);
document.addEventListener('selectionchange', updateSelectionLookup);
selectionLookup.addEventListener('pointerdown', event => event.preventDefault());
selectionLookup.addEventListener('mousedown', event => event.preventDefault());
selectionLookup.onclick = () => {
  if (!capturedSelection) return;
  const {text, context} = capturedSelection;
  hideSelectionLookup();
  lookup(text, context);
};
window.addEventListener('resize', updateSelectionLookup);
window.addEventListener('scroll', updateSelectionLookup, true);

refresh().catch(error => notice.textContent = error.message);
