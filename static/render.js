function preview(result, markdown) {
  const table = add(result, 'table');
  const lines = markdown.split('\n');
  for (const index of [0, 2]) {
    const row = add(table, 'tr');
    const cells = lines[index].slice(1, -1).split(/(?<!\\)\|/);
    cells.forEach(cell => add(row, index ? 'td' : 'th', cell.trim().replace(/\\([\\|])/g, '$1')));
  }
}

function icon(button, name) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  const use = document.createElementNS(ns, 'use');
  use.setAttribute('href', '/static/vendor/icons.svg#' + name);
  svg.setAttribute('aria-hidden', 'true');
  svg.append(use);
  button.prepend(svg);
}

function renderMath(parent, text) {
  const pattern = /\$\$[\s\S]+?\$\$|(?<![\\$])\$(?!\s)[^$\n]+?(?<!\s)\$/g;
  let cursor = 0;
  for (const match of text.matchAll(pattern)) {
    parent.append(text.slice(cursor, match.index));
    const raw = match[0], displayMode = raw.startsWith('$$');
    const tex = displayMode ? raw.slice(2, -2) : raw.slice(1, -1);
    const container = add(parent, 'span');
    try {
      katex.render(tex, container, {displayMode, trust:false, maxSize:20, maxExpand:500});
    } catch {
      container.textContent = raw;
    }
    if (displayMode) {
      container.className = 'formula';
      const copy = add(container, 'button', 'Copy');
      copy.className = 'ghost';
      icon(copy, 'Copy');
      copy.onclick = async () => {
        try {
          await navigator.clipboard.writeText(tex);
          copy.lastChild.textContent = 'Copied';
        } catch {
          copy.lastChild.textContent = 'Copy failed';
        }
      };
    }
    cursor = match.index + raw.length;
  }
  parent.append(text.slice(cursor));
}


function sourceLink(parent, url, title) {
  const link = add(parent, 'a', title);
  link.href = url;
  link.title = title;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  link.className = 'chip';
  return link;
}

function showRetryDelay(button, seconds) {
  if (!Number.isFinite(seconds) || seconds <= 0) return;
  const deadline = Date.now() + seconds * 1000;
  const label = button.lastChild.textContent;
  button.dataset.cooldown = 'true';
  function update() {
    if (!button.isConnected) return;
    const left = Math.ceil((deadline - Date.now()) / 1000);
    if (left > 0) {
      button.lastChild.textContent = label + ' in ' + left + 's';
      setTimeout(update, 1000);
    } else {
      delete button.dataset.cooldown;
      button.lastChild.textContent = label;
      button.disabled = busy;
    }
  }
  update();
}

function onlineAction(card, data, params) {
  const area = add(card, 'div');
  area.className = 'online-action';
  area.setAttribute('aria-live', 'polite');
  const label = data.missing ? 'Search online' : 'Verify online';
  if (data.missing) add(area, 'p', 'Do you want to search it online?');
  const button = add(area, 'button', label);
  button.className = 'action search-online' + (data.missing ? '' : ' secondary');
  icon(button, 'Globe');
  const error = add(area, 'p');
  error.className = 'error';
  const help = add(area, 'div');
  help.className = 'links';
  button.onclick = async () => {
    if (busy || button.disabled) return;
    lock(true);
    button.setAttribute('aria-busy', 'true');
    button.lastChild.textContent = data.missing ? 'Searching…' : 'Verifying…';
    error.textContent = '';
    help.replaceChildren();
    try {
      const response = await api('/query', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({...params, document_version:data.document_version,
          online_search_confirmed:true, verify_online:!data.missing})
      });
      const content = document.createElement('div');
      if (data.missing) {
        if (!response.web?.sources?.length) throw new Error('No sourced answer. Re-run the question.');
        add(content, 'span', 'Web').className = 'pill ok';
        add(content, 'small', 'Search complete');
        const answer = add(content, 'p');
        answer.className = 'answer-text';
        renderMath(answer, response.web.answer);
      } else {
        const statuses = {agrees:'Web agrees', disagrees:'Web disagrees with document',
          inconclusive:'Web check inconclusive'};
        const {status, reason} = response.online;
        add(content, 'div', statuses[status] + ' · ' + reason).className = 'verdict ' + status;
      }
      const links = add(content, 'div');
      links.className = 'links';
      for (const {url, title} of (response.web || response).sources || []) {
        sourceLink(links, url, title + ' ↗');
      }
      area.replaceChildren(content);
      area.classList.add('complete');
    } catch (failure) {
      error.textContent = failure.message;
      button.lastChild.textContent = data.missing ? 'Retry online search' : 'Retry verification';
      if (failure.status === 429) {
        const google = sourceLink(help, 'https://www.google.com/search', 'Open in Google Search');
        // Keep the query out of the link until activation, including speculative navigation.
        function attachQuestion() {
          const url = new URL('https://www.google.com/search');
          url.searchParams.set('q', params.question);
          google.href = url.href;
        }
        google.addEventListener('click', attachQuestion);
        google.addEventListener('auxclick', attachQuestion);
        sourceLink(help, 'https://aistudio.google.com/rate-limit', 'Check Gemini quota ↗');
        showRetryDelay(button, failure.retryAfter);
      }
    } finally {
      button.removeAttribute('aria-busy');
      lock(false);
    }
  };
}

function render(cardData, params, keys) {
  const card = document.createElement('article');
  card.className = 'card';
  const head = add(card, 'div');
  head.className = 'turn';
  add(head, 'strong', params.question);
  if (!cardData.missing) {
    add(head, 'span', cardData.verified ? 'Document checked' : 'Unverified').className =
      'pill' + (cardData.verified ? ' ok' : '');
  }
  add(card, 'h3', 'Answer:');
  const answer = add(card, 'p');
  answer.className = 'answer-text';
  renderMath(answer, cardData.takeaway);
  if (!cardData.missing) renderEvidence(card, cardData);
  onlineAction(card, cardData, params);
  const actions = add(card, 'div');
  actions.className = 'actions';
  const run = add(actions, 'button', 'Re-run');
  run.className = 'secondary action';
  function repeat(changes = {}) {
    const request = {...params, ...changes};
    if (request.document_id === 'all' && documents.length !== keys.length) {
      delete request.document_id;
      request.document_ids = keys;
    }
    ask(request, keys);
  }
  run.onclick = () => repeat();
  const explain = add(actions, 'button', 'Explain selection');
  explain.className = 'ghost action';
  explain.onmousedown = e => e.preventDefault();
  explain.onclick = () => {
    const selection = window.getSelection();
    const text = selection.toString().trim();
    if (!text || !card.contains(selection.anchorNode) || text.length > 2000) {
      explain.textContent = 'Select text in this answer first';
      return;
    }
    repeat({question:text, explain:true});
  };
  return card;
}

function renderLookupCard(query) {
  const card = document.createElement('article');
  card.className = 'card web-lookup';
  const heading = add(card, 'div');
  heading.className = 'lookup-heading';
  add(heading, 'span', 'Web').className = 'pill ok';
  add(card, 'h3', query).className = 'lookup-query-title';
  add(card, 'p', 'Searching the web…').className = 'lookup-status';
  const content = add(card, 'div');
  content.className = 'lookup-content';
  content.hidden = true;
  const failure = add(card, 'div');
  failure.className = 'lookup-failure';
  const error = add(failure, 'p');
  error.className = 'error';
  const retry = add(failure, 'button', 'Retry');
  retry.className = 'secondary';
  retry.hidden = true;
  return card;
}

function fillLookupCard(card, data) {
  const status = card.querySelector('.lookup-status');
  const content = card.querySelector('.lookup-content');
  const failure = card.querySelector('.lookup-failure');
  status.hidden = true;
  failure.hidden = true;
  content.replaceChildren();
  for (const [title, text] of [['Meaning', data.meaning], ['Definition', data.definition],
    ['Explanation', data.explanation]]) {
    const section = add(content, 'section');
    section.className = 'lookup-section';
    add(section, 'h3', title);
    add(section, 'p', text);
  }
  const applications = add(content, 'section');
  applications.className = 'lookup-section';
  add(applications, 'h3', 'Applications');
  const list = add(applications, 'ul');
  for (const item of data.applications) add(list, 'li', item);
  const sourceSection = add(content, 'section');
  sourceSection.className = 'lookup-section';
  add(sourceSection, 'h3', 'Sources');
  const links = add(sourceSection, 'div');
  links.className = 'links';
  for (const source of data.sources) sourceLink(links, source.url, source.title + ' ↗');
  content.hidden = false;
}

function failLookupCard(card, message, retryLookup) {
  const status = card.querySelector('.lookup-status');
  status.hidden = true;
  const failure = card.querySelector('.lookup-failure');
  failure.hidden = false;
  card.querySelector('.lookup-failure .error').textContent = message;
  const retry = card.querySelector('.lookup-failure button');
  retry.hidden = false;
  retry.onclick = retryLookup;
}

function renderEvidence(card, data) {
  add(card, 'h3', 'Formula(s):');
  if (!data.formulas.length) add(card, 'p', 'None');
  for (const formula of data.formulas) renderMath(add(card, 'div'), '$$' + formula + '$$');
  add(card, 'h3', 'Key Points:');
  if (!data.key_points.length) add(card, 'p', 'None');
  else {
    const list = add(card, 'ul');
    for (const point of data.key_points.slice(0, 3)) renderMath(add(list, 'li'), point);
  }
  add(card, 'h3', 'Sources:');
  const links = add(card, 'div');
  links.className = 'links';
  const previews = add(card, 'div');
  previews.className = 'previews';
  const evidence = add(card, 'details');
  add(evidence, 'summary', 'Supporting evidence');
  for (const {document_id, file, page, regions, visual} of data.pages || []) {
    const url = '/documents/' + document_id + '/pages/' + page;
    const title = file + ' · p. ' + page;
    sourceLink(links, url, title);
    if (visual) {
      const link = sourceLink(previews, url, title);
      const img = document.createElement('img');
      img.src = url + '?thumbnail=1';
      img.alt = title;
      img.loading = 'lazy';
      link.prepend(img);
    }
    if (data.formulas.length && regions?.length) {
      add(evidence, 'b', 'Original notation · ' + title);
      for (const [top, bottom] of regions) {
        const strip = add(evidence, 'img');
        strip.alt = title;
        strip.loading = 'lazy';
        strip.src = url + '?top=' + top + '&bottom=' + bottom;
      }
    }
  }
  if (!links.childElementCount) add(links, 'span', 'None');
  for (const table of data.matched_table_markdown || []) preview(evidence, table);
  for (const caption of data.matched_figures || []) add(evidence, 'p', caption);
  if (data.rewritten_query) add(evidence, 'p', 'Second search · ' + data.rewritten_query);
  for (const g of data.chunk_grades || []) add(evidence, 'p', g.citation + ' · ' + g.grade);
  evidence.hidden = evidence.childElementCount === 1;

}
