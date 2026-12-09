'use strict';

const $ = selector => document.querySelector(selector);
const formatNumber = (value, digits = 0) => value.toLocaleString('en-US', { maximumFractionDigits: digits });
const showTime = value => value.replace('T', ' ');
const planningFields = ['as-of', 'horizon-days', 'min-samples', 'language'];
let example;
let messages;
let resultStatus;

async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail = Array.isArray(body.detail) ? body.detail.map(error => error.msg).join(' ') : body.detail;
    throw new Error(detail || 'The dispatch planner could not complete this request.');
  }
  return response;
}

function setOptions(select, choices, prompt) {
  const placeholder = new Option(prompt, '');
  placeholder.disabled = true;
  const options = Object.entries(choices).map(([value, label]) => new Option(label, value));
  select.replaceChildren(placeholder, ...options);
  select.value = '';
}

function translateStatus() {
  const status = $('#result-status');
  const language = $('#language').value;
  if (!resultStatus || !messages?.[language]) return;
  status.textContent = messages[language][resultStatus];
  status.setAttribute('lang', language);
  status.dir = 'auto';
}

function renderResult(response, result) {
  resultStatus = result.status;
  translateStatus();
  $('#coverage-warning').hidden = !response.beyond_history;
  const recommended = result.status === 'recommended';
  $('#result-values').hidden = !recommended;
  if (recommended) {
    $('#recommended-at').textContent = showTime(result.recommended_dispatch_at);
    $('#estimated-at').textContent = showTime(result.estimated_delivery_at);
    $('#transit-hours').textContent = `${formatNumber(result.estimated_transit_hours, 2)} hours`;
    $('#sample-count').textContent = formatNumber(result.historical_samples);
  }
}

function clearResult() {
  resultStatus = undefined;
  const status = $('#result-status');
  status.removeAttribute('lang');
  status.textContent = 'Run the planner to see the proposed carrier handoff.';
  $('#result-values').hidden = true;
  $('#coverage-warning').hidden = true;
}

function planningSettings() {
  return {
    as_of: $('#as-of').value,
    horizon_days: Number($('#horizon-days').value),
    min_samples: Number($('#min-samples').value),
    language: $('#language').value,
  };
}

async function init() {
  try {
    const catalog = await (await request('/api/dispatch')).json();
    example = catalog.example;
    messages = catalog.messages;
    $('#history-count').textContent = formatNumber(catalog.history_rows);
    $('#history-end').textContent = catalog.last_recorded_receipt.slice(0, 10);
    setOptions($('#origin'), Object.fromEntries(catalog.origins.map(state => [state, state])), 'Choose seller state');
    setOptions($('#destination'), Object.fromEntries(catalog.destinations.map(state => [state, state])), 'Choose customer state');
    setOptions($('#language'), catalog.languages, 'Choose a language');
    $('#language').value = 'en';
    for (const id of ['load-example', 'recommend', 'export-results']) $(`#${id}`).disabled = false;
  } catch (error) {
    $('#history-count').textContent = 'Unavailable';
    $('#history-end').textContent = 'Unavailable';
    $('#setup-error').textContent = error.message;
    $('#setup-error').hidden = false;
  }
}

$('#load-example').addEventListener('click', () => {
  $('#as-of').value = example.as_of;
  $('#ready-at').value = example.order.ready_at;
  $('#order-id').value = example.order.order_id;
  $('#origin').value = example.order.origin;
  $('#destination').value = example.order.destination;
  $('#actual-handoff').textContent = showTime(example.recorded_handoff_at);
  $('#actual-receipt').textContent = showTime(example.recorded_receipt_at);
  $('#historical-record').hidden = false;
  clearResult();
});

$('#dispatch-form').addEventListener('input', event => {
  if (event.target.id === 'language') return;
  clearResult();
  if (['as-of', 'ready-at', 'order-id', 'origin', 'destination'].includes(event.target.id)) {
    $('#historical-record').hidden = true;
  }
});
$('#language').addEventListener('change', translateStatus);

$('#dispatch-form').addEventListener('submit', async event => {
  event.preventDefault();
  const form = event.currentTarget;
  const button = $('#recommend');
  button.disabled = true;
  $('#load-example').disabled = true;
  const fields = form.querySelectorAll('input, select');
  fields.forEach(field => { field.disabled = true; });
  clearResult();
  $('#result-status').textContent = 'Comparing historical dispatch slots.';
  const body = {
    ...planningSettings(),
    order: {
      order_id: $('#order-id').value,
      origin: $('#origin').value,
      destination: $('#destination').value,
      ready_at: $('#ready-at').value,
    },
  };
  try {
    const response = await request('/api/dispatch/recommend', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    });
    const data = await response.json();
    renderResult(data, data.results[0]);
  } catch (error) {
    $('#result-status').textContent = error.message;
  } finally {
    fields.forEach(field => { field.disabled = false; });
    button.disabled = false;
    $('#load-example').disabled = false;
  }
});

$('#dispatch-batch').addEventListener('submit', async event => {
  event.preventDefault();
  const invalid = planningFields.map(id => $(`#${id}`)).find(field => !field.checkValidity());
  if (invalid) {
    $('#batch-status').textContent = 'Check the planning time and settings above.';
    if (invalid.closest('details')) invalid.closest('details').open = true;
    invalid.reportValidity();
    return;
  }
  const button = $('#export-results');
  button.disabled = true;
  $('#batch-status').textContent = 'Preparing the CSV.';
  const form = new FormData();
  for (const [key, value] of Object.entries(planningSettings())) form.set(key, value);
  form.set('file', $('#orders-file').files[0]);
  try {
    const response = await request('/api/dispatch/batch', {method: 'POST', body: form});
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement('a');
    link.href = url;
    link.download = 'dispatch_recommendations.csv';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    const afterCoverage = response.headers.get('X-Planning-After-History') === 'true';
    $('#batch-status').textContent = afterCoverage
      ? 'CSV downloaded. The planning date follows the historical Olist coverage period.'
      : 'Dispatch recommendations downloaded.';
  } catch (error) {
    $('#batch-status').textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

init();
