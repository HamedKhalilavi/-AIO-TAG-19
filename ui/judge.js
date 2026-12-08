'use strict';

const $ = selector => document.querySelector(selector);
const fmt = (n, digits = 1) => n == null ? '—' : Number(n).toLocaleString('en-US', {maximumFractionDigits: digits});
const hours = n => n == null ? '—' : `${fmt(n)} h`;
const percent = n => n == null ? '—' : `${fmt(n * 100)}%`;
let historicalExample;

async function api(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === 'string' ? body.detail : response.statusText);
  }
  return response.json();
}

function post(url, payload) {
  return api(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
}

function toast(message) {
  const element = $('#toast');
  element.textContent = message;
  element.style.display = 'block';
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => {element.style.display = 'none';}, 4500);
}

function showStatus(ready, message) {
  $('#connection-label').textContent = ready ? 'Engine connected' : 'Engine unavailable';
  $('#connection-sub').textContent = message;
  $('.live-card .pulse').classList.toggle('on', ready);
  $('#data-status').textContent = ready ? message : 'Data setup required';
  $('.asof .pulse').classList.toggle('on', ready);
}

function formValues() {
  const form = $('#prediction-form');
  const features = Object.fromEntries([...new FormData(form)].filter(([, value]) => value !== ''));
  if (features.weight_kg != null) {
    features.total_weight_g = Number(features.weight_kg) * 1000;
    delete features.weight_kg;
  }
  return features;
}

function loadHistoricalOrder() {
  if (!historicalExample) return;
  const fields = $('#prediction-form').elements;
  for (const [name, feature] of [
    ['origin_city', 'origin_city'], ['destination_city', 'destination_city'], ['order_time', 'order_time'],
    ['distance_km', 'distance_km'], ['weight_kg', 'total_weight_g'], ['item_count', 'item_count'],
    ['scheduled_duration_hours', 'scheduled_duration_hours'],
  ]) {
    const value = historicalExample[feature];
    fields[name].value = value == null ? '' : name === 'weight_kg' ? value / 1000 : value;
  }
  $('#prediction-output').hidden = true;
}

function renderStates(states) {
  const maxDuration = Math.max(...states.map(state => state.avg_hours), 1);
  $('#segment-list').replaceChildren(...states.map(state => {
    const row = document.createElement('div');
    row.className = 'segment-row';
    const name = document.createElement('span');
    const duration = document.createElement('b');
    const track = document.createElement('div');
    const bar = document.createElement('i');
    name.textContent = state.name;
    duration.textContent = hours(state.avg_hours);
    track.className = 'segment-track';
    bar.style.width = `${100 * state.avg_hours / maxDuration}%`;
    track.append(bar);
    row.append(name, duration, track);
    return row;
  }));
}

function renderHoldout(example) {
  const container = $('#held-out-order');
  container.replaceChildren();
  if (!example) {
    container.textContent = 'Train the model to view an order from the test period.';
    return;
  }
  for (const [label, value] of [
    ['Order ID', example.order_id], ['Placed', example.started_at], ['Received', example.completed_at],
    ['Observed duration', hours(example.actual_hours)], ['Model estimate', hours(example.predicted_hours)],
    ['Absolute error', hours(example.absolute_error_hours)],
  ]) {
    const row = document.createElement('div');
    row.className = 'evidence-row';
    const name = document.createElement('span');
    const detail = document.createElement('b');
    name.textContent = label;
    detail.textContent = value;
    row.append(name, detail);
    container.append(row);
  }
}

async function init() {
  try {
    const [catalog, dashboard, sources] = await Promise.all([api('/api/catalog'), api('/api/dashboard'), api('/api/sources')]);
    const info = catalog.sources[0];
    const performance = dashboard.performance;
    $('#kpi-orders').textContent = fmt(dashboard.orders, 0);
    $('#kpi-avg').textContent = hours(dashboard.mean_hours);
    $('#kpi-late').textContent = percent(dashboard.late_rate);
    $('#kpi-late-sub').textContent = `${fmt(dashboard.late_orders_with_promise, 0)} orders with promised dates`;
    $('#kpi-model').textContent = performance ? 'VALIDATED' : 'NOT TRAINED';
    $('#kpi-model-sub').textContent = performance?.model_name ?? 'Train to activate inference';
    $('#metric-mae').textContent = hours(performance?.metrics.MAE);
    $('#metric-rmse').textContent = hours(performance?.metrics.RMSE);
    $('#metric-r2').textContent = fmt(performance?.metrics.R2, 3);
    $('#metric-name').textContent = performance?.model_name ?? '—';
    const baseline = performance?.baseline_metrics.MAE;
    const improvement = baseline > 0 ? 1 - performance.metrics.MAE / baseline : null;
    $('#performance-note').textContent = performance
      ? `Evaluated on ${fmt(performance.test_rows, 0)} historical test orders. Training median baseline MAE: ${hours(baseline)}.`
      : 'Start training to populate the evaluation metrics.';
    if (improvement != null) {
      $('#performance-note').textContent += improvement >= 0
        ? ` Model MAE is ${percent(improvement)} lower on the same orders.`
        : ` Model MAE is ${percent(Math.abs(improvement))} higher on the same orders.`;
    }
    $('#risk-share').textContent = percent(dashboard.late_rate);
    $('.risk-ring').style.setProperty('--pct', percent(dashboard.late_rate ?? 0));
    $('#risk-count').textContent = fmt(dashboard.late_orders_with_promise, 0);
    $('#risk-note').textContent = 'Late orders arrived after the promised calendar date.';
    renderStates(dashboard.segments);
    renderHoldout(dashboard.holdout_example);
    historicalExample = info.example;
    $('#prediction-output').hidden = true;
    $('#sample-btn').disabled = false;
    $('#predict-btn').disabled = !performance;
    $('#scenario-btn').disabled = !performance;
    $('#dataset-meta').textContent = `${fmt(info.rows, 0)} completed Olist orders`;
    const period = sources.prepared.dataset;
    if (period) $('#dataset-date-range').textContent = `${period.first_order_date} to ${period.last_order_date}`;
    showStatus(true, `${fmt(info.rows, 0)} historical orders`);
  } catch (error) {
    showStatus(false, error.message);
    $('#dataset-meta').textContent = error.message;
    toast(error.message);
  }
}

$('#sample-btn').addEventListener('click', loadHistoricalOrder);
$('#prediction-form').addEventListener('submit', async event => {
  event.preventDefault();
  const button = $('#predict-btn');
  button.disabled = true;
  try {
    const result = await post('/api/predict', {features: formValues()});
    $('#pred-duration').textContent = hours(result.duration_hours);
    $('#pred-eta').textContent = result.eta ? `Estimated receipt · ${new Date(result.eta).toLocaleString()}` : 'Duration estimate';
    $('#pred-range').textContent = `${hours(result.lower_hours)} – ${hours(result.upper_hours)}`;
    $('#pred-risk').textContent = result.delay_risk == null ? 'Promise required' : percent(result.delay_risk);
    $('#pred-model').textContent = result.model;
    $('#pred-coverage').textContent = percent(result.confidence.supplied_feature_fraction);
    $('#pred-factors').replaceChildren(...result.factors.map(factor => {
      const chip = document.createElement('span');
      chip.className = 'factor-chip';
      chip.textContent = `${factor.feature.replaceAll('_', ' ')} · ${hours(factor.difference_hours)}`;
      return chip;
    }));
    $('#pred-warnings').textContent = result.warnings.join(' · ');
    $('#prediction-output').hidden = false;
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
  }
});

$('#scenario-feature').addEventListener('change', updateScenarioField);
function updateScenarioField() {
  const input = $('#scenario-value');
  const key = $('#scenario-feature').value;
  input.min = key === 'item_count' ? '1' : '0';
  input.max = key === 'order_hour' ? '23' : '';
  input.step = ['order_hour', 'item_count'].includes(key) ? '1' : 'any';
  input.value = '';
}

$('#scenario-btn').addEventListener('click', async () => {
  const input = $('#scenario-value');
  const form = $('#prediction-form');
  if (!form.reportValidity() || !input.reportValidity()) return;
  const features = formValues();
  const key = $('#scenario-feature').value;
  const value = input.valueAsNumber;
  const changes = key === 'order_hour'
    ? {order_time: `${features.order_time.slice(0, 11)}${String(value).padStart(2, '0')}${features.order_time.slice(13)}`}
    : {[key]: key === 'total_weight_g' ? value * 1000 : value};
  const button = $('#scenario-btn');
  button.disabled = true;
  try {
    const {baseline, scenarios} = await post('/api/scenarios', {features, scenarios: [{changes}]});
    $('#scenario-result').textContent = `Current estimate ${hours(baseline.duration_hours)} · What-if estimate ${hours(scenarios[0].duration_hours)}`;
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
  }
});

$('#train-btn').addEventListener('click', async () => {
  const button = $('#train-btn');
  button.disabled = true;
  const status = $('#train-status');
  try {
    let job = await api('/api/train', {method: 'POST'});
    status.hidden = false;
    while (job.status === 'running') {
      status.textContent = job.message;
      await new Promise(resolve => setTimeout(resolve, 3000));
      job = await api('/api/training');
    }
    status.textContent = job.message;
    if (job.status === 'complete') await init();
    else toast(job.message);
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
  }
});

updateScenarioField();
init();
