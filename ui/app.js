'use strict';

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const state = {source: 'olist', unit: 'days', catalog: null, dashboard: null, intelligence: null, prediction: null, requestId: 0, polling: null,geo: null};
const names = {distance_km:'Route distance', scheduled_duration_hours:'Promised duration', total_weight_g:'Shipment weight',
  origin_city:'Origin city', origin_state:'Origin state', destination_city:'Destination city', destination_state:'Destination state',
  destination_country:'Destination country', origin_latitude:'Origin latitude', origin_longitude:'Origin longitude',
  destination_latitude:'Destination latitude', destination_longitude:'Destination longitude', destination_x:'Destination location X',
  destination_y:'Destination location Y', order_month:'Order month', order_hour:'Order hour', order_day_of_week:'Day of week',
  order_is_weekend:'Weekend order', item_count:'Order size', product_count:'Product variety', seller_count:'Seller count',
  total_price:'Order value', total_freight:'Freight cost', max_volume_cm3:'Package volume', product_category:'Product category',
  shipping_mode:'Shipping method', payment_type:'Payment type', customer_segment:'Customer segment', market:'Market',
  region_id:'Delivery region', aoi_type:'Area type', coordinate_system:'Location format'};
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (n, digits = 1) => n == null || !Number.isFinite(Number(n)) ? '—' : Number(n).toLocaleString('en-US',{maximumFractionDigits:digits, minimumFractionDigits:digits});
const count = n => Number(n || 0).toLocaleString('en-US');
const duration = (hours, digits = 1) => hours == null ? '—' : `${fmt(hours / (state.unit === 'days' ? 24 : 1), digits)} ${state.unit === 'days' ? 'days' : 'h'}`;
const unitValue = h => h / (state.unit === 'days' ? 24 : 1);
const title = s => String(s).replace(/_/g,' ').replace(/\b\p{L}/gu,c=>c.toUpperCase());
const icon = name => `<svg aria-hidden="true"><use href="#i-${name}"/></svg>`;

async function api(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let detail;
    try {const body = await response.json(); detail = body.detail;} catch {detail = response.statusText;}
    throw new Error(typeof detail === 'string' ? detail : `Request failed (${response.status}). Check the supplied values.`);
  }
  return response.json();
}
function toast(message) {
  $('#toast').textContent = message;
  $('#toast').hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(()=>$('#toast').hidden = true,5500);
}
function globalError(error) {$('#global-error').textContent=error.message; $('#global-error').hidden=false;}
function download(blob, filename) {
  const url = URL.createObjectURL(blob), link = document.createElement('a');
  link.href=url;link.download=filename;link.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
}
function sourceInfo() {return state.catalog.sources.find(s=>s.id===state.source);}

async function init() {
  try {
    state.catalog = await api('/api/catalog');
    if (!state.catalog.sources.length) throw new Error('No prepared delivery datasets found. Run python main.py prepare.');
    if (!state.catalog.sources.some(s=>s.id===state.source)) state.source = state.catalog.sources[0].id;
    $('#dataset-select').innerHTML=state.catalog.sources.map(s=>`<option value="${esc(s.id)}">${esc(s.name)}</option>`).join('');
    $('#dataset-select').value=state.source;
    updateSystemStatus();
    await loadSource();
    if(state.catalog.job.status==='running') pollTraining();
  } catch(error) {globalError(error);$('#system-status').textContent='Setup required';}
}
function updateSystemStatus() {
  const ready = state.catalog?.ready;
  $('#system-status').textContent=ready?'System Ready':'Ready to train';
  $('#status-dot').classList.toggle('ready',Boolean(ready));
}
async function loadSource() {
  const id=++state.requestId;
  $('#global-error').hidden=true;
  state.prediction=null;$('#download-estimate').disabled=true;
  $('#prediction-value').textContent='—';
  $('#prediction-hours').textContent='Preparing this dataset’s estimate…';
  $('#prediction-range').textContent='';$('#prediction-factors').innerHTML='';
  $('#prediction-note').textContent='Loading the selected dataset and model.';
  $('#risk-value').textContent='—';$('#confidence-value').textContent='—';$('#eta-value').textContent='';
  $('#predict-button').disabled=true;
  const info=sourceInfo();
  $('#target-label').textContent=info.target_label;
  configureForm(info);
  $('#export-predictions').href=`/api/export/predictions?source=${encodeURIComponent(state.source)}`;
  $('#download-template').href=`/api/template?source=${encodeURIComponent(state.source)}`;
  $('#batch-status').textContent='Use the selected dataset’s template to get started.';
  try {
    const result=await api(`/api/dashboard?source=${encodeURIComponent(state.source)}`);
    if(id!==state.requestId)return;
    state.dashboard=result;state.intelligence=null;renderDashboard();
    configureScenarios();
    $('#predict-button').disabled=!result.performance;
    if(result.performance) {await Promise.all([predict(true,id),loadIntelligence(id)]);}
    else renderNoPrediction();
  }catch(error){if(id===state.requestId)globalError(error);}
}
function populate(select, values, selected) {
  select.innerHTML=values.length?values.map(s=>`<option value="${esc(s)}">${esc(title(s))}</option>`).join(''):'<option value="">Not recorded in this dataset</option>';
  select.disabled=!values.length;
  if(values.includes(String(selected)))select.value=selected;
}
function configureForm(info) {
  const example=info.example;
  populate($('#origin'),info.options.origin_city,example.origin_city);
  populate($('#destination'),info.options.destination_city,example.destination_city);
  populate($('#shipping'),info.options.shipping_mode,example.shipping_mode);
  populate($('#region'),info.options.region_id||[],example.region_id);
  $('#region-field').hidden=info.id!=='lade';$('#region').disabled=info.id!=='lade';
  for(const axis of ['x','y']){
    $(`#location-${axis}-field`).hidden=info.id!=='lade';
    $(`#location-${axis}`).disabled=info.id!=='lade';
    $(`#location-${axis}`).value=example[`destination_${axis}`]??'';
  }
  for(const [field,feature] of [['weight','total_weight_g'],['distance','distance_km'],['scheduled','scheduled_duration_hours'],['items','item_count']]){
    const available=info.available_features.includes(feature);
    $(`#${field}-field`).hidden=!available;
    $(`#${field}`).disabled=!available;
    $(`#${field}`).value=example[feature]!=null?Number(example[feature]/(field==='weight'?1000:1)).toFixed(field==='items'?0:2):'';
  }
  const now=new Date();
  const local=new Date(now.getTime()-now.getTimezoneOffset()*60000).toISOString().slice(0,16);
  $('#order-time').value=local;
  $('.advanced-fields').open=false;
  $('#form-error').hidden=true;
}
function formValues() {
  const data=Object.fromEntries(new FormData($('#prediction-form')));
  const values={};
  for(const [key,value] of Object.entries(data))if(value!=='')values[key]=value;
  if(values.weight_kg!=null){values.total_weight_g=Number(values.weight_kg)*1000;delete values.weight_kg;}
  // Only visible, explicitly supplied features are sent. Missing attributes are
  // handled by fitted preprocessing, not copied from a different historical row.
  return values;
}
async function predict(sample=false,id=state.requestId) {
  const button=$('#predict-button');button.disabled=true;
  $('.button-spinner',button).hidden=false;
  $('#form-error').hidden=true;
  const source=state.source;
  try {
    const result=await api('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source,features:formValues()})});
    if(id!==state.requestId||source!==state.source)return;
    state.prediction={...result,sample,inputs:formValues()};renderPrediction();
    if(!sample)toast('Delivery estimate updated.');
  }catch(error){if(id===state.requestId){$('#form-error').textContent=error.message;$('#form-error').hidden=false;renderNoPrediction();}}
  finally{if(id===state.requestId){button.disabled=!state.dashboard?.performance;$('.button-spinner',button).hidden=true;}}
}
function renderNoPrediction() {
  $('#result-title').textContent='Predicted Delivery Time';$('#prediction-value').textContent='—';
  $('#risk-value').textContent='—';$('#confidence-value').textContent='—';$('#eta-value').textContent='';
  $('#prediction-hours').textContent='Train a model to estimate this order';
  $('#prediction-range').textContent='Start training in Model Performance below.';
  $('#prediction-factors').innerHTML='<li>No model results yet.</li>';
  $('#download-estimate').disabled=true;
}
function renderPrediction() {
  const p=state.prediction;if(!p)return;
  $('#result-title').textContent=p.sample?'Example Order Estimate':'Predicted Delivery Time';
  $('#prediction-value').textContent=duration(p.duration_hours);
  $('#prediction-hours').textContent=state.unit==='days'?`≈ ${fmt(p.duration_hours,0)} hours`:`≈ ${fmt(p.duration_hours/24,2)} days`;
  $('#risk-value').textContent=p.delay_risk==null?'Not available':`${fmt(p.delay_risk*100)}%`;
  $('#risk-value').classList.toggle('elevated-risk',p.delay_risk!=null&&p.delay_risk>=.5);
  $('#risk-value').title=p.delay_risk==null?'This dataset has no recorded promise for a late-delivery classifier.':'Calibrated probability of exceeding the source’s recorded promise.';
  $('#confidence-value').textContent=`${fmt(p.test_band_coverage*100)}%`;
  $('#confidence-value').title='Measured held-out coverage of the empirical validation error band, not a probability that this estimate is correct.';
  $('#eta-value').textContent=p.eta?`Estimated completion: ${new Date(p.eta).toLocaleString('en-US',{dateStyle:'medium',timeStyle:'short'})}`:'';
  $('#prediction-range').textContent=`Validation error band: ${duration(p.lower_hours)} – ${duration(p.upper_hours)}. Historical test coverage ${fmt(p.test_band_coverage*100,1)}%.`;
  $('#prediction-range').title=p.band_label;
  $('#prediction-factors').innerHTML=p.factors.length?p.factors.map(f=>`<li>${icon('check')}<span>${esc(names[f.feature]||title(f.feature))} <span class="factor-difference">(${f.difference_hours>=0?'+':'−'}${esc(duration(Math.abs(f.difference_hours),2))})</span></span></li>`).join(''):'<li>The fitted model uses typical historical delivery duration.</li>';
  let note=p.predicted_delay_hours!=null?`Estimate is ${duration(Math.abs(p.predicted_delay_hours))} ${p.predicted_delay_hours>0?'longer':'shorter'} than the supplied promise. `:'';
  note+=p.missing_features.length?`${p.missing_features.length} unspecified fields use training medians or typical values. `:'';
  if(p.warnings.length)note+=p.warnings.join(' ');
  if(!note)note='Estimate uses historical shipping patterns. Feature differences describe model behavior, not causal effects.';
  $('#prediction-note').textContent=note;
  $('#download-estimate').disabled=false;
}
function renderDashboard() {
  const d=state.dashboard;if(!d)return;
  const p=d.performance;
  $('#stat-duration').textContent=duration(d.mean_hours);
  $('#stat-orders').textContent=`${count(d.orders)} historical orders`;
  $('#stat-r2').textContent=p?fmt(p.metrics.R2,3):'—';
  $('#stat-mae').textContent=p?duration(p.metrics.MAE):'—';
  $('#stat-rmse').textContent=p?duration(p.metrics.RMSE):'—';
  $('#perf-mae').textContent=p?duration(p.metrics.MAE):'—';
  $('#perf-rmse').textContent=p?duration(p.metrics.RMSE):'—';
  $('#perf-r2').textContent=p?fmt(p.metrics.R2,3):'—';
  $('#active-model').textContent=p?`${p.model_name} · ${count(p.test_rows)} test orders`:'No model trained yet';
  $('#train-button').innerHTML=`${icon('refresh')}${p?'Retrain models':'Train models'}`;
  $('#trend-note').textContent=p?'Monthly means · held-out test period':'Train models to compare actual and predicted delivery times';
  drawTrend(d.trend);
  drawBars($('#importance-chart'),p?.importance?.slice(0,5).map(r=>({label:names[r.feature]||title(r.feature),value:r.mae_increase_hours,display:duration(r.mae_increase_hours,2)}))||[]);
  const rate=d.late_rate;
  $('#delay-value').textContent=rate==null?'n/a':`${fmt(rate*100)}%`;
  $('#delay-caption').innerHTML=rate==null?'No delivery<br>promise recorded':'Delayed<br>orders';
  $('#delay-donut').style.background=rate==null?'conic-gradient(#d6e9e1 0 100%)':`conic-gradient(#24a6b0 0 ${100-rate*100}%,#e5bb35 ${100-rate*100}% 100%)`;
  $('.donut-legend').hidden=rate==null;
  $('#delay-note').textContent=rate==null?'Delay cannot be measured without a promised delivery time.':`Among ${count(d.late_orders_with_promise)} orders with a recorded promise.`;
  $('#segment-heading').textContent=d.segment_by==='shipping_mode'?'By Shipping Method':d.segment_by==='destination_city'?'By Destination':'By Destination State';
  const segments=d.segments.slice(0,5),max=Math.max(...segments.map(s=>s.avg_hours),1);
  $('#segment-list').innerHTML=segments.map(s=>`<div class="segment-row" title="${esc(count(s.orders))} historical orders${s.late_rate==null?'':` · ${fmt(s.late_rate*100)}% late`}"><div><span class="segment-label">${esc(title(s.name))}</span><strong>${esc(duration(s.avg_hours))}</strong></div><div class="segment-track"><span style="width:${s.avg_hours/max*100}%"></span></div></div>`).join('')||'<p class="micro-copy">No comparable groups.</p>';
  drawScatter(d.scatter);
  const total=d.error_distribution.reduce((sum,r)=>sum+r.count,0);
  drawBars($('#error-chart'),d.error_distribution.map(r=>({label:r.label,value:r.count,display:`${fmt(r.count/(total||1)*100,0)}%`})), 'Train models to measure prediction error.');
  renderPrediction();
  if(state.intelligence)renderIntelligence();
  $('#export-report').setAttribute('aria-disabled',String(!p));
}
function drawBars(container,rows,empty='No measurable feature importance yet.') {
  const max=Math.max(...rows.map(r=>r.value),0);
  if(!rows.length||max===0){container.innerHTML=`<p class="micro-copy">${esc(empty)}</p>`;return;}
  container.innerHTML=rows.map(r=>`<div class="bar-row" title="${esc(r.label)}: ${esc(r.display)}"><span class="bar-name">${esc(r.label)}</span><div class="bar-track"><div class="bar-fill" style="width:${Math.max(1,r.value/max*100)}%"></div></div><span class="bar-value">${esc(r.display)}</span></div>`).join('');
}
function chartSvg(content,width,height,label){return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(label)}">${content}</svg>`;}
function drawTrend(rows) {
  if(!rows.length){$('#trend-chart').innerHTML='<div class="chart-empty">Train models to explore delivery trends.</div>';return;}
  const w=520,h=220,left=44,right=12,top=12,bottom=34;
  const max=Math.max(...rows.flatMap(r=>[unitValue(r.actual),unitValue(r.predicted)]))*1.18||1;
  const x=i=>left+(rows.length===1?(w-left-right)/2:i*(w-left-right)/(rows.length-1));
  const y=v=>h-bottom-v/max*(h-top-bottom);
  let content='<defs><linearGradient id="trend-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#69cdb9" stop-opacity=".23"/><stop offset="100%" stop-color="#69cdb9" stop-opacity=".02"/></linearGradient></defs>';
  for(let i=0;i<=4;i++){const v=max*i/4,yy=y(v);content+=`<line class="chart-grid" x1="${left}" x2="${w-right}" y1="${yy}" y2="${yy}"/><text class="axis-text" x="${left-10}" y="${yy+3}" text-anchor="end">${fmt(v,max<4?1:0)}</text>`;}
  const line=key=>rows.map((r,i)=>`${i?'L':'M'}${x(i)},${y(unitValue(r[key]))}`).join(' ');
  content+=`<path d="${line('actual')} L${x(rows.length-1)},${h-bottom} L${x(0)},${h-bottom}Z" fill="url(#trend-fill)" stroke="none"/><path class="chart-line" d="${line('actual')}"/><path class="chart-line predicted" d="${line('predicted')}"/>`;
  rows.forEach((r,i)=>{const month=new Date(2024,r.month-1,1).toLocaleString('en-US',{month:'short'});content+=`<line class="chart-grid" x1="${x(i)}" x2="${x(i)}" y1="${top}" y2="${h-bottom}" opacity=".5"/><circle class="chart-point" cx="${x(i)}" cy="${y(unitValue(r.actual))}" r="4" data-tip="${esc(`${month} · ${count(r.orders)} test orders\nActual: ${duration(r.actual)}\nPredicted: ${duration(r.predicted)}`)}"/><text class="axis-text" x="${x(i)}" y="${h-13}" text-anchor="middle">${month}</text>`;});
  content+=`<text class="axis-text" transform="translate(11 ${h/2}) rotate(-90)" text-anchor="middle">Duration (${state.unit})</text>`;
  $('#trend-chart').innerHTML=chartSvg(content,w,h,'Monthly actual and predicted duration in '+state.unit);
}
function drawScatter(rows) {
  if(!rows.length){$('#scatter-chart').innerHTML='<div class="chart-empty">Awaiting evaluation</div>';return;}
  const w=280,h=210,l=40,r=10,t=15,b=36,max=Math.max(...rows.flatMap(p=>[unitValue(p.actual),unitValue(p.predicted)]))*1.04||1;
  const x=v=>l+v/max*(w-l-r),y=v=>h-b-v/max*(h-t-b);
  let content='';
  for(let i=0;i<=4;i++){const v=max*i/4;content+=`<line class="chart-grid" x1="${l}" x2="${w-r}" y1="${y(v)}" y2="${y(v)}"/><line class="chart-grid" x1="${x(v)}" x2="${x(v)}" y1="${t}" y2="${h-b}"/><text class="axis-text" x="${x(v)}" y="${h-b+16}" text-anchor="middle">${fmt(v,0)}</text><text class="axis-text" x="${l-8}" y="${y(v)+3}" text-anchor="end">${fmt(v,0)}</text>`;}
  content+=`<path class="chart-line predicted" d="M${x(0)},${y(0)} L${x(max)},${y(max)}"/>`;
  rows.forEach(p=>content+=`<circle class="scatter-point" cx="${x(unitValue(p.actual))}" cy="${y(unitValue(p.predicted))}" r="2.5" data-tip="${esc(`Actual: ${duration(p.actual)}\nPredicted: ${duration(p.predicted)}`)}"/>`);
  content+=`<text class="axis-text" x="${(w+l)/2}" y="${h-2}" text-anchor="middle">Actual (${state.unit})</text><text class="axis-text" transform="translate(11 ${(h-b+t)/2}) rotate(-90)" text-anchor="middle">Predicted (${state.unit})</text>`;
  $('#scatter-chart').innerHTML=chartSvg(content,w,h,'Actual versus predicted delivery duration for a sample of held-out orders');
}
async function showAbout() {
  $('#about-dialog').showModal();$('#about-content').textContent='Loading data sources…';
  try{
    const data=await api('/api/sources'),r=data.prepared;
    $('#about-content').innerHTML=`<h3>Built for the full delivery journey</h3><p>Order data → feature engineering → regression → delivery-time prediction. Each source has its own model and target definition.</p><div class="source-entry"><strong>${count(r.rows)} unified records · ${count(r.duplicate_rows_removed)} duplicates removed</strong><p>Pickup-only records remain in the unified dataset but are excluded from delivery model training.</p></div><h3>Training datasets</h3>${state.catalog.sources.map(s=>`<div class="source-entry"><strong>${esc(s.name)} · ${count(s.rows)} records</strong><p>${esc(s.target_label)}</p></div>`).join('')}<h3>Evaluation & limitations</h3><p>Models are chosen using temporal validation. Both validation and the final test period exclude training orders whose delivery outcome was not yet known at the split. All encoders and imputers are fitted on training inputs.</p><p>Feature importance is measured by increased validation MAE after shuffling a feature. It shows association, not causation. Weather and traffic are not recorded. LaDe omits the year, so its evaluation orders dates by month and day and does not invent a weekday.</p><p>Prediction bands use the 90th percentile of absolute validation errors. Reported test coverage is measured separately and may be below 90%. DataCo's reported shipping duration is not verified time to customer receipt.</p><h3>Additional sources you provided</h3>${data.external.map(s=>`<div class="source-entry"><strong>${esc(s.name)} · ${esc(s.status)}</strong><p>${esc(s.reason)}</p><a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">View source ↗</a></div>`).join('')}<p class="micro-copy">The application runs locally. Batch uploads are processed in memory and are not added to the training dataset.</p>`;
  }catch(error){$('#about-content').textContent=error.message;}
}
function showModel() {
  const p=state.dashboard?.performance;$('#model-dialog').showModal();
  if(!p){$('#model-content').innerHTML='<p>No saved model yet. Use Train models to run the complete training and evaluation pipeline.</p>';return;}
  const baseline=p.baseline_metrics.MAE,improvement=baseline>0?(1-p.metrics.MAE/baseline)*100:0;
  $('#model-content').innerHTML=`<h3>${esc(p.name)}</h3><p>${esc(p.target_label)}. Selected model: <strong>${esc(p.model_name)}</strong>.</p><table><thead><tr><th>Temporal validation</th><th>MAE (hours)</th><th>RMSE (hours)</th><th>R²</th></tr></thead><tbody>${p.validation.map(r=>`<tr class="${r.model===p.model?'selected-model':''}"><td>${esc(r.name)}</td><td>${fmt(r.MAE,2)}</td><td>${fmt(r.RMSE,2)}</td><td>${fmt(r.R2,3)}</td></tr>`).join('')}</tbody></table><h3>Unseen test-period performance</h3><p>MAE ${duration(p.metrics.MAE)} · RMSE ${duration(p.metrics.RMSE)} · R² ${fmt(p.metrics.R2,3)}.</p><p>Median baseline MAE: ${duration(baseline)}. Selected model MAE is ${fmt(Math.abs(improvement))}% ${improvement>=0?'lower':'higher'} than this baseline.</p><div class="model-note"><p>${count(p.train_rows_available)} available training orders · ${count(p.fit_rows)} used in final fitting · ${count(p.validation_rows)} validation orders · ${count(p.test_rows)} held-out test orders.</p><p>${count(p.validation_purged)} orders were purged at the inner validation boundary because their delivery outcome was not known before validation started.</p><p>Validation error band: ±${duration(p.error_band_hours)}. Measured test coverage: ${fmt(p.test_band_coverage*100)}%. This is an empirical error band, not guaranteed arrival.</p></div><p class="micro-copy">Model selected by validation MAE, never by test scores. Trained ${esc(new Date(state.dashboard.trained_at).toLocaleString())}.</p>`;
  if(p.risk_metrics){const r=p.risk_metrics;$('#model-content').insertAdjacentHTML('beforeend',`<h3>Calibrated delay-risk model</h3><p>Test ROC AUC: ${fmt(r.roc_auc,3)} · Brier score: ${fmt(r.brier_score,3)} (lower is better).</p><p>Calibrated on ${count(r.calibration_rows)} temporal-validation orders with a frozen base classifier. Mean test predicted risk ${fmt(r.mean_predicted_risk*100)}%; observed late share ${fmt(r.observed_late_rate*100)}%.</p>`);}
}
async function startTraining() {
  $('#train-button').disabled=true;
  try{await api('/api/train',{method:'POST'});toast('Training started. You can keep using the current model.');pollTraining();}
  catch(error){toast(error.message);$('#train-button').disabled=false;}
}
function pollTraining() {
  if(state.polling)return;
  const check=async()=>{
    try{
      const job=await api('/api/training');$('#training-progress').hidden=false;$('#training-message').textContent=job.message;
      if(job.status==='running'){state.polling=setTimeout(check,2000);return;}
      state.polling=null;$('#train-button').disabled=false;$('#training-progress').hidden=true;
      if(job.status==='complete'){toast('Training complete. Dashboard updated.');await init();}
      else if(job.status==='failed')toast(`Training failed: ${job.message}`);
    }catch(error){state.polling=null;$('#train-button').disabled=false;toast(error.message);}
  };
  state.polling=setTimeout(check,300);
}
async function uploadBatch(file) {
  if(!file)return;
  if(file.size>5*1024*1024){toast('Choose a CSV smaller than 5 MB.');return;}
  $('#batch-status').textContent=`Predicting orders in ${file.name}…`;$('#batch-file').disabled=true;
  const form=new FormData();form.append('file',file);
  try{
    const response=await fetch(`/api/predict/batch?source=${encodeURIComponent(state.source)}`,{method:'POST',body:form});
    if(!response.ok){const error=await response.json();throw new Error(error.detail||'Batch prediction failed');}
    download(await response.blob(),'shipping_predictions.csv');
    $('#batch-status').textContent='Done. Your CSV includes predictions, error bands, and missing-feature counts.';
    toast('Batch predictions downloaded.');
  }catch(error){$('#batch-status').textContent=error.message;toast(error.message);}
  finally{$('#batch-file').disabled=false;$('#batch-file').value='';}
}

async function loadIntelligence(id=state.requestId){
  try{
    const result=await api(`/api/intelligence?source=${encodeURIComponent(state.source)}`);
    if(id!==state.requestId)return;
    state.intelligence=result;
    if(!state.geo)state.geo=await api('/static/brazil.geojson');
    renderIntelligence();
  }catch(error){if(id===state.requestId)$('#heatmap-note').textContent=error.message;}
}
function simpleTable(headers,rows){return `<table class="data-table"><thead><tr>${headers.map(h=>`<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table>`;}
function renderIntelligence(){
  const d=state.intelligence;if(!d)return;
  $('#residual-bias').textContent=`${d.residuals.bias_hours>=0?'+':'−'}${duration(Math.abs(d.residuals.bias_hours))}`;
  $('#residual-p90').textContent=duration(d.residuals.p90_absolute_error_hours);
  $('#residual-under').textContent=`${fmt(d.residuals.underestimate_fraction*100)}%`;
  $('#residual-export').href=`/api/export/predictions?source=${encodeURIComponent(state.source)}`;
  $('#residual-table').innerHTML=simpleTable(['Order','Actual','Predicted','Error'],d.residuals.largest_errors.map(r=>[`<span class="order-id" title="${esc(r.order_id)}">${esc(r.order_id.slice(0,12))}</span>`,esc(duration(r.actual_hours)),esc(duration(r.predicted_hours)),`${r.residual_hours>=0?'+':'−'}${esc(duration(Math.abs(r.residual_hours)))}`]));
  drawResiduals(d.residuals.points);
  drawHeatmap(d.heatmap);
  $('#carrier-note').textContent=d.carriers.note;
  $('#carrier-table').innerHTML=d.carriers.available?simpleTable(['Carrier','Orders','Avg duration','Late','Test MAE'],d.carriers.rows.map(r=>[esc(r.name),count(r.orders),esc(duration(r.mean_hours)),r.late_rate==null?'n/a':`${fmt(r.late_rate*100)}%`,r.test_mae_hours==null?'n/a':esc(duration(r.test_mae_hours))])):'<div class="inline-empty">Company names are missing from the source data. Import a mapping of real carriers to enable company-level comparisons.</div>';
  $('#service-table').innerHTML=d.shipping_services.length?`<h3 class="services-title">Recorded shipping services</h3>${simpleTable(['Service','Orders','Avg duration','Late'],d.shipping_services.map(r=>[esc(r.name),count(r.orders),esc(duration(r.mean_hours)),r.late_rate==null?'n/a':`${fmt(r.late_rate*100)}%`]))}`:'';
}
function drawHeatmap(heatmap){
  $('#heatmap-note').textContent=heatmap.note;
  $('.heatmap-legend').hidden=!heatmap.available;
  $('#heatmap-source').textContent=heatmap.available?'Brazil · Olist':'Data unavailable';
  if(!heatmap.available){$('#heatmap-chart').innerHTML='<div class="chart-empty">Geographic delay data is not available for this source.<br>Select Olist to explore the delay heatmap.</div>';return;}
  const w=440,h=275,x=lon=>30+(lon+75)/42*370,y=lat=>15+(7-lat)/43*245;
  const shape=state.geo?.geometry;
  const polygons=shape?.type==='Polygon'?[shape.coordinates]:shape?.coordinates||[];
  const path=polygons.flatMap(p=>p.map(ring=>ring.map((p,i)=>`${i?'L':'M'}${x(p[0])},${y(p[1])}`).join(' ')+'Z')).join(' ');
  let content=`<defs><clipPath id="brazil-clip"><path d="${path}"/></clipPath></defs><path d="${path}" fill="#e7f5ed" stroke="#a8d4c6" stroke-width="1"/>`;
  for(const c of heatmap.cells){const scale=Math.min(c.late_rate/.2,1);const red=Math.round(62+178*scale),green=Math.round(172+9*scale),blue=Math.round(163-110*scale);content+=`<rect x="${x(c.lon-1)}" y="${y(c.lat+1)}" width="${x(c.lon+1)-x(c.lon-1)}" height="${y(c.lat-1)-y(c.lat+1)}" fill="rgb(${red},${green},${blue})" opacity=".85" clip-path="url(#brazil-clip)" stroke="#ffffff88" stroke-width=".3" data-tip="${esc(`${fmt(c.late_rate*100)}% late · ${count(c.orders)} orders\nNear ${c.lat}° latitude, ${c.lon}° longitude\nMean duration: ${duration(c.mean_hours)}`)}"/>`;}
  content+=`<text class="axis-text" x="48" y="251">Brazil</text><text class="axis-text" x="48" y="265">2° bins · ≥20 orders per cell</text>`;
  $('#heatmap-chart').innerHTML=chartSvg(content,w,h,'Geographic heatmap of observed late delivery rates in Brazil');
}
function drawResiduals(points){
  const w=490,h=245,l=48,r=14,t=15,b=36,maxX=Math.max(...points.map(p=>unitValue(p.predicted)))*1.05||1,maxY=Math.max(...points.map(p=>Math.abs(unitValue(p.residual))))*1.07||1;
  const x=v=>l+v/maxX*(w-l-r),y=v=>t+(maxY-v)/(2*maxY)*(h-t-b);
  let content='';
  for(let i=0;i<=4;i++){const v=-maxY+i*maxY/2;content+=`<line class="chart-grid" x1="${l}" x2="${w-r}" y1="${y(v)}" y2="${y(v)}"/><text class="axis-text" x="${l-9}" y="${y(v)+3}" text-anchor="end">${fmt(v,0)}</text>`;const xx=maxX*i/4;content+=`<text class="axis-text" x="${x(xx)}" y="${h-b+15}" text-anchor="middle">${fmt(xx,0)}</text>`;}
  content+=`<line x1="${l}" x2="${w-r}" y1="${y(0)}" y2="${y(0)}" stroke="#5caaa2" stroke-dasharray="5 4"/>`;
  for(const p of points)content+=`<circle class="scatter-point" cx="${x(unitValue(p.predicted))}" cy="${y(unitValue(p.residual))}" r="2.7" data-tip="${esc(`Predicted: ${duration(p.predicted)}\nResidual: ${duration(p.residual)}`)}"/>`;
  content+=`<text class="axis-text" x="${(w+l)/2}" y="${h-1}" text-anchor="middle">Predicted duration (${state.unit})</text><text class="axis-text" transform="translate(13 ${h/2}) rotate(-90)" text-anchor="middle">Residual (${state.unit})</text>`;
  $('#residual-chart').innerHTML=chartSvg(content,w,h,'Signed residuals versus predicted delivery duration');
}
function configureScenarios(){
  const features=sourceInfo().available_features,choices=[['order_hour','Dispatch hour']];
  if(features.includes('distance_km'))choices.push(['distance_km','Route distance (km)']);
  if(features.includes('total_weight_g'))choices.push(['total_weight_g','Shipment weight (kg)']);
  if(features.includes('item_count'))choices.push(['item_count','Number of items']);
  if(features.includes('scheduled_duration_hours'))choices.push(['scheduled_duration_hours','Promised duration (hours)']);
  $('#scenario-feature').innerHTML=choices.map(([v,l])=>`<option value="${v}">${l}</option>`).join('');
  updateScenarioInput();
  $('#scenario-results').innerHTML='<p class="micro-copy">Uses the current order details in the prediction form above.</p>';
  $('#recommend-results').innerHTML='';$('#recommend-note').textContent='Recommendations show predicted duration and delay risk. Shipping cost is not recorded.';
}
function updateScenarioInput(){
  const key=$('#scenario-feature').value,input=$('#scenario-value');
  input.min=key==='item_count'?'1':'0';input.max=key==='order_hour'?'23':key==='scheduled_duration_hours'?'24000':'100000';input.step=key==='order_hour'||key==='item_count'?'1':'0.1';
  input.value=key==='order_hour'?'18':key==='distance_km'?'1500':key==='total_weight_g'?'5':key==='item_count'?'3':'72';
  $('#scenario-value-label').textContent=key==='order_hour'?'Alternative hour (0–23)':key==='total_weight_g'?'Alternative weight (kg)':'Alternative value';
}
async function compareScenario(){
  const source=state.source,id=state.requestId,button=$('#scenario-button');
  const key=$('#scenario-feature').value,value=Number($('#scenario-value').value);
  if(!$('#scenario-value').checkValidity()||!$('#scenario-value').value){$('#scenario-value').reportValidity();return;}
  const features=formValues(),changes={};
  if(key==='order_hour'){const date=features.order_time;if(!date){toast('Enter an order time first.');return;}changes.order_time=`${date.slice(0,11)}${String(value).padStart(2,'0')}:00`;}
  else changes[key]=key==='total_weight_g'?value*1000:value;
  button.disabled=true;
  try{
    const data=await api('/api/scenarios',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source,features,scenarios:[{label:names[key]||title(key),changes}]})});
    if(id!==state.requestId)return;
    const alt=data.scenarios[0],base=data.baseline;
    $('#scenario-results').innerHTML=`<div><span>Current order</span><strong>${esc(duration(base.duration_hours))}</strong><small>${base.delay_risk==null?'No risk label':`${fmt(base.delay_risk*100)}% delay risk`}</small></div><span class="scenario-arrow">→</span><div><span>What-if estimate</span><strong>${esc(duration(alt.duration_hours))}</strong><small>${alt.delay_risk==null?'No risk label':`${fmt(alt.delay_risk*100)}% delay risk`}</small></div><p class="scenario-delta">${alt.difference_hours>=0?'+':'−'}${esc(duration(Math.abs(alt.difference_hours),2))} estimated difference</p>`;
  }catch(error){toast(error.message);}finally{button.disabled=false;}
}
async function recommend(){
  const id=state.requestId,button=$('#recommend-button');button.disabled=true;
  try{
    const data=await api('/api/recommend',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source:state.source,features:formValues()})});
    if(id!==state.requestId)return;
    $('#recommend-note').textContent=data.note;
    $('#recommend-results').innerHTML=data.available?simpleTable(['Method','Estimated duration','Delay risk'],data.options.map((r,i)=>[`${esc(r.method)} ${i===0?'<span class="recommend-badge">Fastest estimate</span>':''}`,esc(duration(r.duration_hours)),r.delay_risk==null?'n/a':`${fmt(r.delay_risk*100)}%`])):'<div class="inline-empty">Alternative shipping methods are not recorded for this source. Select DataCo to compare its four shipping services.</div>';
  }catch(error){toast(error.message);}finally{button.disabled=false;}
}
async function importCarriers(file){
  if(!file)return;const form=new FormData();form.append('file',file);$('#carrier-file').disabled=true;
  try{const result=await api('/api/carriers',{method:'POST',body:form});toast(`Matched ${count(result.matched_rows)} carrier mappings.`);await loadIntelligence();}
  catch(error){toast(error.message);}finally{$('#carrier-file').disabled=false;$('#carrier-file').value='';}
}
$('#scenario-feature').addEventListener('change',updateScenarioInput);
$('#scenario-button').addEventListener('click',compareScenario);
$('#recommend-button').addEventListener('click',recommend);
$('#carrier-file').addEventListener('change',e=>importCarriers(e.target.files[0]));
$('#dataset-select').addEventListener('change',()=>{state.source=$('#dataset-select').value;loadSource();});
$$('[data-unit]').forEach(button=>button.addEventListener('click',()=>{state.unit=button.dataset.unit;$$('[data-unit]').forEach(b=>{b.classList.toggle('selected',b===button);b.setAttribute('aria-pressed',String(b===button));});renderDashboard();}));
$('#prediction-form').addEventListener('submit',e=>{e.preventDefault();predict();});
$('#shipping').addEventListener('change',()=>{$('#scheduled').value='';});
for(const id of ['origin','destination'])$(`#${id}`).addEventListener('change',()=>{$('#distance').value='';if(state.source==='lade'){$('#location-x').value='';$('#location-y').value='';}});
$('#sample-button').addEventListener('click',()=>{configureForm(sourceInfo());if(state.dashboard?.performance)predict(true);});
$('#about-button').addEventListener('click',showAbout);
$('#model-details').addEventListener('click',showModel);
$('#train-button').addEventListener('click',startTraining);
$('#batch-file').addEventListener('change',e=>uploadBatch(e.target.files[0]));
$('#download-estimate').addEventListener('click',()=>{if(state.prediction)download(new Blob([JSON.stringify(state.prediction,null,2)],{type:'application/json'}),'delivery_estimate.json');});
$$('.close-dialog').forEach(button=>button.addEventListener('click',()=>button.closest('dialog').close()));
$$('dialog').forEach(dialog=>dialog.addEventListener('click',e=>{if(e.target===dialog){const box=dialog.getBoundingClientRect();if(e.clientX<box.left||e.clientX>box.right||e.clientY<box.top||e.clientY>box.bottom)dialog.close();}}));
$$('.nav-item[href]').forEach(link=>link.addEventListener('click',()=>{$$('.nav-item').forEach(a=>a.classList.toggle('active',a===link));}));
const observer=new IntersectionObserver(entries=>{const visible=entries.filter(e=>e.isIntersecting).sort((a,b)=>b.intersectionRatio-a.intersectionRatio);if(visible.length){const id=visible[0].target.id;$$('.nav-item[href]').forEach(a=>a.classList.toggle('active',a.hash===`#${id}`));}},{rootMargin:'-5% 0px -35% 0px',threshold:[0.15,0.5]});
$$('section[id]').forEach(s=>observer.observe(s));
document.addEventListener('pointermove',e=>{const target=e.target.closest('[data-tip]');if(!target){$('#chart-tooltip').hidden=true;return;}const tip=$('#chart-tooltip');tip.textContent=target.dataset.tip;tip.hidden=false;tip.style.left=Math.min(e.clientX+14,window.innerWidth-tip.offsetWidth-12)+'px';tip.style.top=Math.max(8,e.clientY-tip.offsetHeight-12)+'px';});
init();
