import { html, bytes, time, number, network, networkBlocks, graph, operatorDetails, operators, memory, memoryAdvice, memoryIcon, precisionCode, roofline, timeline } from './charts.js'

import {explainFields, hideHelp, renderDocs} from './help.js'
import {openPicker, pickerField, segmentFilters, segmentOf, filterPresets, groupVariants, seriesKey} from './picker.js'
import {reportCache} from './reports.js'

const $ = selector => document.querySelector(selector)
const view = $('#view')
const controls = $('#controls')
const modal = $('#modal')
const defaults = {
  stage: 'chat', batch: 1, prompt: 16384, output: 2048, w_bits: 4, a_bits: 16, kv_bits: 16,
  flash: true, tp: 1, ep: 1, pp: 1, dp: 1, link_gbps: 0, link_us: 0, overlap: 0,
  compute_efficiency: 0.60, bandwidth_efficiency: 0.75, kernel_launch_us: 1, image_size: 0
}
const startingConfig = {...defaults, model:'Qwen/Qwen4-35B-A3B', hardware:'nvidia_RTX5090'}
const precisionPresets = new Map([
  [16,16,16], [8,16,16], [8,8,16], [8,8,8], [6,8,8],
  [4,16,16], [4,16,8], [4,8,8], [4,8,4], [4,4,4], [3,8,8], [2,8,8], [1.58,8,8]
].map(([w_bits, a_bits, kv_bits]) => {
  const widths = {w_bits, a_bits, kv_bits}
  return [precisionCode(widths), widths]
}))

const icons = {
  share: 'M8 9l8-4M8 15l8 4M8 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0M22 4a3 3 0 1 1-6 0 3 3 0 0 1 6 0M22 20a3 3 0 1 1-6 0 3 3 0 0 1 6 0',
  download: 'M12 3v13m-5-5 5 5 5-5M4 16v4h16v-4',
  moon: 'M20 15A9 9 0 0 1 9 4a9 9 0 1 0 11 11Z',
  sun: 'M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0M12 1v2m0 18v2M1 12h2m18 0h2M4 4l2 2m12 12 2 2m0-16-2 2M6 18l-2 2',
  tune: 'M3 7h4m5 0h9M7 5h5v4H7zM3 17h9m5 0h4M12 15h5v4h-5z',
  clock: 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 7v5l4 2',
  timer: 'M9 2h6M12 2v3M18 7l2-2M20 13a8 8 0 1 1-16 0 8 8 0 0 1 16 0M12 13l3-3',
  prompt: 'M4 5h16M4 10h16M4 15h10M4 20h6',
  bolt: 'M14 2 4 14h7l-1 8 10-13h-7z',
  stack: 'm2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  chip: 'M5 5h14v14H5ZM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3'
}
const icon = name => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${icons[name]}"/></svg>`
const params = n => number(n).replace(/ ([kMGT])$/, (_, p) => p === 'G' ? 'B' : p)
const byId = (list, id) => list.find(item => item.id === id)
const model = config => byId(catalog.models, config.model)
const device = config => typeof config.hardware === 'object' ? config.hardware : byId(catalog.hardware, config.hardware)
let catalog, config, report, request, noticeTimer
const reports = reportCache(api)
let blocks = [], overview = true
let page = 'analysis', layer = 0, selected = 0, zoom = 'auto'
let comparisons = [], pinned = [], sweepKey = 'batch', sweepValues = '1, 2, 4, 8, 16, 32'

let sweepDevices = ['nvidia_H100_SXM', 'nvidia_H200', 'nvidia_B200']

function notice(message) {
  clearTimeout(noticeTimer)
  $('#toast').textContent = message
  $('#toast').hidden = false
  noticeTimer = setTimeout(() => { $('#toast').hidden = true }, 3000)
}

function theme(dark) {
  document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  $('#theme').innerHTML = icon(dark ? 'sun' : 'moon')
  try { localStorage.setItem('theme', dark ? 'dark' : 'light') } catch {}
}

async function api(path, payload) {
  const response = await fetch('/api/' + path, payload ? {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload), signal: AbortSignal.timeout(20000)
  } : {})
  const data = await response.json().catch(() => null)
  if (!response.ok || !data) throw new Error(data?.error || 'The analysis API did not respond. Check the server and retry.')
  return data
}

function field(key, label, value, min, max, step = 1) {
  return `<label>${label}<input name="${key}" type="number" min="${min}" step="${step}" ${max == null ? '' : `max="${max}"`} value="${html(value)}" required></label>`
}

function byVendor(items) {
  const groups = new Map()
  for (const item of items) {
    const vendor = item.vendor || 'Custom'
    if (!groups.has(vendor)) groups.set(vendor, [])
    groups.get(vendor).push(item)
  }
  return groups
}

function options(items, current) {
  return items.map(item => {
    const id = item.id ?? item
    return `<option value="${html(id)}" ${current === id ? 'selected' : ''}>${html(item.name ?? id)}</option>`
  }).join('')
}

function chooser(key, label, items, current) {
  return `<label>${label}<select name="${key}">${options(items, current)}</select></label>`
}

function selectPreset(key) {
  hideHelp()
  const multi = key === 'devices'
  const hw = device(config)
  const items = key === 'model' ? catalog.models : catalog.hardware
  const includeCustom = key === 'hardware' && typeof config.hardware === 'object'
  const current = key === 'model' ? config.model : hw.id
  openPicker({
    key,
    items:includeCustom ? [hw, ...items] : items,
    selected:multi ? sweepDevices : [current],
    onPick(ids) {
      if (multi) {
        sweepDevices = ids
        request?.abort()
        comparisons = []
        compare()
      } else {
        if (ids[0] === current) return
        config[key] = ids[0]
        if (!model(config).vision) config.image_size = 0
        configuration()
        analyze()
      }
      document.querySelector(`[data-picker="${key}"]`)?.focus({preventScroll:true})
    }
  })
}

const utilization = {
  compute_efficiency: 'Compute (%)',
  bandwidth_efficiency: 'Bandwidth (%)'
}

function configuration() {
  const c = config, hw = device(c)
  const custom = typeof c.hardware === 'object'
  const bits = catalog.bit_widths
  const code = precisionCode(c)
  controls.innerHTML = `
    <form id="settings">
      <div class="spread"><h2>${icon('tune')} Configuration</h2><button class="link" type="button" data-action="reset">Reset</button></div>
      ${pickerField('model', 'Model', model(c).name)}
      ${pickerField('hardware', 'Hardware', hw.name)}
      <button class="link" type="button" data-action="custom">${custom ? 'Edit custom device' : '+ Custom device'}</button>
      <fieldset><legend>Inference</legend>
        <div class="segmented">${['chat','prefill','decode'].map(s =>
          `<label><input type="radio" name="stage" value="${s}" ${s === c.stage ? 'checked' : ''}>${s}</label>`).join('')}</div>
        <div class="row">
          ${field('batch', 'Batch size', c.batch, 1, 65536)}
          ${field('prompt', c.stage === 'decode' ? 'Context tokens' : 'Prompt tokens', c.prompt, 1, 1e7)}
        </div>
        <div class="row">
          ${c.stage === 'chat' ? field('output', 'Output tokens', c.output, 1, 65536) : ''}
          ${model(c).vision ? field('image_size', 'Image side (px)', c.image_size, 0, 4096) : ''}
        </div>
      </fieldset>
      <fieldset><legend data-help="precision">Precision · bits</legend>
        <select name="precision" aria-label="Precision preset">
          ${precisionPresets.has(code) ? '' : `<option disabled selected>Custom · ${html(code)}</option>`}
          ${options([...precisionPresets.keys()], code)}
        </select>
        <div class="row">
          ${chooser('w_bits','Weights',bits,c.w_bits)}
          ${chooser('a_bits','Activations',bits,c.a_bits)}
          ${chooser('kv_bits','KV / state',bits,c.kv_bits)}
        </div>
        <label class="switch">FlashAttention<input type="checkbox" name="flash" ${c.flash ? 'checked' : ''}></label>
      </fieldset>
      <fieldset id="utilization"><legend>Hardware utilization</legend>
        <div class="row">${Object.entries(utilization).map(([key, label]) =>
          field(key, label, Number((100 * c[key]).toPrecision(12)), 0.0001, 100, 'any')).join('')}</div>
        <div class="row">${field('kernel_launch_us', 'Kernel launch overhead (µs)', c.kernel_launch_us, 0, 1e7, 'any')}</div>
      </fieldset>
      <fieldset id="parallelism"><legend>Parallelism</legend>
        <div class="row">${['tp','ep','pp','dp'].map(k => field(k, k.toUpperCase(), c[k], 1, 1024)).join('')}</div>
        <div class="row">${field('link_gbps','Link (GB/s)', c.link_gbps, 0, 1e7, 'any')}
          ${field('link_us','Link startup (µs)', c.link_us, 0, 1e7, 'any')}</div>
        ${field('overlap','Compute / link overlap (0–1)',c.overlap,0,1,'any')}
      </fieldset>
      <button class="primary run">Run analysis →</button>
    </form>`
  explainFields(controls)
}

function readSettings() {
  const form = $('#settings')
  if (!form?.reportValidity()) return false
  const data = new FormData(form)
  for (const key of Object.keys(defaults)) {
    if (!data.has(key)) continue
    const value = data.get(key)
    if (Object.hasOwn(utilization, key)) config[key] = Number(value) / 100
    else config[key] = key === 'stage' ? value : Number(value)
  }
  config.flash = data.has('flash')
  if (!model(config).vision) config.image_size = 0
  return true
}

function tools() {
  return `<div class="actions">
    <button data-help="share" data-action="share">${icon('share')} Share</button>
    <button data-help="export" data-action="export">${icon('download')} Export</button>
  </div>`
}

function metric(key, symbol, title, value, note, noteKey = key) {
  return `<section class="metric">
    <div data-help="${key}"><h3>${icon(symbol)}${title}</h3><strong>${value}</strong></div>
    <small data-help="${noteKey}">${note}</small>
  </section>`
}

const researchNote = `<p class="research-note" role="note">
  <strong>Quick theoretical estimates for academic research.</strong>
  Actual performance can vary widely with system and operator optimizations.
</p>`

const rate = value => number(value, 'tok/s')
const stageNames = {chat:'Chat', prefill:'Prefill', decode:'Decode'}

function timingMetrics(s, stage) {
  if (stage !== 'chat') {
    const prefill = stage === 'prefill'
    return metric(stage + '_throughput', prefill ? 'prompt' : 'bolt', stageNames[stage],
      rate(s.throughput), prefill ? 'Input tokens' : 'Output tokens') +
      metric('latency', 'clock', 'Latency', time(s.latency), prefill ? 'Time to first token' : 'One decode step') +
      metric('gpus', 'chip', 'Devices', s.gpus, `Capacity floor · ${s.min_gpus}`)
  }
  const tokenTime = s.decode_steps
    ? metric('tpot', 'timer', 'Time per token', time(s.tpot), `First token · ${time(s.ttft)}`, 'ttft')
    : metric('ttft', 'timer', 'First token', time(s.ttft), 'No decode steps')
  return metric('decode_throughput', 'bolt', 'Decode speed', rate(s.decode_throughput),
    `Prefill · ${rate(s.prefill_throughput)}`, 'prefill_throughput') +
    tokenTime +
    metric('latency', 'clock', 'Total time', time(s.latency), `${rate(s.throughput)} end to end`, 'throughput')
}

const legend = `<div class="legend"><span><i class="memory"></i>Memory</span><span><i class="compute"></i>Compute</span><span><i class="communication"></i>Link</span></div>`
const warn = messages => messages.length ? `<div class="warning">${messages.map(m => html(m)).join('<br>')}</div>` : ''

function memoryAlert(s, advice) {
  if (!advice) return ''
  return `<div class="memory-alert" role="alert">
    ${memoryIcon}
    <div><strong>${bytes(s.memory - s.capacity)} over capacity per device</strong>
      <span>${advice.hint || `Weights: ${bytes(s.weights)}. Cache and state: ${bytes(s.cache)}.`} Timing assumes the model fits.</span>
    </div>
    ${advice.change ? `<button data-action="adjust">${advice.label}</button>` : ''}
  </div>`
}

function analysis() {
  const {summary: s, layers, warnings} = report
  const advice = memoryAdvice(s, config)
  blocks = networkBlocks(layers)
  const c = config
  const hasExperts = layers.some(group => group.ops.some(op => op.name === 'Routed experts'))
  const sequences = c.batch * c.dp
  const scope = sequences > 1 ? ` · ${sequences} sequences combined` : ''
  view.innerHTML = `<div class="spread title">
    <div><div class="kicker">${html(device(c).name)} · ${stageNames[c.stage]} · Roofline estimate${scope}</div>
    <h1 class="model-heading">${html(model(c).name)}
      <span class="precision-tag">(${precisionCode(c)} ${Math.min(c.w_bits, c.a_bits, c.kv_bits) < 16 ? 'Quantization' : 'Precision'})</span>
    </h1></div>${tools()}</div>
    ${researchNote}
    ${memoryAlert(s, advice)}
    ${warn(warnings.filter(w => !advice || !w.startsWith('Estimated memory exceeds device capacity.')))}
    <div class="metrics">
      ${timingMetrics(s, c.stage)}
      ${advice ? `<section data-help="memory" class="metric exceeds"><h3>${memoryIcon} Peak memory</h3>
        <strong>${bytes(s.memory)}</strong><small>Over limit · ${bytes(s.capacity)} available</small></section>`
        : metric('memory', 'stack', 'Peak memory', bytes(s.memory), `Per device · ${bytes(s.capacity)} total`)}
    </div>
    ${c.stage === 'chat' || hasExperts || c.pp > 1 ? `<div class="layout-facts">
      <span data-help="gpus">TP ${c.tp} × PP ${c.pp} × DP ${c.dp} = <b>${s.gpus} ${s.gpus === 1 ? 'device' : 'devices'}</b></span>
      ${c.stage === 'chat' ? `<span data-help="min_gpus">Capacity floor <b>${s.min_gpus}</b></span>` : ''}
      ${hasExperts ? `<span data-help="ep">EP <b>${c.ep}</b></span>
        <span data-help="expert_tp">Expert TP <b>${s.expert_tp}</b></span>
        <span data-help="expert_dp">Expert DP <b>${s.expert_dp}</b></span>` : ''}
      ${c.pp > 1 ? `<span data-help="peak_stage">Peak stage <b>${s.peak_stage} / ${c.pp}</b></span>` : ''}
      <a href="#docs?parallelism">Parallelism guide →</a>
    </div>` : ''}
    <section id="graph" class="panel">
      <div class="head">
      <div class="graph-title"><h2 data-help="layer">Computation graph</h2><small id="graph-hint"></small></div>
      <button class="link" data-action="back" hidden>← Full network</button>
      <select id="layer" aria-label="Network or block">
        <option value="-1">Full network</option>
        ${blocks.map((b,i) => `<option value="${i}">${html(b.name + ' · ' + b.subtitle)}</option>`).join('')}
      </select>
      <div class="actions zoom"><button data-action="out" aria-label="Zoom out">−</button>
        <button data-action="fit">Fit</button><button data-action="in" aria-label="Zoom in">+</button>
      </div></div>
      <div class="canvas"><div class="spread">${legend}</div>
        <span class="swipe">Swipe to explore or choose Fit</span><div id="diagram" class="scroll"></div></div>
      <div id="details"></div><small id="positions"></small>
    </section>
    <div class="pair">
      <section class="panel chart"><div class="head"><h2 data-help="ridge">Roofline</h2><small>Log scale</small></div>
        <div id="roof"></div><small id="intensity"></small></section>
      <section class="panel chart"><div class="head"><h2 data-help="memory">Memory footprint</h2>
        ${advice ? `<small class="over-label">${memoryIcon} ${bytes(s.memory - s.capacity)} over capacity</small>` : '<small>Per device</small>'}</div>${memory(s)}</section>
    </div>
    <section class="panel chart"><div class="head"><h2 data-help="repeat">Execution timeline</h2>
      ${c.stage === 'chat' ? `<small>Prefill ${time(s.prefill_latency)} · Decode ${time(s.decode_latency)}</small>` : ''}</div>
      <div class="phases"><span><i class="memory"></i>Memory-bound <b>${time(s.memory_time)}</b></span>
        <span><i class="compute"></i>Compute-bound <b>${time(s.compute_time)}</b></span>
        <span data-help="kernel_launch_time">Kernel launches <b>${time(s.kernel_launch_time)}</b></span>
        <span><i class="communication"></i>Communication <b>${time(s.communication)}</b></span></div>
      <small class="section-divider">Time by layer group · before overlap</small>
      ${timeline(layers)}</section>
    <section id="ops" class="panel"><div class="head"><h2 id="table-title">Operators</h2><small id="layer-name"></small></div><div id="table"></div></section>
    <section class="panel chart"><h2>Network totals & limits</h2><dl class="facts">
      ${Object.entries({'Parameters':params(s.params), 'Active':params(s.active_params), Work:number(s.ops,'OP'),
        Traffic:bytes(s.traffic), 'Max batch':s.max_batch ?? '—', 'Max context':s.max_context?.toLocaleString('en-US') ?? '—'}).map(([k,v]) =>
         `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('')}
    </dl></section>
    <footer>Estimates use peak rates scaled by your utilization settings. <a href="#docs">Read assumptions →</a></footer>`
  explainFields(view)
  chooseLayer(-1)
}

function chooseLayer(index) {
  overview = index === -1
  zoom = 'auto'
  layer = index
  const diagram = $('#diagram')
  $('#layer').value = String(index)
  $('[data-action="back"]').hidden = overview
  $('#graph-hint').textContent = overview ? 'Click a block to see its operators.' : 'Click an operator to inspect tensor shapes and timing.'
  $('#table-title').textContent = overview ? 'Execution order' : 'Operators'
  diagram.scrollLeft = diagram.scrollTop = 0
  if (overview) {
    $('#layer-name').textContent = 'Full network'
    $('#positions').textContent = ''
    $('#details').innerHTML = `<div class="network-caption"><b>${model(config).layers} decoder blocks</b>
      <span>Follow the arrows in execution order. Select any node to see its operators.</span></div>`
    drawNetwork()
    $('#roof').innerHTML = roofline(blocks, -1, report.peak_ops, report.bandwidth)
    $('#intensity').textContent = 'Each point represents one network node.'
    $('#table').innerHTML = operators(blocks, -1, 'Node')
    return
  }
  const block = blocks[layer]
  $('#layer-name').textContent = block.name + ' · ' + block.subtitle
  $('#positions').textContent = config.stage === 'chat' ? 'Prefill shapes · costs include generation' : ''
  selectOp(0)
}

function drawNetwork() {
  const diagram = $('#diagram')
  diagram.innerHTML = network(blocks, diagram.clientWidth)
  applyZoom()
}

function selectOp(index, reveal = false) {
  selected = index
  if (overview) {
    chooseLayer(index)
    if (reveal) $('#graph').scrollIntoView({block:'start'})
    return
  }
  const ops = report.layers[blocks[layer].group].ops, op = ops[index]
  if (!op) return
  const left = $('#diagram').scrollLeft
  $('#diagram').innerHTML = graph(ops, index)
  applyZoom()
  $('#diagram').scrollLeft = left
  $('#details').innerHTML = operatorDetails(op)
  $('#roof').innerHTML = roofline(ops, selected, report.peak_ops, report.bandwidth)
  $('#intensity').textContent = op.name + ' · ' + (op.bytes ? number(op.flops / op.bytes) + ' OP/B' : op.bound)
  $('#table').innerHTML = operators(ops, selected)
  if (reveal) $('.node.selected').scrollIntoView({block:'nearest', inline:'center'})
}

function applyZoom() {
  const svg = $('.dag')
  const width = svg.viewBox.baseVal.width
  const fit = Math.min(1, $('#diagram').clientWidth / width)
  const scale = zoom === 'fit' ? fit : zoom === 'auto' ? Math.max(0.88, fit) : zoom
  svg.style.width = width * scale + 'px'
  svg.style.height = svg.viewBox.baseVal.height * scale + 'px'
}

const sweepChoices = { batch:'Batch size', prompt:'Prompt / context', output:'Output tokens',
  w_bits:'Weight bits', a_bits:'Activation bits', kv_bits:'KV / state bits', tp:'Tensor parallelism', hardware:'Hardware' }
const score = {
  decode_throughput:['Decode',rate], prefill_throughput:['Prefill',rate], latency:['Latency',time],
  throughput:['End to end',rate], memory:['Peak memory',bytes], ttft:['First token',time], tpot:['Decode step',time]
}

function compare() {
  const choices = Object.entries(sweepChoices).filter(([key]) => key !== 'output' || config.stage === 'chat')
  if (config.stage !== 'chat' && sweepKey === 'output') {
    sweepKey = 'batch'
    sweepValues = '1, 2, 4, 8'
  }
  view.innerHTML = `<div class="spread title"><h1>Compare runs</h1>${tools()}</div>
    ${researchNote}
    <section class="panel chart">
      <h2>Parameter sweep</h2>
      <p>Vary one setting while keeping the rest of your configuration fixed.</p>
      <form id="sweep" class="row">
        ${chooser('axis','Vary',choices.map(([id,name])=>({id,name})),sweepKey)}
        ${sweepKey === 'hardware' ?
          pickerField('devices', 'Devices', sweepDevices.map(id => byId(catalog.hardware, id).name).join(', ')) :
          `<label>Values separated by commas<input name="values" value="${html(sweepValues)}" required></label>`}
        <button class="primary">Run sweep →</button>
      </form>
    </section>
    <section class="panel chart"><div class="spread"><h2>Saved runs · ${pinned.length}/8</h2>
      <button data-help="saved" data-action="save" ${pinned.length >= 8 ? 'disabled' : ''}>+ Save current run</button></div>
      <p>Save a result, change your settings, then run another analysis. Saved runs last until you reload.</p>
      <div class="actions"><button data-action="saved" ${!pinned.length ? 'disabled' : ''}>Compare saved runs</button>
      <button data-action="clear">Clear saved</button></div></section>
    <div id="comparisons"></div>`
  explainFields(view)
  if (comparisons.length) showComparison()
}

function showComparison(metric) {
  // Saved runs can mix stages. Only Chat counts outputs over the full request.
  const rows = comparisons.map(({config, summary, name, warnings}) => ({
    name, warnings, summary: {
      ...summary,
      throughput: config.stage === 'chat' ? summary.throughput : null,
      ttft: summary.prefill_latency || null,
      tpot: summary.decode_steps ? summary.tpot : null
    }
  }))
  const columns = Object.entries(score).filter(([key]) => rows.some(row => row.summary[key] != null))
  metric ??= columns[0][0]
  const format = score[metric][1]
  const max = Math.max(...rows.map(row=>row.summary[metric])) || 1
  $('#comparisons').innerHTML = `<section class="panel chart">
    <div class="spread"><h2>Results</h2>${chooser('metric','Chart metric',columns.map(([id,[name]])=>({id,name})),metric)}</div>
    <div class="bars">${rows.map((row,i) => `<button data-run="${i}">
      <span>${html(row.name)}</span><span class="track"><span style="width:${row.summary[metric] / max * 100}%"></span></span>
      <b>${format(row.summary[metric])}</b></button>`).join('')}</div>
    <p>Choose a run to inspect its graph.</p>
    <div class="scroll"><table><thead><tr><th>Run</th>${columns.map(([,[label]])=>`<th>${label}</th>`).join('')}</tr></thead>
      <tbody>${rows.map((row,i) => `<tr><td><button data-run="${i}">${html(row.name)}</button></td>
      ${columns.map(([key,[,fmt]])=>`<td>${key === 'memory' && row.summary.memory > row.summary.capacity
          ? `<span class="over-label">${memoryIcon} ${fmt(row.summary.memory)} · over limit</span>` : fmt(row.summary[key])}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
      ${warn(rows.flatMap(r => r.warnings.map(w => r.name + ': ' + w)))}</section>`
  explainFields($('#comparisons'))
}

async function sweep(form) {
  const data = new FormData(form)
  const hw = sweepKey === 'hardware'
  sweepValues = data.get('values') ?? sweepValues
  const values = hw ? sweepDevices : sweepValues.split(',').map(v => Number(v.trim()))
  const output = $('#comparisons')
  request?.abort()
  comparisons = []
  const precision = sweepKey.endsWith('_bits')
  if (precision && values.some(n => !catalog.bit_widths.includes(n))) {
    output.innerHTML = warn(['Choose from these bit widths: ' + catalog.bit_widths.join(', ')])
    return
  }
  if (!values.length || values.length > 16 || (!hw && !precision && values.some(n=>!Number.isInteger(n) || n < 1))) {
    output.innerHTML = warn(['Choose up to 16 devices or enter up to 16 valid values.'])
    return
  }
  const signal = begin()
  const inputs = values.map(value => ({...config, [sweepKey]:value}))
  output.textContent = 'Comparing runs…'
  try {
    const results = await reports.many(inputs)
    if (signal.aborted) return
    comparisons = results.map(({summary, warnings}, i) => ({
      config:inputs[i], summary, warnings,
      name: hw ? device(inputs[i]).name : sweepChoices[sweepKey] + ' · ' + values[i]
    }))
    showComparison()
  } catch (error) {
    if (!signal.aborted) output.innerHTML = warn([error.message])
  }
}

function deviceSources(item) {
  const sources = new Map()
  for (const [label, url] of [
    ['Specifications', item.source], ['Release date', item.release_source],
    ['Date evidence', item.date_evidence], ['Compute estimate', item.estimate_source],
    ['Memory bandwidth', item.bandwidth_source], ['Board specifications', item.board_source],
    ['Interconnect', item.link_source]
  ]) {
    if (!url?.startsWith('https://')) continue
    if (!sources.has(url)) sources.set(url, [])
    sources.get(url).push(label)
  }
  const notes = [item.compute_note, item.date_note]
  if (item.date_evidence && !sources.has(item.date_evidence)) notes.push(item.date_evidence)
  dialog('Specifications & sources', `<div class="device-sources">
    <h3>${html(item.name)}</h3><small>${html(item.id)} · ${html(item.released)}</small>
    ${item.source_kind ? `<b>${html(item.source_kind)}</b>` : ''}
    ${notes.filter(Boolean).map(note => `<p>${html(note)}</p>`).join('')}
    ${[...sources].map(([url, labels]) =>
      `<a href="${html(url)}" title="${html(url)}" target="_blank" rel="noopener">${html(labels.join(' · '))}
        <small>${html(new URL(url).hostname)} ↗</small></a>`).join('')}
  </div>`)
}

function libraryRow(item, hw, variants) {
  const fields = hw ? [item.memory_gb + ' GB', item.bandwidth_gbps + ' GB/s', item.fp16_tflops + (item.fp16_kind?.startsWith('estimated') ? ' *' : ''),
    item.fp8_tflops || '—', item.int8_tops || '—', item.link_gbps ? item.link_gbps + ' GB/s' : '—'] :
    [item.family, params(item.params), params(item.active_params), item.hidden, item.layers, item.vision ? 'Text + image' : 'Text']
  const releaseSource = item.release_source || item.source
  const date = `<time datetime="${html(item.released)}">${html(item.released)}</time>`
  const versions = variants.length > 1 ? `<div class="versions" role="group" aria-label="${html(item.series)} versions">
    ${variants.map(v => `<button data-variant="${html(v.id)}" aria-pressed="${v === item}">${html(v.variant)}</button>`).join('')}
  </div>` : ''
  const source = hw ? `<button class="show-sources" data-sources="${html(item.id)}"
    aria-haspopup="dialog" aria-label="Sources for ${html(item.name)}">Sources</button>` :
    item.source?.startsWith('https://') ? `<a href="${html(item.source)}" target="_blank" rel="noopener">Source ↗</a>` : ''
  return `<tr><td><b>${html(item.series || item.name)}</b>${item.aa ? ' <span class="badge" title="Artificial Analysis">AA</span>' : ''}
    ${versions || (item.variant ? `<small>${html(item.variant)}</small>` : '')}
    <small>${html(item.id)}${source ? ' · ' + source : ''}</small>
    <small>${hw ? html(item.segment + (item.unified ? ' · Unified memory' : '')) : html(item.kinds.join(' · '))}</small></td>
    <td>${releaseSource?.startsWith('https://') ? `<a href="${html(releaseSource)}" target="_blank" rel="noopener" title="Release source">${date}</a>` : date}</td>
    ${fields.map(value => `<td>${html(value)}</td>`).join('')}
    <td><button data-pick="${html(item.id)}">Analyze →</button></td></tr>`
}

function library() {
  const hw = page === 'hardware'
  const title = hw ? 'Hardware' : 'Models'
  const items = hw ? catalog.hardware : catalog.models
  let segment = ''
  const selected = new Map()
  const current = hw && byId(items, config.hardware)
  if (current?.series) selected.set(seriesKey(current), current.id)
  const total = groupVariants(items).length
  const columns = hw ? ['Device','Announced','Memory','Bandwidth','FP16 TFLOP/s','FP8 TFLOP/s','INT8 TOP/s','Link'] :
    ['Model','Released','Family','Parameters','Active','Hidden','Layers','Input']
  view.innerHTML = `<div class="spread title"><h1>${title} <small id="results-count" aria-live="polite"></small></h1>
    ${hw ? '<button class="primary" data-action="custom">+ Custom device</button>' : ''}</div>
    <section class="panel">
    ${segmentFilters(!hw)}
    <div class="head library-controls">
      <input type="search" id="filter" placeholder="Find ${title.toLowerCase()}…" aria-label="Filter ${title}">
      <select id="vendor" aria-label="Vendor"><option value="">All vendors</option></select>
      <select id="order" aria-label="Release order"><option value="new">Newest first</option><option value="old">Oldest first</option></select>
    </div>
    <div class="scroll"><table class="library">
      <thead><tr>${columns.map(x => `<th scope="col">${x}</th>`).join('')}<th></th></tr></thead>
    </table></div>
    <p id="no-matches" class="caption" hidden>No matches. Change the vendor or search term.</p>
    <p class="caption" id="library-note">${hw ? '' :
      'Size filters use total parameters, including all experts. The 100B–1T group includes both endpoints.'}</p></section>`

  function update() {
    const query = $('#filter').value.trim().toLowerCase()
    const vendor = $('#vendor').value
    const results = filterPresets(items, vendor, query, segment)
    const groups = byVendor(results)
    const table = $('.library')
    let count = 0
    let body = ''
    for (const [name, matches] of groups) {
      if ($('#order').value === 'old') matches.sort((a,b) => a.released.localeCompare(b.released))
      const displayed = group => byId(group, selected.get(seriesKey(group[0]))) || group[0]
      const direction = $('#order').value === 'old' ? 1 : -1
      const rows = groupVariants(matches).sort((a, b) =>
        direction * displayed(a).released.localeCompare(displayed(b).released))
      count += rows.length
      body += `<tbody><tr class="vendor"><th scope="rowgroup" colspan="${columns.length + 1}">
        <span>${html(name)} <em>${rows.length}</em></span></th></tr>
        ${rows.map(group => {
          const item = displayed(group)
          return libraryRow(item, hw, group)
        }).join('')}</tbody>`
    }
    table.querySelectorAll('tbody').forEach(group => group.remove())
    table.insertAdjacentHTML('beforeend', body)
    const rowCount = count === total ? count : count + ' / ' + total
    $('#results-count').textContent = hw ? `${rowCount} rows · ${results.length} ${results.length === 1 ? 'profile' : 'profiles'}` : rowCount
    $('#no-matches').hidden = count > 0
    if (hw) {
      const note = $('#library-note')
      note.hidden = !count
      note.textContent = [
        count < results.length ? 'Choose a version to see its specifications.' : '',
        results.some(item => item.fp16_kind?.startsWith('estimated')) ? '* Estimated FP16 rate.' : '',
        'Open Sources for specifications and calculation notes.'
      ].filter(Boolean).join(' ')
    }
  }
  function updateVendors() {
    const vendors = [...byVendor(items.filter(item => !segment || segmentOf(item) === segment)).keys()]
    $('#vendor').innerHTML = '<option value="">All vendors</option>' + options(vendors, $('#vendor').value)
  }
  updateVendors()
  if (hw) $('.library').onclick = event => {
    const button = event.target.closest('button')
    if (!button) return
    if (button.dataset.sources) deviceSources(byId(items, button.dataset.sources))
    if (button.dataset.variant) {
      const item = byId(items, button.dataset.variant)
      selected.set(seriesKey(item), item.id)
      update()
      view.querySelector(`[data-variant="${CSS.escape(item.id)}"]`).focus({preventScroll:true})
    }
  }
  for (const button of view.querySelectorAll('[data-segment]')) {
    button.onclick = () => {
      segment = button.dataset.segment
      for (const tab of view.querySelectorAll('[data-segment]')) {
        tab.setAttribute('aria-pressed', String(tab === button))
      }
      updateVendors()
      update()
    }
  }
  $('#filter').oninput = $('#vendor').onchange = $('#order').onchange = update
  update()
  explainFields(view)
}

function custom() {
  const d = device(config)
  const fields = {memory_gb:'Memory (GB)',bandwidth_gbps:'Bandwidth (GB/s)', fp16_tflops:'FP16 (TFLOP/s)',
    fp8_tflops:'FP8 (TFLOP/s)', int8_tops:'INT8 (TOP/s)', link_gbps:'Link (GB/s)'}
  dialog('Custom device', `<form id="custom">
    <label>Device name<input name="name" required pattern=".*\\S.*" maxlength="60" value="${typeof config.hardware === 'object' ? html(d.name) : 'Custom GPU'}"></label>
    <div class="specs">${Object.entries(fields).map(([k,name])=>field(k,name,d[k] || 0,['fp8_tflops','int8_tops','link_gbps'].includes(k) ? 0 : 1e-6,1e9,'any')).join('')}</div>
    <small>Use zero for unavailable FP8, INT8 or link rates. Set the effective link bandwidth in Parallelism to include transfer time.</small>
    <button class="primary run">Analyze device →</button></form>`)
}

function dialog(title, content) {
  modal.innerHTML = `<div class="spread"><h2 id="modal-title">${title}</h2><button data-action="close" aria-label="Close">×</button></div>${content}`
  explainFields(modal)
  modal.showModal()
}

function download(type) {
  const rows = page === 'compare' && comparisons.length ? comparisons : [{config, ...report}]
  let text = JSON.stringify(rows, null, 2)
  if (type === 'csv') {
    const records = rows.map(row => ({
      ...row.config, hardware:device(row.config).name, ...row.summary, warnings:row.warnings.join('; ')
    }))
    const quote = value => {
      const str = String(value ?? '')
      return '"' + (/^[=+\-@\s]/.test(str) ? "'" : '') + str.replaceAll('"','""') + '"'
    }
    const keys = Object.keys(records[0])
    text = [keys, ...records.map(r => keys.map(k => r[k]))].map(row=>row.map(quote).join(',')).join('\r\n')
  }
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([text], {type:type === 'json' ? 'application/json' : 'text/csv'}))
  a.download = 'llm-viewer-' + page + '.' + type
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
  modal.close()
}

function begin() {
  request?.abort()
  request = new AbortController()
  return request.signal
}

function busy(waiting) {
  view.inert = waiting
  view.setAttribute('aria-busy', String(waiting))
  const run = $('#settings .run')
  if (run) run.textContent = waiting ? 'Updating…' : 'Run analysis →'
}

async function analyze() {
  hideHelp()
  const signal = begin()
  const hit = reports.peek(config)
  if (hit && hit === report && page === 'analysis' && $('#graph')) {
    busy(false)
    return
  }
  comparisons = []
  if (!hit) {
    if (!report || !$('#graph, #sweep')) view.innerHTML = '<p class="loading">Estimating inference costs…</p>'
    busy(true)
  }
  try {
    const result = await reports.one(config)
    if (signal.aborted) return
    report = result
    if (page === 'analysis') analysis()
    else compare()
  } catch (error) {
    if (signal.aborted) return
    report = null
    view.innerHTML = warn([error.message]) + '<button data-action="retry">Retry</button>'
  } finally {
    if (!signal.aborted) busy(false)
  }
}

function initial() {
  return {...startingConfig}
}

function navigate() {
  document.querySelector('dialog.picker[open]')?.close()
  hideHelp()
  request?.abort()
  busy(false)
  const [path, fragment] = location.hash.slice(1).split('?')
  page = ['compare','hardware','models','docs'].includes(path) ? path : 'analysis'
  if (page !== 'docs' && fragment) {
    try {
      const shared = JSON.parse(decodeURIComponent(fragment))
      const next = initial()
      // Older shared runs did not charge for kernel launches.
      if (!Object.hasOwn(shared, 'kernel_launch_us')) next.kernel_launch_us = 0
      for (const key of Object.keys(next)) {
        if (typeof next[key] === typeof shared[key]) next[key] = shared[key]
      }
      if (Object.hasOwn(catalog.hardware_aliases || {}, next.hardware)) {
        next.hardware = catalog.hardware_aliases[next.hardware]
      }
      for (const key of ['w_bits', 'a_bits', 'kv_bits']) {
        if (!catalog.bit_widths.includes(next[key])) throw new Error('Unsupported precision')
      }
      if (shared.hardware?.id === 'custom' && typeof shared.hardware.name === 'string') next.hardware = shared.hardware
      if (!model(next) || !device(next) || !['chat','prefill','decode'].includes(next.stage)) throw new Error()
      config = next
    } catch { notice('This link is invalid. Showing your current settings.') }
    history.replaceState(null,'','#analysis')
    page = 'analysis'
  }
  for (const link of document.querySelectorAll('nav a')) {
    if (link.hash === '#' + page) link.setAttribute('aria-current','page')
    else link.removeAttribute('aria-current')
  }
  controls.hidden = !['analysis','compare'].includes(page)
  if (!controls.hidden) {
    configuration()
    analyze()
  } else if (page === 'docs') renderDocs(view)
  else library()
  window.scrollTo(0,0)
  if (page === 'docs' && fragment === 'parallelism') {
    const section = $('[data-term="tp"]')?.closest('section')
    section?.scrollIntoView()
  }
}

function openAnalysis() {
  if (location.hash === '#analysis') navigate()
  else location.hash = 'analysis'
}

async function action(name) {
  switch (name) {
    case 'close': modal.close(); break
    case 'retry': analyze(); break
    case 'adjust': {
      const advice = memoryAdvice(report.summary, config)
      if (advice?.change) {
        Object.assign(config, advice.change)
        configuration()
        analyze()
      }
      break
    }
    case 'reset': config = initial(); configuration(); analyze(); break
    case 'custom': custom(); break
    case 'save':
      if (pinned.length >= 8) return notice('Clear saved runs to start a new set.')
      request?.abort()
      pinned.push({name:`${pinned.length + 1}. ${stageNames[config.stage]} · ${model(config).name} · ${device(config).name} · ${precisionCode(config)}`,
        config:{...config},summary:report.summary,warnings:report.warnings})
      compare()
      break
    case 'clear': request?.abort(); pinned = []; comparisons = []; compare(); break
    case 'saved': request?.abort(); comparisons = [...pinned]; showComparison(); break
    case 'back': {
      const previous = layer
      chooseLayer(-1)
      const node = $(`[data-block="${previous}"]`)
      node?.focus({preventScroll:true})
      node?.scrollIntoView({block:'nearest', inline:'nearest'})
      break
    }
    case 'fit': zoom = zoom === 'fit' ? 1 : 'fit'; applyZoom(); break
    case 'in':
    case 'out':
      zoom = Math.min(1.8, Math.max(0.35, $('.dag').clientWidth / $('.dag').viewBox.baseVal.width + (name==='in' ? .15 : -.15)))
      applyZoom()
      break
    case 'share': {
      const url = location.href.split('#')[0] + '#analysis?' + encodeURIComponent(JSON.stringify(config))
      try { await navigator.clipboard.writeText(url); notice('Configuration link copied') }
      catch { dialog('Copy this configuration link', `<input aria-label="Share URL" value="${html(url)}" readonly>`); modal.querySelector('input').select() }
      break
    }
    case 'export':
      dialog('Export results', '<p>CSV lists settings and totals by device name. JSON includes custom device specs and, for a single analysis, operator details.</p><div class="actions"><button data-file="csv">Summary CSV</button><button class="primary" data-file="json">Download JSON</button></div>')
  }
}

document.addEventListener('click', e => {
  const target = e.target.closest('button,[data-op],[data-block]')
  if (!target) return
  const d = target.dataset
  if (target.id === 'theme') theme(document.documentElement.dataset.theme !== 'dark')
  else if (d.picker) selectPreset(d.picker)
  else if (d.action) action(d.action)
  else if (d.file) download(d.file)
  else if (d.block != null) chooseLayer(+d.block)
  else if (d.op) selectOp(+d.op, !target.closest('#diagram'))
  else if (d.layer) { chooseLayer(blocks.findIndex(b => b.group === +d.layer)); $('#graph').scrollIntoView() }
  else if (d.run) { config = {...comparisons[d.run].config}; openAnalysis() }
  else if (d.pick) {
    if (page === 'hardware') config.hardware = d.pick
    else { config.model = d.pick; config.image_size = 0 }
    openAnalysis()
  }
})

document.addEventListener('keydown', e => {
  if (e.target.matches('svg [data-block]') && ['Enter',' '].includes(e.key)) {
    e.preventDefault()
    chooseLayer(+e.target.dataset.block)
    $('.node.selected')?.focus()
  } else if (e.target.matches('svg [data-op]') && ['Enter',' '].includes(e.key)) {
    e.preventDefault()
    const selector = e.target.closest('svg').classList.contains('dag') ? '.node' : '.point'
    const i = e.target.dataset.op
    const wasOverview = overview
    selectOp(+i)
    if (wasOverview) {
      $('.node.selected')?.focus()
      return
    }
    $(`${selector}[data-op="${i}"]`)?.focus()
  }
})

document.addEventListener('submit', e => {
  e.preventDefault()
  if (e.target.id === 'custom') {
    const hw = {id:'custom'}
    for (const [key,v] of new FormData(e.target)) hw[key] = key === 'name' ? v.trim() : Number(v)
    if (!hw.name) return
    config.hardware = hw
    modal.close()
    openAnalysis()
  } else if (e.target.id === 'settings' && readSettings()) {
    analyze().then(() => {
      if (matchMedia('(max-width:880px)').matches) view.scrollIntoView({block:'start'})
    })
  } else if (e.target.id === 'sweep') sweep(e.target)
})

document.addEventListener('change', e => {
  const el = e.target
  if (el.id === 'layer') chooseLayer(+el.value)
  if (el.name === 'metric') showComparison(el.value)
  if (el.name === 'axis') {
    request?.abort()
    comparisons = []
    sweepKey = el.value
    sweepValues = { prompt:'128, 512, 2048, 8192', output:'16, 64, 128, 256',
      w_bits:catalog.bit_widths.join(', '), a_bits:catalog.bit_widths.join(', '),
      kv_bits:catalog.bit_widths.join(', '), tp:'1, 2, 4, 8' }[sweepKey] || '1, 2, 4, 8, 16, 32'
    compare()
  }
  if (el.form?.id === 'settings' && readSettings()) {
    if (el.name === 'precision') Object.assign(config, precisionPresets.get(el.value))
    if (['stage','precision','w_bits','a_bits','kv_bits'].includes(el.name)) {
      configuration()
      if (el.tagName === 'SELECT') $('#settings').elements.namedItem(el.name)?.focus({preventScroll:true})
    }
    analyze()
  }
})

window.addEventListener('resize', () => {
  if ($('.dag')) overview ? drawNetwork() : applyZoom()
})

let dark = matchMedia('(prefers-color-scheme: dark)').matches
try { dark = localStorage.getItem('theme') ? localStorage.getItem('theme') === 'dark' : dark } catch {}
theme(dark)
view.innerHTML = '<p class="loading">Loading models and hardware…</p>'
try {
  // The first report and catalog can travel in parallel on a fresh visit.
  if (['', '#analysis', '#compare'].includes(location.hash)) {
    reports.one(startingConfig).catch(() => {})
  }
  catalog = await api('catalog')
  config = initial()
  window.addEventListener('hashchange', navigate)
  navigate()
} catch (error) {
  view.innerHTML = warn([error.message]) + '<a href="">Reload viewer</a>'
}
