// Rendering is pure: the controller owns selection and all network requests.
export function html(value) {
  return String(value ?? '—').replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  })[c])
}

const prefixes = ['', 'k', 'M', 'G', 'T', 'P', 'E', 'Z', 'Y']
export function number(value, unit = '') {
  if (!Number.isFinite(value)) return '—'
  const i = Math.min(8, Math.floor(Math.log10(Math.max(1, Math.abs(value))) / 3))
  const digits = Number((value / 1000 ** i).toPrecision(3))
  return `${digits} ${prefixes[i]}${unit}`.trim()
}

export const bytes = n => number(n, 'B')
export function time(n) {
  if (!Number.isFinite(n)) return '—'
  if (!n) return '0 s'
  for (const [scale, unit] of [[1, 's'], [1e3, 'ms'], [1e6, 'µs'], [1e9, 'ns']]) {
    if (n * scale >= 1 || unit === 'ns') return number(n * scale, unit)
  }
}

const color = op => ['memory', 'compute', 'communication'].includes(op.bound) ? op.bound : 'mixed'
const label = op => html(op.name.replaceAll('_', ' '))
const intensity = op => op.bytes > 0 ? op.flops / op.bytes : 0
const metric = (name, value) => `<div><dt>${name}</dt><dd>${value}</dd></div>`

export function operatorDetails(op) {
  return `<dl class="details">
    ${metric('Operator', label(op))}
    ${metric('Input', html(op.input || '—'))}
    ${metric('Weights', html(op.weight || '—'))}
    ${metric('Output', html(op.output || '—'))}
    ${metric('Work', number(op.flops, 'OP'))}
    ${metric('Traffic', bytes(op.bytes))}
    ${metric('Latency', time(op.seconds))}
  </dl>`
}

// Arrange a DAG by dependency depth. Parallel projections share a column;
// residual paths bypass intermediate columns along the outer rails.
export function graph(ops, selected) {
  const width = 136, height = 62, gap = 39
  const columns = []
  const byName = new Map()
  for (const [index, op] of ops.entries()) {
    const parents = (op.inputs || []).map(name => byName.get(name)).filter(Boolean)
    const depth = Math.max(0, ...parents.map(p => p.depth + 1))
    const node = { op, index, depth, parents }
    byName.set(op.name, node)
    ;(columns[depth] ??= []).push(node)
  }
  const nodes = columns.flat()
  // Fold the FFN back underneath the attention path. This keeps the
  // complete block visible on a laptop without shrinking text to fit.
  const split = columns.findIndex(c => c.some(n => n.op.name === 'FFN norm'))
  const fold = split > 0
  const length = fold ? Math.max(split, columns.length - split) : columns.length
  const w = 64 + length * (width + gap) - gap
  const laneHeight = cols => Math.max(...cols.map(c => c.length)) * 78 + 32
  const top = laneHeight(fold ? columns.slice(0, split) : columns)
  const bottom = fold ? laneHeight(columns.slice(split)) : 0
  const h = top + bottom
  for (const col of columns) {
    col.forEach((node, i) => {
      node.back = fold && node.depth >= split
      const column = node.back ? length - 1 - (node.depth - split) : node.depth
      node.x = 32 + column * (width + gap)
      node.y = (node.back ? top + bottom / 2 : top / 2) + 78 * (i - (col.length - 1) / 2)
    })
  }
  const paths = nodes.flatMap(node => node.parents.map(parent => {
    const x = parent.x + (parent.back ? 0 : width), y = parent.y
    const end = node.x + (node.back ? width : 0), target = node.y
    const dir = node.back ? -1 : 1
    const rail = node.back ? h - 7 - (parent.depth % 2) * 7 : 7 + (parent.index % 2) * 7
    let d
    if (parent.back !== node.back) {
      d = `M${x} ${y} H${w-14} V${target} H${end}`
    } else if (node.depth - parent.depth === 1) {
      d = `M${x} ${y} C${x + 20*dir} ${y},${end - 20*dir} ${target},${end} ${target}`
    } else {
      const bend = (10 + 6 * (parent.index % 2)) * dir
      d = `M${x} ${y} h${bend} V${rail} H${end - bend} V${target} H${end}`
    }
    const active = parent.index === selected || node.index === selected
    return `<path d="${d}" class="edge ${active ? 'active' : ''}" marker-end="url(#arrow)"/>`
  }))
  const max = Math.max(1e-30, ...ops.map(op => op.seconds))
  return `<svg class="dag" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-label="Operator dependencies">
    <defs><marker id="arrow" markerWidth="5" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L5 3 0 6Z" fill="#9aaeb6"/></marker></defs>
    ${paths.join('')}
    ${nodes.map(({ op, x, y, index }) => {
      const name = op.name.replaceAll('_', ' ')
      const short = name.length > 19 ? name.slice(0, 18) + '…' : name
      return `<g transform="translate(${x} ${y - height / 2})" tabindex="0" role="button" aria-label="${label(op)}, ${time(op.seconds)}" data-op="${index}" class="node ${color(op)} ${index === selected ? 'selected' : ''}">
        <title>${label(op)} · ${html(op.bound)} · ${time(op.seconds)}</title>
        <rect class="tile" width="${width}" height="${height}" rx="9"/>
        <text x="12" y="21" ${short.length > 16 ? 'textLength="110" lengthAdjust="spacingAndGlyphs"' : ''}>${html(short)}</text>
        <text class="cost" x="12" y="42">${time(op.seconds)}</text>
        <circle cx="120" cy="38" r="4" fill="currentColor"/>
        <rect x="12" y="51" width="112" height="3" rx="1.5" fill="#32444e"/>
        <rect x="12" y="51" width="${112 * op.seconds / max}" height="3" rx="1.5" fill="currentColor"/>
      </g>`
    }).join('')}
  </svg>`
}

export function roofline(ops, selected, peak, bandwidth) {
  const points = ops.map((op, i) => ({ op, i, x: intensity(op), y: op.flops / op.seconds }))
    .filter(p => p.x > 0 && p.y > 0 && isFinite(p.y) && p.op.bound !== 'communication')
  if (!points.length || !(peak > 0 && bandwidth > 0)) return '<p>No nonzero arithmetic to plot.</p>'
  const ridge = peak / bandwidth
  const left = Math.floor(Math.log10(Math.min(...points.map(p => p.x), ridge / 2)))
  const right = Math.ceil(Math.log10(Math.max(...points.map(p => p.x), ridge * 2)))
  const bottom = Math.floor(Math.log10(Math.min(...points.map(p => p.y), bandwidth * 10 ** left)))
  const top = Math.ceil(Math.log10(Math.max(peak, ...points.map(p => p.y))))
  const x = n => 61 + 371 * (Math.log10(n) - left) / (right - left)
  const y = n => 198 - 173 * (Math.log10(n) - bottom) / (top - bottom)
  const grid = []
  for (let i = left; i <= right; i += Math.ceil((right - left) / 6)) {
    const px = x(10 ** i)
    grid.push(`<path d="M${px} 25V198"/><text x="${px}" y="216" text-anchor="middle">${number(10 ** i)}</text>`)
  }
  for (let i = bottom; i <= top; i += Math.ceil((top - bottom) / 5)) {
    const py = y(10 ** i)
    grid.push(`<path d="M61 ${py}H432"/><text x="51" y="${py + 4}" text-anchor="end">${number(10 ** i)}</text>`)
  }
  return `<svg class="roofline" viewBox="0 0 460 249" aria-label="Performance versus arithmetic intensity on logarithmic axes">
    <g class="grid">${grid.join('')}</g>
    <text x="8" y="12">OP/s</text>
    <text x="246" y="242" text-anchor="middle">Arithmetic intensity (OP/byte)</text>
    <path class="ridge" d="M${x(ridge)} ${y(peak)}V198"/>
    <path class="roof memory" d="M61 ${y(bandwidth * 10 ** left)} L${x(ridge)} ${y(peak)}"/>
    <path class="roof compute" d="M${x(ridge)} ${y(peak)}H432"/>
    ${points.sort((a,b) => Number(a.i === selected) - Number(b.i === selected)).map(p =>
      `<circle cx="${x(p.x)}" cy="${y(p.y)}" r="${p.i === selected ? 7 : 4.5}" data-op="${p.i}" tabindex="0" role="button" aria-label="${label(p.op)}" class="point ${color(p.op)}">
        <title>${label(p.op)} · ${number(p.x)} OP/B · ${number(p.y, 'OP/s')}</title>
      </circle>`
    ).join('')}
  </svg>`
}

export function memory(s) {
  const items = [
    ['Weights', s.weights, 'memory'], ['Cache &amp; state', s.cache, 'compute'],
    ['Activations', s.activations, 'communication'], ['Buffers', s.buffers, 'buffer'],
    ['Metadata', s.metadata, 'mixed']
  ]
  const total = items.reduce((sum, [,v]) => sum + v, 0)
  let offset = 0
  const segments = items.map(([, value, cls]) => {
    const pct = total ? value / total * 100 : 0
    const circle = `<circle cx="90" cy="90" r="75" pathLength="100" class="${cls}" stroke-dasharray="${pct} 100" stroke-dashoffset="${-offset}"/>`
    offset += pct
    return circle
  })
  return `<div class="breakdown">
    <div class="donut">
      <svg viewBox="0 0 180 180" aria-hidden="true">${segments.join('')}</svg>
      <strong>${bytes(s.memory)}</strong><small>Peak / device</small>
    </div>
    <dl>${items.map(([name, value, cls]) => metric(`<i class="${cls}"></i>${name}`, bytes(value))).join('')}</dl>
  </div>
  <div class="spread"><span>Device capacity</span><b>${bytes(s.capacity)}</b></div>
  <div class="gauge"><div style="width:${s.capacity ? Math.min(100, s.memory / s.capacity * 100) : 0}%" class="${s.memory > s.capacity ? 'over' : ''}"></div></div>`
}

export function timeline(layers) {
  const values = layers.map(l => l.ops.reduce((s,o) => s + o.seconds, 0) * l.count)
  const total = values.reduce((a,b) => a + b, 0)
  return `<div class="timeline">${layers.map((l,i) => `<button data-layer="${i}" style="flex-grow:${total ? values[i] / total * 100 : 1}" title="${html(l.name)} · ${time(values[i])}" aria-label="${html(l.name)}"></button>`).join('')}</div>
    <div class="timings">${layers.map((l,i) => `<button data-layer="${i}"><i></i>${html(l.name)} × ${l.count}<b>${time(values[i])}</b></button>`).join('')}</div>`
}

export function operators(ops, selected) {
  const peak = Math.max(1e-30, ...ops.map(op => op.seconds))
  return `<div class="scroll"><table>
    <thead><tr><th>Operator</th><th>Bound by</th><th>Work</th><th>Traffic</th><th>OP/byte</th><th>Latency</th></tr></thead>
    <tbody>${ops.map((op,i) => `<tr class="${i === selected ? 'chosen' : ''}" data-op="${i}">
      <td><button data-op="${i}">${label(op)}</button></td>
      <td><i class="${color(op)}"></i>${html(op.bound)}</td>
      <td>${number(op.flops, 'OP')}</td><td>${bytes(op.bytes)}</td>
      <td>${op.bytes ? number(intensity(op)) : '—'}</td>
      <td><span class="bar ${color(op)}" style="--value:${op.seconds / peak * 100}%"></span>${time(op.seconds)}</td>
    </tr>`).join('')}</tbody>
  </table></div>`
}
