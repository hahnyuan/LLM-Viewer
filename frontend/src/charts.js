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

// Expand grouped cost traces into their actual execution order. Loop iterations
// are distinct blocks even when they use the same weights.
export function networkBlocks(layers) {
  const blocks = []
  for (const [group, layer] of layers.entries()) {
    const {ops, kind} = layer
    const totals = {seconds:0, flops:0, bytes:0}
    const duration = {memory:0, compute:0, communication:0}
    for (const op of ops) {
      totals.seconds += op.seconds
      totals.flops += op.flops
      if (op.bound !== 'communication') totals.bytes += op.bytes
      duration[op.bound] += op.seconds
    }
    const bound = Object.keys(duration).sort((a,b) => duration[b] - duration[a])[0]
    const positions = layer.positions?.length ? layer.positions :
      Array.from({length:layer.count}, (_,i) => i + 1)
    const type = kind === 'vision' ? 0 : kind === 'embedding' ? 1 : kind === 'output' ? 3 : 2
    const subtype = layer.name.replace(/^\d+ · /, '')
    for (const position of positions) {
      const name = type === 2 ? 'Block ' + position :
        layer.count > 1 ? 'Vision ' + position : layer.name
      blocks.push({...totals, group, position, type, name, bound,
        subtitle:type === 2 ? subtype : ops.length + (ops.length === 1 ? ' op' : ' ops'),
        input:ops[0].input, output:(ops.find(op => op.name === "LM head") || ops.at(-1)).output})
    }
  }
  return blocks.sort((a,b) => a.type - b.type ||
    (a.type === 2 ? a.position - b.position : a.group - b.group || a.position - b.position))
}

export function network(blocks, available) {
  const width = 106, height = 58, dx = 132, dy = 80
  const columns = Math.min(blocks.length, Math.max(3, Math.floor((available - 6) / dx)))
  const w = columns * dx + 6
  const h = Math.ceil(blocks.length / columns) * dy + 8
  const edges = []
  const nodes = blocks.map((block, index) => {
    const row = Math.floor(index / columns)
    const offset = index % columns
    const reverse = row % 2 === 1
    const x = (reverse ? columns - offset - 1 : offset) * dx + 16
    const y = 15 + row * dy
    if (index) {
      const path = offset === 0 ? `M${x + width / 2} ${y - dy + height}V${y - 2}` :
        reverse ? `M${x + dx} ${y + height / 2}H${x + width + 2}` :
                  `M${x + width - dx} ${y + height / 2}H${x - 2}`
      edges.push(`<path class="edge" d="${path}" marker-end="url(#flow)"/>`)
    }
    const title = `${label(block)} · ${html(block.subtitle)} · ${time(block.seconds)}`
    return `<g class="node ${color(block)}" tabindex="0" role="button" data-block="${index}"
        aria-label="${title}" transform="translate(${x} ${y})">
      <title>${title}</title>
      <rect class="tile" width="${width}" height="${height}" rx="8"/>
      <text x="9" y="16" ${block.name.length > 12 ? 'textLength="85" lengthAdjust="spacingAndGlyphs"' : ''}>${label(block)}</text>
      <text class="kind" x="9" y="32">${html(block.subtitle)}</text>
      <text class="cost" x="9" y="48">${time(block.seconds)}</text>
      <circle cx="93" cy="44" r="3.5" fill="currentColor"/>
    </g>`
  })
  return `<svg class="dag network" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-label="Full network in execution order">
    <defs><marker id="flow" markerWidth="5" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L5 3 0 6Z" fill="#9aaeb6"/></marker></defs>
    ${edges.join('')}${nodes.join('')}
  </svg>`
}

// Each skipped column has a reserved, empty lane. This lets long edges pass
// through the graph without sharing rails or cutting through an operator.
export function layout(ops) {
  const nodes = ops.map((op, index) => ({op, index, order:index, incoming:[], outgoing:[]}))
  const seen = new Map()
  const columns = []
  for (const node of nodes) {
    const parents = node.op.inputs.map(name => seen.get(name))
    node.depth = Math.max(0, ...parents.map(p => p.depth + 1))
    if (!columns[node.depth]) columns[node.depth] = []
    columns[node.depth].push(node)
    for (const parent of parents) {
      const edge = {parent, node, via:[]}
      parent.outgoing.push(edge)
      node.incoming.push(edge)
    }
    seen.set(node.op.name, node)
  }

  const edges = nodes.flatMap(n => n.incoming)
  for (const edge of edges) {
    const {parent, node} = edge
    const order = parent.outgoing.length > 1 ? node.index : parent.index
    for (let depth = parent.depth + 1; depth < node.depth; depth++) {
      const lane = {depth, order}
      columns[depth].push(lane)
      edge.via.push(lane)
    }
  }
  const split = columns.findIndex(col => col.some(n => n.op?.name === 'FFN norm'))
  const fold = split > 0 ? split : columns.length
  const length = Math.max(fold, columns.length - fold)
  const width = 136, height = 62, pitch = 182
  const w = 76 + length * pitch - (pitch - width)
  const band = cols => cols.length ? Math.max(...cols.map(c => c.length)) * 80 + 20 : 0
  const top = band(columns.slice(0, fold))
  const bottom = band(columns.slice(fold))
  for (const col of columns) {
    col.sort((a,b) => a.order - b.order)
    col.forEach((n, i) => {
      n.back = n.depth >= fold
      const index = n.back ? length - 1 - (n.depth - fold) : n.depth
      n.x = 38 + index * pitch
      n.y = (n.back ? top + bottom / 2 : top / 2) + 80 * (i - (col.length - 1) / 2)
    })
  }
  // Fan out in the same order as the destinations, including virtual lanes.
  for (const node of nodes) {
    const sourceY = e => (e.via.at(-1) || e.parent).y
    const targetY = e => (e.via[0] || e.node).y
    node.incoming.sort((a,b) => sourceY(a) - sourceY(b))
    node.outgoing.sort((a,b) => targetY(a) - targetY(b))
  }

  const port = (list, edge) => (list.indexOf(edge) - (list.length - 1) / 2) * 15
  for (const edge of edges) {
    const {parent, node, via} = edge
    const dir = parent.back ? -1 : 1
    let x = parent.x + (parent.back ? 0 : width)
    let y = parent.y + port(parent.outgoing, edge)
    const end = node.x + (node.back ? width : 0)
    const target = node.y + port(node.incoming, edge)
    let d = `M${x} ${y}`
    if (parent.back !== node.back) {
      const outer = w - 12
      d += ` H${outer-10} q10 0 10 10 V${target-10} q0 10 -10 10 H${end}`
    } else {
      for (const lane of [...via, node]) {
        const dest = lane.x + (lane.back ? width : 0)
        const nextY = lane === node ? target : lane.y
        d += ` C${x+22*dir} ${y} ${dest-22*dir} ${nextY} ${dest} ${nextY}`
        if (lane !== node) {
          x = dest + dir * width
          y = nextY
          d += ` H${x}`
        }
      }
    }
    edge.d = d
  }
  return {nodes, edges, width, height, w, h:top + bottom}
}

export function graph(ops, selected) {
  const {nodes, edges, width, height, w, h} = layout(ops)
  const paths = edges.map(({parent, node, d}) => {
    const active = parent.index === selected || node.index === selected
    return `<path d="${d}" class="edge ${active ? 'active' : ''}" marker-end="url(#arrow)"/>`
  })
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

export function precisionCode({w_bits, a_bits, kv_bits}) {
  return `W${w_bits}A${a_bits}KV${kv_bits}`
}

// Prefer standard widths for one-click changes. The server recalculates on click.
export function memoryAdvice(s, c) {
  if (s.memory <= s.capacity) return null
  const excess = s.memory - s.capacity
  const fixed = s.weights + s.metadata
  const variable = s.memory - fixed
  const batch = s.max_batch > 0 && s.max_batch < c.batch
    ? {change:{batch:s.max_batch}, label:`Try batch size ${s.max_batch}`} : null

  if (batch && variable > fixed) return batch
  for (const bits of [16, 8, 4]) {
    if (bits >= c.w_bits) continue
    const raw = s.weights * bits / c.w_bits
    const scales = bits < 16 ? raw * 8 / bits * 2 / 128 : 0
    if (raw + scales + variable <= s.capacity) {
      return {change:{w_bits:bits}, label:`Try ${bits}-bit weights`}
    }
  }
  if (batch) return batch
  for (const bits of [16, 8, 4]) {
    if (bits < c.kv_bits && s.cache * (c.kv_bits - bits) >= excess * c.kv_bits) {
      return {change:{kv_bits:bits}, label:`Try ${bits}-bit cache`}
    }
  }
  if (!c.flash && s.activations > excess) {
    return {change:{flash:true}, label:'Try FlashAttention'}
  }
  return {hint: fixed >= s.capacity
    ? 'Try a smaller model or distribute its weights across more devices.'
    : 'Shorten the context or choose a device with more memory.'}
}

export const memoryIcon = '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M10.3 4.2a2 2 0 0 1 3.4 0L22 19a1.5 1.5 0 0 1-1.3 2.2H3.3A1.5 1.5 0 0 1 2 19Z M12 9v5 M12 17h.01"/></svg>'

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

export function operators(ops, selected, title = 'Operator') {
  const peak = Math.max(1e-30, ...ops.map(op => op.seconds))
  return `<div class="scroll"><table>
    <thead><tr><th>${title}</th><th>Bound by</th><th>Work</th><th>Traffic</th><th>OP/byte</th><th>Latency</th></tr></thead>
    <tbody>${ops.map((op,i) => `<tr class="${i === selected ? 'chosen' : ''}" data-op="${i}">
      <td><button data-op="${i}">${label(op)}</button></td>
      <td><i class="${color(op)}"></i>${html(op.bound)}</td>
      <td>${number(op.flops, 'OP')}</td><td>${bytes(op.bytes)}</td>
      <td>${op.bytes ? number(intensity(op)) : '—'}</td>
      <td><span class="bar ${color(op)}" style="--value:${op.seconds / peak * 100}%"></span>${time(op.seconds)}</td>
    </tr>`).join('')}</tbody>
  </table></div>`
}
