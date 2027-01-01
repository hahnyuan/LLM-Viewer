import {html, number} from './charts.js'

const searchIcon = '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/></svg>'

export function pickerField(key, label, value) {
  return `<label>${label}<button type="button" name="${key}" data-picker="${key}"
    class="picker-field" aria-haspopup="dialog" aria-label="${label}: ${html(value)}">
    <span>${html(value)}</span>${searchIcon}</button></label>`
}

const normalize = text => text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '')

const modelSizes = ['<10B', '10–100B', '100B–1T', '>1T']

export function segmentOf(item) {
  if (item.params == null) return item.segment
  if (item.params < 10e9) return modelSizes[0]
  if (item.params < 100e9) return modelSizes[1]
  if (item.params <= 1e12) return modelSizes[2]
  return modelSizes[3]
}

export function segmentFilters(isModel) {
  const options = isModel ? modelSizes : ['Consumer', 'Server', 'Workstation', 'Edge']
  return `<div class="segments" role="group" aria-label="${isModel ? 'Total parameters' : 'Device class'}">
    ${['', ...options].map(segment =>
      `<button type="button" data-segment="${html(segment)}" aria-pressed="${!segment}">${html(segment || 'All')}</button>`).join('')}
  </div>`
}

export function filterPresets(items, vendor, query, segment = '') {
  const capacity = items[0]?.memory_gb && query.match(/\b(\d+(?:\.\d+)?)\s*gb\b/i)
  const text = capacity ? query.replace(capacity[0], '') : query
  const words = text.trim().split(/\s+/).map(normalize)
  return items.filter(item => {
    if (segment && segmentOf(item) !== segment) return false
    if (capacity && Number(item.memory_gb) !== Number(capacity[1])) return false
    if (vendor && (item.vendor || 'Custom') !== vendor) return false
    const fields = [item.name, item.id, item.vendor, item.family, item.series, item.variant,
      item.segment, item.released, ...(item.kinds || [])]
    if (item.memory_gb) fields.push(item.memory_gb + ' GB')
    const haystack = fields.filter(Boolean).map(normalize)
    return words.every(word => haystack.some(text => text.includes(word)))
  })
}

// Filter individual SKUs first. Only a declared series within one vendor can
// group rows; models and standalone devices keep their original positions.
export function seriesKey(item) {
  return item.series && item.variant ? JSON.stringify([item.vendor, item.series]) : item
}

export function groupVariants(items) {
  const groups = new Map()
  for (const item of items) {
    const key = seriesKey(item)
    if (!groups.has(key)) groups.set(key, [])
    groups.get(key).push(item)
  }
  return [...groups.values()]
}

function familyRow(items, multiple) {
  const {series, vendor, segment} = items[0]
  return `<div class="family-row" role="group" aria-label="${html(series)}">
    <div class="family-title"><b>${html(series)}</b><small>${html(vendor)} · ${html(segment)}</small></div>
    <div class="family-options">${items.map(item => `
      <button type="button" class="variant-choice" data-id="${html(item.id)}" title="${html(item.name)}"
        aria-label="${html(series)} · ${html(item.variant)}">
        <span>${html(item.variant)}<small>${item.variant.includes('GB') ? '' : item.memory_gb + ' GB · '}${item.bandwidth_gbps} GB/s</small></span>
        <span class="pick-check${multiple ? ' square' : ''}" aria-hidden="true"></span>
      </button>`).join('')}</div>
  </div>`
}

function row(item, isModel, checked, multiple) {
  const spec = isModel
    ? number(item.params).replace(/ G$/, 'B') + ' params'
    : item.memory_gb + ' GB'
  const detail = isModel ? item.family :
    [item.segment, item.bandwidth_gbps + ' GB/s', item.unified && 'Unified'].filter(Boolean).join(' · ')
  return `<button class="choice" data-id="${html(item.id)}" aria-pressed="${checked}">
    <span class="choice-name">${html(item.name)}<small>${html(item.vendor || 'Custom')} · ${html(detail)}</small></span>
    <span class="choice-spec">${html(spec)}<small>${html(item.released || '')}</small></span>
    <span aria-hidden="true" class="pick-check ${multiple ? 'square' : ''}">${checked ? '✓' : ''}</span>
  </button>`
}

// Single selections take effect immediately. A sweep edits a private draft.
export function openPicker({key, items, selected, onPick}) {
  const isModel = key === 'model'
  const multiple = key === 'devices'
  const title = isModel ? 'Choose a model' : multiple ? 'Compare devices' : 'Choose hardware'
  const prompt = isModel ? 'Model, family or ID' : 'Device, vendor or memory'
  const draft = new Set(selected)
  const vendors = [...new Set(items.map(item => item.vendor || 'Custom'))]
  const dialog = document.createElement('dialog')
  dialog.className = 'picker'
  dialog.setAttribute('aria-labelledby', 'picker-title')
  dialog.innerHTML = `
    <div class="picker-top">
      <div class="spread"><h2 id="picker-title">${title}</h2>
        <button type="button" class="picker-close" aria-label="Close">×</button></div>
      <div class="picker-search">${searchIcon}
        <input type="search" autofocus autocomplete="off" aria-label="${prompt}" placeholder="${prompt}">
      </div>
      ${segmentFilters(isModel)}
    </div>
    <div class="picker-body">
      <div class="vendors" role="group" aria-label="Filter by vendor">
        ${['', ...vendors].map(name => `<button data-vendor="${html(name)}">${html(name || 'All vendors')}</button>`).join('')}
      </div>
      <div class="choices" role="group" aria-label="Search results"></div>
    </div>
    <div class="picker-foot">
      <span role="status"></span>
      ${multiple ? '<button class="link clear-picks">Clear</button><button class="primary apply-picks">Apply selection</button>'
        : '<small>↑ ↓ Navigate · Enter Select · Esc Close</small>'}
    </div>`

  const search = dialog.querySelector('input')
  const choices = dialog.querySelector('.choices')
  const status = dialog.querySelector('[role=status]')
  const apply = dialog.querySelector('.apply-picks')
  const vendorButtons = dialog.querySelectorAll('[data-vendor]')
  let vendor = ''
  let segment = ''

  function updateSelection() {
    const full = draft.size >= 16
    for (const button of choices.querySelectorAll('[data-id]')) {
      const picked = draft.has(button.dataset.id)
      button.setAttribute('aria-pressed', String(picked))
      button.querySelector('.pick-check').textContent = picked ? '✓' : ''
      button.disabled = full && !picked
    }
    if (multiple) {
      apply.disabled = draft.size === 0
      status.textContent = `${draft.size} / 16 selected`
    }
  }

  function render() {
    for (const button of dialog.querySelectorAll('[data-segment]')) {
      button.setAttribute('aria-pressed', String(button.dataset.segment === segment))
    }
    const available = new Set(items.filter(d => !segment || segmentOf(d) === segment).map(d => d.vendor || 'Custom'))
    if (!available.has(vendor)) vendor = ''
    for (const button of vendorButtons) {
      button.hidden = !!button.dataset.vendor && !available.has(button.dataset.vendor)
      button.setAttribute('aria-pressed', String(button.dataset.vendor === vendor))
    }
    const matches = filterPresets(items, vendor, search.value, segment)
    choices.innerHTML = groupVariants(matches).map(group => {
      const item = group[0]
      return item.variant ? familyRow(group, multiple) : row(item, isModel, draft.has(item.id), multiple)
    }).join('') ||
      '<div class="picker-empty">No matches. Try another name or vendor.<button class="link reset-search">Clear filters</button></div>'
    choices.scrollTop = 0
    status.textContent = `${matches.length} of ${items.length} ${isModel ? 'models' : 'profiles'}`
    updateSelection()
  }

  function accept(ids) {
    dialog.close()
    onPick(ids)
  }

  search.oninput = render
  dialog.onclick = event => {
    const button = event.target.closest('button')
    if (!button) {
      if (event.target === dialog) dialog.close()
      return
    }
    if (button.matches('.picker-close')) dialog.close()
    else if (button === apply) accept([...draft])
    else if (button.matches('.clear-picks')) {
      draft.clear()
      updateSelection()
    } else if (button.matches('.reset-search')) {
      search.value = ''
      vendor = ''
      segment = ''
      render()
      search.focus()
    } else if (button.hasAttribute('data-segment')) {
      segment = button.dataset.segment
      render()
    } else if (button.hasAttribute('data-vendor')) {
      vendor = button.dataset.vendor
      render()
    } else if (button.hasAttribute('data-id')) {
      const id = button.dataset.id
      if (!multiple) return accept([id])
      if (draft.has(id)) draft.delete(id)
      else if (draft.size < 16) draft.add(id)
      updateSelection()
    }
  }
  dialog.onkeydown = event => {
    if (event.isComposing) return
    if (event.key === 'Escape') {
      event.preventDefault()
      dialog.close()
      return
    }
    const inSearch = event.target === search
    if (!inSearch && !event.target.matches('[data-id]')) return
    const rows = Array.from(choices.querySelectorAll('[data-id]:enabled'))
    if (event.key === 'Enter' && inSearch) {
      event.preventDefault()
      rows[0]?.click()
    } else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault()
      const next = rows.indexOf(event.target) + (event.key === 'ArrowDown' ? 1 : -1)
      if (next < 0) search.focus()
      else rows[Math.min(next, rows.length - 1)]?.focus()
    }
  }
  dialog.onclose = () => dialog.remove()
  render()
  document.body.append(dialog)
  dialog.showModal()
  const active = choices.querySelector('[aria-pressed=true]')
  if (active && active.getBoundingClientRect().bottom > choices.getBoundingClientRect().bottom) {
    active.scrollIntoView({block:'center'})
  }
}
