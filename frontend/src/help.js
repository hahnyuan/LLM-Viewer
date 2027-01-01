import {html} from './charts.js'
import {sections, terms} from './reference.js'

// The hint follows its input on keyboard focus and its label on hover.
// Touch users can tap the small question mark without opening the input.
let anchor, timer
const tip = document.createElement('div')
tip.className = 'hint'
tip.setAttribute('role', 'tooltip')
tip.id = 'parameter-help'

export function hideHelp() {
  clearTimeout(timer)
  tip.remove()
  anchor = null
}

function showHelp(target) {
  hideHelp()
  const term = terms.get(target.dataset.help)
  if (!term || !target.isConnected) return
  anchor = target
  tip.innerHTML = `<strong>${html(term.title)}</strong>${html(term.hint)}`
  // A modal lives in the top layer; a tooltip in the body would be behind it.
  const dialog = target.closest('dialog')
  ;(dialog || document.body).append(tip)
  const box = target.getBoundingClientRect()
  const {width, height} = tip.getBoundingClientRect()
  const beside = box.right + width + 12 < innerWidth
  const x = beside ? box.right + 10 : Math.max(8, Math.min(innerWidth - width - 8, box.left))
  const y = beside ? box.top + (box.height - height) / 2 :
    box.top > height + 10 ? box.top - height - 8 : box.bottom + 8
  tip.style.left = x + 'px'
  tip.style.top = Math.max(8, Math.min(innerHeight - height - 8, y)) + 'px'
}

export function explainFields(container) {
  for (const field of container.querySelectorAll('input, select, button[data-picker]')) {
    const {name, id, value} = field
    const key = name === 'stage' ? value :
      name === 'link_gbps' && field.form?.id === 'custom' ? 'device_link' : name || id
    const term = terms.get(key)
    if (!term) continue
    const label = field.closest('label')
    const target = label || field
    if (target.dataset.help) continue
    target.dataset.help = key
    field.setAttribute('aria-description', term.hint)
    if (!label || field.type === 'radio') continue
    const title = document.createElement('span')
    title.className = 'field-name'
    title.append(label.firstChild)
    title.insertAdjacentHTML('beforeend', '<span class="hint-icon" aria-hidden="true">?</span>')
    label.prepend(title)
  }
}

document.addEventListener('pointerover', e => {
  const target = e.target.closest('[data-help]')
  if (!target || e.pointerType === 'touch' || target.contains(e.relatedTarget)) return
  hideHelp()
  timer = setTimeout(() => showHelp(target), 280)
})
document.addEventListener('pointerout', e => {
  const target = e.target.closest('[data-help]')
  if (target && e.pointerType !== 'touch' && !target.contains(e.relatedTarget)) hideHelp()
})
document.addEventListener('focusin', e => {
  const target = e.target.closest('[data-help]')
  if (target && e.target.matches(':focus-visible')) showHelp(target)
})
document.addEventListener('click', e => {
  const target = e.target.closest('[data-help]')
  if (!target || !e.target.closest('.hint-icon')) return
  e.preventDefault()
  showHelp(target)
})
document.addEventListener('pointerdown', hideHelp)
document.addEventListener('focusout', hideHelp)
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && anchor) {
    e.preventDefault()
    hideHelp()
  }
})
window.addEventListener('scroll', hideHelp, true)
window.addEventListener('resize', hideHelp)

export function renderDocs(view) {
  view.innerHTML = `<div class="reference">
    <div class="docs-head">
      <div class="kicker">LLM Viewer · Reference</div>
      <h1>Parameters and metrics</h1>
      <p>Estimates use tensor shapes and device specifications. The viewer does not run model weights or measure a serving engine.</p>
      <input type="search" id="term-search" placeholder="Find a term, e.g. TTFT, KV or bandwidth" aria-label="Search the reference">
    </div>
    <div class="docs-layout">
      <div class="docs-index" role="navigation" aria-label="Reference sections">
        ${sections.map(([title], i) => `<button data-section="${i}">${html(title)}</button>`).join('')}
      </div>
      <div class="docs-content">
        <p id="no-terms" hidden>No matching terms. Try a shorter search.</p>
        ${sections.map(([title, rows], i) => `<section class="panel docs" id="section-${i}">
          <h2 tabindex="-1">${html(title)}</h2>
          <dl>${rows.map(([id, label, hint, detail]) => `<div data-term="${id}">
            <dt>${html(label)}</dt><dd>${html(hint)}${detail ? ' ' + html(detail) : ''}</dd>
          </div>`).join('')}</dl>
        </section>`).join('')}
        <footer><a href="https://github.com/hahnyuan/LLM-Viewer/blob/main/docs/estimates.md">Worked example ↗</a>
          · <a href="https://arxiv.org/abs/2402.16363">LLM Viewer paper ↗</a></footer>
      </div>
    </div>
  </div>`
  const input = view.querySelector('#term-search')
  const buttons = [...view.querySelectorAll('[data-section]')]
  const panels = [...view.querySelectorAll('.docs')]
  buttons.forEach((button, i) => {
    button.onclick = () => {
      panels[i].querySelector('h2').focus({preventScroll:true})
      panels[i].scrollIntoView({block:'start'})
    }
  })
  input.oninput = () => {
    const query = input.value.trim().toLowerCase()
    panels.forEach((panel, i) => {
      const heading = sections[i][0].toLowerCase()
      const rows = [...panel.querySelectorAll('[data-term]')]
      for (const row of rows) {
        row.hidden = ![heading, row.dataset.term, row.textContent].join(' ').toLowerCase().includes(query)
      }
      buttons[i].hidden = panel.hidden = rows.every(row => row.hidden)
    })
    view.querySelector('#no-terms').hidden = panels.some(panel => !panel.hidden)
  }
}
