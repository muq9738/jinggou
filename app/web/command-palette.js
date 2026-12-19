// Command Palette (⌘K / Ctrl+K) and Keyboard Shortcuts modal (? / ⌘/).

import { t } from './i18n.js'

let paletteDialog = null
let shortcutsDialog = null
let activeIndex = 0
let currentItems = []
let getCommandsFn = () => []

function fuzzyScore(text, query) {
  if (!query) return 1
  const hay = String(text || '').toLowerCase()
  const needle = query.toLowerCase().trim()
  if (!needle) return 1
  const idx = hay.indexOf(needle)
  if (idx >= 0) return 100 - idx
  let qi = 0
  let score = 0
  for (let i = 0; i < hay.length && qi < needle.length; i++) {
    if (hay[i] === needle[qi]) {
      score += 5
      qi++
    }
  }
  return qi === needle.length ? score : 0
}

function ensurePalette() {
  if (paletteDialog) return paletteDialog
  const d = document.createElement('dialog')
  d.id = 'command-palette-dialog'
  d.className = 'dialog command-palette-dialog'
  d.innerHTML = `
    <div class="cmd-head">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" aria-hidden="true"><circle cx="11" cy="11" r="6.5"/><path d="m20 20-3.6-3.6"/></svg>
      <input type="text" id="cmd-search-input" class="cmd-input" autocomplete="off" spellcheck="false">
      <kbd class="kbd-hint">Esc</kbd>
    </div>
    <div id="cmd-results" class="cmd-results" role="listbox"></div>
  `
  document.body.appendChild(d)

  const input = d.querySelector('#cmd-search-input')
  input.addEventListener('input', () => renderResults(input.value))
  input.addEventListener('keydown', event => {
    if (event.key === 'ArrowDown') {
      event.preventDefault()
      moveSelection(1)
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      moveSelection(-1)
    } else if (event.key === 'Enter') {
      event.preventDefault()
      runSelected()
    }
  })
  d.addEventListener('click', event => {
    if (event.target === d) d.close()
  })

  paletteDialog = d
  return d
}

function moveSelection(delta) {
  if (!currentItems.length) return
  activeIndex = (activeIndex + delta + currentItems.length) % currentItems.length
  const rows = paletteDialog.querySelectorAll('.cmd-item')
  rows.forEach((row, idx) => {
    const selected = idx === activeIndex
    row.classList.toggle('is-active', selected)
    row.setAttribute('aria-selected', String(selected))
    if (selected) row.scrollIntoView({ block: 'nearest' })
  })
}

function runSelected() {
  const item = currentItems[activeIndex]
  if (!item) return
  paletteDialog.close()
  item.run()
}

function renderResults(query = '') {
  const listEl = paletteDialog.querySelector('#cmd-results')
  const scored = getCommandsFn()
    .map(item => ({ item, score: Math.max(fuzzyScore(item.label, query), fuzzyScore(item.keywords || '', query)) }))
    .filter(x => x.score > 0)
    .sort((a, b) => b.score - a.score || (a.item.order || 0) - (b.item.order || 0))
    .slice(0, 40)

  currentItems = scored.map(x => x.item)
  activeIndex = 0

  if (!currentItems.length) {
    const empty = document.createElement('div')
    empty.className = 'cmd-empty'
    empty.textContent = t('cmd.empty')
    listEl.replaceChildren(empty)
    return
  }

  let lastGroup = ''
  const nodes = []
  currentItems.forEach((item, idx) => {
    if (item.group && item.group !== lastGroup && !query) {
      lastGroup = item.group
      const g = document.createElement('div')
      g.className = 'cmd-group-label'
      g.textContent = item.group
      nodes.push(g)
    }
    const btn = document.createElement('button')
    btn.type = 'button'
    btn.className = `cmd-item${idx === 0 ? ' is-active' : ''}`
    btn.setAttribute('role', 'option')
    btn.setAttribute('aria-selected', String(idx === 0))

    const lbl = document.createElement('span')
    lbl.className = 'cmd-item-label'
    lbl.textContent = item.label
    btn.appendChild(lbl)
    if (item.shortcut) {
      const kbd = document.createElement('kbd')
      kbd.className = 'kbd-hint'
      kbd.textContent = item.shortcut
      btn.appendChild(kbd)
    }
    btn.addEventListener('pointerenter', () => {
      activeIndex = idx
      paletteDialog.querySelectorAll('.cmd-item').forEach((r, i) => {
        r.classList.toggle('is-active', i === idx)
        r.setAttribute('aria-selected', String(i === idx))
      })
    })
    btn.addEventListener('click', () => {
      activeIndex = idx
      runSelected()
    })
    nodes.push(btn)
  })
  listEl.replaceChildren(...nodes)
}

export function openCommandPalette(getCommands) {
  if (typeof getCommands === 'function') getCommandsFn = getCommands
  const d = ensurePalette()
  const input = d.querySelector('#cmd-search-input')
  input.placeholder = t('cmd.searchPh')
  input.value = ''
  renderResults('')
  if (!d.open) d.showModal()
  setTimeout(() => input.focus(), 0)
}

export function openShortcutsDialog() {
  if (!shortcutsDialog) {
    const d = document.createElement('dialog')
    d.id = 'shortcuts-dialog'
    d.className = 'dialog small shortcuts-dialog'
    d.innerHTML = `
      <div class="dialog-head">
        <h2 id="sc-title"></h2>
        <button type="button" class="chrome-icon-btn" id="sc-close" aria-label="Close">×</button>
      </div>
      <div id="sc-body" class="dialog-body sc-list"></div>
    `
    document.body.appendChild(d)
    d.querySelector('#sc-close').addEventListener('click', () => d.close())
    d.addEventListener('click', event => {
      if (event.target === d) d.close()
    })
    shortcutsDialog = d
  }
  shortcutsDialog.querySelector('#sc-title').textContent = t('sc.title')
  const rows = [
    ['⌘K', 'sc.cmdPalette'],
    ['/', 'sc.search'],
    ['⌘1–5', 'sc.tabs'],
    ['⌘N', 'sc.newTask'],
    ['⌘\\ / ⌘B', 'sc.sidebar'],
    ['⌘I', 'sc.inspector'],
    ['⌘⇧R', 'sc.refresh'],
    ['? / ⌘/', 'sc.help'],
    ['Esc', 'sc.esc'],
  ]
  shortcutsDialog.querySelector('#sc-body').replaceChildren(...rows.map(([keys, labelKey]) => {
    const row = document.createElement('div')
    row.className = 'sc-row'
    const lbl = document.createElement('span')
    lbl.textContent = t(labelKey)
    const kbd = document.createElement('kbd')
    kbd.className = 'kbd-hint'
    kbd.textContent = keys
    row.append(lbl, kbd)
    return row
  }))
  if (!shortcutsDialog.open) shortcutsDialog.showModal()
}
