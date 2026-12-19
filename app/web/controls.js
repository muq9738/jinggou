// Custom accessible <select> popovers matching JingGou Studio's graphite/alabaster tokens.
// The native <select> stays in the DOM (visually hidden) as the single source of truth
// so forms, event listeners, and automated selectOption() calls keep working unchanged.

const ENHANCED = new WeakMap()
const VALUE_DESC = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')
const INDEX_DESC = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'selectedIndex')

let activeMenu = null
let globalBound = false
let nextListId = 1

function closeActiveMenu(restoreFocus = false) {
  if (!activeMenu) return
  const menu = activeMenu
  activeMenu = null
  menu.close(restoreFocus)
}

function bindGlobalListeners() {
  if (globalBound) return
  globalBound = true
  document.addEventListener('pointerdown', event => {
    if (activeMenu && !activeMenu.root.contains(event.target) && !activeMenu.popover.contains(event.target)) {
      closeActiveMenu(false)
    }
  })
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && activeMenu) {
      event.preventDefault()
      event.stopPropagation()
      closeActiveMenu(true)
    }
  })
  window.addEventListener('resize', () => closeActiveMenu(false))
  window.addEventListener('scroll', event => {
    if (activeMenu && !activeMenu.popover.contains(event.target)) {
      activeMenu.reposition()
    }
  }, true)
}

function enhanceOne(select) {
  if (!(select instanceof HTMLSelectElement)) return null
  if (select.multiple || select.size > 1 || select.dataset.nativeSelect === 'true') return null
  if (ENHANCED.has(select)) {
    ENHANCED.get(select).sync()
    return ENHANCED.get(select)
  }
  bindGlobalListeners()

  const listId = `jg-select-list-${nextListId++}`
  const wrap = document.createElement('div')
  wrap.className = 'jg-select'
  if (select.className) {
    wrap.className += ' ' + select.className.split(/\s+/).filter(Boolean).map(c => `jg-select--${c}`).join(' ')
  }

  const trigger = document.createElement('button')
  trigger.type = 'button'
  trigger.className = 'jg-select-trigger'
  trigger.setAttribute('role', 'combobox')
  trigger.setAttribute('aria-haspopup', 'listbox')
  trigger.setAttribute('aria-expanded', 'false')
  trigger.setAttribute('aria-controls', listId)
  if (select.getAttribute('aria-label')) trigger.setAttribute('aria-label', select.getAttribute('aria-label'))
  if (select.getAttribute('aria-describedby')) trigger.setAttribute('aria-describedby', select.getAttribute('aria-describedby'))

  const labelSpan = document.createElement('span')
  labelSpan.className = 'jg-select-label'
  const chevron = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  chevron.setAttribute('viewBox', '0 0 16 16')
  chevron.setAttribute('fill', 'none')
  chevron.setAttribute('class', 'jg-select-chevron')
  chevron.setAttribute('aria-hidden', 'true')
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path')
  path.setAttribute('d', 'M4.5 6.25 8 9.75l3.5-3.5')
  path.setAttribute('stroke', 'currentColor')
  path.setAttribute('stroke-width', '1.5')
  path.setAttribute('stroke-linecap', 'round')
  path.setAttribute('stroke-linejoin', 'round')
  chevron.appendChild(path)
  trigger.append(labelSpan, chevron)

  const popover = document.createElement('div')
  popover.className = 'jg-select-popover'
  popover.id = listId
  popover.setAttribute('role', 'listbox')
  popover.hidden = true

  select.parentNode.insertBefore(wrap, select)
  select.classList.add('jg-select-native')
  select.tabIndex = -1
  wrap.append(select, trigger)

  // Match visibility when callers toggle select.hidden
  const syncHidden = () => {
    wrap.hidden = Boolean(select.hidden)
  }

  let focusedIndex = -1
  let typeBuffer = ''
  let typeTimer = null

  const getOptions = () => Array.from(select.options)

  const sync = () => {
    syncHidden()
    const opts = getOptions()
    const idx = INDEX_DESC.get.call(select)
    const selected = opts[idx] || opts.find(o => o.selected) || opts[0]
    labelSpan.textContent = selected ? selected.textContent : ''
    trigger.disabled = Boolean(select.disabled)
    wrap.classList.toggle('is-disabled', Boolean(select.disabled))
    if (select.disabled && activeMenu?.root === wrap) closeActiveMenu(false)
    if (activeMenu?.root === wrap) renderOptions()
  }

  const highlight = idx => {
    const items = Array.from(popover.querySelectorAll('.jg-select-option'))
    focusedIndex = idx
    items.forEach((btn, i) => {
      const active = i === idx
      btn.classList.toggle('is-active', active)
      if (active) {
        trigger.setAttribute('aria-activedescendant', btn.id)
        btn.scrollIntoView({ block: 'nearest' })
      }
    })
  }

  const selectIndex = idx => {
    const opts = getOptions()
    const opt = opts[idx]
    if (!opt || opt.disabled) return
    const changed = INDEX_DESC.get.call(select) !== idx
    INDEX_DESC.set.call(select, idx)
    sync()
    closeActiveMenu(true)
    if (changed) {
      select.dispatchEvent(new Event('input', { bubbles: true }))
      select.dispatchEvent(new Event('change', { bubbles: true }))
    }
  }

  const renderOptions = () => {
    const opts = getOptions()
    const curIdx = INDEX_DESC.get.call(select)
    popover.replaceChildren(...opts.map((opt, idx) => {
      const btn = document.createElement('button')
      btn.type = 'button'
      btn.id = `${listId}-opt-${idx}`
      btn.className = 'jg-select-option'
      btn.setAttribute('role', 'option')
      btn.setAttribute('aria-selected', String(idx === curIdx))
      btn.disabled = Boolean(opt.disabled)
      btn.classList.toggle('is-selected', idx === curIdx)
      const txt = document.createElement('span')
      txt.textContent = opt.textContent
      const check = document.createElement('span')
      check.className = 'jg-select-check'
      check.textContent = idx === curIdx ? '✓' : ''
      btn.append(txt, check)
      btn.addEventListener('pointerenter', () => { if (!opt.disabled) highlight(idx) })
      btn.addEventListener('click', () => selectIndex(idx))
      return btn
    }))
    highlight(curIdx >= 0 ? curIdx : 0)
  }

  const reposition = () => {
    const rect = trigger.getBoundingClientRect()
    const vw = window.innerWidth
    const vh = window.innerHeight
    const width = Math.max(rect.width, 148)
    popover.style.minWidth = `${Math.min(width, vw - 16)}px`
    popover.style.maxWidth = `${Math.min(Math.max(width, 280), vw - 16)}px`
    const estH = Math.min(popover.scrollHeight || 220, 280)
    const spaceBelow = vh - rect.bottom - 10
    const openUp = spaceBelow < Math.min(estH, 160) && rect.top > spaceBelow
    const left = Math.max(8, Math.min(rect.left, vw - Math.min(width, vw - 16) - 8))
    popover.style.left = `${left}px`
    if (openUp) {
      popover.style.top = 'auto'
      popover.style.bottom = `${vh - rect.top + 4}px`
      popover.style.maxHeight = `${Math.max(120, Math.min(280, rect.top - 12))}px`
    } else {
      popover.style.bottom = 'auto'
      popover.style.top = `${rect.bottom + 4}px`
      popover.style.maxHeight = `${Math.max(120, Math.min(280, spaceBelow))}px`
    }
  }

  const open = () => {
    if (select.disabled) return
    if (activeMenu?.root === wrap) {
      closeActiveMenu(true)
      return
    }
    closeActiveMenu(false)
    renderOptions()
    document.body.appendChild(popover)
    popover.hidden = false
    reposition()
    trigger.setAttribute('aria-expanded', 'true')
    wrap.classList.add('is-open')
    activeMenu = { root: wrap, popover, close, reposition }
  }

  const close = (restoreFocus = false) => {
    popover.hidden = true
    if (popover.parentNode === document.body) popover.remove()
    trigger.setAttribute('aria-expanded', 'false')
    trigger.removeAttribute('aria-activedescendant')
    wrap.classList.remove('is-open')
    if (restoreFocus) trigger.focus()
  }

  const moveFocus = delta => {
    const opts = getOptions()
    if (!opts.length) return
    let idx = focusedIndex
    for (let step = 0; step < opts.length; step++) {
      idx = (idx + delta + opts.length) % opts.length
      if (!opts[idx].disabled) {
        highlight(idx)
        return
      }
    }
  }

  trigger.addEventListener('click', open)
  trigger.addEventListener('keydown', event => {
    const opts = getOptions()
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault()
      if (activeMenu?.root !== wrap) open()
      else moveFocus(event.key === 'ArrowDown' ? 1 : -1)
      return
    }
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      if (activeMenu?.root === wrap) {
        if (focusedIndex >= 0) selectIndex(focusedIndex)
      } else {
        open()
      }
      return
    }
    if (event.key === 'Home' && activeMenu?.root === wrap) {
      event.preventDefault()
      const first = opts.findIndex(o => !o.disabled)
      if (first >= 0) highlight(first)
      return
    }
    if (event.key === 'End' && activeMenu?.root === wrap) {
      event.preventDefault()
      for (let i = opts.length - 1; i >= 0; i--) {
        if (!opts[i].disabled) { highlight(i); break }
      }
      return
    }
    if (event.key.length === 1 && !event.metaKey && !event.ctrlKey && !event.altKey) {
      clearTimeout(typeTimer)
      typeBuffer += event.key.toLowerCase()
      typeTimer = setTimeout(() => { typeBuffer = '' }, 500)
      const match = opts.findIndex(o => !o.disabled && o.textContent.trim().toLowerCase().startsWith(typeBuffer))
      if (match >= 0) {
        if (activeMenu?.root === wrap) highlight(match)
        else {
          INDEX_DESC.set.call(select, match)
          sync()
          select.dispatchEvent(new Event('input', { bubbles: true }))
          select.dispatchEvent(new Event('change', { bubbles: true }))
        }
      }
    }
  })

  // Keep programmatic select.value = ... and select.selectedIndex = ... in sync.
  Object.defineProperty(select, 'value', {
    configurable: true,
    get() { return VALUE_DESC.get.call(this) },
    set(v) { VALUE_DESC.set.call(this, v); sync() },
  })
  Object.defineProperty(select, 'selectedIndex', {
    configurable: true,
    get() { return INDEX_DESC.get.call(this) },
    set(v) { INDEX_DESC.set.call(this, v); sync() },
  })

  select.addEventListener('change', sync)
  select.addEventListener('input', sync)

  const observer = new MutationObserver(sync)
  observer.observe(select, {
    childList: true,
    subtree: true,
    characterData: true,
    attributes: true,
    attributeFilter: ['disabled', 'hidden', 'selected', 'label', 'aria-label'],
  })

  // Focus native <select> forwards to visible trigger.
  select.addEventListener('focus', () => { trigger.focus() })

  const handle = { sync, close, destroy() { observer.disconnect() } }
  ENHANCED.set(select, handle)
  sync()
  return handle
}

export function enhanceSelects(root = document) {
  if (!root || typeof root.querySelectorAll !== 'function') return
  for (const sel of root.querySelectorAll('select')) {
    enhanceOne(sel)
  }
}

export function refreshSelect(el) {
  if (el && ENHANCED.has(el)) ENHANCED.get(el).sync()
}

export function refreshAllSelects(root = document) {
  if (!root || typeof root.querySelectorAll !== 'function') return
  for (const sel of root.querySelectorAll('select')) {
    refreshSelect(sel)
  }
}
