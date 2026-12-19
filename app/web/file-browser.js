// In-app loopback filesystem browser & input preflight renderer.
// Used whenever native OS pickers are unavailable (--browser / --headless mode),
// replacing raw window.prompt dialogs with a cohesive modal experience.

import { t } from './i18n.js'

let dialogEl = null
let activeResolver = null
let currentApi = null
let currentState = {
  path: '',
  parent: '',
  mode: 'dir', // dir | file
  filter: '',
  exts: [],
  selectedPath: '',
}

function formatSize(bytes) {
  if (!bytes || bytes <= 0) return ''
  if (bytes >= 1073741824) return `${(bytes / 1073741824).toFixed(2)} GB`
  if (bytes >= 1048576) return `${(bytes / 1048576).toFixed(1)} MB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${bytes} B`
}

function ensureDialog() {
  if (dialogEl) return dialogEl
  const d = document.createElement('dialog')
  d.id = 'file-browser-dialog'
  d.className = 'dialog file-browser-dialog'
  d.innerHTML = `
    <div class="dialog-head">
      <div>
        <span class="dialog-kicker" id="fb-kicker"></span>
        <h2 id="fb-title"></h2>
      </div>
      <button type="button" class="chrome-icon-btn" id="fb-close">×</button>
    </div>
    <div class="fb-toolbar">
      <button type="button" class="secondary-btn fb-up-btn" id="fb-up"></button>
      <input type="text" id="fb-path-input" class="fb-path-input" autocomplete="off" spellcheck="false">
    </div>
    <div class="fb-body">
      <aside class="fb-roots">
        <div class="fb-roots-label" id="fb-roots-label"></div>
        <div id="fb-roots-list" class="fb-roots-list"></div>
      </aside>
      <div class="fb-list-wrap">
        <div id="fb-list" class="fb-list" role="listbox"></div>
        <div id="fb-error" class="fb-error" hidden></div>
      </div>
    </div>
    <div class="dialog-foot fb-foot">
      <code id="fb-selected" class="fb-selected mono-dim"></code>
      <div class="fb-foot-actions">
        <button type="button" class="secondary-btn" id="fb-cancel"></button>
        <button type="button" class="primary-cta" id="fb-confirm"></button>
      </div>
    </div>
  `
  document.body.appendChild(d)

  const closeWith = value => {
    d.close()
    const resolve = activeResolver
    activeResolver = null
    if (resolve) resolve(value)
  }

  d.querySelector('#fb-close').addEventListener('click', () => closeWith(''))
  d.querySelector('#fb-cancel').addEventListener('click', () => closeWith(''))
  d.addEventListener('cancel', event => {
    event.preventDefault()
    closeWith('')
  })
  d.querySelector('#fb-up').addEventListener('click', () => {
    if (currentState.parent) loadDir(currentState.parent)
  })
  d.querySelector('#fb-path-input').addEventListener('keydown', event => {
    if (event.key === 'Enter') {
      event.preventDefault()
      const typed = event.target.value.trim()
      if (typed) loadDir(typed)
    }
  })
  d.querySelector('#fb-confirm').addEventListener('click', () => {
    if (currentState.mode === 'dir') {
      closeWith(currentState.selectedPath || currentState.path)
    } else {
      closeWith(currentState.selectedPath)
    }
  })

  dialogEl = d
  return d
}

function updateLabels() {
  const d = ensureDialog()
  d.querySelector('#fb-kicker').textContent = t('fb.kicker')
  d.querySelector('#fb-close').setAttribute('aria-label', t('common.close'))
  d.querySelector('#fb-title').textContent = currentState.title || t(currentState.mode === 'dir' ? 'fb.title.dir' : 'fb.title.file')
  d.querySelector('#fb-up').textContent = `↑ ${t('fb.up')}`
  d.querySelector('#fb-path-input').placeholder = t('fb.pathPh')
  d.querySelector('#fb-roots-label').textContent = t('fb.roots')
  d.querySelector('#fb-cancel').textContent = t('fb.cancel')
  d.querySelector('#fb-confirm').textContent = t(currentState.mode === 'dir' ? 'fb.selectDir' : 'fb.selectFile')
}

async function loadRoots() {
  const d = ensureDialog()
  const rootsEl = d.querySelector('#fb-roots-list')
  rootsEl.replaceChildren()
  try {
    const res = await currentApi('/api/fs/roots')
    const roots = res.roots || []
    rootsEl.replaceChildren(...roots.map(r => {
      const btn = document.createElement('button')
      btn.type = 'button'
      btn.className = 'fb-root-btn'
      btn.textContent = r.name
      btn.title = r.path
      btn.addEventListener('click', () => loadDir(r.path))
      return btn
    }))
    return roots[0]?.path || ''
  } catch {
    return ''
  }
}

async function loadDir(targetPath) {
  const d = ensureDialog()
  const listEl = d.querySelector('#fb-list')
  const errEl = d.querySelector('#fb-error')
  const pathInput = d.querySelector('#fb-path-input')
  const confirmBtn = d.querySelector('#fb-confirm')
  const selEl = d.querySelector('#fb-selected')
  errEl.hidden = true
  try {
    const res = await currentApi('/api/fs/list', {
      method: 'POST',
      body: JSON.stringify({
        path: targetPath || '',
        filter: currentState.mode === 'dir' ? 'dir' : (currentState.filter || ''),
        exts: currentState.mode === 'dir' ? [] : (currentState.exts || []),
      }),
    })
    currentState.path = res.path || ''
    currentState.parent = res.parent || ''
    currentState.selectedPath = currentState.mode === 'dir' ? currentState.path : ''
    pathInput.value = currentState.path
    d.querySelector('#fb-up').disabled = !currentState.parent
    selEl.textContent = currentState.selectedPath || ''
    confirmBtn.disabled = !currentState.selectedPath

    const entries = res.entries || []
    if (!entries.length) {
      const empty = document.createElement('div')
      empty.className = 'fb-empty'
      empty.textContent = t('fb.empty')
      listEl.replaceChildren(empty)
      return
    }
    listEl.replaceChildren(...entries.map(item => {
      const row = document.createElement('button')
      row.type = 'button'
      row.className = `fb-entry ${item.isDir ? 'is-dir' : 'is-file'}`
      row.setAttribute('role', 'option')
      row.setAttribute('aria-selected', 'false')

      const icon = document.createElement('span')
      icon.className = 'fb-entry-icon'
      icon.textContent = item.isDir ? '▸' : '·'
      const name = document.createElement('span')
      name.className = 'fb-entry-name'
      name.textContent = item.name
      const meta = document.createElement('span')
      meta.className = 'fb-entry-meta'
      meta.textContent = item.isDir ? '' : formatSize(item.size)
      row.append(icon, name, meta)

      row.addEventListener('click', () => {
        for (const el of listEl.querySelectorAll('.fb-entry.is-selected')) {
          el.classList.remove('is-selected')
          el.setAttribute('aria-selected', 'false')
        }
        row.classList.add('is-selected')
        row.setAttribute('aria-selected', 'true')
        if (currentState.mode === 'dir' && item.isDir) {
          currentState.selectedPath = item.path
          selEl.textContent = item.path
          confirmBtn.disabled = false
        } else if (currentState.mode === 'file' && !item.isDir) {
          currentState.selectedPath = item.path
          selEl.textContent = item.path
          confirmBtn.disabled = false
        } else {
          currentState.selectedPath = ''
          selEl.textContent = ''
          confirmBtn.disabled = true
        }
      })
      row.addEventListener('dblclick', () => {
        if (item.isDir) {
          loadDir(item.path)
        } else if (currentState.mode === 'file') {
          currentState.selectedPath = item.path
          d.querySelector('#fb-confirm').click()
        }
      })
      return row
    }))
  } catch (error) {
    errEl.textContent = t('fb.loadErr', { err: error.message || String(error) })
    errEl.hidden = false
    listEl.replaceChildren()
  }
}

export async function openFileBrowser({ api, mode = 'dir', title = '', startPath = '', exts = [], filter = '' }) {
  currentApi = api
  currentState = {
    path: startPath || '',
    parent: '',
    mode,
    title,
    filter,
    exts,
    selectedPath: '',
  }
  const d = ensureDialog()
  updateLabels()
  return new Promise(async resolve => {
    activeResolver = resolve
    if (!d.open) d.showModal()
    const firstRoot = await loadRoots()
    await loadDir(startPath || firstRoot || '')
  })
}

export function renderPreflightCard(container, pf, { withToken = u => u } = {}) {
  if (!container) return
  if (!pf) {
    const empty = document.createElement('p')
    empty.className = 'preflight-empty'
    empty.textContent = t('preflight.empty')
    container.replaceChildren(empty)
    return
  }

  const wrap = document.createElement('div')
  wrap.className = 'preflight-card'

  const pills = document.createElement('div')
  pills.className = 'preflight-pills'
  const addPill = (text, tone = '') => {
    const s = document.createElement('span')
    s.className = `preflight-pill ${tone}`.trim()
    s.textContent = text
    pills.appendChild(s)
  }
  if (pf.kind === 'video') {
    if (pf.width && pf.height) addPill(t('preflight.video', { w: pf.width, h: pf.height }), 'ok')
    if (pf.totalBytes) addPill(formatSize(pf.totalBytes))
  } else {
    if (pf.photoCount) {
      addPill(t(pf.truncated ? 'preflight.photosTrunc' : 'preflight.photos', { count: pf.photoCount }), 'ok')
    }
    if (pf.osgbCount) {
      addPill(t(pf.truncated ? 'preflight.osgbTrunc' : 'preflight.osgb', { count: pf.osgbCount }), 'ok')
    }
    if (pf.totalBytes) addPill(pf.truncated ? `${formatSize(pf.totalBytes)}+` : formatSize(pf.totalBytes))
    if (pf.truncated) {
      addPill(t('preflight.truncatedPill', { limit: pf.maxFiles || 10000 }), 'warn')
    }
    const sampled = pf.gpsSampled || pf.sampledCount || 0
    if (sampled > 0) {
      const pct = Math.round((pf.gpsRatio || 0) * 100)
      const gpsCount = typeof pf.gpsCount === 'number' ? pf.gpsCount : Math.round((pf.gpsRatio || 0) * sampled)
      const isSubset = (pf.photoCount || 0) > sampled || Boolean(pf.truncated)
      const gpsLabel = isSubset
        ? t('preflight.gpsSampled', { pct, gps: gpsCount, sampled })
        : t('preflight.gps', { pct })
      addPill(gpsLabel, pf.gpsRatio > 0 ? 'ok' : 'warn')
    }
    if (pf.droneXmp) addPill(t('preflight.droneXmp'), 'ok')
    if (pf.hasMetadata) addPill(t('preflight.metadata'), 'ok')
  }
  if (pills.childElementCount) wrap.appendChild(pills)

  if (pf.cameras?.length) {
    const cam = document.createElement('div')
    cam.className = 'preflight-meta mono-dim'
    cam.textContent = pf.cameras.join(' · ')
    wrap.appendChild(cam)
  }

  if (pf.previewData) {
    const img = document.createElement('img')
    img.className = 'preflight-video-thumb'
    img.src = pf.previewData
    img.alt = ''
    wrap.appendChild(img)
  } else if (pf.samplePaths?.length) {
    const grid = document.createElement('div')
    grid.className = 'preflight-thumbs'
    for (const sample of pf.samplePaths.slice(0, 6)) {
      const img = document.createElement('img')
      img.src = withToken(`/api/inputs/thumb?path=${encodeURIComponent(sample)}`)
      img.loading = 'lazy'
      img.alt = ''
      img.addEventListener('error', () => { img.hidden = true })
      grid.appendChild(img)
    }
    wrap.appendChild(grid)
  }

  if (pf.warnings?.length) {
    const warnBox = document.createElement('div')
    warnBox.className = 'preflight-warnings'
    for (const wk of pf.warnings) {
      const p = document.createElement('p')
      p.className = 'preflight-warn'
      p.textContent = t(wk)
      warnBox.appendChild(p)
    }
    wrap.appendChild(warnBox)
  }

  container.replaceChildren(wrap)
}
