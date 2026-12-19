// JingGou Studio · Codex-style 3-pane split command center controller.
// Unifies inline 5-pipeline Studio composer, embedded 3D Viewport, Runs queue,
// Engines manager, Settings, live thread sidebar, and collapsible Inspector pane.

import {
  initI18n,
  t,
  getLang,
  setLang,
  getTheme,
  setTheme,
  applyI18n,
  onPrefsChange,
  localeCode,
  tBackend,
  translateApiError,
} from './i18n.js'
import { setupCertificateSettings } from './certificate-settings.js'
import { enhanceSelects, refreshAllSelects } from './controls.js'
import { openFileBrowser, renderPreflightCard } from './file-browser.js'
import { openCommandPalette, openShortcutsDialog } from './command-palette.js'
import { setupGaussianRuntime } from './gaussian-runtime.js'
import { setupVideoImport } from './video-import.js'
import {
  resolveWorkspaceRoute,
  isGaussianQueueJob,
  isSemanticJob,
  isMeshJob,
  queueOfJob,
  gaussianOnlyEngines,
  hasMeshEngine,
  hasGaussianOnlyEngine,
  filterJobsForView,
  jobKindLabel,
  groupJobsByProject,
} from './workspace-views.js'

const token = new URLSearchParams(location.search).get('token') || sessionStorage.getItem('token') || ''
if (token) sessionStorage.setItem('token', token)

const initialRoute = resolveWorkspaceRoute(location.hash)

const state = {
  config: null,
  wsTab: initialRoute.tab,
  pipeline: initialRoute.pipeline,
  threadFilter: 'tasks',
  runsFilter: 'tasks',
  inspTab: 'overview',
  sidebarCollapsed: false,
  inspectorOpen: false,
  allJobs: [],
  search: '',
  pending: new Set(),
  selected: null,
  viewportJobId: null,
  viewportImmersive: false,
  previousTabBeforeViewport: 'studio',
  source: null,
  fallbackTimer: null,
  lines: [],
  sequence: 0,
  level: 'all',
  logPinned: true,
  logScrollTop: 0,
}

const $ = selector => document.querySelector(selector)
const $$ = selector => [...document.querySelectorAll(selector)]

function withToken(url) {
  if (!token) return url
  const parsed = new URL(url, location.origin)
  parsed.searchParams.set('token', token)
  return parsed.pathname + parsed.search
}

async function api(path, options = {}) {
  let response
  try {
    response = await fetch(withToken(path), {
      ...options,
      headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    })
  } catch (error) {
    if (error.name === 'AbortError') throw error
    throw new Error(t('msg.serviceUnavailable'))
  }
  const text = await response.text()
  let payload = {}
  if (text) {
    try { payload = JSON.parse(text) }
    catch {
      if (response.ok) throw new Error(t('msg.parseError'))
    }
  }
  if (!response.ok) {
    const err = new Error(translateApiError(payload, t('msg.requestFailed', { status: response.status })))
    if (payload.code) err.code = payload.code
    if (payload.args) err.args = payload.args
    throw err
  }
  return payload
}

// Initialize trilingual i18n and Dark/Light/System theme immediately.
initI18n()
enhanceSelects(document)

function syncPrefButtons() {
  const themePref = getTheme()
  const lang = getLang()
  for (const btn of $$('[data-theme-choice]')) {
    const active = btn.dataset.themeChoice === themePref
    btn.classList.toggle('active', active)
    btn.setAttribute('aria-pressed', String(active))
  }
  for (const btn of $$('[data-lang-choice]')) {
    const active = btn.dataset.langChoice === lang
    btn.classList.toggle('active', active)
    btn.setAttribute('aria-pressed', String(active))
  }
}
syncPrefButtons()

for (const btn of $$('[data-theme-choice]')) {
  btn.addEventListener('click', () => {
    setTheme(btn.dataset.themeChoice)
    syncPrefButtons()
  })
}
for (const btn of $$('[data-lang-choice]')) {
  btn.addEventListener('click', () => {
    setLang(btn.dataset.langChoice)
    syncPrefButtons()
  })
}

// ---------- Translations & Job Helpers ----------

const stateLabel = value => t(`state.${value}`)

function formatDuration(milliseconds) {
  const total = Math.max(0, Math.floor(milliseconds / 1000))
  const minutes = Math.floor(total / 60)
  const seconds = total % 60
  return minutes
    ? t('time.minSec', { m: minutes, s: String(seconds).padStart(2, '0') })
    : t('time.sec', { s: seconds })
}

function elapsed(job) {
  if (!job.startedAt) return '—'
  const endAt = job.finishedAt || (job.state === 'paused' ? job.pausedAt : null)
  const end = endAt ? new Date(endAt) : new Date()
  return formatDuration(end - new Date(job.startedAt))
}

function percent(job) {
  const { done = 0, total = 0 } = job.progress || {}
  if (!total) return job.state === 'succeeded' ? 100 : 0
  return Math.min(100, Math.round((done / total) * 100))
}

const isVideo = job => job.spec?.type === 'video-frames'
const isPhoto = job => job.spec?.type === 'photo-params'
const isGaussian = isGaussianQueueJob
const isActiveJob = job => ['queued', 'running', 'pausing', 'paused'].includes(job.state)
const isPreviewable3D = job => (!job.spec?.type || (isGaussian(job) && !isSemanticJob(job))) && job.state === 'succeeded'
const hasLightPreview = job => (!isGaussian(job) && job.spec?.preview) || job.report?.preview?.status === 'complete'
const queueOf = queueOfJob
const jobPath = job => `/api/${queueOf(job)}/jobs/${encodeURIComponent(job.id)}`
const jobKind = job => jobKindLabel(job, t)
const showJobBar = job => !(isGaussian(job) && job.state === 'running' && !job.progress?.total)

function stageTextMap() {
  if (getLang() === 'en') {
    return {
      extract: 'Extracting frames from video',
      gpu: 'Checking GPU device', prepare: 'Preparing images', features: 'Extracting features',
      matching: 'Matching views', mapping: 'Solving camera poses', adjust: 'Bundle adjusting GPS & poses',
      undistort: 'Undistorting frames', patchmatch: 'CUDA Multi-View Stereo', fusion: 'Fusing depths & normals',
      surface: 'Verifying metric surface', multiview: 'OpenMVS dense matching', structure: 'Structuring mesh topology',
      densify: 'Dense point cloud', reconstruct: 'Mesh reconstruction', polish: 'Facade bilateral filter',
      enhance: 'Texture sharpness boost', texture: 'Generating texture atlas',
      stereo: 'Generating geometric priors', train: 'Training Gaussian splats', clean: 'Pruning floaters',
      refine: 'Refining texture details', appearance: 'Exposure optimization', export: 'Exporting 3D Tiles',
      semantic_2d: 'Native 2D aerial semantic inference', semantic_3d: '3D occlusion-aware CRF backprojection',
      semantic_instances: 'Cross-view instance hierarchy', semantic_export: 'Exporting semantic assets',
      semantic_done: 'Semantic analysis complete',
    }
  }
  return {
    extract: t('stage.extract'),
    gpu: t('stage.gpu'), prepare: t('stage.prepare'), features: t('stage.features'), matching: t('stage.matching'),
    mapping: t('stage.mapping'), adjust: t('stage.adjust'), undistort: t('stage.undistort'),
    patchmatch: t('stage.patchmatch'), fusion: t('stage.fusion'), surface: t('stage.surface'),
    multiview: t('stage.multiview'), structure: t('stage.structure'),
    densify: t('stage.densify'), reconstruct: t('stage.reconstruct'), polish: t('stage.polish'), enhance: t('stage.enhance'), texture: t('stage.texture'),
    stereo: t('stage.stereo'), train: t('stage.train'), clean: t('stage.clean'),
    refine: t('stage.refine'), appearance: t('stage.appearance'), export: t('stage.export'),
    semantic_2d: t('stage.semantic_2d'), semantic_3d: t('stage.semantic_3d'),
    semantic_instances: t('stage.semantic_instances'), semantic_export: t('stage.semantic_export'), semantic_done: t('stage.semantic_done'),
  }
}

function progressText(job) {
  const loc = localeCode()
  if (isGaussian(job)) {
    const { stage, done = 0, total = 0 } = job.progress || {}
    if (job.state === 'succeeded') {
      if (isSemanticJob(job)) {
        const cnt = job.report?.instancesTotal
        return cnt != null ? t('app.done.semanticCount', { count: cnt }) : t('app.done.semantic')
      }
      if (isMeshJob(job)) return t('app.done.mesh')
      const splats = job.report?.splats ?? job.report?.inputSplats
      if (splats == null) return t('app.done.gs')
      return t('app.done.gsCount', { count: splats.toLocaleString(loc) })
    }
    if (job.state === 'queued') return t('state.queued')
    if (job.state === 'running') {
      const label = stageTextMap()[stage] || t('state.running')
      return total ? `${label} · ${done.toLocaleString(loc)} / ${total.toLocaleString(loc)}` : label
    }
    return stateLabel(job.state)
  }
  if (isPhoto(job)) {
    if (job.state === 'succeeded') return `${t('state.succeeded')} · ${job.report?.summary?.total ?? 0}`
    if (job.state === 'running' && job.progress?.total) return `${job.progress.done} / ${job.progress.total}`
    return stateLabel(job.state)
  }
  if (isVideo(job)) {
    const { stage, done = 0, total = 0 } = job.progress || {}
    if (job.state === 'succeeded') return `${t('state.succeeded')} · ${job.report?.count ?? done}`
    if (stage && total) return `${stage} · ${done} / ${total}`
    return stage || stateLabel(job.state)
  }
  const { done = 0, total = 0 } = job.progress || {}
  if (!total) return done > 0 ? `${done}` : stateLabel(job.state)
  return `${done} / ${total} · ${percent(job)}%`
}

const GENERIC_TASK_SEGMENTS = new Set([
  'out', 'output', 'outputs', '3dtiles', '3d_tiles', 'tiles_3d', 'tiles', 'tileset',
  'b3dm', 'b3dms', 'glb', 'gltf', 'result', 'results', 'dist', 'build', 'export',
  'osgb', 'osgbs', 'pcd', 'data', 'model', 'models', 'pc', 'block', 'blocks',
  'production', 'productions', 'video-frames', 'frames', 'frame', 'photo-params', 'photos',
  'photo', 'images', 'image', 'gaussian', 'mesh', '3dgs', 'semantic', 'scene',
  'scenes', 'jinggou_out', 'temp', 'tmp', 'work', 'workspace',
])

function cleanTaskSegment(seg) {
  const s = (seg || '').trim()
  for (const marker of ['-prepared-', '-frames-']) {
    const idx = s.toLowerCase().lastIndexOf(marker)
    if (idx <= 0) continue
    const tail = s.slice(idx + marker.length)
    if (tail.length >= 16 && /^[0-9a-f]+$/i.test(tail)) return s.slice(0, idx).trim()
  }
  return s
}

function isGenericTaskSegment(seg) {
  const s = (seg || '').trim()
  if (!s || s === '.' || s === '..' || /^[a-zA-Z]:$/.test(s) || /^\d+$/.test(s)) return true
  const lower = s.toLowerCase()
  if (GENERIC_TASK_SEGMENTS.has(lower)) return true
  for (const suffix of ['-3dtiles', '_3dtiles', '-mesh', '_mesh', '-gaussian', '_gaussian', '-semantic', '_semantic']) {
    if (lower.endsWith(suffix)) return isGenericTaskSegment(lower.slice(0, -suffix.length))
  }
  return false
}

function splitPathSegments(path) {
  return String(path || '').split(/[\\/]+/).map(s => s.trim()).filter(Boolean)
}

function pickProjectSegment(path, stripOsgbFile = false) {
  const segs = splitPathSegments(path)
  if (stripOsgbFile && segs.length > 0 && segs[segs.length - 1].toLowerCase().endsWith('.osgb')) segs.pop()
  for (let i = segs.length - 1; i >= 0; i -= 1) {
    const cleaned = cleanTaskSegment(segs[i])
    if (!isGenericTaskSegment(cleaned)) return cleaned
  }
  return ''
}

function taskName(job) {
  const explicit = cleanTaskSegment(job.spec?.name || '')
  if (explicit && !isGenericTaskSegment(explicit)) return explicit
  const outSegs = splitPathSegments(job.spec?.output)
  if (outSegs.length > 0) {
    const last = cleanTaskSegment(outSegs[outSegs.length - 1])
    if (!isGenericTaskSegment(last)) return last
  }
  return pickProjectSegment(job.spec?.output, false)
    || pickProjectSegment(job.spec?.input, true)
    || outSegs[outSegs.length - 1]
    || job.id
}

function matchesSearch(job, query) {
  if (!query) return true
  return taskName(job).toLowerCase().includes(query)
    || (job.spec?.input || '').toLowerCase().includes(query)
    || (job.spec?.output || '').toLowerCase().includes(query)
}

function filterByThreadChip(jobs, chip) {
  if (chip === 'media') return jobs.filter(j => isVideo(j) || isPhoto(j))
  return filterJobsForView(jobs, chip)
}

// ---------- Banner & Confirm ----------

const banner = $('#banner')
const popoverBanner = typeof banner.showPopover === 'function'
if (!popoverBanner) banner.hidden = true

function hideBanner() {
  if (popoverBanner) { if (banner.matches(':popover-open')) banner.hidePopover() }
  else banner.hidden = true
}

function notify(text, isError = false) {
  banner.textContent = text
  banner.classList.toggle('error', isError)
  if (popoverBanner) {
    hideBanner()
    banner.showPopover()
  } else {
    banner.hidden = false
  }
  clearTimeout(banner.timer)
  banner.timer = setTimeout(hideBanner, isError ? 12000 : 5000)
}

function confirmAction({ title, description, accept }) {
  const dialog = $('#confirm-dialog')
  $('#confirm-title').textContent = title
  $('#confirm-description').textContent = description
  $('#confirm-accept').textContent = accept
  dialog.returnValue = ''
  dialog.showModal()
  return new Promise(resolve => {
    dialog.addEventListener('close', () => resolve(dialog.returnValue === 'confirm'), { once: true })
  })
}

function linkButton(text, handler, cls = '') {
  const button = document.createElement('button')
  button.type = 'button'
  button.className = `link-btn ${cls}`.trim()
  button.textContent = text
  button.addEventListener('click', event => { event.stopPropagation(); handler() })
  return button
}

// ---------- Sidebar & Inspector Layout Controls ----------

function setSidebarCollapsed(collapsed) {
  state.sidebarCollapsed = Boolean(collapsed)
  $('#app').classList.toggle('sidebar-collapsed', state.sidebarCollapsed)
  $('#toggle-sidebar')?.setAttribute('aria-pressed', String(state.sidebarCollapsed))
}

function setInspectorOpen(open) {
  state.inspectorOpen = Boolean(open)
  $('#inspector-pane').hidden = !state.inspectorOpen
  $('#toggle-inspector')?.setAttribute('aria-pressed', String(state.inspectorOpen))
}

function setInspTab(tab) {
  if (!['overview', 'console', 'artifacts'].includes(tab)) return
  state.inspTab = tab
  for (const btn of $$('[data-insp-tab]')) {
    const active = btn.dataset.inspTab === tab
    btn.classList.toggle('active', active)
    btn.setAttribute('aria-selected', String(active))
  }
  syncInspectorTabVisibility()
}

function syncInspectorTabVisibility() {
  const hasJob = Boolean(state.selected && state.allJobs.some(j => j.id === state.selected))
  $('#inspector-empty').hidden = hasJob
  $('#inspector-overview').hidden = !hasJob || state.inspTab !== 'overview'
  $('#inspector-console').hidden = !hasJob || state.inspTab !== 'console'
  $('#inspector-artifacts').hidden = !hasJob || state.inspTab !== 'artifacts'
  if (hasJob && state.inspTab === 'console') renderLog()
}

$('#toggle-sidebar')?.addEventListener('click', () => setSidebarCollapsed(!state.sidebarCollapsed))
$('#expand-sidebar-btn')?.addEventListener('click', () => setSidebarCollapsed(false))
$('#toggle-inspector')?.addEventListener('click', () => setInspectorOpen(!state.inspectorOpen))
$('#close-inspector')?.addEventListener('click', () => setInspectorOpen(false))

for (const btn of $$('[data-insp-tab]')) {
  btn.addEventListener('click', () => setInspTab(btn.dataset.inspTab))
}

// ---------- Workspace Tabs & Pipeline Switcher ----------

function syncUnavailableNotice() {
  const notice = $('#gaussian-unavailable')
  const txt = $('#gaussian-unavailable-text')
  if (!notice || !txt) return
  if (state.pipeline === 'mesh') {
    const ready = hasMeshEngine(state.config)
    notice.hidden = Boolean(ready)
    txt.textContent = tBackend(state.config, 'gaussianMeshError') || tBackend(state.config, 'gaussianError') || t('gr.summaryMeshWait')
  } else if (state.pipeline === 'gaussian') {
    const ready = hasGaussianOnlyEngine(state.config)
    notice.hidden = Boolean(ready)
    txt.textContent = tBackend(state.config, 'gaussianError') || t('gr.summaryGsWait')
  } else {
    notice.hidden = true
  }
}

function switchPipeline(pipe) {
  if (!['conversions', 'mesh', 'gaussian', 'video-frames', 'photo-params'].includes(pipe)) return
  state.pipeline = pipe
  for (const btn of $$('[data-pipeline]')) {
    const active = btn.dataset.pipeline === pipe
    btn.classList.toggle('active', active)
    btn.setAttribute('aria-selected', String(active))
  }
  for (const pane of $$('[data-pipeline-pane]')) {
    pane.hidden = pane.dataset.pipelinePane !== pipe
  }
  if (pipe === 'mesh') prepareMeshForm()
  if (pipe === 'gaussian') prepareGaussianForm()
  if (pipe === 'video-frames') openVideoInline()
  syncUnavailableNotice()
  renderStudioContext()
  scheduleStudioPreflight()
}

const PIPELINE_INPUT_IDS = {
  conversions: '#input',
  mesh: '#mesh-input',
  gaussian: '#gaussian-input',
  'video-frames': '#video-input',
  'photo-params': '#photo-input',
}

let cachedRuntimeStatus = null
let preflightTimer = null
let preflightReqSeq = 0
let preflightAbort = null
const RECENT_INPUTS_KEY = 'jinggou.recentInputs'

function rememberRecentInput(path) {
  const clean = String(path || '').trim()
  if (!clean) return
  try {
    const prev = JSON.parse(localStorage.getItem(RECENT_INPUTS_KEY) || '[]')
    const next = [clean, ...(Array.isArray(prev) ? prev.filter(p => p !== clean) : [])].slice(0, 8)
    localStorage.setItem(RECENT_INPUTS_KEY, JSON.stringify(next))
  } catch {}
}

function getRecentInputs() {
  const out = []
  const seen = new Set()
  const add = p => {
    const s = String(p || '').trim()
    if (!s || seen.has(s)) return
    seen.add(s)
    out.push(s)
  }
  try {
    const saved = JSON.parse(localStorage.getItem(RECENT_INPUTS_KEY) || '[]')
    if (Array.isArray(saved)) saved.forEach(add)
  } catch {}
  for (const job of state.allJobs) add(job?.spec?.input)
  return out.slice(0, 6)
}

function renderStudioRecent() {
  const list = $('#studio-recent-list')
  if (!list) return
  const recents = getRecentInputs()
  if (!recents.length) {
    const empty = document.createElement('p')
    empty.className = 'preflight-empty'
    empty.textContent = t('ctx.recentEmpty')
    list.replaceChildren(empty)
    return
  }
  list.replaceChildren(...recents.map(p => {
    const btn = document.createElement('button')
    btn.type = 'button'
    btn.className = 'ctx-recent-btn'
    btn.title = p
    const parts = p.replace(/[\\/]+$/, '').split(/[\\/]+/)
    const name = document.createElement('span')
    name.className = 'ctx-recent-name'
    name.textContent = parts[parts.length - 1] || p
    const pathEl = document.createElement('span')
    pathEl.className = 'ctx-recent-path'
    pathEl.textContent = p
    btn.append(name, pathEl)
    btn.addEventListener('click', () => {
      const sel = PIPELINE_INPUT_IDS[state.pipeline] || '#input'
      const el = $(sel)
      if (!el) return
      el.value = p
      el.dispatchEvent(new Event('change'))
      rememberRecentInput(p)
      scheduleStudioPreflight()
    })
    return btn
  }))
}

async function fetchStudioRuntimeStatus(force = false) {
  if (cachedRuntimeStatus && !force) return cachedRuntimeStatus
  if (!state.config?.gaussianRuntimeAvailable) return null
  try {
    cachedRuntimeStatus = await api('/api/gaussian/runtime', { headers: { 'X-Jinggou-Settings': '1' } })
  } catch {}
  return cachedRuntimeStatus
}

function renderStudioEngines(rt) {
  const list = $('#studio-engine-list')
  if (!list) return
  const pipe = state.pipeline
  const rows = []
  const pushRow = (name, comp) => {
    if (comp?.notApplicable) rows.push([name, 'na', t('ctx.na')])
    else if (comp?.ready) rows.push([name, 'ok', t('ctx.ready')])
    else rows.push([name, 'warn', t('ctx.missing')])
  }
  if (pipe === 'conversions') {
    const sidecarOk = Boolean(state.config?.sidecar?.available)
    rows.push(['osgb-tiles (native)', sidecarOk ? 'ok' : 'warn', sidecarOk ? t('ctx.ready') : t('ctx.missing')])
  } else if (pipe === 'mesh') {
    pushRow('OpenMVS', rt?.openmvs)
    pushRow('texrecon', rt?.texrecon)
    pushRow('COLMAP', rt?.colmap)
    pushRow('FFmpeg', rt?.ffmpeg)
  } else if (pipe === 'gaussian') {
    pushRow('Brush (3DGS)', rt?.brush)
    pushRow('Python', rt?.python)
    pushRow('CUDA / gsplat', rt?.cuda)
  } else if (pipe === 'video-frames') {
    pushRow('FFmpeg', rt?.ffmpeg)
  } else if (pipe === 'photo-params') {
    pushRow('Python', rt?.python)
  }
  list.replaceChildren(...rows.map(([name, tone, label]) => {
    const row = document.createElement('div')
    row.className = 'ctx-engine-row'
    const n = document.createElement('span')
    n.className = 'ctx-engine-name'
    n.textContent = name
    const p = document.createElement('span')
    p.className = `ctx-engine-pill ${tone}`
    p.textContent = label
    row.append(n, p)
    return row
  }))
}

function renderStudioContext() {
  renderStudioRecent()
  renderStudioEngines(cachedRuntimeStatus)
  fetchStudioRuntimeStatus(false).then(rt => { if (rt) renderStudioEngines(rt) })
}

function scheduleStudioPreflight() {
  clearTimeout(preflightTimer)
  const seq = ++preflightReqSeq
  if (preflightAbort) {
    try { preflightAbort.abort() } catch {}
    preflightAbort = null
  }
  const box = $('#studio-preflight')
  const sel = PIPELINE_INPUT_IDS[state.pipeline] || '#input'
  const immediateRaw = ($(sel)?.value || '').trim()
  if (!immediateRaw || !(/^(\/|[A-Za-z]:[\\/])/.test(immediateRaw))) {
    if (box) renderPreflightCard(box, null)
    return
  }
  preflightTimer = setTimeout(async () => {
    if (seq !== preflightReqSeq) return
    const targetBox = $('#studio-preflight')
    if (!targetBox) return
    const curSel = PIPELINE_INPUT_IDS[state.pipeline] || '#input'
    const raw = ($(curSel)?.value || '').trim()
    if (!raw || !(/^(\/|[A-Za-z]:[\\/])/.test(raw))) {
      renderPreflightCard(targetBox, null)
      return
    }
    const controller = new AbortController()
    preflightAbort = controller
    try {
      const pf = await api('/api/inputs/preflight', {
        method: 'POST',
        body: JSON.stringify({ path: raw }),
        signal: controller.signal,
      })
      if (seq !== preflightReqSeq) return
      const latestRaw = ($(PIPELINE_INPUT_IDS[state.pipeline] || '#input')?.value || '').trim()
      if (latestRaw !== raw) return
      renderPreflightCard(targetBox, pf, { withToken })
    } catch (err) {
      if (err?.name === 'AbortError') return
      if (seq === preflightReqSeq) renderPreflightCard(targetBox, null)
    } finally {
      if (preflightAbort === controller) preflightAbort = null
    }
  }, 260)
}

$('#ctx-open-engines')?.addEventListener('click', () => switchWorkspaceTab('runtime'))
for (const sel of Object.values(PIPELINE_INPUT_IDS)) {
  $(sel)?.addEventListener('input', scheduleStudioPreflight)
  $(sel)?.addEventListener('change', () => { rememberRecentInput($(sel)?.value); scheduleStudioPreflight(); renderStudioRecent() })
  $(sel)?.addEventListener('blur', scheduleStudioPreflight)
}

function switchWorkspaceTab(tab) {
  if (!['studio', 'viewport', 'runs', 'runtime', 'settings'].includes(tab)) return
  if (tab !== 'viewport' && state.viewportImmersive) {
    state.viewportImmersive = false
    $('#app').classList.remove('viewport-immersive')
  }
  if (tab === 'viewport' && state.wsTab !== 'viewport') {
    state.previousTabBeforeViewport = state.wsTab
  }
  state.wsTab = tab
  for (const btn of $$('[data-ws-tab]')) {
    const active = btn.dataset.wsTab === tab
    btn.classList.toggle('active', active)
    btn.setAttribute('aria-selected', String(active))
  }
  for (const id of ['studio', 'viewport', 'runs', 'runtime', 'settings']) {
    const panel = $(`#tab-${id}`)
    if (panel) panel.hidden = id !== tab
  }
  if (tab === 'runtime') {
    gaussianRuntime.open()
  } else {
    gaussianRuntime.hide()
  }
  if (tab === 'settings') {
    loadDoctor()
    loadCertificateSettings()
    loadRetention()
  }
  if (tab === 'runs') renderRunsTable()
  if (tab === 'viewport') syncViewportUI()
}

for (const btn of $$('[data-ws-tab]')) {
  btn.addEventListener('click', () => switchWorkspaceTab(btn.dataset.wsTab))
}
for (const btn of $$('[data-pipeline]')) {
  btn.addEventListener('click', () => switchPipeline(btn.dataset.pipeline))
}
$('#sidebar-runtime-btn')?.addEventListener('click', () => switchWorkspaceTab('runtime'))
$('#sidebar-settings-btn')?.addEventListener('click', () => switchWorkspaceTab('settings'))
$('#gaussian-runtime-toggle')?.addEventListener('click', () => switchWorkspaceTab('runtime'))
$('#vp-go-runs')?.addEventListener('click', () => switchWorkspaceTab('runs'))
$('#vp-go-studio')?.addEventListener('click', () => switchWorkspaceTab('studio'))

$('#add')?.addEventListener('click', () => {
  switchWorkspaceTab('studio')
  const focusMap = {
    conversions: '#input',
    mesh: '#mesh-input',
    gaussian: '#gaussian-input',
    'video-frames': '#video-input',
    'photo-params': '#photo-input',
  }
  $(focusMap[state.pipeline] || '#input')?.focus()
})

for (const chip of $$('[data-thread-filter]')) {
  chip.addEventListener('click', () => {
    state.threadFilter = chip.dataset.threadFilter
    for (const c of $$('[data-thread-filter]')) c.classList.toggle('active', c === chip)
    renderSidebarThreads()
  })
}

for (const tab of $$('[data-runs-filter]')) {
  tab.addEventListener('click', () => {
    state.runsFilter = tab.dataset.runsFilter
    for (const el of $$('[data-runs-filter]')) el.classList.toggle('active', el === tab)
    renderRunsTable()
  })
}

for (const chip of $$('[data-gr-filter]')) {
  chip.addEventListener('click', () => {
    const mode = chip.dataset.grFilter
    for (const el of $$('[data-gr-filter]')) el.classList.toggle('active', el === chip)
    gaussianRuntime.setFilter(mode)
  })
}

window.addEventListener('hashchange', () => {
  const next = resolveWorkspaceRoute(location.hash)
  if (next.tab === 'studio') switchPipeline(next.pipeline)
  switchWorkspaceTab(next.tab)
})

// ---------- Thread Sidebar, Runs Table & Recent Scenes ----------

function renderThreadItem(job) {
  const row = document.createElement('button')
  row.type = 'button'
  row.className = `thread-row${state.selected === job.id ? ' selected' : ''}`
  row.dataset.id = job.id

  const top = document.createElement('div')
  top.className = 'thread-row-top'
  const dot = document.createElement('span')
  dot.className = `status-dot ${job.state}`
  const name = document.createElement('span')
  name.className = 'thread-name'
  name.textContent = taskName(job)
  name.title = taskName(job)
  top.append(dot, name)

  if (isPreviewable3D(job)) {
    const quick = document.createElement('span')
    quick.className = 'thread-quick-3d'
    quick.textContent = t('sidebar.preview3d')
    quick.title = t('insp.openViewport')
    quick.addEventListener('click', event => {
      event.stopPropagation()
      openPreview(job.id)
    })
    top.append(quick)
  }

  const meta = document.createElement('div')
  meta.className = 'thread-meta'
  const leftMeta = document.createElement('span')
  leftMeta.textContent = isActiveJob(job) ? progressText(job) : jobKind(job)
  const rightMeta = document.createElement('span')
  rightMeta.textContent = isActiveJob(job) ? `${percent(job)}%` : elapsed(job)
  meta.append(leftMeta, rightMeta)

  row.append(top, meta)
  if (isActiveJob(job) && showJobBar(job)) {
    const prog = document.createElement('div')
    prog.className = 'thread-progress'
    const fill = document.createElement('span')
    fill.style.width = `${percent(job)}%`
    prog.append(fill)
    row.append(prog)
  }

  row.addEventListener('click', () => openDetail(job.id, 'job'))
  return row
}

const SIDEBAR_COLLAPSED_KEY = 'jinggou.sidebar.collapsed'
function loadCollapsedProjects() {
  try {
    const raw = JSON.parse(localStorage.getItem(SIDEBAR_COLLAPSED_KEY) || '[]')
    return new Set(Array.isArray(raw) ? raw : [])
  } catch { return new Set() }
}
function saveCollapsedProjects(set) {
  try { localStorage.setItem(SIDEBAR_COLLAPSED_KEY, JSON.stringify([...set])) } catch {}
}

function renderProjectTree(container, jobs) {
  const collapsed = loadCollapsedProjects()
  const groups = groupJobsByProject(jobs, collapsed)
  const nodes = groups.map(group => {
    const wrap = document.createElement('div')
    wrap.className = `project-group${group.collapsed ? ' is-collapsed' : ''}`
    const head = document.createElement('button')
    head.type = 'button'
    head.className = 'project-group-head'
    head.setAttribute('aria-expanded', String(!group.collapsed))
    const chev = document.createElement('span')
    chev.className = 'project-chev'
    chev.textContent = group.collapsed ? '▸' : '▾'
    const name = document.createElement('span')
    name.className = 'project-group-name'
    name.textContent = group.key === 'ungrouped' ? t('sidebar.ungrouped') : group.key
    const meta = document.createElement('span')
    meta.className = 'project-group-meta'
    if (group.activeCount > 0) {
      const pulse = document.createElement('span')
      pulse.className = 'group-pulse'
      meta.appendChild(pulse)
    }
    const cnt = document.createElement('span')
    cnt.className = 'group-count'
    cnt.textContent = String(group.jobs.length)
    meta.appendChild(cnt)
    head.append(chev, name, meta)

    const body = document.createElement('div')
    body.className = 'project-group-items'
    body.hidden = group.collapsed
    body.replaceChildren(...group.jobs.map(renderThreadItem))

    head.addEventListener('click', () => {
      const set = loadCollapsedProjects()
      if (set.has(group.key)) set.delete(group.key)
      else set.add(group.key)
      saveCollapsedProjects(set)
      renderSidebarThreads()
    })
    wrap.append(head, body)
    return wrap
  })
  container.replaceChildren(...nodes)
}

function renderSidebarThreads() {
  const query = state.search.trim().toLowerCase()
  const filtered = filterByThreadChip(state.allJobs, state.threadFilter).filter(j => matchesSearch(j, query))
  const active = filtered.filter(isActiveJob)
  const history = filtered.filter(j => !isActiveJob(j))

  $('#threads-active-group').hidden = active.length === 0
  $('#threads-active-count').textContent = String(active.length)
  $('#threads-active-list').replaceChildren(...active.map(renderThreadItem))

  $('#threads-history-count').textContent = String(history.length)
  renderProjectTree($('#threads-history-list'), history)
  $('#threads-empty').hidden = history.length > 0 || active.length > 0

  const totalActive = state.allJobs.filter(isActiveJob).length
  const totalDone = state.allJobs.filter(j => j.state === 'succeeded').length
  $('#topbar-active-pill').hidden = totalActive === 0
  if (totalActive > 0) $('#topbar-active-text').textContent = `${totalActive} ${t('runs.kpiActive')}`
  const badge = $('#ws-runs-badge')
  badge.hidden = totalActive === 0
  badge.textContent = String(totalActive)

  $('#runs-active-count').textContent = String(totalActive)
  $('#runs-done-count').textContent = String(totalDone)
  $('#task-count').textContent = String(state.allJobs.length)
}

function renderRecentScenes() {
  const ready = state.allJobs.filter(isPreviewable3D).slice(0, 3)
  const strip = $('#recent-scenes-strip')
  const list = $('#recent-scenes-list')
  if (!strip || !list) return
  strip.hidden = ready.length === 0
  list.replaceChildren(...ready.map(job => {
    const chip = document.createElement('button')
    chip.type = 'button'
    chip.className = 'scene-chip'
    const dot = document.createElement('span')
    dot.className = 'status-dot ok'
    const label = document.createElement('span')
    label.textContent = taskName(job)
    chip.append(dot, label)
    chip.addEventListener('click', () => openPreview(job.id))
    return chip
  }))
}

function updateElapsedCells() {
  const byId = new Map(state.allJobs.map(job => [job.id, job]))
  for (const row of $('#jobs').rows) {
    const job = byId.get(row.dataset.id)
    const cell = row.querySelector('.col-time')
    if (job && cell) cell.textContent = elapsed(job)
  }
  if (state.selected && state.inspTab === 'overview') {
    const el = $('#inspector-overview .detail-state .time')
    const job = byId.get(state.selected)
    if (el && job) el.textContent = elapsed(job)
  }
}

function renderRunsTable() {
  const query = state.search.trim().toLowerCase()
  const filtered = filterJobsForView(state.allJobs, state.runsFilter).filter(j => matchesSearch(j, query))
  const body = $('#jobs')
  body.replaceChildren(...filtered.map(job => {
    const row = document.createElement('tr')
    row.dataset.id = job.id
    row.classList.toggle('selected', state.selected === job.id)
    const active = isActiveJob(job)

    const nameCell = document.createElement('td')
    const name = document.createElement('div')
    name.className = 'name'
    name.textContent = taskName(job)
    name.title = job.spec.input
    const sub = document.createElement('div')
    sub.className = 'sub'
    sub.textContent = jobKind(job) + ' · ' + new Date(job.createdAt).toLocaleString(localeCode(), { hour12: false })
    nameCell.append(name, sub)

    const stateCell = document.createElement('td')
    const badge = document.createElement('span')
    badge.className = `badge ${job.state}`
    badge.textContent = stateLabel(job.state)
    stateCell.append(badge)
    if (active) {
      const bar = document.createElement('div')
      bar.className = 'mini-progress'
      const fill = document.createElement('span')
      fill.style.width = `${percent(job)}%`
      bar.append(fill)
      const caption = document.createElement('div')
      caption.className = 'progress-caption'
      caption.textContent = progressText(job)
      if (showJobBar(job)) stateCell.append(bar)
      stateCell.append(caption)
    }

    const timeCell = document.createElement('td')
    timeCell.className = 'time col-time'
    timeCell.textContent = elapsed(job)

    const pathCell = document.createElement('td')
    pathCell.className = 'path'
    pathCell.textContent = job.spec.output
    pathCell.title = job.spec.output

    const opsCell = document.createElement('td')
    opsCell.className = 'col-ops-cell'
    const opsInline = document.createElement('div')
    opsInline.className = 'ops ops-inline'
    const opsEntries = []
    for (const btn of jobActions(job)) opsEntries.push(btn)
    if (isPreviewable3D(job)) {
      const previewTxt = isGaussian(job) ? t('action.previewGaussian') : (job.spec.preview ? t('action.previewFaithful') : t('action.preview'))
      opsEntries.push(linkButton(previewTxt, () => openPreview(job.id), 'preview-link'))
      if (hasLightPreview(job)) opsEntries.push(linkButton(t('action.previewLight'), () => openPreview(job.id, true), 'preview-link'))
      if (job.report?.semantic?.instancesTotal != null || job.spec?.semanticAnalysis) {
        opsEntries.push(linkButton(t('action.semantic'), () => openPreview(job.id, false, '', true), 'semantic-link'))
      }
    } else if (isSemanticJob(job) && job.state === 'succeeded' && job.spec?.sourceJobId) {
      opsEntries.push(linkButton(t('action.openSemanticStudio'), () => openPreview(job.spec.sourceJobId, false, '', true), 'semantic-link'))
    }
    if (state.config?.revealAvailable && job.state === 'succeeded') {
      opsEntries.push(linkButton(t('action.reveal'), async () => {
        try { await api(`${jobPath(job)}/reveal`, { method: 'POST' }) }
        catch (error) { notify(error.message, true) }
      }))
    }
    if (!job.spec.type || isMeshJob(job)) {
      opsEntries.push(linkButton(t('action.ortho'), () => openDetail(job.id, 'orthophoto'), job.report?.orthophoto?.status === 'failed' ? 'danger' : ''))
    }
    opsEntries.push(linkButton(t('action.detail'), () => openDetail(job.id, 'job')))
    opsInline.append(...opsEntries)

    const overflow = document.createElement('details')
    overflow.className = 'ops-overflow'
    const sum = document.createElement('summary')
    sum.className = 'ops-overflow-btn'
    sum.title = t('runs.moreActions')
    sum.setAttribute('aria-label', t('runs.moreActions'))
    sum.textContent = '⋯'
    sum.addEventListener('click', event => event.stopPropagation())
    const menu = document.createElement('div')
    menu.className = 'ops-overflow-menu'
    menu.replaceChildren(...opsEntries.map(srcBtn => {
      const clone = document.createElement('button')
      clone.type = 'button'
      clone.className = `ops-overflow-item ${srcBtn.className || ''}`.trim()
      clone.textContent = srcBtn.textContent
      clone.addEventListener('click', event => {
        event.stopPropagation()
        overflow.open = false
        srcBtn.click()
      })
      return clone
    }))
    overflow.append(sum, menu)

    opsCell.append(opsInline, overflow)

    row.append(nameCell, stateCell, timeCell, pathCell, opsCell)
    row.tabIndex = 0
    row.addEventListener('click', event => {
      if (event.target.closest('button, details, summary')) return
      openDetail(job.id, 'job')
    })
    row.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); openDetail(job.id, 'job') }
    })
    return row
  }))
  const hasJobs = filtered.length > 0
  $('.jobs-table').hidden = !hasJobs
  $('#empty').hidden = hasJobs
  if (!hasJobs) {
    $('#empty-title').textContent = query ? t('empty.searchTitle') : t('empty.title')
    $('#empty-description').textContent = query ? t('empty.searchDesc') : t('empty.desc')
  }
}

function renderAllJobViews() {
  renderSidebarThreads()
  renderRecentScenes()
  renderStudioRecent()
  renderRunsTable()
  syncViewportSelectOptions()
  syncInspectorTabVisibility()
}

function jobActions(job) {
  const buttons = []
  const pauseResume = !job.spec.type ? state.config?.sidecar?.pauseResume : isVideo(job)
  if ((job.state === 'running' || job.state === 'queued') && pauseResume && !isGaussian(job)) {
    buttons.push(linkButton(t('action.pause'), () => act(job, 'pause')))
  }
  if (job.state === 'paused' && pauseResume && !isGaussian(job)) {
    buttons.push(linkButton(t('action.resume'), () => act(job, 'resume')))
  }
  if (isActiveJob(job)) {
    buttons.push(linkButton(t('action.cancel'), () => act(job, 'cancel')))
  }
  if (job.state === 'failed' || job.state === 'canceled') {
    buttons.push(linkButton(t('action.retry'), () => retryJob(job)))
    buttons.push(linkButton(t('action.delete'), () => deleteJob(job)))
  }
  if (job.state === 'succeeded') {
    buttons.push(linkButton(t('action.delete'), () => deleteJob(job)))
  }
  for (const button of buttons) button.disabled = state.pending.has(job.id)
  return buttons
}

async function act(job, action) {
  state.pending.add(job.id)
  renderAllJobViews()
  try {
    const updated = await api(`${jobPath(job)}/${action}`, { method: 'POST' })
    applyJob(updated)
  } catch (error) { notify(error.message, true) }
  finally { state.pending.delete(job.id); renderAllJobViews() }
}

async function retryJob(job) {
  state.pending.add(job.id)
  renderAllJobViews()
  try {
    const created = await api(`/api/${queueOf(job)}/jobs`, { method: 'POST', body: JSON.stringify(job.spec) })
    applyJob(created)
    if (state.selected === job.id) openDetail(created.id, 'job')
  } catch (error) { notify(error.message, true) }
  finally { state.pending.delete(job.id); renderAllJobViews() }
}

async function deleteJob(job) {
  const confirmed = await confirmAction({
    title: t('confirm.deleteTitle'),
    description: t('confirm.deleteDesc', { name: taskName(job) }),
    accept: t('confirm.deleteAccept'),
  })
  if (!confirmed) return
  state.pending.add(job.id)
  renderAllJobViews()
  try {
    const response = await fetch(withToken(jobPath(job)), { method: 'DELETE' })
    if (!response.ok) {
      let msg = `${response.status}`
      try { msg = (await response.json()).error || msg } catch {}
      throw new Error(msg)
    }
    state.allJobs = state.allJobs.filter(j => j.id !== job.id)
    if (state.selected === job.id) {
      state.selected = null
      stopStreaming()
      $('#detail-title').textContent = t('insp.title')
      $('#detail-kind').hidden = true
    }
    if (state.viewportJobId === job.id) {
      state.viewportJobId = null
      $('#preview-frame').src = 'about:blank'
      syncViewportUI()
    }
    notify(t('msg.deleted'))
  } catch (error) {
    notify(t('msg.deleteFailed', { msg: error.message }), true)
  } finally {
    state.pending.delete(job.id)
    renderAllJobViews()
  }
}

function applyJob(job) {
  if (!job?.id) return
  const index = state.allJobs.findIndex(item => item.id === job.id)
  if (index >= 0) state.allJobs[index] = job
  else state.allJobs.unshift(job)
  renderAllJobViews()
  if (state.selected === job.id) renderDetail(job)
}

async function refreshJobs() {
  try {
    const payload = await api('/api/jobs')
    const list = Array.isArray(payload) ? payload : (Array.isArray(payload?.jobs) ? payload.jobs : [])
    state.allJobs = list
    renderAllJobViews()
    if (state.selected) {
      const current = state.allJobs.find(item => item.id === state.selected)
      if (current) renderDetail(current)
    }
  } catch {}
}

// ---------- Inline 3D Viewport ----------

function syncViewportSelectOptions() {
  const select = $('#viewport-scene-select')
  if (!select) return
  const scenes = state.allJobs.filter(isPreviewable3D)
  const opts = [new Option(t('vp.noSceneOption'), '')]
  for (const j of scenes) {
    opts.push(new Option(`${taskName(j)} (${jobKind(j)})`, j.id))
  }
  select.replaceChildren(...opts)
  select.value = state.viewportJobId && scenes.some(j => j.id === state.viewportJobId) ? state.viewportJobId : ''
  const semBtn = $('#viewport-semantic-btn')
  if (semBtn) semBtn.hidden = !select.value
}

function syncViewportUI() {
  syncViewportSelectOptions()
  const frame = $('#preview-frame')
  const empty = $('#viewport-empty')
  const hasLoaded = Boolean(state.viewportJobId && frame.src && frame.src !== 'about:blank')
  frame.hidden = !hasLoaded
  empty.hidden = hasLoaded
  $('#viewport-immersive-btn').textContent = state.viewportImmersive ? t('vp.exitImmersive') : t('vp.immersive')
  const detailsBtn = $('#viewport-details-btn')
  if (detailsBtn) detailsBtn.disabled = !state.viewportJobId
}

function openPreview(id, lightweight = false, forcedKind = '', openSemantic = false) {
  const job = state.allJobs.find(item => item.id === id)
  const targetId = (job && isSemanticJob(job) && job.spec?.sourceJobId) ? job.spec.sourceJobId : id
  const targetJob = state.allJobs.find(item => item.id === targetId) || job
  const isMesh = forcedKind === 'mesh' || (targetJob && isMeshJob(targetJob))
  const kind = forcedKind === 'gaussian'
    ? '&kind=gaussian'
    : isMesh
      ? '&kind=mesh'
      : targetJob?.spec?.type === 'gaussian'
        ? '&kind=gaussian'
        : ''
  const entry = lightweight && !isGaussian({ spec: targetJob?.spec }) && state.config?.previewRenderer === 'three'
    ? '/preview.html'
    : `/viewer.html${lightweight ? '?mode=light' : ''}`
  const sep = entry.includes('?') ? '&' : '?'
  const semParam = openSemantic && !lightweight ? '&semantic=1' : ''
  const url = withToken(`${entry}${sep}job=${encodeURIComponent(targetId)}${kind}${semParam}&embed=1`)
  state.viewportJobId = targetId
  $('#preview-frame').src = url
  switchWorkspaceTab('viewport')
  syncViewportUI()
}

$('#viewport-scene-select')?.addEventListener('change', event => {
  const id = event.target.value
  if (!id) {
    state.viewportJobId = null
    $('#preview-frame').src = 'about:blank'
    syncViewportUI()
    return
  }
  openPreview(id)
})

$('#viewport-details-btn')?.addEventListener('click', () => {
  if (state.viewportJobId) openDetail(state.viewportJobId, 'job')
})

$('#viewport-semantic-btn')?.addEventListener('click', () => {
  if (state.viewportJobId) openPreview(state.viewportJobId, false, '', true)
})

function sendViewportBridgePrefs() {
  const win = $('#preview-frame')?.contentWindow
  if (!win) return
  try {
    win.postMessage({ type: 'jg:theme', theme: getTheme() }, location.origin)
    win.postMessage({ type: 'jg:lang', lang: getLang() }, location.origin)
  } catch {}
}

window.addEventListener('message', event => {
  const frame = $('#preview-frame')
  if (!frame || event.source !== frame.contentWindow) return
  const msg = event.data
  if (!msg || typeof msg !== 'object') return
  if (msg.type === 'jg:ready') {
    sendViewportBridgePrefs()
  } else if (msg.type === 'jg:selection') {
    state.viewportSelection = msg.selection || null
    if (state.viewportSelection && state.viewportJobId) {
      if (!state.inspectorOpen || state.selected !== state.viewportJobId) {
        openDetail(state.viewportJobId, 'job')
      } else {
        const current = state.jobs.get(state.selected)
        if (current) renderDetail(current)
      }
    } else if (state.inspectorOpen && state.selected && state.selected === state.viewportJobId) {
      const current = state.jobs.get(state.selected)
      if (current) renderDetail(current)
    }
  }
})

$('#viewport-immersive-btn')?.addEventListener('click', () => {
  state.viewportImmersive = !state.viewportImmersive
  $('#app').classList.toggle('viewport-immersive', state.viewportImmersive)
  syncViewportUI()
})

$('#preview-frame')?.addEventListener('load', () => {
  try {
    $('#preview-frame').contentWindow?.postMessage({
      type: 'jinggou-prefs',
      lang: getLang(),
      theme: getTheme(),
    }, location.origin)
    sendViewportBridgePrefs()
  } catch {}
})

window.addEventListener('message', event => {
  if (event.origin === location.origin && event.data?.type === 'close-preview') {
    if (state.viewportImmersive) {
      state.viewportImmersive = false
      $('#app').classList.remove('viewport-immersive')
      syncViewportUI()
    } else {
      switchWorkspaceTab(state.previousTabBeforeViewport || 'studio')
    }
  }
})

// ---------- Inline Studio Pipeline Forms ----------

// Video Frames (setupVideoImport already POSTs /api/video-frames/jobs and returns job)
const openVideoFn = setupVideoImport({
  api,
  onSubmit: job => {
    applyJob(job)
    openDetail(job.id, 'job')
    notify(t('state.queued'))
  },
})

function openVideoInline(prefillPath = '') {
  if (prefillPath) {
    $('#video-input').value = prefillPath
    $('#video-input').dispatchEvent(new Event('change'))
  }
  openVideoFn()
}

function openPhotosInline(prefillPath = '') {
  $('#photo-status').textContent = ''
  if (prefillPath) $('#photo-input').value = prefillPath
  switchWorkspaceTab('studio')
  switchPipeline('photo-params')
  $('#photo-input').focus()
}

$('#photo-form').onsubmit = async event => {
  event.preventDefault()
  const button = event.currentTarget.querySelector('[type=submit]')
  button.disabled = true
  $('#photo-status').textContent = ''
  try {
    const spec = { type: 'photo-params', input: $('#photo-input').value.trim(), output: $('#photo-output').value.trim(), forceGimbal: $('#force-gimbal').checked }
    const job = await api('/api/photo-params/jobs', { method: 'POST', body: JSON.stringify(spec) })
    applyJob(job)
    openDetail(job.id, 'job')
  } catch (error) { $('#photo-status').textContent = error.message }
  finally { button.disabled = false }
}

function defaultModelingOutput(input, suffix) {
  const cleaned = (input || '').trim().replace(/[\\/]+$/, '').replace(/\.mp4$/i, '')
  return cleaned ? `${cleaned}-${suffix}` : ''
}

function prepareMeshForm(prefillPath = '') {
  const videoAvailable = Boolean(state.config?.videoAvailable)
  const canPickVideo = Boolean(videoAvailable && state.config?.videoPickerAvailable && ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname))
  $('#mesh-input-label').textContent = videoAvailable ? 'IN/MP4' : 'IN'
  $('#mesh-input').placeholder = t(videoAvailable ? 'mesh.inputPhVideo' : 'mesh.inputPhPhoto')
  $('#mesh-input-hint').textContent = t(videoAvailable ? 'mesh.inputHintVideo' : 'mesh.inputHintPhoto')
  $('#mesh-video-pick').hidden = !canPickVideo
  if (prefillPath) {
    $('#mesh-input').value = prefillPath
    delete $('#mesh-output').dataset.touched
  }
  const derived = defaultModelingOutput($('#mesh-input').value, 'mesh')
  if (derived && $('#mesh-output').dataset.touched !== '1') $('#mesh-output').value = derived
  if ($('#mesh-submit')) $('#mesh-submit').disabled = !hasMeshEngine(state.config)
}

$('#mesh-video-pick')?.addEventListener('click', async () => {
  try {
    const picked = await api('/api/video/pick', { method: 'POST' })
    if (picked?.path) {
      $('#mesh-input').value = picked.path
      $('#mesh-input').dispatchEvent(new Event('change'))
    }
  } catch (error) {
    $('#mesh-status').textContent = error.message
  }
})

$('#mesh-input').addEventListener('change', () => {
  const derived = defaultModelingOutput($('#mesh-input').value, 'mesh')
  if (!derived || ($('#mesh-output').dataset.touched === '1' && $('#mesh-output').value.trim())) return
  $('#mesh-output').value = derived
})
$('#mesh-output').addEventListener('input', () => { $('#mesh-output').dataset.touched = '1' })
$('#mesh-semantic')?.addEventListener('change', () => {
  $('#mesh-semantic-options').hidden = !$('#mesh-semantic').checked
})
$('#gaussian-semantic')?.addEventListener('change', () => {
  $('#gaussian-semantic-options').hidden = !$('#gaussian-semantic').checked
})

$('#mesh-form').addEventListener('submit', async event => {
  event.preventDefault()
  const button = $('#mesh-submit')
  const message = $('#mesh-status')
  button.disabled = true
  message.textContent = ''
  const spec = {
    type: 'gaussian',
    input: $('#mesh-input').value.trim(),
    output: $('#mesh-output').value.trim(),
    quality: $('#mesh-quality').value,
    gaussianEngine: 'mesh',
    textureEnhance: $('#mesh-texture-enhance').value,
    orthophotoOutput: $('#mesh-ortho').value.trim(),
    ...($('#mesh-semantic')?.checked ? {
      semanticAnalysis: true,
      semanticBackend: $('#mesh-semantic-backend').value,
      semanticExport: $('#mesh-semantic-export').checked,
    } : {}),
  }
  try {
    const job = await api('/api/gaussian/jobs', { method: 'POST', body: JSON.stringify(spec) })
    applyJob(job)
    openDetail(job.id, 'job')
    notify(t('msg.meshSubmitted'))
  } catch (error) {
    message.textContent = error.message
  } finally {
    button.disabled = !hasMeshEngine(state.config)
  }
})

// 3D Gaussian Form
const gaussianQualityOptions = Array.from($('#gaussian-quality').options).map(opt => ({
  value: opt.value,
  i18nKey: opt.getAttribute('data-i18n') || '',
  fallback: opt.text,
}))
function gaussianEngineLabel(key) {
  const map = {
    cuda: 'opt.gsEngine.cuda',
    openmvs: 'opt.gsEngine.openmvs',
    brush: 'opt.gsEngine.brush',
  }
  return map[key] ? t(map[key]) : key
}
function syncGaussianEngineLabels() {
  const engine = $('#gaussian-engine')
  if (!engine) return
  for (const opt of Array.from(engine.options)) {
    opt.textContent = gaussianEngineLabel(opt.value)
  }
}
function showGaussianEngine() {
  const engine = $('#gaussian-engine').value
  const portable = engine === 'openmvs'
  const quality = $('#gaussian-quality')
  const prevQuality = quality.value !== 'full' ? quality.value : (quality.dataset.lastNonFull || 'balanced')
  if (quality.value !== 'full') quality.dataset.lastNonFull = quality.value
  if (portable) {
    const opt = new Option(t('opt.gsQ.openmvsFull'), 'full')
    opt.setAttribute('data-i18n', 'opt.gsQ.openmvsFull')
    quality.replaceChildren(opt)
    quality.value = 'full'
  } else {
    quality.replaceChildren(...gaussianQualityOptions.map(item => {
      const label = item.i18nKey ? t(item.i18nKey) : item.fallback
      const opt = new Option(label, item.value)
      if (item.i18nKey) opt.setAttribute('data-i18n', item.i18nKey)
      return opt
    }))
    quality.value = ['quick', 'balanced', 'standard', 'high'].includes(prevQuality) ? prevQuality : 'balanced'
  }
  quality.disabled = portable
  $('#gaussian-terrain-field').hidden = engine !== 'brush'
  $('#gaussian-terrain').disabled = engine !== 'brush'
  const infoEl = $('#gaussian-engine-info')
  if (portable) {
    infoEl.textContent = tBackend(state.config, 'gaussianOpenMVSError') || t('gs.engineInfo.openmvs')
  } else if (engine === 'cuda') {
    infoEl.textContent = tBackend(state.config, 'gaussianCUDAError') || t('gs.engineInfo.cuda')
  } else {
    infoEl.textContent = hasGaussianOnlyEngine(state.config)
      ? t('gs.engineInfo.brush')
      : (tBackend(state.config, 'gaussianError') || t('gs.engineInfo.brush'))
  }
  refreshAllSelects(document)
  const derived = defaultModelingOutput($('#gaussian-input').value, 'gaussian')
  if (derived && $('#gaussian-output').dataset.touched !== '1') $('#gaussian-output').value = derived
}
$('#gaussian-engine').addEventListener('change', showGaussianEngine)

function prepareGaussianForm(prefillPath = '') {
  $('#gaussian-status').textContent = ''
  if (prefillPath) {
    $('#gaussian-input').value = prefillPath
    delete $('#gaussian-output').dataset.touched
  }
  const engine = $('#gaussian-engine')
  const rawChoices = gaussianOnlyEngines(state.config)
  const isDarwin = String(state.config?.platform || '').startsWith('darwin')
  const preferredOrder = isDarwin ? ['brush', 'openmvs', 'cuda'] : ['cuda', 'openmvs', 'brush']
  const choices = [
    ...preferredOrder.filter(key => rawChoices.includes(key)),
    ...rawChoices.filter(key => !preferredOrder.includes(key)),
  ]
  engine.replaceChildren(...(choices.length ? choices : ['brush']).map(key => new Option(gaussianEngineLabel(key), key)))
  engine.value = choices[0] || 'brush'
  engine.disabled = choices.length < 2
  $('#gaussian-quality').value = engine.value === 'cuda' ? 'standard' : 'balanced'
  showGaussianEngine()
  if ($('#gaussian-submit')) $('#gaussian-submit').disabled = !hasGaussianOnlyEngine(state.config)
}

$('#gaussian-input').addEventListener('change', () => {
  const derived = defaultModelingOutput($('#gaussian-input').value, 'gaussian')
  if (!derived || ($('#gaussian-output').dataset.touched === '1' && $('#gaussian-output').value.trim())) return
  $('#gaussian-output').value = derived
})
$('#gaussian-output').addEventListener('input', () => { $('#gaussian-output').dataset.touched = '1' })

$('#gaussian-form').addEventListener('submit', async event => {
  event.preventDefault()
  const button = $('#gaussian-submit')
  const message = $('#gaussian-status')
  button.disabled = true
  message.textContent = ''
  const engine = $('#gaussian-engine').value
  const spec = {
    type: 'gaussian',
    input: $('#gaussian-input').value.trim(),
    output: $('#gaussian-output').value.trim(),
    quality: $('#gaussian-quality').value,
    gaussianEngine: engine,
    disableTerrain: engine === 'brush' && !$('#gaussian-terrain').checked,
    ...($('#gaussian-semantic')?.checked ? {
      semanticAnalysis: true,
      semanticBackend: $('#gaussian-semantic-backend').value,
      semanticExport: $('#gaussian-semantic-export').checked,
    } : {}),
  }
  try {
    const job = await api('/api/gaussian/jobs', { method: 'POST', body: JSON.stringify(spec) })
    applyJob(job)
    openDetail(job.id, 'job')
    notify(t('msg.gsSubmitted'))
  } catch (error) {
    message.textContent = error.message
  } finally {
    button.disabled = !hasGaussianOnlyEngine(state.config)
  }
})

// OSGB Conversion Form
$('#input').addEventListener('change', () => {
  if (document.activeElement === $('#output')) return
  const input = $('#input').value.trim().replace(/[\\/]+$/, '')
  if (!input || ($('#output').dataset.touched === '1' && $('#output').value.trim())) return
  $('#output').value = `${input}-3dtiles`
})
$('#output').addEventListener('input', () => { $('#output').dataset.touched = '1' })

$('#new-job').addEventListener('submit', async event => {
  event.preventDefault()
  const submit = $('#submit')
  const message = $('#form-message')
  submit.disabled = true
  message.textContent = ''
  const body = {
    input: $('#input').value.trim(),
    output: $('#output').value.trim(),
    threads: Number($('#threads').value),
    geometry: $('#geometry').value,
    memoryBudgetMiB: Number($('#memoryBudgetMiB').value),
    preview: $('#generatePreview').checked,
    rebuildTop: $('#rebuildTop').value === 'true',
    embedTextures: $('#embedTextures') ? $('#embedTextures').value === 'true' : false,
    topSealDistance: Number($('#topSealDistance').value),
    textureFormat: $('#textureFormat').value,
    dracoSpeed: Number($('#dracoSpeed').value),
    srs: $('#srs').value.trim(),
    origin: $('#origin').value.trim(),
  }
  try {
    const job = await api('/api/conversions/jobs', { method: 'POST', body: JSON.stringify(body) })
    rememberDefaults(body)
    applyJob(job)
    openDetail(job.id, 'job')
    notify(t('msg.convSubmitted'))
  } catch (error) {
    message.textContent = error.message
  } finally {
    submit.disabled = false
  }
})

// Smart Drag-and-Drop Intake
const dropOverlay = $('#drop-overlay')
let dragDepth = 0

function extractDroppedPath(dataTransfer) {
  if (!dataTransfer) return ''
  for (const f of [...(dataTransfer.files || [])]) {
    if (f?.path) return f.path
  }
  const plain = (dataTransfer.getData('text/plain') || '').trim()
  if (plain && (plain.startsWith('/') || /^[A-Za-z]:[\\/]/.test(plain))) return plain
  const uri = (dataTransfer.getData('text/uri-list') || '').trim().split('\n')[0] || ''
  if (uri.startsWith('file://')) {
    try { return decodeURIComponent(new URL(uri).pathname) } catch {}
  }
  return ''
}

function openDropPicker(droppedPath) {
  $('#drop-path-preview').textContent = droppedPath
  const pfEl = $('#drop-preflight')
  if (pfEl) {
    pfEl.replaceChildren()
    api('/api/inputs/preflight', { method: 'POST', body: JSON.stringify({ path: droppedPath }) })
      .then(pf => renderPreflightCard(pfEl, pf, { withToken }))
      .catch(() => { pfEl.replaceChildren() })
  }
  const isMp4 = /\.mp4$/i.test(droppedPath)
  const items = isMp4
    ? [
        [t('drop.useForVideo'), () => { switchWorkspaceTab('studio'); switchPipeline('video-frames'); openVideoInline(droppedPath) }],
        [t('drop.useForMesh'), () => { switchWorkspaceTab('studio'); switchPipeline('mesh'); prepareMeshForm(droppedPath) }],
      ]
    : [
        [t('drop.useForConv'), () => { switchWorkspaceTab('studio'); switchPipeline('conversions'); $('#input').value = droppedPath; $('#input').dispatchEvent(new Event('change')) }],
        [t('drop.useForMesh'), () => { switchWorkspaceTab('studio'); switchPipeline('mesh'); prepareMeshForm(droppedPath) }],
        [t('drop.useForGs'), () => { switchWorkspaceTab('studio'); switchPipeline('gaussian'); prepareGaussianForm(droppedPath) }],
        [t('drop.useForPhotos'), () => openPhotosInline(droppedPath)],
      ]
  $('#drop-choices').replaceChildren(...items.map(([label, fn]) => {
    const btn = document.createElement('button')
    btn.type = 'button'
    btn.className = 'secondary-btn'
    btn.textContent = label
    btn.addEventListener('click', () => { $('#drop-dialog').close(); fn() })
    return btn
  }))
  $('#drop-dialog').showModal()
}

window.addEventListener('dragenter', event => { event.preventDefault(); dragDepth++; dropOverlay.hidden = false })
window.addEventListener('dragover', event => { event.preventDefault() })
window.addEventListener('dragleave', () => { dragDepth = Math.max(0, dragDepth - 1); if (dragDepth === 0) dropOverlay.hidden = true })
window.addEventListener('drop', event => {
  event.preventDefault()
  dragDepth = 0
  dropOverlay.hidden = true
  const path = extractDroppedPath(event.dataTransfer)
  if (path) {
    openDropPicker(path)
  } else if (event.dataTransfer?.files?.length) {
    notify(t('drop.browserNoPath'))
  }
})

window.__jgNativeFileDrop = paths => {
  if (Array.isArray(paths) && paths[0]) openDropPicker(String(paths[0]))
}

// Directory picker buttons (native OS picker when available, loopback file browser otherwise)
for (const button of $$('.pick')) {
  button.addEventListener('click', async () => {
    const target = $(`#${button.dataset.target}`)
    const previous = button.textContent
    button.disabled = true
    button.textContent = '…'
    try {
      let chosen = ''
      if (state.config?.pickerAvailable) {
        const result = await api('/api/pick-directory', { method: 'POST', body: '{}' })
        chosen = result.path || ''
      } else {
        chosen = await openFileBrowser({ api, mode: 'dir', startPath: target?.value?.trim() || '' })
      }
      if (chosen) {
        target.value = chosen
        target.dataset.touched = '1'
        target.dispatchEvent(new Event('change'))
      }
    } catch (error) {
      notify(error.message, true)
    } finally {
      button.disabled = false
      button.textContent = previous
    }
  })
}

// ---------- Inspector Split-Pane & SSE Streaming Logs ----------

function stopStreaming() {
  if (state.source) { state.source.close(); state.source = null }
  if (state.fallbackTimer) { clearInterval(state.fallbackTimer); state.fallbackTimer = null }
}

function openDetail(id, view = 'job') {
  stopStreaming()
  state.selected = id
  state.lines = []
  state.sequence = 0
  state.logPinned = true
  setInspectorOpen(true)
  setInspTab(view === 'orthophoto' ? 'artifacts' : 'overview')
  const job = state.allJobs.find(item => item.id === id)
  renderAllJobViews()
  if (job) {
    renderDetail(job)
    startStreaming(jobPath(job))
  }
}

function detailFields(entries) {
  const grid = document.createElement('div')
  grid.className = 'detail-grid'
  for (const [k, v] of entries) {
    if (v === null || v === undefined || v === '') continue
    const card = document.createElement('div')
    card.className = 'detail-kv'
    const label = document.createElement('span')
    label.textContent = k
    const val = document.createElement('b')
    val.textContent = String(v)
    val.title = String(v)
    card.append(label, val)
    grid.append(card)
  }
  return grid
}

function orthophotoDetails(job) {
  const image = job.report?.orthophoto
  if (image?.status === 'failed') return detailFields([['Status', 'Failed'], ['Error', image.error || '—']])
  if (image?.uri) {
    return detailFields([
      ['Status', t('state.succeeded')],
      ['URI', image.uri],
      ['World', image.worldFileUri],
      ['PRJ', image.projectionUri],
      ['Size', image.width && image.height ? `${image.width} × ${image.height}` : null],
      ['Resolution', image.metersPerPixel ? `${image.metersPerPixel} m/px` : null],
      ['CRS', image.crs],
      ['Output', image.directory || job.spec.output],
    ])
  }
  return detailFields([['Output', job.spec.output], ['Status', progressText(job)]])
}

function reportGrid(r) {
  return detailFields([
    ['Converter', r.converterVersion],
    ['Geometry', r.geometryEncoding],
    ['Texture', r.textureFormat],
    ['Tileset', r.tileset || r.output],
    ['Tile count', r.tileCount],
    ['Triangles', r.triangles],
    ['SRS', r.srs],
    ['Total time', r.elapsedSeconds != null ? `${r.elapsedSeconds} s` : null],
  ])
}

function gaussianReportGrid(report) {
  if (report.engine === 'semantic') {
    const cov = report.coverageSummary || {}
    return detailFields([
      ['Mode', t('kind.semantic')],
      ['Source Job', report.sourceJobId],
      ['Scene ID', report.sceneId],
      ['Instances', report.instancesTotal],
      ['Coverage', cov.labeled_ratio != null ? `${(cov.labeled_ratio * 100).toFixed(1)}%` : null],
      ['Exported', report.exportSummary?.exported_instances],
      ['Dir', report.semanticDir],
    ])
  }
  if (report.engine === 'mesh' || report.productType === 'mesh-3dtiles') {
    return detailFields([
      ['Mode', t('kind.mesh')],
      ['Version', report.appVersion],
      ['Quality', report.quality],
      ['Photos', report.photos],
      ['Registered', report.registered],
      ['Triangles', report.mesh?.sourceTriangles ?? report.triangles],
      ['Tiles', report.glbs ? `${report.glbs} GLB` : null],
      ['Total time', report.totalSeconds != null ? `${report.totalSeconds.toFixed(1)}s` : null],
    ])
  }
  return detailFields([
    ['Engine', report.engine],
    ['Quality', report.quality],
    ['Photos', report.photos],
    ['Splats', report.splats ?? report.inputSplats],
    ['Steps', report.steps],
    ['Total time', report.totalSeconds != null ? `${report.totalSeconds.toFixed(1)}s` : null],
  ])
}

async function appendSemanticJob(job) {
  try {
    const created = await api(`${jobPath(job)}/semantic`, {
      method: 'POST',
      body: JSON.stringify({ backend: 'balanced', export: true }),
    })
    applyJob(created)
    openDetail(created.id, 'job')
    notify(t('msg.semanticSubmitted'))
  } catch (error) {
    notify(error.message, true)
  }
}

async function loadSemanticDetailSummary(job, slot) {
  try {
    const manifest = await api(`${jobPath(job)}/semantic/manifest`)
    if (state.selected !== job.id || !slot.isConnected) return
    const cov = manifest.coverage_summary || {}
    const instances = Array.isArray(manifest.instances) ? manifest.instances : []
    const counts = {}
    const areas = {}
    for (const r of instances) {
      const k = r.semantic_class_key || ''
      counts[k] = (counts[k] || 0) + 1
      areas[k] = (areas[k] || 0) + (Number(r.area_m2) || 0)
    }

    const card = document.createElement('section')
    card.className = 'semantic-summary-card'
    const head = document.createElement('div')
    head.className = 'sem-card-head'
    const title = document.createElement('strong')
    title.textContent = t('sem.studioTitle')
    const badge = document.createElement('span')
    badge.className = 'chip ready'
    badge.textContent = cov.labeled_ratio != null
      ? `${(cov.labeled_ratio * 100).toFixed(1)}% · ${instances.length}`
      : String(instances.length)
    head.append(title, badge)

    const kpis = document.createElement('div')
    kpis.className = 'sem-card-kpis'
    for (const [lbl, val, sub] of [
      [t('sem.kpi.buildings'), String(counts.building || 0), `${(areas.building || 0).toFixed(0)} m²`],
      [t('sem.kpi.roofs'), String(counts.roof || 0), `${(areas.roof || 0).toFixed(1)} m²`],
      [t('sem.kpi.solar'), String(counts.solar_panel || 0), `${(areas.solar_panel || 0).toFixed(1)} m²`],
      [t('sem.kpi.treesVehicles'), `${counts.tree_canopy || 0} / ${counts.vehicle || 0}`, t('sem.localBadge')],
    ]) {
      const tile = document.createElement('div')
      tile.className = 'sem-kpi-tile'
      tile.innerHTML = `<span>${lbl}</span><b>${val}</b><small>${sub}</small>`
      kpis.append(tile)
    }

    const actions = document.createElement('div')
    actions.className = 'sem-card-actions'
    const dlBox = document.createElement('div')
    dlBox.className = 'sem-card-downloads'
    dlBox.hidden = true

    const openStudioBtn = document.createElement('button')
    openStudioBtn.type = 'button'
    openStudioBtn.className = 'primary-cta'
    openStudioBtn.textContent = t('action.openSemanticStudio')
    openStudioBtn.addEventListener('click', () => {
      const targetId = (isSemanticJob(job) && job.spec?.sourceJobId) ? job.spec.sourceJobId : job.id
      openPreview(targetId, false, '', true)
    })

    const surveyBtn = document.createElement('button')
    surveyBtn.type = 'button'
    surveyBtn.className = 'secondary-btn'
    surveyBtn.textContent = t('sem.exportSurveyBtn')
    surveyBtn.addEventListener('click', async () => {
      surveyBtn.disabled = true
      try {
        const res = await api(`${jobPath(job)}/semantic/export`, {
          method: 'POST',
          body: JSON.stringify({ survey: true }),
        })
        const base = res.filesBaseUrl || `${jobPath(job)}/semantic/files/`
        const sv = res.survey || {}
        const files = [['CSV', sv.csv], ['GeoJSON', sv.geojson], ['DXF', sv.dxf]].filter(([, rel]) => Boolean(rel))
        dlBox.replaceChildren(...files.map(([name, rel]) => {
          const a = document.createElement('a')
          a.className = 'sem-dl-pill'
          a.href = withToken(`${base}${rel}?download=1`)
          a.target = '_blank'
          a.rel = 'noopener'
          a.textContent = name
          return a
        }))
        dlBox.hidden = files.length === 0
      } catch (error) {
        notify(error.message, true)
      } finally { surveyBtn.disabled = false }
    })

    actions.append(openStudioBtn, surveyBtn)
    card.append(head, kpis, actions, dlBox)
    slot.replaceChildren(card)
  } catch {}
}

function renderDetail(job) {
  $('#detail-kind').textContent = jobKind(job)
  $('#detail-kind').hidden = false
  $('#detail-title').textContent = taskName(job)

  const ov = $('#inspector-overview')
  ov.replaceChildren()

  const status = document.createElement('div')
  status.className = 'detail-state'
  const badge = document.createElement('span')
  badge.className = `badge ${job.state}`
  badge.textContent = stateLabel(job.state)
  const time = document.createElement('span')
  time.className = 'time'
  time.textContent = elapsed(job)
  status.append(badge, time, ...jobActions(job))
  ov.append(status)

  if (state.viewportSelection && state.viewportJobId === job.id) {
    const sel = state.viewportSelection
    const selCard = document.createElement('div')
    selCard.className = 'semantic-summary-card'
    const head = document.createElement('div')
    head.className = 'sem-card-head'
    const title = document.createElement('strong')
    title.textContent = t('insp.vpSelectionTitle')
    const countBadge = document.createElement('span')
    countBadge.className = 'chip ready'
    countBadge.textContent = sel.count > 1
      ? t('insp.vpSelectionMulti', { count: sel.count })
      : [sel.objectId, sel.classLabel].filter(Boolean).join(' · ')
    head.append(title, countBadge)
    selCard.append(head)
    if (sel.count === 1 && (sel.areaM2 > 0 || sel.confidence > 0)) {
      const meta = document.createElement('p')
      meta.className = 'note'
      meta.textContent = t('sem.sel.metricsShort', {
        area: Number(sel.areaM2 || 0).toFixed(1),
        conf: (Number(sel.confidence || 0) * 100).toFixed(0),
      })
      selCard.append(meta)
    } else if (sel.count > 1 && sel.objectId) {
      const meta = document.createElement('p')
      meta.className = 'note'
      meta.textContent = sel.objectId
      selCard.append(meta)
    }
    ov.append(selCard)
  }

  if (job.state === 'succeeded') {
    const pActs = document.createElement('div')
    pActs.className = 'insp-primary-actions'
    if (isPreviewable3D(job)) {
      const openBtn = document.createElement('button')
      openBtn.type = 'button'
      openBtn.className = 'primary-cta'
      openBtn.textContent = t('insp.openViewport')
      openBtn.addEventListener('click', () => openPreview(job.id))
      pActs.append(openBtn)
      if (hasLightPreview(job)) {
        const lt = document.createElement('button')
        lt.type = 'button'
        lt.className = 'secondary-btn'
        lt.textContent = t('action.previewLight')
        lt.addEventListener('click', () => openPreview(job.id, true))
        pActs.append(lt)
      }
      const sem = document.createElement('button')
      sem.type = 'button'
      sem.className = 'secondary-btn'
      sem.textContent = t('action.semantic')
      sem.addEventListener('click', () => appendSemanticJob(job))
      pActs.append(sem)
    } else if (isSemanticJob(job) && job.spec?.sourceJobId) {
      const openSem = document.createElement('button')
      openSem.type = 'button'
      openSem.className = 'primary-cta'
      openSem.textContent = t('action.openSemanticStudio')
      openSem.addEventListener('click', () => openPreview(job.spec.sourceJobId, false, '', true))
      pActs.append(openSem)
    }
    if (state.config?.revealAvailable) {
      const rev = document.createElement('button')
      rev.type = 'button'
      rev.className = 'secondary-btn'
      rev.textContent = t('action.reveal')
      rev.addEventListener('click', async () => {
        try { await api(`${jobPath(job)}/reveal`, { method: 'POST' }) }
        catch (error) { notify(error.message, true) }
      })
      pActs.append(rev)
    }
    if (pActs.childElementCount > 0) ov.append(pActs)
  }

  const bar = document.createElement('div')
  bar.className = `big-progress${job.state === 'failed' ? ' failed' : ''}`
  const fill = document.createElement('span')
  fill.style.width = `${percent(job)}%`
  bar.append(fill)
  if (showJobBar(job)) ov.append(bar)

  const caption = document.createElement('div')
  caption.className = 'progress-caption'
  caption.textContent = progressText(job)
  ov.append(caption)

  const paths = document.createElement('div')
  paths.className = 'detail-paths'
  for (const [label, value] of [['IN', job.spec.input], ['OUT', job.spec.output]]) {
    const item = document.createElement('div')
    item.className = 'item'
    const tag = document.createElement('span')
    tag.textContent = label
    const code = document.createElement('code')
    code.textContent = value
    item.append(tag, code)
    paths.append(item)
  }
  ov.append(paths)

  if (job.error) {
    const err = document.createElement('p')
    err.className = 'error-text'
    err.textContent = job.error
    ov.append(err)
  }

  if (job.state === 'succeeded' && job.report) {
    const r = job.report
    ov.append(isGaussian(job) ? gaussianReportGrid(r) : isVideo(job) ? detailFields([
      ['Frames', r.count], ['Dimensions', `${r.width} × ${r.height}`], ['Positioned', r.positioned],
    ]) : isPhoto(job) ? detailFields([
      ['Total', r.summary?.total], ['Compensated', r.summary?.compensated], ['Photos', r.photos], ['POS CSV', r.posCsvPath],
    ]) : reportGrid(r))
  }
  const hasSemantic = Boolean(isSemanticJob(job) || job.spec?.semanticAnalysis || job.report?.semantic?.instancesTotal != null)
  if (job.state === 'succeeded' && hasSemantic) {
    const semSlot = document.createElement('div')
    ov.append(semSlot)
    loadSemanticDetailSummary(job, semSlot)
  }

  // Artifacts tab
  const art = $('#inspector-artifacts')
  art.replaceChildren(orthophotoDetails(job))
  syncInspectorTabVisibility()
  renderLog()
}

// Console tab controls
const logEl = $('#log')
logEl?.addEventListener('scroll', () => {
  state.logPinned = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 24
  state.logScrollTop = logEl.scrollTop
})
$('#log-level')?.addEventListener('change', event => {
  state.level = event.target.value
  renderLog()
})
$('#log-copy')?.addEventListener('click', () => copyText(state.lines.map(l => l.text).join('\n')))

async function copyText(text) {
  try { await navigator.clipboard.writeText(text); notify(t('msg.copied')) }
  catch { notify(t('msg.copyFailed'), true) }
}

const levelMinimum = { all: 0, warn: 2, error: 3 }
const levelOrder = { debug: 0, info: 1, warn: 2, error: 3 }
function renderLog() {
  if (!logEl) return
  const filtered = state.lines.filter(line => (levelOrder[line.level] ?? 1) >= levelMinimum[state.level])
  if (filtered.length === 0) {
    logEl.textContent = t('insp.noLogs')
    return
  }
  logEl.replaceChildren(...filtered.map(line => {
    const row = document.createElement('span')
    row.className = line.level
    const time = document.createElement('span')
    time.className = 'ts'
    time.textContent = new Date(line.at).toLocaleTimeString(localeCode(), { hour12: false })
    row.append(time, document.createTextNode(line.text + '\n'))
    return row
  }))
  logEl.scrollTop = state.logPinned ? logEl.scrollHeight : state.logScrollTop
}

function pushLine(line) {
  if (line.seq <= state.sequence) return
  state.lines.push(line)
  if (state.lines.length > 20000) state.lines.splice(0, 5000)
  state.sequence = Math.max(state.sequence, line.seq)
  if (state.inspTab === 'console') renderLog()
}

function startStreaming(path) {
  if (typeof EventSource !== 'function') { startPolling(path); return }
  const source = new EventSource(withToken(`${path}/events?after=0`))
  state.source = source
  source.addEventListener('log', event => {
    const payload = JSON.parse(event.data)
    if (payload.line) pushLine(payload.line)
  })
  source.addEventListener('state', event => {
    const payload = JSON.parse(event.data)
    applyJob(payload.job)
    if (['succeeded', 'failed', 'canceled'].includes(payload.job?.state)) { stopStreaming(); refreshJobs() }
  })
  source.addEventListener('progress', event => applyJob(JSON.parse(event.data).job))
  source.onerror = () => { stopStreaming(); startPolling(path) }
}

function startPolling(path) {
  let failures = 0
  state.fallbackTimer = setInterval(async () => {
    try {
      const data = await api(`${path}/logs?after=${state.sequence}`)
      for (const line of data.lines || []) pushLine(line)
      const job = await api(path)
      applyJob(job)
      failures = 0
      if (['succeeded', 'failed', 'canceled'].includes(job.state)) { stopStreaming(); refreshJobs() }
    } catch {
      if (++failures >= 5) stopStreaming()
    }
  }, 1200)
}

// ---------- Settings & Diagnostics ----------

const cleanupDialog = $('#cleanup-dialog')
const cleanupButton = $('#cleanup-artifacts')
const retention = $('#retention-days')
const cleanupStatus = $('#cleanup-status')
const cleanupHeaders = { 'X-Jinggou-Settings': '1' }
let savedDays = null
let confirmedDays = null
let cleanupBusy = false

function lockCleanup(busy) {
  cleanupBusy = busy
  retention.disabled = busy || savedDays === null
  cleanupButton.disabled = retention.disabled
}

async function loadRetention() {
  if (cleanupBusy) return
  lockCleanup(true)
  try {
    const result = await api('/api/settings/artifacts', { headers: cleanupHeaders })
    savedDays = result.retentionDays
    retention.value = String(savedDays)
  } catch (error) {
    savedDays = null
    cleanupStatus.textContent = error.message
  } finally { lockCleanup(false) }
}

retention.addEventListener('change', async () => {
  if (cleanupBusy) return
  lockCleanup(true)
  try {
    const result = await api('/api/settings/artifacts', {
      method: 'PUT', headers: cleanupHeaders,
      body: JSON.stringify({ retentionDays: Number(retention.value) }),
    })
    savedDays = result.retentionDays
    cleanupStatus.textContent = `${savedDays}d`
  } catch (error) {
    retention.value = String(savedDays)
    cleanupStatus.textContent = error.message
  } finally { lockCleanup(false) }
})

cleanupButton.addEventListener('click', () => {
  if (savedDays === null || cleanupBusy) return
  confirmedDays = savedDays
  $('#cleanup-description').textContent = `>${confirmedDays} days`
  cleanupDialog.showModal()
})

$('#cleanup-confirm').addEventListener('click', async () => {
  if (!cleanupDialog.open) return
  cleanupDialog.close()
  lockCleanup(true)
  try {
    const result = await api('/api/artifacts/cleanup', {
      method: 'POST', headers: cleanupHeaders,
      body: JSON.stringify({ retentionDays: confirmedDays }),
    })
    cleanupStatus.textContent = result.files ? `${result.files} files (${(result.bytes / 1048576).toFixed(1)} MiB)` : '0 files'
  } catch (error) {
    cleanupStatus.textContent = error.message
  } finally { lockCleanup(false); await loadRetention() }
})

const loadCertificateSettings = setupCertificateSettings({ api, withToken, refreshDoctor: loadDoctor })

const gaussianRuntime = setupGaussianRuntime({
  api,
  notify,
  getConfig: () => state.config,
  async onConfigUpdated() {
    state.config = await api('/api/config')
    syncEngineDot()
    syncUnavailableNotice()
    if (state.pipeline === 'mesh') prepareMeshForm()
    if (state.pipeline === 'gaussian') prepareGaussianForm()
  },
})

function syncEngineDot() {
  const dot = $('#sidebar-engine-dot')
  if (!dot) return
  const ready = Boolean(state.config?.sidecar?.available || state.config?.gaussianAvailable)
  dot.className = `status-dot ${ready ? 'ok' : 'idle'}`
}

function formatUpdaterStatus(updater) {
  if (!updater) return state.config?.updaterAvailable ? 'Enabled' : 'Disabled'
  if (!updater.enabled) return 'Disabled (read-only install)'
  if (updater.availableVersion) return `Update v${updater.availableVersion}`
  return 'Up to date'
}

function syncUpdaterUI(updaterInfo) {
  const available = Boolean(state.config?.updaterAvailable)
  if ($('#check-updates')) $('#check-updates').hidden = !available
  if ($('#sidebar-update')) $('#sidebar-update').hidden = !(available && updaterInfo?.availableVersion)
  const tag = $('#sidebar-update-tag')
  if (tag && available && updaterInfo?.availableVersion) tag.textContent = 'v' + updaterInfo.availableVersion
}

async function triggerUpdateCheck() {
  try { await api('/api/check-updates', { method: 'POST' }) }
  catch (error) { notify(error.message, true) }
}

async function openLogsDirectory() {
  try { await api('/api/open-logs', { method: 'POST', headers: { 'X-Jinggou-Settings': '1' } }) }
  catch (error) { notify(error.message, true) }
}

async function loadDoctor() {
  const container = $('#doctor-body')
  try {
    const report = await api('/api/doctor')
    const sidecar = report.sidecar || {}
    const rows = [
      ['Version', 'v' + report.version],
      ['Platform', report.platform],
      ['HTTPS', report.httpsAddr || '—'],
      ['Updater', formatUpdaterStatus(report.updater)],
      ['Data Dir', report.dataDir],
      ...(report.logDir ? [['Log Dir', report.logDir]] : []),
      ['Native Core', sidecar.path || 'Not found'],
      ['3D Semantic', sidecar.semanticAvailable ? t('gr.ready') : (sidecar.semanticError || t('gr.missing'))],
      ['Writable', String(Boolean(report.dataDirWritable))],
    ]
    syncUpdaterUI(report.updater)
    container.replaceChildren(...rows.map(([key, value]) => {
      const card = document.createElement('div')
      card.className = 'detail-kv'
      const k = document.createElement('span')
      k.textContent = key
      const v = document.createElement('b')
      v.textContent = value
      v.title = value
      card.append(k, v)
      return card
    }))
    const chip = $('#engine-chip')
    chip.textContent = sidecar.available ? t('gr.ready') : t('gr.missing')
    chip.className = `chip ${sidecar.available ? 'ok' : 'bad'}`
  } catch (error) {
    container.textContent = error.message
  }
}

// ---------- Keyboard Shortcuts & Dialog Closers ----------

function buildPaletteCommands() {
  const nav = t('cmd.group.nav')
  const create = t('cmd.group.new')
  const pref = t('cmd.group.pref')
  const jobsGroup = t('cmd.group.jobs')
  const items = [
    { group: nav, order: 1, label: t('cmd.tab.studio'), shortcut: '⌘1', keywords: 'studio create', run: () => switchWorkspaceTab('studio') },
    { group: nav, order: 2, label: t('cmd.tab.viewport'), shortcut: '⌘2', keywords: 'viewport 3d viewer', run: () => switchWorkspaceTab('viewport') },
    { group: nav, order: 3, label: t('cmd.tab.runs'), shortcut: '⌘3', keywords: 'runs jobs tasks queue', run: () => switchWorkspaceTab('runs') },
    { group: nav, order: 4, label: t('cmd.tab.runtime'), shortcut: '⌘4', keywords: 'engines runtime colmap openmvs brush', run: () => switchWorkspaceTab('runtime') },
    { group: nav, order: 5, label: t('cmd.tab.settings'), shortcut: '⌘5', keywords: 'settings preferences', run: () => switchWorkspaceTab('settings') },
    { group: create, order: 10, label: t('cmd.new.conversions'), keywords: 'osgb 3dtiles convert', run: () => { switchWorkspaceTab('studio'); switchPipeline('conversions') } },
    { group: create, order: 11, label: t('cmd.new.mesh'), keywords: 'mesh openmvs texrecon photo', run: () => { switchWorkspaceTab('studio'); switchPipeline('mesh') } },
    { group: create, order: 12, label: t('cmd.new.gaussian'), keywords: 'gaussian 3dgs brush cuda', run: () => { switchWorkspaceTab('studio'); switchPipeline('gaussian') } },
    { group: create, order: 13, label: t('cmd.new.video'), keywords: 'video mp4 ffmpeg frames', run: () => { switchWorkspaceTab('studio'); switchPipeline('video-frames') } },
    { group: create, order: 14, label: t('cmd.new.photo'), keywords: 'photo exif pose gimbal', run: () => { switchWorkspaceTab('studio'); switchPipeline('photo-params') } },
    { group: pref, order: 20, label: t('cmd.action.refresh'), shortcut: '⌘⇧R', keywords: 'refresh reload', run: () => refreshJobs() },
    { group: pref, order: 21, label: t('cmd.action.toggleSidebar'), shortcut: '⌘\\', keywords: 'sidebar collapse', run: () => setSidebarCollapsed(!state.sidebarCollapsed) },
    { group: pref, order: 22, label: t('cmd.action.toggleInspector'), shortcut: '⌘I', keywords: 'inspector details logs', run: () => setInspectorOpen(!state.inspectorOpen) },
    { group: pref, order: 23, label: t('cmd.action.shortcuts'), shortcut: '?', keywords: 'shortcuts keyboard help', run: () => openShortcutsDialog() },
    { group: pref, order: 24, label: t('cmd.theme.dark'), keywords: 'theme dark', run: () => setTheme('dark') },
    { group: pref, order: 25, label: t('cmd.theme.light'), keywords: 'theme light', run: () => setTheme('light') },
    { group: pref, order: 26, label: t('cmd.theme.system'), keywords: 'theme system auto', run: () => setTheme('system') },
    { group: pref, order: 27, label: t('cmd.lang.zhCN'), keywords: 'language chinese simplified', run: () => setLang('zh-CN') },
    { group: pref, order: 28, label: t('cmd.lang.en'), keywords: 'language english', run: () => setLang('en') },
    { group: pref, order: 29, label: t('cmd.lang.zhTW'), keywords: 'language chinese traditional', run: () => setLang('zh-TW') },
  ]
  if (state.config?.openLogsAvailable) {
    items.push({ group: pref, order: 23.1, label: t('cmd.action.openLogs'), keywords: 'logs folder', run: () => $('#open-logs')?.click() })
  }
  if (state.config?.updaterAvailable) {
    items.push({ group: pref, order: 23.2, label: t('cmd.action.checkUpdates'), keywords: 'updates version', run: () => $('#check-updates')?.click() })
  }
  for (const job of state.allJobs.slice(0, 12)) {
    items.push({
      group: jobsGroup,
      order: 40,
      label: taskName(job),
      keywords: `${job.spec?.input || ''} ${job.id || ''}`,
      run: () => openDetail(job.id, 'job'),
    })
  }
  return items
}

window.addEventListener('keydown', event => {
  const target = event.target
  const inEditable = target && (['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName) || target.isContentEditable)
  const mod = event.metaKey || event.ctrlKey
  const k = event.key.toLowerCase()

  if (mod && k === 'k') {
    event.preventDefault()
    openCommandPalette(buildPaletteCommands)
    return
  }
  if (event.key === 'Escape') {
    if ($('#command-palette-dialog')?.open) { $('#command-palette-dialog').close(); return }
    if ($('#shortcuts-dialog')?.open) { $('#shortcuts-dialog').close(); return }
  }
  if (!mod) {
    if (!inEditable && event.key === '/') {
      event.preventDefault()
      if (state.sidebarCollapsed) setSidebarCollapsed(false)
      $('#search')?.focus()
    } else if (!inEditable && event.key === '?') {
      event.preventDefault()
      openShortcutsDialog()
    }
    return
  }
  if (k === 'b' || event.key === '\\') { event.preventDefault(); setSidebarCollapsed(!state.sidebarCollapsed) }
  else if (k === 'i') { event.preventDefault(); setInspectorOpen(!state.inspectorOpen) }
  else if (k === '/') { event.preventDefault(); openShortcutsDialog() }
  else if (k === 'r' && event.shiftKey) { event.preventDefault(); refreshJobs() }
  else if (k === 'n') { event.preventDefault(); $('#add')?.click() }
  else if (k === '1') { event.preventDefault(); switchWorkspaceTab('studio') }
  else if (k === '2') { event.preventDefault(); switchWorkspaceTab('viewport') }
  else if (k === '3') { event.preventDefault(); switchWorkspaceTab('runs') }
  else if (k === '4') { event.preventDefault(); switchWorkspaceTab('runtime') }
  else if (k === '5') { event.preventDefault(); switchWorkspaceTab('settings') }
})

for (const button of $$('[data-close]')) {
  button.addEventListener('click', () => $(`#${button.dataset.close}`)?.close())
}
$('#search')?.addEventListener('input', event => {
  state.search = event.target.value
  renderSidebarThreads()
  renderRunsTable()
})
$('#refresh')?.addEventListener('click', () => refreshJobs())

function rememberDefaults(body) {
  localStorage.setItem('osgb-tiles-input', body.input)
  localStorage.setItem('osgb-tiles-output', body.output)
  localStorage.setItem('osgb-tiles-threads', String(body.threads))
  localStorage.setItem('osgb-tiles-geometry', body.geometry)
  localStorage.setItem('osgb-tiles-memoryBudgetMiB', String(body.memoryBudgetMiB))
  localStorage.setItem('osgb-tiles-srs', body.srs)
  localStorage.setItem('osgb-tiles-origin', body.origin)
}

onPrefsChange(() => {
  applyI18n()
  syncPrefButtons()
  syncGaussianEngineLabels()
  showGaussianEngine()
  refreshAllSelects(document)
  renderAllJobViews()
  syncUnavailableNotice()
  renderStudioContext()
  scheduleStudioPreflight()
  if (state.wsTab === 'runtime') gaussianRuntime.open()
  if (state.wsTab === 'settings') loadDoctor()
  if (state.selected) {
    const job = state.allJobs.find(item => item.id === state.selected)
    if (job) renderDetail(job)
  }
})

async function bootstrap() {
  for (const key of ['input', 'output', 'threads', 'geometry', 'memoryBudgetMiB', 'srs', 'origin']) {
    const value = localStorage.getItem(`osgb-tiles-${key}`)
    if (value && $(`#${key}`)) $(`#${key}`).value = value
  }
  try {
    state.config = await api('/api/config')
    const defaults = state.config.conversionDefaults
    if (defaults) {
      if (!Number($('#threads').value)) $('#threads').value = defaults.threads
      if (!Number($('#memoryBudgetMiB').value)) $('#memoryBudgetMiB').value = defaults.memoryBudgetMiB
    }
    $('#video-pick').hidden = !(state.config.videoPickerAvailable && ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname))
    if (state.config.version && $('#app-version')) $('#app-version').textContent = 'v' + state.config.version
    syncUpdaterUI(state.config.updater)
    syncEngineDot()
    if ($('#open-logs')) {
      $('#open-logs').hidden = !state.config.openLogsAvailable
      if (state.config.openLogsAvailable) $('#open-logs').addEventListener('click', openLogsDirectory)
    }
    if (state.config.updaterAvailable) {
      $('#check-updates')?.addEventListener('click', triggerUpdateCheck)
      $('#sidebar-update')?.addEventListener('click', triggerUpdateCheck)
    }
    const sidecar = state.config.sidecar || {}
    for (const option of $('#geometry').options) {
      if (option.value === 'draco') option.disabled = !sidecar.geometryFormats?.includes('draco')
    }
    for (const option of $('#textureFormat').options) {
      option.disabled = option.value !== 'original' && !sidecar.textureFormats?.includes(option.value)
    }
    $('#rebuildTop').options[1].disabled = !sidecar.rebuildTop
    $('#topSealDistance').disabled = !sidecar.rebuildTop
    if ($('#embedTextures')) $('#embedTextures').options[1].disabled = !sidecar.embedTextures
    $('#generatePreview').disabled = sidecar.available && !sidecar.preview
    if ($('#generatePreview').disabled) $('#generatePreview').checked = false
    for (const button of $$('.pick')) {
      button.hidden = false
      if (!state.config.pickerAvailable) button.textContent = t('fb.openBtn')
    }
  } catch (error) {
    notify(error.message, true)
    return
  }

  switchPipeline(state.pipeline)
  switchWorkspaceTab(state.wsTab)
  await refreshJobs()

  setInterval(() => { if (!document.hidden) refreshJobs() }, 4000)
  document.addEventListener('visibilitychange', () => { if (!document.hidden) refreshJobs() })
  setInterval(() => {
    if (!document.hidden && state.allJobs.some(job => ['running', 'pausing'].includes(job.state))) {
      updateElapsedCells()
      renderSidebarThreads()
    }
  }, 1000)
}

bootstrap()
