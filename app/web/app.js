// JingGou Studio workbench logic: spatial nav, Bento quick-launch, drag-drop intake,
// trilingual i18n, theme switcher, job table stream, semantic studio triggers & settings.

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
} from './i18n.js'
import { setupCertificateSettings } from './certificate-settings.js'
import { setupGaussianRuntime } from './gaussian-runtime.js'
import { setupVideoImport } from './video-import.js'
import {
  resolveViewFromHash,
  isGaussianQueueJob,
  isSemanticJob,
  isMeshJob,
  queueOfJob,
  gaussianOnlyEngines,
  hasMeshEngine,
  hasGaussianOnlyEngine,
  filterJobsForView,
  jobKindLabel,
} from './workspace-views.js'

const token = new URLSearchParams(location.search).get('token') || sessionStorage.getItem('token') || ''
if (token) sessionStorage.setItem('token', token)

const state = {
  config: null,
  view: resolveViewFromHash(location.hash),
  jobs: [],
  search: '',
  pending: new Set(),
  selected: null,
  detailView: 'job',
  source: null,
  fallbackTimer: null,
  lines: [],
  sequence: 0,
  level: 'all',
  expanded: false,
  logPinned: true,
  logScrollTop: 0,
}

const $ = selector => document.querySelector(selector)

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
  if (!response.ok) throw new Error(payload.error || t('msg.requestFailed', { status: response.status }))
  return payload
}

// Initialize trilingual i18n and adaptive Dark/Light/System theme immediately
initI18n()

function syncPrefButtons() {
  const themePref = getTheme()
  const lang = getLang()
  for (const btn of document.querySelectorAll('[data-theme-choice]')) {
    const active = btn.dataset.themeChoice === themePref
    btn.classList.toggle('active', active)
    btn.setAttribute('aria-pressed', String(active))
  }
  for (const btn of document.querySelectorAll('[data-lang-choice]')) {
    const active = btn.dataset.langChoice === lang
    btn.classList.toggle('active', active)
    btn.setAttribute('aria-pressed', String(active))
  }
}

syncPrefButtons()

for (const btn of document.querySelectorAll('[data-theme-choice]')) {
  btn.addEventListener('click', () => {
    setTheme(btn.dataset.themeChoice)
    syncPrefButtons()
  })
}

for (const btn of document.querySelectorAll('[data-lang-choice]')) {
  btn.addEventListener('click', () => {
    setLang(btn.dataset.langChoice)
    syncPrefButtons()
  })
}

// ---------- Translations for dynamic statuses & formats ----------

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
const hasLightPreview = job => (!isGaussian(job) && job.spec?.preview) || job.report?.preview?.status === 'complete'
const queueOf = queueOfJob
const jobPath = job => `/api/${queueOf(job)}/jobs/${encodeURIComponent(job.id)}`
const jobKind = job => jobKindLabel(job, t)
const showJobBar = job => !(isGaussian(job) && job.state === 'running' && !job.progress?.total)

const tools = {
  conversions: { titleKey: 'header.list.tasks', createKey: 'header.create.conversions', available: cfg => cfg?.sidecar?.available, open: () => openNewJob() },
  'video-frames': { titleKey: 'nav.video', createKey: 'header.create.video', available: cfg => cfg?.videoAvailable, open: () => openVideo() },
  'photo-params': { titleKey: 'nav.photos', createKey: 'header.create.photos', available: cfg => cfg?.sidecar?.photoParams, open: () => openPhotos() },
  mesh: { titleKey: 'header.view.mesh', createKey: 'header.create.mesh', available: hasMeshEngine, open: () => openMesh() },
  gaussian: { titleKey: 'header.view.gaussian', createKey: 'header.create.gaussian', available: hasGaussianOnlyEngine, open: () => openGaussian() },
}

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
    extract: '从视频抽取原始帧',
    gpu: '检查 NVIDIA 显卡', prepare: '准备照片与姿态', features: '提取图像特征', matching: '匹配重叠视角',
    mapping: '解算相机位姿', adjust: '联合优化 GPS 与姿态', undistort: '去畸变',
    patchmatch: 'CUDA 多视立体匹配', fusion: '融合深度与法向', surface: '复核多视测量表面',
    multiview: 'OpenMVS 多视匹配', structure: '优化建筑结构拓扑',
    densify: '生成稠密点云', reconstruct: '三维构网', polish: '建筑立面平滑', enhance: '贴图视图提清', texture: '生成纹理图集',
    stereo: '生成表面先验', train: '训练三维高斯', clean: '清理浮空噪点',
    refine: '精修边缘纹理', appearance: '逐帧曝光一致化', export: '导出 3D Tiles',
    semantic_2d: '原生 2D 航拍智能解译', semantic_3d: '遮挡感知 3D 图割回投',
    semantic_instances: '提取建筑/屋顶/光伏层级实例', semantic_export: '导出台账与语义资产', semantic_done: '三维语义解译完成',
  }
}

function progressText(job) {
  const loc = localeCode()
  if (isGaussian(job)) {
    const { stage, done = 0, total = 0 } = job.progress || {}
    if (job.state === 'succeeded') {
      if (isSemanticJob(job)) {
        const cnt = job.report?.instancesTotal
        return getLang() === 'en'
          ? (cnt != null ? `3D Semantic ready (${cnt} objects)` : '3D Semantic ready')
          : (cnt != null ? `三维语义完成（${cnt} 个实例）` : '三维语义完成')
      }
      if (isMeshJob(job)) return getLang() === 'en' ? 'Textured Mesh exported' : '实景网格已导出'
      const splats = job.report?.splats ?? job.report?.inputSplats
      if (splats == null) return getLang() === 'en' ? '3DGS exported' : '高斯模型已导出'
      return getLang() === 'en' ? `${splats.toLocaleString(loc)} splats exported` : `已导出 ${splats.toLocaleString(loc)} 个高斯`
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
  if (stripOsgbFile && segs.length > 0 && segs[segs.length - 1].toLowerCase().endsWith('.osgb')) {
    segs.pop()
  }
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

// ---------- Job Table ----------

function captureTableFocus() {
  const active = document.activeElement
  const row = active?.closest?.('#jobs tr')
  if (!row) return null
  return { id: row.dataset.id, button: active.matches('button') ? active.textContent : null }
}

function restoreTableFocus(focus) {
  if (!focus) return
  const row = [...$('#jobs').rows].find(item => item.dataset.id === focus.id)
  if (!row) return
  const button = focus.button && [...row.querySelectorAll('button')].find(item => item.textContent === focus.button && !item.disabled)
  ;(button || row).focus({ preventScroll: true })
}

function updateElapsedCells() {
  const byId = new Map(state.jobs.map(job => [job.id, job]))
  for (const row of $('#jobs').rows) {
    const job = byId.get(row.dataset.id)
    const cell = row.querySelector('.col-time')
    if (job && cell) cell.textContent = elapsed(job)
  }
}

function linkButton(text, handler, cls = '') {
  const button = document.createElement('button')
  button.type = 'button'
  button.className = `link-btn ${cls}`.trim()
  button.textContent = text
  button.addEventListener('click', event => { event.stopPropagation(); handler() })
  return button
}

function renderJobs() {
  const focus = captureTableFocus()
  const query = state.search.trim().toLowerCase()
  $('#task-count').textContent = String(state.jobs.length)
  const filtered = state.jobs.filter(job => !query
    || taskName(job).toLowerCase().includes(query)
    || (job.spec?.input || '').toLowerCase().includes(query)
    || (job.spec?.output || '').toLowerCase().includes(query))
  const body = $('#jobs')
  body.replaceChildren(...filtered.map(job => {
    const row = document.createElement('tr')
    row.dataset.id = job.id
    const active = ['queued', 'running', 'pausing', 'paused'].includes(job.state)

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
    const ops = document.createElement('div')
    ops.className = 'ops'
    ops.append(...jobActions(job))
    if ((!job.spec.type || (isGaussian(job) && !isSemanticJob(job))) && job.state === 'succeeded') {
      const previewTxt = isGaussian(job) ? t('action.previewGaussian') : (job.spec.preview ? t('action.previewFaithful') : t('action.preview'))
      ops.append(linkButton(previewTxt, () => openPreview(job.id), 'preview-link'))
      if (hasLightPreview(job)) ops.append(linkButton(t('action.previewLight'), () => openPreview(job.id, true), 'preview-link'))
      if (job.report?.semantic?.instancesTotal != null || job.spec?.semanticAnalysis) {
        ops.append(linkButton(t('action.semantic'), () => openPreview(job.id, false, '', true), 'semantic-link'))
      }
    } else if (isSemanticJob(job) && job.state === 'succeeded' && job.spec?.sourceJobId) {
      ops.append(linkButton(t('action.openSemanticStudio'), () => openPreview(job.spec.sourceJobId, false, '', true), 'semantic-link'))
    }
    if (state.config?.revealAvailable && job.state === 'succeeded') {
      ops.append(linkButton(t('action.reveal'), async () => {
        try { await api(`${jobPath(job)}/reveal`, { method: 'POST' }) }
        catch (error) { notify(error.message, true) }
      }))
    }
    if (!job.spec.type || isMeshJob(job)) {
      ops.append(linkButton(t('action.ortho'), () => openDetail(job.id, 'orthophoto'), job.report?.orthophoto?.status === 'failed' ? 'danger' : ''))
    }
    ops.append(linkButton(t('action.detail'), () => openDetail(job.id)))
    opsCell.append(ops)

    row.append(nameCell, stateCell, timeCell, pathCell, opsCell)
    row.tabIndex = 0
    row.addEventListener('click', event => {
      if (event.target.closest('button')) return
      openDetail(job.id)
    })
    row.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); openDetail(job.id) }
    })
    return row
  }))
  const hasJobs = filtered.length > 0
  $('.jobs-table').hidden = !hasJobs
  $('#empty').hidden = hasJobs
  if (!hasJobs) {
    const searching = Boolean(query)
    $('#empty-title').textContent = searching ? t('empty.searchTitle') : t('empty.title')
    $('#empty-description').textContent = searching ? t('empty.searchDesc') : t('empty.desc')
  }
  restoreTableFocus(focus)
}

function actionButton(label, handler) {
  return linkButton(label, handler)
}

function jobActions(job) {
  const buttons = []
  const pauseResume = !job.spec.type ? state.config?.sidecar?.pauseResume : isVideo(job)
  if ((job.state === 'running' || job.state === 'queued') && pauseResume && !isGaussian(job)) {
    buttons.push(actionButton(t('action.pause'), () => act(job, 'pause')))
  }
  if (job.state === 'paused' && pauseResume && !isGaussian(job)) {
    buttons.push(actionButton(t('action.resume'), () => act(job, 'resume')))
  }
  if (['queued', 'running', 'pausing', 'paused'].includes(job.state)) {
    buttons.push(actionButton(t('action.cancel'), () => act(job, 'cancel')))
  }
  if (job.state === 'failed' || job.state === 'canceled') {
    buttons.push(actionButton(t('action.retry'), () => retryJob(job)))
    buttons.push(actionButton(t('action.delete'), () => deleteJob(job)))
  }
  if (job.state === 'succeeded') {
    buttons.push(actionButton(t('action.delete'), () => deleteJob(job)))
  }
  for (const button of buttons) button.disabled = state.pending.has(job.id)
  return buttons
}

async function act(job, action) {
  state.pending.add(job.id)
  renderJobs()
  try {
    const updated = await api(`${jobPath(job)}/${action}`, { method: 'POST' })
    applyJob(updated)
  } catch (error) { notify(error.message, true) }
  finally { state.pending.delete(job.id); renderJobs() }
}

async function retryJob(job) {
  state.pending.add(job.id)
  renderJobs()
  try {
    const created = await api(`/api/${queueOf(job)}/jobs`, { method: 'POST', body: JSON.stringify(job.spec) })
    applyJob(created)
    if (state.selected === job.id) openDetail(created.id)
  } catch (error) { notify(error.message, true) }
  finally { state.pending.delete(job.id); renderJobs() }
}

async function deleteJob(job) {
  const confirmed = await confirmAction({
    title: t('confirm.deleteTitle'),
    description: t('confirm.deleteDesc', { name: taskName(job) }),
    accept: t('confirm.deleteAccept'),
  })
  if (!confirmed) return
  state.pending.add(job.id)
  renderJobs()
  try {
    const response = await fetch(withToken(jobPath(job)), { method: 'DELETE' })
    if (!response.ok) {
      let msg = `${response.status}`
      try { msg = (await response.json()).error || msg } catch {}
      throw new Error(msg)
    }
    state.jobs = state.jobs.filter(j => j.id !== job.id)
    if (state.selected === job.id) $('#detail-dialog').close()
    notify(t('msg.deleted'))
  } catch (error) {
    notify(t('msg.deleteFailed', { msg: error.message }), true)
  } finally {
    state.pending.delete(job.id)
    renderJobs()
  }
}

function applyJob(job) {
  if (!job?.id) return
  if (!['tasks', 'conversions', 'video-frames', 'photo-params', 'mesh', 'gaussian'].includes(state.view)) return
  const index = state.jobs.findIndex(item => item.id === job.id)
  if (index >= 0) state.jobs[index] = job
  else state.jobs.unshift(job)
  state.jobs = filterJobsForView(state.jobs, state.view)
  renderJobs()
  if (state.selected === job.id) renderDetail(job)
}

async function refreshJobs() {
  if (!['tasks', 'conversions', 'video-frames', 'photo-params', 'mesh', 'gaussian'].includes(state.view)) return
  const requestedView = state.view
  const queue = ['mesh', 'gaussian'].includes(requestedView) ? 'gaussian' : (requestedView === 'tasks' ? '' : requestedView)
  try {
    const jobs = await api(queue ? `/api/${queue}/jobs` : '/api/jobs')
    if (state.view !== requestedView) return
    state.jobs = filterJobsForView(jobs, requestedView)
    renderJobs()
    if (state.selected) {
      const current = state.jobs.find(item => item.id === state.selected)
      if (current) renderDetail(current)
    }
  } catch {}
}

// ---------- 3D Viewport & Creation Modals ----------

function openPreview(id, lightweight = false, forcedKind = '', openSemantic = false) {
  const job = state.jobs.find(item => item.id === id)
  const targetId = (job && isSemanticJob(job) && job.spec?.sourceJobId) ? job.spec.sourceJobId : id
  const targetJob = state.jobs.find(item => item.id === targetId) || job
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
  const url = withToken(`${entry}${sep}job=${encodeURIComponent(targetId)}${kind}${semParam}`)
  $('#preview-frame').src = url
  $('#preview-dialog').showModal()
}

$('#preview-frame').addEventListener('load', () => {
  try {
    $('#preview-frame').contentWindow?.postMessage({
      type: 'jinggou-prefs',
      lang: getLang(),
      theme: getTheme(),
    }, location.origin)
  } catch {}
})

$('#preview-dialog').addEventListener('close', () => {
  $('#preview-frame').src = 'about:blank'
})

window.addEventListener('message', event => {
  if (event.origin === location.origin && event.data?.type === 'close-preview') {
    $('#preview-dialog').close()
  }
})

// Video Frames
const videoModal = setupVideoImport({
  api,
  onSubmit: async spec => {
    const job = await api('/api/video-frames/jobs', { method: 'POST', body: JSON.stringify(spec) })
    $('#video-dialog').close()
    applyJob(job)
    openDetail(job.id)
  },
})

function openVideo(prefillPath = '') {
  videoModal.open()
  if (prefillPath) {
    $('#video-input').value = prefillPath
    $('#video-input').dispatchEvent(new Event('change'))
  }
}

// Photo Pose Prep
function openPhotos(prefillPath = '') {
  $('#photo-status').textContent = ''
  if (prefillPath) $('#photo-input').value = prefillPath
  $('#photos-dialog').showModal()
  $('#photo-input').focus()
}

$('#photo-form').onsubmit = async event => {
  event.preventDefault()
  const button = event.currentTarget.querySelector('[type=submit]')
  button.disabled = true
  try {
    const spec = { type: 'photo-params', input: $('#photo-input').value.trim(), output: $('#photo-output').value.trim(), forceGimbal: $('#force-gimbal').checked }
    const job = await api('/api/photo-params/jobs', { method: 'POST', body: JSON.stringify(spec) })
    $('#photos-dialog').close()
    applyJob(job)
    openDetail(job.id)
  } catch (error) { $('#photo-status').textContent = error.message }
  finally { button.disabled = false }
}

function defaultModelingOutput(input, suffix) {
  const cleaned = (input || '').trim().replace(/[\\/]+$/, '').replace(/\.mp4$/i, '')
  return cleaned ? `${cleaned}-${suffix}` : ''
}

// Mesh Dialog
function openMesh(prefillPath = '') {
  delete $('#mesh-output').dataset.touched
  $('#mesh-ortho').value = ''
  $('#mesh-texture-enhance').value = 'auto'
  $('#mesh-quality').value = 'standard'
  if ($('#mesh-semantic')) {
    $('#mesh-semantic').checked = false
    $('#mesh-semantic-options').hidden = true
  }
  $('#mesh-status').textContent = ''
  const videoAvailable = Boolean(state.config?.videoAvailable)
  const canPickVideo = Boolean(videoAvailable && state.config?.videoPickerAvailable && ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname))
  $('#mesh-input-label').textContent = t(videoAvailable ? 'mesh.inputLabelVideo' : 'mesh.inputLabelPhoto')
  $('#mesh-input').placeholder = t(videoAvailable ? 'mesh.inputPhVideo' : 'mesh.inputPhPhoto')
  $('#mesh-input-hint').textContent = t(videoAvailable ? 'mesh.inputHintVideo' : 'mesh.inputHintPhoto')
  $('#mesh-video-pick').hidden = !canPickVideo
  if (prefillPath) $('#mesh-input').value = prefillPath
  const derived = defaultModelingOutput($('#mesh-input').value, 'mesh')
  if (derived) $('#mesh-output').value = derived
  $('#mesh-dialog').showModal()
  $('#mesh-input').focus()
}

$('#mesh-video-pick').addEventListener('click', async () => {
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
  if (!derived) return
  if ($('#mesh-output').dataset.touched === '1' && $('#mesh-output').value.trim()) return
  $('#mesh-output').value = derived
})
$('#mesh-output').addEventListener('input', () => { $('#mesh-output').dataset.touched = '1' })

if ($('#mesh-semantic')) {
  $('#mesh-semantic').addEventListener('change', () => {
    $('#mesh-semantic-options').hidden = !$('#mesh-semantic').checked
  })
}
if ($('#gaussian-semantic')) {
  $('#gaussian-semantic').addEventListener('change', () => {
    $('#gaussian-semantic-options').hidden = !$('#gaussian-semantic').checked
  })
}

$('#mesh-form').addEventListener('submit', async event => {
  event.preventDefault()
  const form = event.currentTarget
  const button = form.querySelector('[type=submit]')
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
    $('#mesh-dialog').close()
    applyJob(job)
    openDetail(job.id)
    notify(t('msg.meshSubmitted'))
  } catch (error) {
    message.textContent = error.message
  } finally {
    button.disabled = false
  }
})

// 3D Gaussian Dialog
const gaussianQualityOptions = Array.from($('#gaussian-quality').options)
function showGaussianEngine() {
  const engine = $('#gaussian-engine').value
  const portable = engine === 'openmvs'
  const quality = $('#gaussian-quality')
  const prevQuality = quality.value !== 'full' ? quality.value : (quality.dataset.lastNonFull || 'balanced')
  if (quality.value !== 'full') quality.dataset.lastNonFull = quality.value
  if (portable) {
    quality.replaceChildren(new Option('OpenMVS · 2,560 px · 4,200 steps', 'full'))
    quality.value = 'full'
  } else {
    quality.replaceChildren(...gaussianQualityOptions.map(opt => new Option(opt.text, opt.value)))
    quality.value = ['quick', 'balanced', 'standard', 'high'].includes(prevQuality) ? prevQuality : 'balanced'
  }
  quality.disabled = portable
  $('#gaussian-terrain-field').hidden = engine !== 'brush'
  $('#gaussian-terrain').disabled = engine !== 'brush'
  $('#gaussian-engine-info').textContent = portable
    ? 'OpenMVS multi-view depth + Brush training.'
    : engine === 'cuda'
      ? (state.config?.gaussianCUDAError ? state.config.gaussianCUDAError : 'CUDA COLMAP + gsplat GPU training.')
      : state.config?.gaussianOpenMVSError || state.config?.gaussianCUDAError || 'Brush multi-view 3DGS training.'

  const derived = defaultModelingOutput($('#gaussian-input').value, 'gaussian')
  if (derived && $('#gaussian-output').dataset.touched !== '1') {
    $('#gaussian-output').value = derived
  }
}
$('#gaussian-engine').addEventListener('change', showGaussianEngine)

function openGaussian(prefillPath = '') {
  delete $('#gaussian-output').dataset.touched
  $('#gaussian-status').textContent = ''
  $('#gaussian-quality').replaceChildren(...gaussianQualityOptions.map(opt => new Option(opt.text, opt.value)))
  $('#gaussian-terrain').checked = true
  if ($('#gaussian-semantic')) {
    $('#gaussian-semantic').checked = false
    $('#gaussian-semantic-options').hidden = true
  }
  if (prefillPath) $('#gaussian-input').value = prefillPath
  const engine = $('#gaussian-engine')
  const rawChoices = gaussianOnlyEngines(state.config)
  const preferredOrder = ['cuda', 'openmvs', 'brush']
  const choices = [
    ...preferredOrder.filter(key => rawChoices.includes(key)),
    ...rawChoices.filter(key => !preferredOrder.includes(key)),
  ]
  const names = {
    cuda: 'CUDA Gaussian (COLMAP + gsplat)',
    openmvs: 'Multi-View Depth + Brush',
    brush: 'Brush 3DGS',
  }
  const options = (choices.length ? choices : ['brush']).map(key => new Option(names[key] || key, key))
  engine.replaceChildren(...options)
  engine.value = choices[0] || 'brush'
  engine.disabled = choices.length < 2
  $('#gaussian-quality').value = engine.value === 'cuda' ? 'standard' : 'balanced'
  showGaussianEngine()
  $('#gaussian-dialog').showModal()
  $('#gaussian-input').focus()
}

$('#gaussian-input').addEventListener('change', () => {
  const derived = defaultModelingOutput($('#gaussian-input').value, 'gaussian')
  if (!derived) return
  if ($('#gaussian-output').dataset.touched === '1' && $('#gaussian-output').value.trim()) return
  $('#gaussian-output').value = derived
})
$('#gaussian-output').addEventListener('input', () => { $('#gaussian-output').dataset.touched = '1' })

$('#gaussian-form').addEventListener('submit', async event => {
  event.preventDefault()
  const form = event.currentTarget
  const button = form.querySelector('[type=submit]')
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
    $('#gaussian-dialog').close()
    applyJob(job)
    openDetail(job.id)
    notify(t('msg.gsSubmitted'))
  } catch (error) {
    message.textContent = error.message
  } finally {
    button.disabled = false
  }
})

// OSGB Conversion Dialog
function openNewJob(prefillPath = '') {
  delete $('#output').dataset.touched
  $('#form-message').textContent = ''
  if (prefillPath) {
    $('#input').value = prefillPath
    $('#input').dispatchEvent(new Event('change'))
  }
  $('#new-job-dialog').showModal()
  $('#input').focus()
}

$('#add').addEventListener('click', () => tools[state.view]?.open())

$('#input').addEventListener('change', () => {
  const input = $('#input').value.trim().replace(/[\\/]+$/, '')
  if (!input) return
  if ($('#output').dataset.touched === '1' && $('#output').value.trim()) return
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
    $('#new-job-dialog').close()
    await refreshJobs()
    openDetail(job.id)
    notify(t('msg.convSubmitted'))
  } catch (error) {
    message.textContent = error.message
  } finally {
    submit.disabled = false
  }
})

// Bento Quick-Launch Cards
$('#bento-conv')?.addEventListener('click', () => openNewJob())
$('#bento-mesh')?.addEventListener('click', () => openMesh())
$('#bento-gs')?.addEventListener('click', () => openGaussian())
$('#bento-video')?.addEventListener('click', () => openVideo())
$('#bento-photos')?.addEventListener('click', () => openPhotos())

// Smart Drag-and-Drop Intake
const dropOverlay = $('#drop-overlay')
let dragDepth = 0

function extractDroppedPath(dataTransfer) {
  if (!dataTransfer) return ''
  const files = [...(dataTransfer.files || [])]
  for (const f of files) {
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
  const choices = $('#drop-choices')
  const isMp4 = /\.mp4$/i.test(droppedPath)
  const items = isMp4
    ? [
        [t('drop.useForVideo'), () => openVideo(droppedPath)],
        [t('drop.useForMesh'), () => openMesh(droppedPath)],
      ]
    : [
        [t('drop.useForConv'), () => openNewJob(droppedPath)],
        [t('drop.useForMesh'), () => openMesh(droppedPath)],
        [t('drop.useForGs'), () => openGaussian(droppedPath)],
        [t('drop.useForPhotos'), () => openPhotos(droppedPath)],
      ]
  choices.replaceChildren(...items.map(([label, fn]) => {
    const btn = document.createElement('button')
    btn.type = 'button'
    btn.className = 'secondary'
    btn.textContent = label
    btn.addEventListener('click', () => {
      $('#drop-dialog').close()
      fn()
    })
    return btn
  }))
  $('#drop-dialog').showModal()
}

window.addEventListener('dragenter', event => {
  event.preventDefault()
  dragDepth++
  dropOverlay.hidden = false
})
window.addEventListener('dragover', event => {
  event.preventDefault()
})
window.addEventListener('dragleave', () => {
  dragDepth = Math.max(0, dragDepth - 1)
  if (dragDepth === 0) dropOverlay.hidden = true
})
window.addEventListener('drop', event => {
  event.preventDefault()
  dragDepth = 0
  dropOverlay.hidden = true
  const path = extractDroppedPath(event.dataTransfer)
  if (path) openDropPicker(path)
})

// Picker buttons
for (const button of document.querySelectorAll('.pick')) {
  button.addEventListener('click', async () => {
    const target = $(`#${button.dataset.target}`)
    const previous = button.textContent
    button.disabled = true
    button.textContent = '…'
    try {
      const result = await api('/api/pick-directory', { method: 'POST', body: '{}' })
      if (result.path) {
        target.value = result.path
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

// ---------- Detail Dialog & Streaming Logs ----------

function stopStreaming() {
  if (state.source) { state.source.close(); state.source = null }
  if (state.fallbackTimer) { clearInterval(state.fallbackTimer); state.fallbackTimer = null }
}

function openDetail(id, view = 'job') {
  stopStreaming()
  state.detailView = view
  state.selected = id
  state.lines = []
  state.sequence = 0
  state.level = 'all'
  state.expanded = false
  state.logPinned = true
  const job = state.jobs.find(item => item.id === id)
  $('#detail-dialog').showModal()
  if (job) renderDetail(job)
  if (job && (view === 'job' || ['queued', 'running', 'pausing'].includes(job.state))) startStreaming(jobPath(job))
}

$('#detail-dialog').addEventListener('close', () => {
  state.selected = null
  stopStreaming()
  refreshJobs()
})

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
  return detailFields([['Status', progressText(job)]])
}

function reportGrid(r) {
  const entries = [
    ['Converter', r.converterVersion],
    ['Geometry', r.geometryEncoding],
    ['Texture', r.textureFormat],
    ['Tileset', r.tileset || r.output],
    ['Tile count', r.tileCount],
    ['Triangles', r.triangles],
    ['SRS', r.srs],
    ['Total time', r.elapsedSeconds != null ? `${r.elapsedSeconds} s` : null],
  ]
  return detailFields(entries)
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
      ['Exported Classes', Array.isArray(report.exportSummary?.exported_classes) ? report.exportSummary.exported_classes.join(', ') : null],
      ['Exported Count', report.exportSummary?.exported_instances],
      ['Semantic Dir', report.semanticDir],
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
      ['Tiles', report.glbs ? `${report.glbs} GLB (${report.geometryEncoding})` : null],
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
    openDetail(created.id)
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
      [getLang() === 'en' ? 'Buildings' : '建筑物', String(counts.building || 0), `${(areas.building || 0).toFixed(0)} m²`],
      [getLang() === 'en' ? 'Roofs' : '屋顶', String(counts.roof || 0), `${(areas.roof || 0).toFixed(1)} m²`],
      [getLang() === 'en' ? 'Solar Arrays' : '光伏板', String(counts.solar_panel || 0), `${(areas.solar_panel || 0).toFixed(1)} m²`],
      [getLang() === 'en' ? 'Trees / Vehicles' : '树木 / 车辆', `${counts.tree_canopy || 0} / ${counts.vehicle || 0}`, t('sem.localBadge')],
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
    openStudioBtn.className = 'primary'
    openStudioBtn.textContent = t('action.openSemanticStudio')
    openStudioBtn.addEventListener('click', () => {
      const targetId = (isSemanticJob(job) && job.spec?.sourceJobId) ? job.spec.sourceJobId : job.id
      openPreview(targetId, false, '', true)
    })

    const surveyBtn = document.createElement('button')
    surveyBtn.type = 'button'
    surveyBtn.className = 'secondary'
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

function logSection(job) {
  const section = document.createElement('section')
  section.className = 'log-section'
  const toolbar = document.createElement('div')
  toolbar.className = 'log-toolbar'
  const lvl = document.createElement('select')
  for (const [val, txt] of [['all', 'All Logs'], ['warn', 'Warnings+'], ['error', 'Errors']]) {
    lvl.append(new Option(txt, val))
  }
  lvl.value = state.level
  lvl.addEventListener('change', () => { state.level = lvl.value; renderLog() })
  const copyBtn = linkButton('Copy', () => copyText(state.lines.map(l => l.text).join('\n')))
  const expandBtn = linkButton(state.expanded ? 'Compact' : 'Expand', () => {
    state.expanded = !state.expanded
    renderDetail(state.jobs.find(j => j.id === state.selected))
  })
  toolbar.append(lvl, copyBtn, expandBtn)
  const log = document.createElement('pre')
  log.id = 'log'
  log.className = `log${state.expanded ? ' expanded' : ''}`
  log.addEventListener('scroll', () => {
    state.logPinned = log.scrollHeight - log.scrollTop - log.clientHeight < 24
    state.logScrollTop = log.scrollTop
  })
  section.append(toolbar, log)
  return section
}

function renderDetail(job) {
  $('#detail-kind').textContent = jobKind(job)
  if (state.detailView === 'orthophoto') {
    $('#detail-title').textContent = `${t('action.ortho')} · ${taskName(job)}`
    $('#detail-body').replaceChildren(orthophotoDetails(job))
    return
  }
  const failed = job.state === 'failed'
  if (failed && !state.expanded) state.expanded = true
  $('#detail-title').textContent = taskName(job)
  const container = $('#detail-body')
  container.replaceChildren()

  const status = document.createElement('div')
  status.className = 'detail-state'
  const badge = document.createElement('span')
  badge.className = `badge ${job.state}`
  badge.textContent = stateLabel(job.state)
  const time = document.createElement('span')
  time.className = 'time'
  time.textContent = elapsed(job)
  status.append(badge, time, ...jobActions(job))

  if ((!job.spec.type || (isGaussian(job) && !isSemanticJob(job))) && job.state === 'succeeded') {
    status.append(linkButton(t('action.preview'), () => openPreview(job.id), 'preview-link'))
    if (hasLightPreview(job)) status.append(linkButton(t('action.previewLight'), () => openPreview(job.id, true), 'preview-link'))
    status.append(linkButton(t('action.semantic'), () => appendSemanticJob(job), 'semantic-link'))
  } else if (isSemanticJob(job) && job.state === 'succeeded' && job.spec?.sourceJobId) {
    status.append(linkButton(t('action.openSemanticStudio'), () => openPreview(job.spec.sourceJobId, false, '', true), 'semantic-link'))
  }
  if (state.config?.revealAvailable && job.state === 'succeeded') {
    status.append(linkButton(t('action.reveal'), async () => {
      try { await api(`${jobPath(job)}/reveal`, { method: 'POST' }) }
      catch (error) { notify(error.message, true) }
    }))
  }
  container.append(status)

  const bar = document.createElement('div')
  bar.className = `big-progress${failed ? ' failed' : ''}`
  const fill = document.createElement('span')
  fill.style.width = `${percent(job)}%`
  bar.append(fill)
  if (showJobBar(job)) container.append(bar)
  const caption = document.createElement('div')
  caption.className = 'progress-caption'
  caption.textContent = progressText(job)
  container.append(caption)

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
  container.append(paths)

  if (job.error) {
    const err = document.createElement('p')
    err.className = 'error-text'
    err.textContent = job.error
    container.append(err)
  }

  if (job.state === 'succeeded' && job.report) {
    const r = job.report
    container.append(isGaussian(job) ? gaussianReportGrid(r) : isVideo(job) ? detailFields([
      ['Frames', r.count], ['Dimensions', `${r.width} × ${r.height}`], ['Positioned', r.positioned],
    ]) : isPhoto(job) ? detailFields([
      ['Total', r.summary?.total], ['Compensated', r.summary?.compensated], ['Photos', r.photos], ['POS CSV', r.posCsvPath],
    ]) : reportGrid(r))
  }
  if (job.state === 'succeeded' && (!job.spec.type || isGaussian(job))) {
    const semSlot = document.createElement('div')
    container.append(semSlot)
    loadSemanticDetailSummary(job, semSlot)
  }
  container.append(logSection(job))
  renderLog()
}

async function copyText(text) {
  try { await navigator.clipboard.writeText(text); notify(t('msg.copied')) }
  catch { notify(t('msg.copyFailed'), true) }
}

const levelMinimum = { all: 0, warn: 2, error: 3 }
const levelOrder = { debug: 0, info: 1, warn: 2, error: 3 }
function visibleLines() {
  const filtered = state.lines.filter(line => (levelOrder[line.level] ?? 1) >= levelMinimum[state.level])
  return state.expanded ? filtered : filtered.slice(-8)
}
function renderLog() {
  const log = $('#log')
  if (!log) return
  log.replaceChildren()
  for (const line of visibleLines()) {
    const row = document.createElement('span')
    row.className = line.level
    const time = document.createElement('span')
    time.className = 'ts'
    time.textContent = new Date(line.at).toLocaleTimeString(localeCode(), { hour12: false })
    row.append(time, document.createTextNode(line.text + '\n'))
    log.append(row)
  }
  log.scrollTop = state.logPinned ? log.scrollHeight : state.logScrollTop
}
function pushLine(line) {
  if (line.seq <= state.sequence) return
  state.lines.push(line)
  if (state.lines.length > 20000) state.lines.splice(0, 5000)
  state.sequence = Math.max(state.sequence, line.seq)
  renderLog()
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

function syncUnavailableNotice(view) {
  const unavailable = $('#gaussian-unavailable')
  if (view === 'mesh') {
    const ready = hasMeshEngine(state.config)
    unavailable.hidden = Boolean(ready || state.config?.gaussianRuntimeAvailable)
    unavailable.textContent = state.config?.gaussianMeshError || state.config?.gaussianError || ''
  } else if (view === 'gaussian') {
    const ready = hasGaussianOnlyEngine(state.config)
    unavailable.hidden = Boolean(ready || state.config?.gaussianRuntimeAvailable)
    unavailable.textContent = state.config?.gaussianError || ''
  } else {
    unavailable.hidden = true
  }
}

const gaussianRuntime = setupGaussianRuntime({
  api,
  notify,
  getConfig: () => state.config,
  async onConfigUpdated() {
    state.config = await api('/api/config')
    if (state.view === 'mesh' || state.view === 'gaussian') {
      const tool = tools[state.view]
      $('#add').disabled = !tool.available(state.config)
      syncUnavailableNotice(state.view)
      renderJobs()
    }
  },
})

function syncViewLabels() {
  const tool = tools[state.view]
  $('#tasks-title').textContent = tool ? t(tool.titleKey) : t('header.view.tasks')
  $('#list-label').textContent = state.view === 'mesh'
    ? t('header.list.mesh')
    : state.view === 'gaussian'
      ? t('header.list.gaussian')
      : t('header.list.tasks')
  $('#add').hidden = !tool
  if (tool) {
    $('#add').disabled = !tool.available(state.config)
    $('#add-label').textContent = t(tool.createKey)
  }
}

function showView(view) {
  state.view = view
  for (const item of document.querySelectorAll('.rail-item')) {
    const active = item.dataset.view === view
    item.classList.toggle('active', active)
    if (active) item.setAttribute('aria-current', 'page')
    else item.removeAttribute('aria-current')
  }
  $('#view-tasks').hidden = view === 'settings'
  $('#view-settings').hidden = view !== 'settings'
  if ($('#bento-dock')) $('#bento-dock').hidden = view !== 'tasks'
  if (view === 'settings') {
    gaussianRuntime.hide()
    loadDoctor()
    loadCertificateSettings()
    loadRetention()
    return
  }
  syncViewLabels()
  syncUnavailableNotice(view)
  gaussianRuntime.syncView(view)
  state.search = $('#search').value = ''
  state.jobs = []
  renderJobs()
  return refreshJobs()
}

for (const button of document.querySelectorAll('.rail-item')) {
  button.addEventListener('click', () => {
    const target = button.dataset.view
    if (target === 'video-frames') { openVideo(); return }
    if (target === 'photo-params') { openPhotos(); return }
    if (target === 'conversions') { openNewJob(); return }
    showView(target)
  })
}

window.addEventListener('hashchange', () => {
  const next = resolveViewFromHash(location.hash)
  if (next !== state.view) showView(next)
})

function formatUpdaterStatus(updater) {
  if (!updater) return state.config?.updaterAvailable ? 'Enabled' : 'Disabled'
  if (!updater.enabled) return 'Disabled (read-only install)'
  if (updater.availableVersion) return `Update v${updater.availableVersion}`
  return 'Up to date'
}

function syncUpdaterUI(updaterInfo) {
  const available = Boolean(state.config?.updaterAvailable)
  if ($('#check-updates')) $('#check-updates').hidden = !available
  if ($('#sidebar-update')) $('#sidebar-update').hidden = !available
  const tag = $('#sidebar-update-tag')
  if (tag) {
    if (available && updaterInfo?.availableVersion) {
      tag.textContent = 'v' + updaterInfo.availableVersion
      tag.hidden = false
    } else {
      tag.hidden = true
    }
  }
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
    container.className = 'doctor settings-panel doctor-kv-grid'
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

// ---------- Bootstrap & Reactive Re-render ----------

for (const button of document.querySelectorAll('[data-close]')) {
  button.addEventListener('click', () => $(`#${button.dataset.close}`).close())
}
$('#search').addEventListener('input', event => { state.search = event.target.value; renderJobs() })
$('#refresh').addEventListener('click', () => refreshJobs())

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
  syncViewLabels()
  renderJobs()
  gaussianRuntime.syncView(state.view)
  if (state.view === 'settings') loadDoctor()
  if (state.selected) {
    const job = state.jobs.find(item => item.id === state.selected)
    if (job) renderDetail(job)
  }
})

async function bootstrap() {
  for (const key of ['input', 'output', 'threads', 'geometry', 'memoryBudgetMiB', 'srs', 'origin']) {
    const value = localStorage.getItem(`osgb-tiles-${key}`)
    if (value) $(`#${key}`).value = value
  }
  try {
    state.config = await api('/api/config')
    const defaults = state.config.conversionDefaults
    if (defaults) {
      if (!Number($('#threads').value)) $('#threads').value = defaults.threads
      if (!Number($('#memoryBudgetMiB').value)) $('#memoryBudgetMiB').value = defaults.memoryBudgetMiB
    }
    $('#video-pick').hidden = !(state.config.videoPickerAvailable && ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname))
    if (state.config.version && $('#app-version')) {
      $('#app-version').textContent = 'v' + state.config.version
    }
    syncUpdaterUI(state.config.updater)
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
    if (state.config.pickerAvailable) {
      for (const button of document.querySelectorAll('.pick')) button.hidden = false
    }
  } catch (error) {
    notify(error.message, true)
    return
  }
  await showView(state.view)
  setInterval(() => {
    if (!document.hidden) refreshJobs()
  }, 4000)
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) refreshJobs()
  })
  setInterval(() => {
    if (!document.hidden && state.jobs.some(job => ['running', 'pausing'].includes(job.state))) updateElapsedCells()
  }, 1000)
}

bootstrap()
