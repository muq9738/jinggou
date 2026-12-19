import { t } from './i18n.js'

export function setupVideoImport({ api, onSubmit }) {
  const get = id => document.getElementById(id)
  const dialog = get('video-dialog')
  const input = get('video-input')
  const output = get('video-output')
  const pick = get('video-pick')
  const run = get('video-run')
  const status = get('video-status')
  const canvas = get('video-canvas')
  const clear = get('video-clear')
  const target = get('video-target')
  let image, region, start, previewRequest, loadedPath = '', submitting = false

  const sr = get('video-sr')
  let width, height
  function showDimensions() {
    if (!image) return
    const scale = sr.checked ? 2 : 1
    get('video-resolution').textContent = t('video.resSummary', { w: width, h: height, mp: Math.round(width * height / 10000), ow: width * scale, oh: height * scale })
  }
  sr.addEventListener('change', showDimensions)
  function syncRun() {
    run.disabled = submitting || !loadedPath || loadedPath !== input.value.trim() || !output.value.trim()
  }
  function draw() {
    const ctx = canvas.getContext('2d')
    ctx.drawImage(image, 0, 0)
    if (region) {
      ctx.lineWidth = 3
      ctx.strokeStyle = '#1bd7ff'
      ctx.strokeRect(region.x * canvas.width, region.y * canvas.height, region.w * canvas.width, region.h * canvas.height)
    }
    clear.disabled = !region
  }
  function point(event) {
    const rect = canvas.getBoundingClientRect()
    const clamp = value => Math.max(0, Math.min(1, value))
    return { x: clamp((event.clientX - rect.left) / rect.width), y: clamp((event.clientY - rect.top) / rect.height) }
  }
  canvas.onpointerdown = event => {
    if (!image) return
    start = point(event)
    canvas.setPointerCapture(event.pointerId)
  }
  canvas.onpointermove = event => {
    if (!start) return
    const end = point(event)
    region = { x: Math.min(start.x, end.x), y: Math.min(start.y, end.y), w: Math.abs(end.x - start.x), h: Math.abs(end.y - start.y) }
    draw()
  }
  canvas.onlostpointercapture = () => {
    start = undefined
    if (region && (region.w < 0.02 || region.h < 0.02)) { region = undefined; draw() }
  }
  clear.onclick = () => { region = undefined; draw() }

  function resetPreview() {
    previewRequest?.abort()
    loadedPath = ''
    image = region = start = undefined
    target.hidden = true
    status.textContent = ''
    syncRun()
  }
  async function preview() {
    const path = input.value.trim()
    if (path === loadedPath && path) return
    resetPreview()
    if (!path) return
    const request = previewRequest = new AbortController()
    status.textContent = t('video.readingFrame')
    try {
      const data = await api('/api/video/preview', { method: 'POST', signal: request.signal, body: JSON.stringify({ input: path }) })
      const next = new Image()
      next.src = data.image
      await next.decode()
      if (request.signal.aborted) return
      image = next
      loadedPath = path
      canvas.width = image.naturalWidth
      canvas.height = image.naturalHeight
      draw()
      width = data.width
      height = data.height
      showDimensions()
      target.hidden = false
      status.textContent = ''
      syncRun()
    } catch (error) { if (!request.signal.aborted) status.textContent = error.message }
  }
  input.addEventListener('input', resetPreview)
  input.addEventListener('change', preview)
  input.addEventListener('keydown', event => { if (event.key === 'Enter') { event.preventDefault(); preview() } })
  output.addEventListener('input', syncRun)
  output.addEventListener('change', syncRun)
  const isNativeDialog = typeof dialog?.showModal === 'function'
  const isOpen = () => Boolean(dialog && (isNativeDialog ? dialog.open : !dialog.hidden))
  pick.onclick = async () => {
    pick.disabled = true
    try {
      const data = await api('/api/video/pick', { method: 'POST' })
      if (data.path && isOpen()) { input.value = data.path; await preview() }
    } catch (error) { status.textContent = error.message }
    finally { pick.disabled = false }
  }
  function open() {
    if (isNativeDialog) dialog.showModal()
    else if (dialog) dialog.hidden = false
    input.focus()
    if (!loadedPath) preview()
  }
  if (isNativeDialog) {
    dialog.addEventListener('close', () => { previewRequest?.abort(); start = undefined })
  }
  run.onclick = async () => {
    submitting = true
    syncRun()
    status.textContent = ''
    try {
      const spec = { type: 'video-frames', input: loadedPath, output: output.value.trim(), region, superResolution: sr.checked }
      const job = await api('/api/video-frames/jobs', { method: 'POST', body: JSON.stringify(spec) })
      if (isNativeDialog) dialog.close()
      onSubmit(job)
    } catch (error) { status.textContent = error.message }
    finally { submitting = false; syncRun() }
  }
  return open
}
