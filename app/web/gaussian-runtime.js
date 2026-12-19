// 照片建模外部组件模块化管理：支持本机 Python 复用、便携下载、在线安装与免校验离线包导入。

import { t, tBackend } from './i18n.js'
import { openFileBrowser } from './file-browser.js'

const headers = { 'X-Jinggou-Settings': '1' }

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return ''
  if (bytes >= 1073741824) return `${(bytes / 1073741824).toFixed(2)} GB`
  if (bytes >= 1048576) return `${(bytes / 1048576).toFixed(1)} MB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${bytes} B`
}

function sourceLabel(comp) {
  if (!comp) return ''
  if (comp.envOverride) return t('gr.srcEnv')
  switch (comp.source) {
    case 'managed': return t('gr.srcManaged')
    case 'settings': return t('gr.srcSettings')
    case 'bundled': return t('gr.srcBundled')
    case 'system': return t('gr.srcSystem')
    default: return ''
  }
}

export function setupGaussianRuntime({ api, notify, getConfig, onConfigUpdated }) {
  const $ = selector => document.querySelector(selector)
  const panel = $('#gaussian-runtime-panel')
  const toggleBtn = $('#gaussian-runtime-toggle')
  if (!panel) {
    return { syncView() {}, open() {}, hide() {}, setFilter() {} }
  }

  let status = null
  let pollTimer = null
  let manualOpen = true
  let visible = false
  let currentMode = 'all'
  let lastActive = false

  const STEP_MARKS = ['①', '②', '③', '④', '⑤', '⑥', '⑦']

  function modeReady(st) {
    if (!st) return false
    const engines = st.engines || []
    if (currentMode === 'mesh') return engines.includes('mesh')
    if (currentMode === 'gaussian') return engines.some(k => k !== 'mesh')
    return engines.length > 0
  }

  function applyModeRows() {
    let stepIndex = 0
    for (const row of panel.querySelectorAll('.gr-row[data-gr-modes]')) {
      const modes = (row.dataset.grModes || '').split(/\s+/).filter(Boolean)
      const show = currentMode === 'all' || modes.includes(currentMode)
      row.hidden = !show
      if (show) {
        const mark = row.querySelector('.gr-step')
        if (mark) mark.textContent = STEP_MARKS[stepIndex] || `${stepIndex + 1}.`
        stepIndex++
      }
    }
    const heading = $('#gr-heading')
    if (heading) {
      heading.textContent = t('gr.title')
    }
  }

  const isDesktopPicker = () => Boolean(getConfig()?.filePickerAvailable)
  const isDirPicker = () => Boolean(getConfig()?.pickerAvailable)

  const isWin = () => String(status?.platform || getConfig()?.platform || '').startsWith('windows')
  const exeExts = () => (isWin() ? ['exe'] : [])
  const examplePath = kind => {
    const w = isWin()
    switch (kind) {
      case 'runtimeDir': return w ? 'D:\\jinggou-engines' : '~/Library/Application Support/JingGou/gaussian'
      case 'bundle': return w ? 'D:\\jinggou-gaussian-runtime.zip' : '~/Downloads/jinggou-gaussian-runtime.zip'
      case 'python': return w ? 'C:\\Python312\\python.exe' : '/opt/homebrew/bin/python3'
      case 'pythonArchive': return w ? 'D:\\python-venv.zip' : '~/Downloads/python-venv.zip'
      case 'brush': return w ? 'D:\\brush_app.exe' : '~/Downloads/brush_app'
      case 'colmapArchive': return w ? 'D:\\colmap-x64-windows-cuda.zip' : '~/Downloads/colmap-arm64-macos.zip'
      case 'colmapExe': return w ? 'C:\\Tools\\COLMAP\\bin\\colmap.exe' : '/opt/homebrew/bin/colmap'
      case 'openmvsArchive': return w ? 'D:\\OpenMVS_Windows_x64_CUDA.7z' : '~/Downloads/OpenMVS_macOS_arm64.zip'
      case 'openmvsDir': return w ? 'D:\\jinggou-engines\\openmvs' : '~/Library/Application Support/JingGou/gaussian/openmvs'
      case 'texreconArchive': return w ? 'D:\\texrecon-bundle.zip' : '~/Downloads/texrecon-bundle.zip'
      case 'texreconExe': return w ? 'D:\\jinggou-engines\\texrecon\\texrecon.exe' : '/usr/local/bin/texrecon'
      case 'cudaWheels': return w ? 'D:\\cuda-wheels.zip' : '~/Downloads/cuda-wheels.zip'
      case 'semModelsArchive': return w ? 'D:\\jinggou-semantic-models.zip' : '~/Downloads/jinggou-semantic-models.zip'
      case 'semModelsDir': return '.agent/semantic-models'
      case 'semPython': return w ? '.agent\\venv-semantic\\Scripts\\python.exe' : '.agent/venv-semantic/bin/python'
      default: return ''
    }
  }

  function showConfirm(title, description, acceptText, cancelText) {
    const dialog = $('#confirm-dialog')
    if (!dialog || typeof dialog.showModal !== 'function') {
      return Promise.resolve(false)
    }
    const titleEl = $('#confirm-title')
    const descEl = $('#confirm-description')
    const acceptBtn = $('#confirm-accept')
    const cancelBtn = dialog.querySelector('button[value="cancel"]')
    const prevAcceptClass = acceptBtn.className
    const prevCancelText = cancelBtn?.textContent || ''
    titleEl.textContent = title
    descEl.textContent = description
    acceptBtn.textContent = acceptText || t('confirm.yesAction')
    acceptBtn.className = 'primary-cta'
    if (cancelBtn) cancelBtn.textContent = cancelText || t('confirm.cancelAction')
    return new Promise(resolve => {
      dialog.returnValue = ''
      const onClose = () => {
        dialog.removeEventListener('close', onClose)
        acceptBtn.className = prevAcceptClass
        if (cancelBtn) cancelBtn.textContent = prevCancelText
        resolve(dialog.returnValue === 'confirm')
      }
      dialog.addEventListener('close', onClose)
      dialog.showModal()
    })
  }

  async function pickOrPromptFile(title, extensions, placeholder) {
    if (isDesktopPicker()) {
      const res = await api('/api/pick-file', {
        method: 'POST',
        body: JSON.stringify({ title, extensions }),
      })
      return (res.path || '').trim()
    }
    const startPath = placeholder && (placeholder.startsWith('/') || /^[A-Za-z]:\\/.test(placeholder)) ? placeholder : ''
    const chosen = await openFileBrowser({
      api,
      mode: 'file',
      title,
      exts: extensions || [],
      startPath,
    })
    return chosen ? chosen.trim() : ''
  }

  async function pickOrPromptDirectory(title, placeholder) {
    if (isDirPicker()) {
      const res = await api('/api/pick-directory', {
        method: 'POST',
        body: '{}',
      })
      return (res.path || '').trim()
    }
    const startPath = placeholder && (placeholder.startsWith('/') || /^[A-Za-z]:\\/.test(placeholder)) ? placeholder : ''
    const chosen = await openFileBrowser({
      api,
      mode: 'dir',
      title,
      startPath,
    })
    return chosen ? chosen.trim() : ''
  }

  function renderCompMeta(detailEl, comp, extraParts = [], pathLabelKey = 'gr.pathPrefix') {
    if (!detailEl) return
    const text = [
      tBackend(comp, 'detail') || '',
      comp?.path ? `${t(pathLabelKey)}: ${comp.path}` : '',
      sourceLabel(comp) ? `${t('gr.srcPrefix')}: ${sourceLabel(comp)}` : '',
      ...extraParts,
    ].filter(Boolean).join(' · ')
    detailEl.textContent = text
    let hintEl = detailEl.parentElement?.querySelector('.gr-install-hint')
    if (comp?.installHint && !comp?.ready && !comp?.notApplicable) {
      if (!hintEl) {
        hintEl = document.createElement('code')
        hintEl.className = 'gr-install-hint mono-dim'
        detailEl.insertAdjacentElement('afterend', hintEl)
      }
      hintEl.textContent = comp.installHint
      hintEl.hidden = false
    } else if (hintEl) {
      hintEl.hidden = true
    }
  }

  function stopPoll() {
    if (pollTimer) {
      clearInterval(pollTimer)
      pollTimer = null
    }
  }

  function startPoll() {
    if (pollTimer) return
    pollTimer = setInterval(() => {
      if (!document.hidden && visible) loadStatus(false)
    }, 900)
  }

  function setBadge(el, ready, envOverride, optional = false) {
    if (!el) return
    el.classList.remove('ok', 'bad', 'warn')
    if (ready) {
      el.textContent = t('gr.ready') + (envOverride ? t('gr.envOverride') : '')
      el.classList.add('ok')
    } else if (optional) {
      el.textContent = `${t('gr.missing')} (${t('gr.optional')})`
      el.classList.add('warn')
    } else {
      el.textContent = t('gr.missing')
      el.classList.add('bad')
    }
  }

  function render() {
    if (!status) return
    const busy = Boolean(status.task?.active)
    const win = String(status.platform || '').startsWith('windows/')

    applyModeRows()
    const ready = modeReady(status)
    const summaryBadge = $('#gr-summary-badge')
    if (summaryBadge) {
      summaryBadge.classList.remove('ok', 'bad')
      const names = { mesh: 'Mesh', openmvs: 'OpenMVS', cuda: 'CUDA', brush: 'Brush', semantic: 'Semantic' }
      if (currentMode === 'mesh') {
        summaryBadge.textContent = ready ? t('gr.summaryMeshOk') : t('gr.summaryMeshWait')
        summaryBadge.classList.add(ready ? 'ok' : 'bad')
      } else if (currentMode === 'gaussian') {
        const list = (status.engines || []).filter(k => k !== 'mesh').map(k => names[k] || k).join(' / ')
        summaryBadge.textContent = ready ? (list ? t('gr.summaryGsOk', { list }) : t('gr.summaryGsReady')) : t('gr.summaryGsWait')
        summaryBadge.classList.add(ready ? 'ok' : 'bad')
      } else {
        const list = (status.engines || []).map(k => names[k] || k).join(' · ')
        summaryBadge.textContent = list ? t('gr.summaryAllOk', { list }) : t('gr.summaryAllWait')
        summaryBadge.classList.add(ready ? 'ok' : 'bad')
      }
    }

    const dirEl = $('#gr-runtime-dir')
    if (dirEl) {
      if (status.runtimeDir) {
        const tag = status.runtimeDirEnvOverride
          ? t('gr.dirEnv')
          : status.settings?.runtimeDir
            ? t('gr.dirCustom')
            : t('gr.dirDefault')
        dirEl.textContent = t('gr.dirLabel', { tag, dir: status.runtimeDir })
      } else {
        dirEl.textContent = ''
      }
    }
    $('#gr-dir-pick').disabled = busy || Boolean(status.runtimeDirEnvOverride)
    const resetDirBtn = $('#gr-dir-reset')
    resetDirBtn.hidden = Boolean(status.runtimeDirEnvOverride || !status.settings?.runtimeDir)
    resetDirBtn.disabled = busy

    const notesEl = $('#gr-engine-notes')
    const notes = []
    if (currentMode === 'mesh' || currentMode === 'all') {
      const md = tBackend(status, 'meshDetail')
      if (md) notes.push({ kind: 'warn', text: t('gr.noteMesh', { detail: md }) })
    }
    if (currentMode === 'gaussian' || currentMode === 'all') {
      const cd = tBackend(status, 'cudaDetail')
      if (cd) notes.push({ kind: 'warn', text: t('gr.noteCuda', { detail: cd }) })
      const mvd = tBackend(status, 'mvsDetail')
      if (mvd) notes.push({ kind: 'warn', text: t('gr.noteMvs', { detail: mvd }) })
    }
    if (!ready && status.error) {
      notes.push({ kind: 'error', text: t('gr.noteUnavailable', { err: tBackend(status, 'error') }) })
    }
    notesEl.hidden = notes.length === 0
    if (notes.length > 0) {
      notesEl.replaceChildren(...notes.map(item => {
        const p = document.createElement('p')
        p.className = `gr-note ${item.kind}`
        p.textContent = item.text
        return p
      }))
    } else {
      notesEl.replaceChildren()
    }

    // PyPI mirror selector
    const mirrorSel = $('#gr-pip-mirror')
    if (mirrorSel && !mirrorSel.dataset.touched) {
      const saved = status.settings?.pipIndexUrl || 'https://pypi.tuna.tsinghua.edu.cn/simple'
      const matched = Array.from(mirrorSel.options).some(opt => opt.value === saved)
      mirrorSel.value = matched ? saved : 'https://pypi.tuna.tsinghua.edu.cn/simple'
    }

    // 1. Python component
    setBadge($('#gr-py-badge'), status.python?.ready, status.python?.envOverride, false)
    renderCompMeta($('#gr-py-detail'), status.python)

    const sysSelect = $('#gr-sys-python')
    const sysBtn = $('#gr-py-system')
    const pythons = status.systemPythons || []
    const prevVal = sysSelect.value
    if (pythons.length > 0) {
      sysSelect.replaceChildren(...pythons.map(item =>
        new Option(t('gr.sysPyOption', { ver: item.version, path: item.path }), item.path)
      ))
      if (prevVal && pythons.some(item => item.path === prevVal)) sysSelect.value = prevVal
      sysSelect.hidden = false
      sysBtn.disabled = busy
      sysBtn.textContent = t('gr.pySysBtn')
    } else {
      sysSelect.replaceChildren(new Option(t('gr.missing'), ''))
      sysSelect.hidden = true
      sysBtn.disabled = true
      sysBtn.textContent = t('gr.missing')
    }
    $('#gr-py-portable').disabled = busy
    $('#gr-py-pick').disabled = busy
    $('#gr-py-import').disabled = busy

    // 2. Brush component
    setBadge($('#gr-brush-badge'), status.brush?.ready, status.brush?.envOverride, false)
    renderCompMeta($('#gr-brush-detail'), status.brush)
    $('#gr-brush-download').disabled = busy || !status.brush?.downloadUrl
    $('#gr-brush-import').disabled = busy
    $('#gr-brush-pick').disabled = busy

    // 3. COLMAP CUDA component
    setBadge($('#gr-colmap-badge'), status.colmap?.ready, status.colmap?.envOverride, true)
    const orbitNote = status.orbit?.ready ? t('gr.orbitReady') : t('gr.orbitMissing')
    renderCompMeta($('#gr-colmap-detail'), status.colmap, [orbitNote])
    $('#gr-colmap-download').hidden = !status.colmap?.downloadUrl
    $('#gr-colmap-download').disabled = busy || !status.colmap?.downloadUrl
    $('#gr-colmap-import').disabled = busy
    $('#gr-colmap-pick').disabled = busy

    // 4. OpenMVS v2.4.0 component (for Mesh 3D Tiles)
    setBadge($('#gr-openmvs-badge'), status.openmvs?.ready, status.openmvs?.envOverride, false)
    renderCompMeta($('#gr-openmvs-detail'), status.openmvs, [], 'gr.dirPrefix')
    $('#gr-openmvs-download').disabled = busy || !status.openmvs?.downloadUrl
    $('#gr-openmvs-import').disabled = busy
    $('#gr-openmvs-pick').disabled = busy

    // 5. texrecon component (BSD-3 multi-atlas texturer)
    setBadge($('#gr-texrecon-badge'), status.texrecon?.ready, status.texrecon?.envOverride, true)
    const polishNote = status.meshPolish?.ready ? t('gr.polishReady') : ''
    renderCompMeta($('#gr-texrecon-detail'), status.texrecon, [polishNote])
    $('#gr-texrecon-import').disabled = busy
    $('#gr-texrecon-pick').disabled = busy

    // 6. CUDA PyTorch + gsplat component
    if (status.cuda?.notApplicable) {
      const badge = $('#gr-cuda-badge')
      if (badge) {
        badge.textContent = t('gr.notApplicable')
        badge.className = 'gr-badge optional'
      }
    } else {
      setBadge($('#gr-cuda-badge'), status.cuda?.ready, status.cuda?.envOverride, true)
    }
    renderCompMeta($('#gr-cuda-detail'), status.cuda)
    $('#gr-cuda-install').disabled = busy || !status.python?.ready || Boolean(status.cuda?.notApplicable)
    $('#gr-cuda-import').disabled = busy || !status.python?.ready || Boolean(status.cuda?.notApplicable)

    // 7. Semantic interpretation component (zero-Python C++20 native engine + static aerial models)
    if ($('#gr-semantic-badge')) {
      setBadge($('#gr-semantic-badge'), status.semantic?.ready, status.semantic?.envOverride, true)
      const isNativeSem = status.semantic?.source === 'native' || (status.semantic?.path || '').includes('jinggou-semantic')
      const modelsHint = status.semantic?.modelsDir ? `${t('gr.modelsPrefix')}: ${status.semantic.modelsDir}` : ''
      $('#gr-semantic-detail').textContent = [
        tBackend(status.semantic, 'detail') || t('gr.semDefaultDetail'),
        modelsHint,
        status.semantic?.path ? `${isNativeSem ? t('gr.nativePrefix') : 'Python'}: ${status.semantic.path}` : '',
        status.semantic?.source === 'native' ? t('gr.srcNative') : status.semantic?.source === 'workspace' ? t('gr.srcWorkspace') : sourceLabel(status.semantic) ? `${t('gr.srcPrefix')}: ${sourceLabel(status.semantic)}` : '',
      ].filter(Boolean).join(' · ')
      if ($('#gr-semantic-models-import')) $('#gr-semantic-models-import').disabled = busy
      if ($('#gr-semantic-models-pick')) $('#gr-semantic-models-pick').disabled = busy
      if ($('#gr-semantic-system')) $('#gr-semantic-system').disabled = busy || pythons.length === 0
      if ($('#gr-semantic-pick')) $('#gr-semantic-pick').disabled = busy
    }

    $('#gr-bundle-import').disabled = busy
    $('#gr-probe').disabled = busy

    // Sync advanced inputs when not actively editing
    if (!panel.contains(document.activeElement) || !['INPUT', 'SELECT'].includes(document.activeElement.tagName)) {
      const s = status.settings || {}
      $('#gr-adv-runtimedir').value = s.runtimeDir || ''
      $('#gr-adv-python').value = s.python || ''
      $('#gr-adv-brush').value = s.brush || ''
      $('#gr-adv-colmap').value = s.colmap || ''
      $('#gr-adv-openmvs').value = s.openmvsBin || ''
      $('#gr-adv-texrecon').value = s.texrecon || ''
      $('#gr-adv-mvstool').value = s.mvsTool || ''
      $('#gr-adv-orbit').value = s.orbitLibrary || ''
      if ($('#gr-adv-semantic-models')) $('#gr-adv-semantic-models').value = s.semanticModelsDir || ''
      if ($('#gr-adv-semantic-bin')) $('#gr-adv-semantic-bin').value = s.semanticNativeBin || ''
      if ($('#gr-adv-semantic-python')) $('#gr-adv-semantic-python').value = s.semanticPython || ''
      if ($('#gr-adv-semantic-device')) $('#gr-adv-semantic-device').value = s.semanticDevice || ''
      $('#gr-adv-guided').checked = Boolean(s.brushGuided)
      $('#gr-adv-separate').checked = Boolean(s.separatePriors)
    }

    // Task progress & logs
    const task = status.task || {}
    const taskBox = $('#gr-task-box')
    const showTask = Boolean(task.active || task.error || task.done)
    taskBox.hidden = !showTask
    if (showTask) {
      const pct = task.percent || 0
      const bytesText = task.downloadedBytes
        ? (task.totalBytes > 0 ? `${formatBytes(task.downloadedBytes)} / ${formatBytes(task.totalBytes)}` : formatBytes(task.downloadedBytes))
        : ''
      const errText = task.error ? tBackend(task, 'error') : ''
      $('#gr-task-title').textContent = task.error
        ? (task.stage === 'canceled' ? errText : t('gr.taskFailed', { err: errText }))
        : [tBackend(task, 'message') || t('gr.taskWorking'), bytesText, pct > 0 ? `${pct}%` : ''].filter(Boolean).join(' · ')
      $('#gr-task-title').className = task.error ? 'gr-task-title error' : task.done ? 'gr-task-title ok' : 'gr-task-title'
      const barWrap = $('#gr-task-bar-wrap')
      barWrap.hidden = !task.active
      $('#gr-task-bar').style.width = `${Math.max(4, Math.min(100, pct))}%`
      $('#gr-task-cancel').hidden = !task.active
      const logsEl = $('#gr-task-logs')
      const lines = task.logs || []
      logsEl.hidden = lines.length === 0
      if (lines.length > 0) {
        logsEl.textContent = lines.join('\n')
        logsEl.scrollTop = logsEl.scrollHeight
      }
    }

    // Panel stays open inside the dedicated Runtime workspace tab.
    if (toggleBtn) toggleBtn.textContent = ready ? t('gr.toggleReady') : t('gr.toggleSetup')
    panel.hidden = !visible || (!manualOpen && currentMode !== 'all')
  }

  async function loadStatus(refreshMainConfig = false) {
    try {
      const next = await api('/api/gaussian/runtime', { headers })
      const finishedNow = lastActive && !next.task?.active
      lastActive = Boolean(next.task?.active)
      status = next
      render()
      if (next.task?.active) {
        startPoll()
      } else {
        stopPoll()
      }
      if (finishedNow || refreshMainConfig) {
        await onConfigUpdated()
        if (finishedNow && next.task?.done) {
          notify(tBackend(next.task, 'message') || t('gr.notifyDone'))
        }
      }
    } catch (error) {
      stopPoll()
      if (visible) notify(t('gr.notifyLoadErr', { err: error.message }), true)
    }
  }

  async function triggerInstall(payload) {
    try {
      await api('/api/gaussian/runtime/install', {
        method: 'POST',
        headers,
        body: JSON.stringify(payload),
      })
      lastActive = true
      manualOpen = true
      startPoll()
      await loadStatus(false)
    } catch (error) {
      notify(error.message, true)
    }
  }

  // Event bindings
  if (toggleBtn) {
    toggleBtn.addEventListener('click', () => {
      manualOpen = true
      panel.hidden = false
      loadStatus(false)
    })
  }

  $('#gr-pip-mirror').addEventListener('change', () => {
    $('#gr-pip-mirror').dataset.touched = '1'
  })

  async function saveRuntimeDir(nextDir) {
    try {
      const s = status?.settings || {}
      const payload = {
        ...s,
        runtimeDir: nextDir,
        pipIndexUrl: $('#gr-pip-mirror').value,
      }
      status = await api('/api/gaussian/runtime/settings', {
        method: 'PUT',
        headers,
        body: JSON.stringify(payload),
      })
      render()
      await onConfigUpdated()
      notify(nextDir ? t('gr.notifyDirSet', { dir: status.runtimeDir }) : t('gr.notifyDirReset'))
    } catch (error) {
      notify(t('gr.notifyDirErr', { err: error.message }), true)
    }
  }

  $('#gr-dir-pick').addEventListener('click', async () => {
    try {
      const path = await pickOrPromptDirectory(t('gr.pick.runtimeDir'), status?.runtimeDir || examplePath('runtimeDir'))
      if (!path) return
      await saveRuntimeDir(path)
    } catch (error) { notify(error.message, true) }
  })

  $('#gr-dir-reset').addEventListener('click', () => {
    saveRuntimeDir('')
  })

  $('#gr-probe').addEventListener('click', async () => {
    try {
      status = await api('/api/gaussian/runtime/probe', { method: 'POST', headers })
      render()
      await onConfigUpdated()
      notify(modeReady(status) ? t('gr.notifyProbedOk') : t('gr.notifyProbed'))
    } catch (error) {
      notify(error.message, true)
    }
  })

  $('#gr-bundle-import').addEventListener('click', async () => {
    try {
      const path = await pickOrPromptFile(t('gr.pick.bundleArchive'), ['zip', 'gz', 'tgz', 'xz'], examplePath('bundle'))
      if (!path) return
      await triggerInstall({ component: 'bundle', mode: 'import-archive', path })
    } catch (error) { notify(error.message, true) }
  })

  $('#gr-py-system').addEventListener('click', () => {
    const systemPython = $('#gr-sys-python').value
    const pipIndexUrl = $('#gr-pip-mirror').value
    triggerInstall({ component: 'python', mode: 'system-python', systemPython, pipIndexUrl })
  })

  $('#gr-py-portable').addEventListener('click', () => {
    const pipIndexUrl = $('#gr-pip-mirror').value
    triggerInstall({ component: 'python', mode: 'portable-python', pipIndexUrl })
  })

  $('#gr-py-pick').addEventListener('click', async () => {
    try {
      const path = await pickOrPromptFile(t('gr.pick.pythonExe'), exeExts(), examplePath('python'))
      if (!path) return
      const installDeps = await showConfirm(t('confirm.installDepsTitle'), t('gr.confirm.pythonDeps'), t('confirm.yesAction'), t('confirm.cancelAction'))
      await triggerInstall({ component: 'python', mode: 'use-existing', path, installDeps, pipIndexUrl: $('#gr-pip-mirror').value })
    } catch (error) { notify(error.message, true) }
  })

  $('#gr-py-import').addEventListener('click', async () => {
    try {
      const path = await pickOrPromptFile(t('gr.pick.pythonArchive'), ['zip', 'gz', 'tgz'], examplePath('pythonArchive'))
      if (!path) return
      await triggerInstall({ component: 'python', mode: 'import-archive', path })
    } catch (error) { notify(error.message, true) }
  })

  $('#gr-brush-download').addEventListener('click', () => {
    triggerInstall({ component: 'brush', mode: 'download' })
  })

  $('#gr-brush-import').addEventListener('click', async () => {
    try {
      const path = await pickOrPromptFile(t('gr.pick.brushFile'), [...exeExts(), 'zip', 'gz', 'xz'], examplePath('brush'))
      if (!path) return
      await triggerInstall({ component: 'brush', mode: 'import-file', path })
    } catch (error) { notify(error.message, true) }
  })

  $('#gr-brush-pick').addEventListener('click', async () => {
    try {
      const path = await pickOrPromptFile(t('gr.pick.brushExe'), exeExts(), examplePath('brush'))
      if (!path) return
      await triggerInstall({ component: 'brush', mode: 'use-existing', path })
    } catch (error) { notify(error.message, true) }
  })

  $('#gr-colmap-download').addEventListener('click', () => {
    triggerInstall({ component: 'colmap', mode: 'download' })
  })

  $('#gr-colmap-import').addEventListener('click', async () => {
    try {
      const path = await pickOrPromptFile(t('gr.pick.colmapArchive'), ['zip'], examplePath('colmapArchive'))
      if (!path) return
      await triggerInstall({ component: 'colmap', mode: 'import-archive', path })
    } catch (error) { notify(error.message, true) }
  })

  $('#gr-colmap-pick').addEventListener('click', async () => {
    try {
      const path = await pickOrPromptFile(t('gr.pick.colmapExe'), exeExts(), examplePath('colmapExe'))
      if (!path) return
      await triggerInstall({ component: 'colmap', mode: 'use-existing', path })
    } catch (error) { notify(error.message, true) }
  })

  $('#gr-openmvs-download').addEventListener('click', () => {
    triggerInstall({ component: 'openmvs', mode: 'download' })
  })

  $('#gr-openmvs-import').addEventListener('click', async () => {
    try {
      const path = await pickOrPromptFile(t('gr.pick.openmvsArchive'), ['7z', 'zip'], examplePath('openmvsArchive'))
      if (!path) return
      await triggerInstall({ component: 'openmvs', mode: 'import-archive', path })
    } catch (error) { notify(error.message, true) }
  })

  $('#gr-openmvs-pick').addEventListener('click', async () => {
    try {
      const path = await pickOrPromptDirectory(t('gr.pick.openmvsDir'), examplePath('openmvsDir'))
      if (!path) return
      await triggerInstall({ component: 'openmvs', mode: 'use-existing', path })
    } catch (error) { notify(error.message, true) }
  })

  $('#gr-texrecon-import').addEventListener('click', async () => {
    try {
      const path = await pickOrPromptFile(t('gr.pick.texreconArchive'), ['zip'], examplePath('texreconArchive'))
      if (!path) return
      await triggerInstall({ component: 'texrecon', mode: 'import-archive', path })
    } catch (error) { notify(error.message, true) }
  })

  $('#gr-texrecon-pick').addEventListener('click', async () => {
    try {
      const path = await pickOrPromptFile(t('gr.pick.texreconExe'), exeExts(), examplePath('texreconExe'))
      if (!path) return
      await triggerInstall({ component: 'texrecon', mode: 'use-existing', path })
    } catch (error) { notify(error.message, true) }
  })

  $('#gr-cuda-install').addEventListener('click', () => {
    triggerInstall({ component: 'cuda', mode: 'install', pipIndexUrl: $('#gr-pip-mirror').value })
  })

  $('#gr-cuda-import').addEventListener('click', async () => {
    try {
      const path = await pickOrPromptFile(t('gr.pick.cudaArchive'), ['whl', 'zip', 'gz', 'tgz'], examplePath('cudaWheels'))
      if (!path) return
      await triggerInstall({ component: 'cuda', mode: 'import-file', path, pipIndexUrl: $('#gr-pip-mirror').value })
    } catch (error) { notify(error.message, true) }
  })

  if ($('#gr-semantic-models-import')) {
    $('#gr-semantic-models-import').addEventListener('click', async () => {
      try {
        const path = await pickOrPromptFile(t('gr.pick.semModelsArchive'), ['zip', 'gz', 'tgz'], examplePath('semModelsArchive'))
        if (!path) return
        await triggerInstall({ component: 'semantic', mode: 'import-models-archive', path })
      } catch (error) { notify(error.message, true) }
    })
  }

  if ($('#gr-semantic-models-pick')) {
    $('#gr-semantic-models-pick').addEventListener('click', async () => {
      try {
        const path = await pickOrPromptDirectory(t('gr.pick.semModelsDir'), status?.semantic?.modelsDir || examplePath('semModelsDir'))
        if (!path) return
        await triggerInstall({ component: 'semantic', mode: 'use-models-dir', path })
      } catch (error) { notify(error.message, true) }
    })
  }

  if ($('#gr-semantic-system')) {
    $('#gr-semantic-system').addEventListener('click', () => {
      const systemPython = $('#gr-sys-python').value
      const pipIndexUrl = $('#gr-pip-mirror').value
      triggerInstall({ component: 'semantic', mode: 'system-python', systemPython, pipIndexUrl })
    })
  }

  if ($('#gr-semantic-pick')) {
    $('#gr-semantic-pick').addEventListener('click', async () => {
      try {
        const path = await pickOrPromptFile(t('gr.pick.semPython'), exeExts(), examplePath('semPython'))
        if (!path) return
        const installDeps = await showConfirm(t('confirm.installDepsTitle'), t('gr.confirm.semDeps'), t('confirm.yesAction'), t('confirm.cancelAction'))
        await triggerInstall({ component: 'semantic', mode: 'use-existing', path, installDeps, pipIndexUrl: $('#gr-pip-mirror').value })
      } catch (error) { notify(error.message, true) }
    })
  }

  $('#gr-task-cancel').addEventListener('click', async () => {
    try {
      await api('/api/gaussian/runtime/cancel', { method: 'POST', headers })
      await loadStatus(false)
    } catch (error) { notify(error.message, true) }
  })

  $('#gr-adv-form').addEventListener('submit', async event => {
    event.preventDefault()
    try {
      const payload = {
        runtimeDir: $('#gr-adv-runtimedir').value.trim(),
        python: $('#gr-adv-python').value.trim(),
        brush: $('#gr-adv-brush').value.trim(),
        colmap: $('#gr-adv-colmap').value.trim(),
        openmvsBin: $('#gr-adv-openmvs').value.trim(),
        texrecon: $('#gr-adv-texrecon').value.trim(),
        mvsTool: $('#gr-adv-mvstool').value.trim(),
        orbitLibrary: $('#gr-adv-orbit').value.trim(),
        semanticModelsDir: $('#gr-adv-semantic-models')?.value.trim() || '',
        semanticNativeBin: $('#gr-adv-semantic-bin')?.value.trim() || '',
        semanticPython: $('#gr-adv-semantic-python')?.value.trim() || '',
        semanticDevice: $('#gr-adv-semantic-device')?.value || '',
        brushGuided: $('#gr-adv-guided').checked,
        separatePriors: $('#gr-adv-separate').checked,
        pipIndexUrl: $('#gr-pip-mirror').value,
      }
      status = await api('/api/gaussian/runtime/settings', {
        method: 'PUT',
        headers,
        body: JSON.stringify(payload),
      })
      render()
      await onConfigUpdated()
      notify(t('gr.notifySaved'))
    } catch (error) {
      notify(t('gr.notifySaveErr', { err: error.message }), true)
    }
  })

  return {
    async syncView(view) {
      const isRuntimeView = view === 'runtime' || view === 'mesh' || view === 'gaussian'
      const avail = Boolean(getConfig()?.gaussianRuntimeAvailable)
      visible = isRuntimeView && avail
      if (toggleBtn) toggleBtn.hidden = !avail
      if (!visible) {
        panel.hidden = true
        stopPoll()
        return
      }
      if (view === 'mesh' || view === 'gaussian') {
        currentMode = view
      }
      manualOpen = true
      applyModeRows()
      await loadStatus(false)
    },
    setFilter(mode) {
      if (!['all', 'mesh', 'gaussian'].includes(mode)) return
      currentMode = mode
      applyModeRows()
      if (status) render()
    },
    open() {
      manualOpen = true
      visible = true
      panel.hidden = false
      applyModeRows()
      return loadStatus(false)
    },
    hide() {
      visible = false
      panel.hidden = true
      stopPoll()
    },
  }
}
