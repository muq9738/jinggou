import { t } from './i18n.js'

export function setupCertificateSettings({api, withToken, refreshDoctor}) {
  const $ = id => document.getElementById(id)
  const headers = {'X-Jinggou-Settings': '1'}
  const base = '/api/settings/tls'
  const request = (path = '', options = {}) => api(base + path, {...options, headers: {...headers, ...options.headers}})
  const controls = ['https-enabled', 'cert-connect']
  let settings
  let busy = false
  function lock() {
    for (const id of controls) $(id).disabled = busy || !settings || (id === 'https-enabled' && settings.fixed)
  }
  async function reload() {
    settings = await request()
    $('https-enabled').checked = settings.enabled
    $('https-address').textContent = settings.address + t(settings.fixed ? 'tls.fixed' : 'tls.dualPort')
    if (!$('cert-url').value) {
      const target = new URL('https://' + settings.address)
      if (['0.0.0.0', '[::]'].includes(target.hostname)) target.hostname = '127.0.0.1'
      $('cert-url').value = target.origin
    }
  }
  async function action(fn) {
    if (busy) return
    busy = true
    lock()
    $('cert-status').textContent = ''
    try { $('cert-status').textContent = await fn() || '' }
    catch (error) { $('cert-status').textContent = error.message }
    finally { busy = false; lock() }
  }
  $('https-enabled').addEventListener('change', () => action(async () => {
    const enabled = $('https-enabled').checked
    $('https-enabled').checked = settings.enabled
    await request('', {method: 'PUT', body: JSON.stringify({enabled})})
    settings.enabled = enabled
    $('https-enabled').checked = enabled
    const currentPort = location.port || '443'
    if (!enabled && location.protocol === 'https:' && settings.address.endsWith(':' + currentPort)) {
      const localPage = new URL(withToken('/'), location.origin)
      localPage.protocol = 'http:'
      localPage.port = currentPort
      localPage.hash = 'settings'
      location.replace(localPage.href)
      return
    }
    await refreshDoctor()
    return t(enabled ? 'tls.enabled' : 'tls.disabled')
  }))
  $('cert-test').addEventListener('submit', event => {
    event.preventDefault()
    action(async () => {
      await request('/test', {method: 'POST', body: JSON.stringify({url: $('cert-url').value})})
      return t('tls.testOk')
    })
  })
  return () => action(async () => {settings = null; await reload()})
}
