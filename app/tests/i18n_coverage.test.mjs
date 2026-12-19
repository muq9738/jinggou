import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import test from 'node:test'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.resolve(__dirname, '..')
const webDir = path.join(appDir, 'web')
const internalDir = path.join(appDir, 'internal')

const CJK_RE = /[\u4e00-\u9fff]/

// Provide minimal browser globals before importing i18n.js in Node.
if (!globalThis.localStorage) {
  globalThis.localStorage = { getItem: () => null, setItem: () => {} }
}
if (!globalThis.navigator) {
  globalThis.navigator = { language: 'en-US' }
}

const { DICTS, tBackend, setLang, t } = await import('../web/i18n.js')
const { SEMANTIC_CLASSES, className } = await import('../web/semantic-logic.js')

test('zh-CN, en, and zh-TW dictionaries have identical key sets', () => {
  const zhKeys = new Set(Object.keys(DICTS['zh-CN']))
  const enKeys = new Set(Object.keys(DICTS.en))
  const twKeys = new Set(Object.keys(DICTS['zh-TW']))

  const missingInEn = [...zhKeys].filter(k => !enKeys.has(k))
  const extraInEn = [...enKeys].filter(k => !zhKeys.has(k))
  const missingInTw = [...zhKeys].filter(k => !twKeys.has(k))
  const extraInTw = [...twKeys].filter(k => !zhKeys.has(k))

  assert.deepEqual(missingInEn, [], `Keys missing in en: ${missingInEn.join(', ')}`)
  assert.deepEqual(extraInEn, [], `Extra keys in en: ${extraInEn.join(', ')}`)
  assert.deepEqual(missingInTw, [], `Keys missing in zh-TW: ${missingInTw.join(', ')}`)
  assert.deepEqual(extraInTw, [], `Extra keys in zh-TW: ${extraInTw.join(', ')}`)
})

test('English dictionary values contain no CJK characters', () => {
  const bad = Object.entries(DICTS.en)
    .filter(([, val]) => CJK_RE.test(String(val)))
    .map(([k, val]) => `${k}: ${val}`)
  assert.deepEqual(bad, [], `CJK found in English values:\n${bad.join('\n')}`)
})

function walkGoFiles(dir, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) walkGoFiles(full, out)
    else if (entry.name.endsWith('.go') && !entry.name.endsWith('_test.go')) out.push(full)
  }
  return out
}

test('every be.* key referenced in Go exists in DICTS', () => {
  const keys = new Set()
  for (const file of walkGoFiles(internalDir)) {
    const content = fs.readFileSync(file, 'utf8')
    for (const m of content.matchAll(/"(be\.[a-zA-Z0-9_.]+)"/g)) {
      keys.add(m[1])
    }
  }
  assert.ok(keys.size > 0, 'Expected at least one be.* key in Go source')
  const missing = [...keys].filter(k => !(k in DICTS['zh-CN']) || !(k in DICTS.en) || !(k in DICTS['zh-TW']))
  assert.deepEqual(missing, [], `Missing backend i18n keys: ${missing.join(', ')}`)
})

function stripJsComments(source) {
  let out = ''
  let i = 0
  let quote = null
  while (i < source.length) {
    const ch = source[i]
    const next = source[i + 1]
    if (quote) {
      out += ch
      if (ch === '\\' && i + 1 < source.length) {
        out += next
        i += 2
        continue
      }
      if (ch === quote) quote = null
      i++
      continue
    }
    if (ch === '/' && next === '/') {
      while (i < source.length && source[i] !== '\n') i++
      continue
    }
    if (ch === '/' && next === '*') {
      i += 2
      while (i < source.length && !(source[i] === '*' && source[i + 1] === '/')) {
        if (source[i] === '\n') out += '\n'
        i++
      }
      i += 2
      continue
    }
    if (ch === "'" || ch === '"' || ch === '`') {
      quote = ch
    }
    out += ch
    i++
  }
  return out
}

test('no hardcoded CJK literals remain in app/web/*.js outside i18n.js', () => {
  const violations = []
  for (const entry of fs.readdirSync(webDir, { withFileTypes: true })) {
    if (!entry.isFile() || !entry.name.endsWith('.js') || entry.name === 'i18n.js') continue
    const rawLines = fs.readFileSync(path.join(webDir, entry.name), 'utf8').split('\n')
    const strippedLines = stripJsComments(rawLines.join('\n')).split('\n')
    for (let idx = 0; idx < strippedLines.length; idx++) {
      if ((rawLines[idx] || '').includes('// i18n-exempt')) continue
      if (CJK_RE.test(strippedLines[idx])) {
        violations.push(`${entry.name}:${idx + 1}: ${strippedLines[idx].trim().slice(0, 100)}`)
      }
    }
  }
  assert.deepEqual(violations, [], `Hardcoded CJK in JS:\n${violations.join('\n')}`)
})

test('no static CJK text nodes remain in HTML files without data-i18n or data-lang-choice', () => {
  const violations = []
  for (const name of ['index.html', 'viewer.html', 'preview.html']) {
    const content = fs.readFileSync(path.join(webDir, name), 'utf8').replace(/<!--[\s\S]*?-->/g, '')
    const lines = content.split('\n')
    lines.forEach((line, idx) => {
      if (line.includes('data-i18n') || line.includes('data-lang-choice')) return
      if (CJK_RE.test(line)) {
        violations.push(`${name}:${idx + 1}: ${line.trim().slice(0, 100)}`)
      }
    })
  }
  assert.deepEqual(violations, [], `Hardcoded CJK in HTML:\n${violations.join('\n')}`)
})

test('every data-i18n* attribute in HTML exists in all three locales', () => {
  const missing = []
  const attrRe = /data-i18n(?:-(?:placeholder|title|aria|title-text))?="([^"]+)"/g
  for (const name of ['index.html', 'viewer.html', 'preview.html']) {
    const content = fs.readFileSync(path.join(webDir, name), 'utf8').replace(/<!--[\s\S]*?-->/g, '')
    for (const m of content.matchAll(attrRe)) {
      const key = m[1]
      for (const locale of ['zh-CN', 'en', 'zh-TW']) {
        if (!(key in DICTS[locale])) {
          missing.push(`${name}: ${key} missing in ${locale}`)
        }
      }
    }
  }
  assert.deepEqual(missing, [], `Missing HTML i18n keys:\n${missing.join('\n')}`)
})

test('no untranslated visible labels, options, or aria-labels remain in HTML', () => {
  const EXEMPT_TEXT = /^(JingGou|JG|IN|OUT|ORTHO|MP4|A|B|v\d+\.\d+\.\d+|Python|Brush|COLMAP|texrecon|OpenMVS|3D Tiles|OSGB|FFmpeg|CUDA|KTX2)$/i
  const violations = []
  for (const name of ['index.html', 'viewer.html', 'preview.html']) {
    const lines = fs.readFileSync(path.join(webDir, name), 'utf8').split('\n')
    lines.forEach((raw, idx) => {
      const line = raw.replace(/<!--.*?-->/g, '')
      const tagRe = /<(label|button|h[1-6]|th|option|summary|span)\b([^>]*)>([^<]+)</gi
      let m
      while ((m = tagRe.exec(line)) !== null) {
        const attrs = m[2]
        const text = m[3].trim()
        if (!text || /^[\d\s·×+.,:/\\()\-–—!?⌘⇧⌥⌃①②③④⑤⑥⑦%⋯…<>|▸↓↑←→]+$/.test(text)) continue
        if (attrs.includes('data-i18n') || attrs.includes('data-lang-choice')) continue
        if (EXEMPT_TEXT.test(text)) continue
        violations.push(`${name}:${idx + 1} <${m[1]}> "${text}"`)
      }
      const attrRe = /(aria-label|title|placeholder)="([^"]+)"/g
      while ((m = attrRe.exec(line)) !== null) {
        const attr = m[1]
        const val = m[2].trim()
        if (!val || /^https?:|^[\d./\\:,\- ]+$/.test(val) || EXEMPT_TEXT.test(val)) continue
        if (attr === 'aria-label' && line.includes('data-i18n-aria')) continue
        if (attr === 'title' && line.includes('data-i18n-title')) continue
        if (attr === 'placeholder' && line.includes('data-i18n-placeholder')) continue
        violations.push(`${name}:${idx + 1} ${attr}="${val}"`)
      }
    })
  }
  assert.deepEqual(violations, [], `Untranslated HTML strings:\n${violations.join('\n')}`)
})

test('tBackend preserves concrete raw error text when errorKey is empty', () => {
  setLang('zh-CN')
  const rawTask = { error: 'download http 404: missing archive', errorKey: '' }
  assert.equal(tBackend(rawTask, 'error'), 'download http 404: missing archive')
  assert.equal(t('gr.taskFailed', { err: tBackend(rawTask, 'error') }), '安装失败：download http 404: missing archive')

  const codedTask = { error: 'fallback', errorKey: 'be.install.cudaDarwin' }
  setLang('en')
  assert.match(tBackend(codedTask, 'error'), /macOS.*Brush/i)
  setLang('zh-TW')
  assert.match(tBackend(codedTask, 'error'), /macOS/)
})

test('all static ESM named imports across app/web/*.js resolve to real exports', () => {
  const files = fs.readdirSync(webDir).filter(f => f.endsWith('.js'))
  const exportsMap = new Map()
  for (const f of files) {
    const src = stripJsComments(fs.readFileSync(path.join(webDir, f), 'utf8'))
    const ex = new Set()
    for (const m of src.matchAll(/\bexport\s+(?:async\s+)?(?:function|const|let|var|class)\s+([A-Za-z0-9_$]+)/g)) {
      ex.add(m[1])
    }
    for (const m of src.matchAll(/\bexport\s*\{([^}]+)\}/g)) {
      for (const part of m[1].split(',')) {
        const cleaned = part.trim()
        if (!cleaned) continue
        const asMatch = cleaned.match(/\bas\s+([A-Za-z0-9_$]+)$/)
        ex.add(asMatch ? asMatch[1] : cleaned)
      }
    }
    exportsMap.set(f, ex)
  }

  const missing = []
  for (const f of files) {
    const src = stripJsComments(fs.readFileSync(path.join(webDir, f), 'utf8'))
    for (const m of src.matchAll(/\bimport\s*\{([^}]+)\}\s*from\s*['"]\.\/([^'"]+)['"]/g)) {
      const target = m[2]
      const targetEx = exportsMap.get(target)
      if (!targetEx) {
        missing.push(`${f} imports missing file ./${target}`)
        continue
      }
      for (const part of m[1].split(',')) {
        const cleaned = part.trim()
        if (!cleaned) continue
        const orig = cleaned.split(/\s+as\s+/)[0].trim()
        if (orig && !targetEx.has(orig)) {
          missing.push(`${f} imports '${orig}' which is not exported by ./${target}`)
        }
      }
    }
  }
  assert.deepEqual(missing, [], `Broken ESM named imports:\n${missing.join('\n')}`)
})

test('semantic-logic className translates every semantic class in all three locales', () => {
  for (const locale of ['zh-CN', 'en', 'zh-TW']) {
    setLang(locale)
    for (const cls of SEMANTIC_CLASSES) {
      const label = className(cls, t)
      assert.ok(label && !label.startsWith('sem.class.'), `Missing translation for ${cls.key} in ${locale}`)
      if (locale === 'en') {
        assert.equal(CJK_RE.test(label), false, `CJK leaked into EN className(${cls.key}): ${label}`)
      }
      assert.equal(className(cls.id, t), label, `Numeric id lookup mismatch for ${cls.id} in ${locale}`)
    }
  }
  assert.equal(className(null, t), '')
  assert.equal(className({ key: 'custom_unknown', name: 'Fallback Name' }, t), 'Fallback Name')
})

test('app.js localizes gaussian engine hints via tBackend and refreshes selects on language change', () => {
  const appJs = stripJsComments(fs.readFileSync(path.join(webDir, 'app.js'), 'utf8'))
  assert.equal(/state\.config\?\.gaussian(?:CUDA|OpenMVS)Error\b/.test(appJs), false,
    'app.js must read gaussianCUDAError/gaussianOpenMVSError through tBackend(), not raw fields')
  assert.match(appJs, /tBackend\(state\.config,\s*['"]gaussianCUDAError['"]\)/)
  assert.match(appJs, /tBackend\(state\.config,\s*['"]gaussianOpenMVSError['"]\)/)
  assert.match(appJs, /refreshAllSelects\(document\)/)
  const controlsJs = stripJsComments(fs.readFileSync(path.join(webDir, 'controls.js'), 'utf8'))
  assert.match(controlsJs, /characterData:\s*true/)
})
