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

const { DICTS } = await import('../web/i18n.js')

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
