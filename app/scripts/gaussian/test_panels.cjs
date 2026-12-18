/* Node-only synthetic checks for viewer-measure.js panel and surface witnesses.
 * No Cesium viewer, DOM, photo, or reference geometry is created. */

const assert = require('node:assert/strict');
const {readFile} = require('node:fs/promises');
const {pathToFileURL} = require('node:url');
const path = require('node:path');

const WITNESS = path.resolve(__dirname, '..', '..', 'web', 'viewer-measure.js');

// Extract a nested function without editing production viewer-measure.js. This small
// scanner handles strings and comments so braces in diagnostics do not end the
// extraction early.
function extractFunction(source, name) {
  const start = source.indexOf(`function ${name}(`);
  assert(start >= 0, `viewer-measure.js must contain ${name}`);
  const open = source.indexOf('{', start);
  assert(open >= 0, `${name} must have a body`);
  let depth = 0;
  let quote = null;
  let lineComment = false;
  let blockComment = false;
  let escaped = false;
  for (let i = open; i < source.length; i++) {
    const ch = source[i], next = source[i + 1];
    if (lineComment) {
      if (ch === '\n') lineComment = false;
      continue;
    }
    if (blockComment) {
      if (ch === '*' && next === '/') {
        blockComment = false;
        i++;
      }
      continue;
    }
    if (quote) {
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '/' && next === '/') {
      lineComment = true;
      i++;
      continue;
    }
    if (ch === '/' && next === '*') {
      blockComment = true;
      i++;
      continue;
    }
    if (ch === '\'' || ch === '"' || ch === '`') {
      quote = ch;
      continue;
    }
    if (ch === '{') depth++;
    if (ch === '}' && --depth === 0) return source.slice(start, i + 1);
  }
  throw new Error(`unterminated ${name}`);
}

function makePanel(mask = '1'.repeat(12 * 12)) {
  return {
    n: [1, 0],
    t: [0, 1],
    a: 0,
    origin: [0, 0],
    shape: [12, 12],
    step: 0.1,
    mask,
  };
}

function makeRay(y = 0.5, z = 0.5, direction = {x: -1, y: 0, z: 0}) {
  return {origin: {x: 1, y, z}, direction};
}

function makePanelDiagnostic(overrides = {}) {
  return {
    surface: {depth: 2, count: 12, weight: 0.8, deviation: 0.05},
    occluded: true,
    ...overrides,
  };
}

function supportStub(options = {}) {
  return function cylinderSupport(_ray, name, _cloud, _stride, depth, _radius) {
    if (name === 'tracks') {
      if (options.trackFrontCount !== undefined && Math.abs(depth - options.frontDepth) < 1e-9) {
        return {count: options.trackFrontCount, median: depth, nearest: 0.001};
      }
      return {count: options.trackCount ?? 20, median: depth, nearest: 0.001};
    }
    const count = name === 'stereo' ? (options.coarseCount ?? 20) : (options.fineCount ?? 20);
    const median = name === 'stereo' ? (options.coarseMedian ?? depth) : (options.fineMedian ?? depth);
    return {count, median, nearest: 0.001};
  };
}

async function main() {
  const source = await readFile(WITNESS, 'utf8');
  // Import the actual module in Node to ensure the extraction stays tied to
  // the current source, while supplying only the top-level Cesium symbol.
  globalThis.Cesium = {};
  const imported = await import(pathToFileURL(WITNESS).href);
  assert.equal(typeof imported.installMeasure, 'function');

  const panelSource = extractFunction(source, 'panelSolution');
  const surfaceSource = extractFunction(source, 'corroboratedSurface');
  const tileset = {boundingSphere: {radius: 5}};
  const panelSolution = new Function('tileset', `${panelSource}; return panelSolution;`)(tileset);
  const corroboratedSurface = (stereo, detail, gaussian, support) =>
    new Function('stereoPoints', 'detailPoints', 'gaussianPoints', 'cylinderSupport',
      `${surfaceSource}; return corroboratedSurface;`)(stereo, detail, gaussian, support);

  // Invalid metadata is rejected before any ray can invent a wall.
  const ray = makeRay();
  const validDiagnostic = makePanelDiagnostic();
  const invalidPanels = [
    null,
    {...makePanel(), mask: '1'},
    makePanel('1'.repeat(143)+'x'),
    {...makePanel(), shape: [301, 12], mask: '1'.repeat(301 * 12)},
    {...makePanel(), step: 0.01},
    {...makePanel(), n: [1, 0, 0]},
    {...makePanel(), n: [1, 0], t: [1, 0]},
  ];
  for (const invalid of invalidPanels) {
    assert.equal(panelSolution(ray, 2, {...validDiagnostic}, [invalid]), null,
      'invalid panel metadata must not create a surface');
  }
  assert.equal(panelSolution(ray, 2, validDiagnostic, Array(65).fill(makePanel())), null,
    'panel count cap must be conservative');

  // A camera-facing ray through a supported interior cell may use the panel.
  const positive = panelSolution(ray, 2, makePanelDiagnostic(), [makePanel()]);
  assert(positive);
  assert.equal(positive.depth, 1);
  assert.equal(positive.method, '多视图立面');

  // Grazing incidence, a far extension past the patch, empty support, and a
  // competing foreground layer must all remain unresolved.
  assert.equal(panelSolution(makeRay(0.5, 0.5, {x: -0.1, y: 0, z: 0}), 2,
    makePanelDiagnostic(), [makePanel()]), null, 'grazing ray');
  assert.equal(panelSolution(makeRay(-1, 0.5), 2, makePanelDiagnostic(), [makePanel()]), null,
    'outside extension');
  assert.equal(panelSolution(ray, 2, makePanelDiagnostic(), [makePanel('0'.repeat(12 * 12))]), null,
    'empty mask');
  assert.equal(panelSolution(ray, 2, makePanelDiagnostic({foreground: {depth: 0.4}}), [makePanel()]), null,
    'foreground layer');

  // Strong front evidence is accepted only when sparse tracks and both stereo
  // scales agree at the same depth.
  const surfaceDiagnostic = {
    surface: {depth: 4, count: 20, weight: 0.8, deviation: 0.05},
    frontFootprint: {gap: 2, count: 12},
    reason: 'synthetic',
  };
  const positiveSurface = corroboratedSurface({}, {}, {}, supportStub());
  const diagnostic = {...surfaceDiagnostic};
  assert.equal(positiveSurface(makeRay(), diagnostic), 4);
  assert.equal(diagnostic.method, '双尺度支持的可见层');
  assert(diagnostic.support && diagnostic.support.coarse.count >= 12);

  // Missing fine/coarse support or a disagreement between scales rejects the
  // candidate rather than filling an unobserved front/back layer.
  for (const options of [
    {coarseCount: 4},
    {fineCount: 4},
    {coarseMedian: 4, fineMedian: 4.2},
  ]) {
    const rejectDiagnostic = {...surfaceDiagnostic};
    assert.equal(corroboratedSurface({}, {}, {}, supportStub(options))(makeRay(), rejectDiagnostic), null);
  }

  // A weak front fit can move to a track-backed layer only if the front layer
  // has no sparse support; seeing points at both depths is an ambiguity.
  const weak = {
    surface: {depth: 3.95, count: 5, weight: 0.4, deviation: 0.2},
    frontFootprint: {bias: 0.5, gap: 2, count: 12},
    track: {count: 20, rms: 0.03, intercept: 4.0},
  };
  const trackSupport = corroboratedSurface({}, {}, {}, supportStub({frontDepth: 3.95, trackFrontCount: 0}));
  const weakDiagnostic = {...weak};
  assert.equal(trackSupport(makeRay(), weakDiagnostic), 4);
  const ambiguousDiagnostic = {...weak};
  assert.equal(corroboratedSurface({}, {}, {}, supportStub({frontDepth: 3.95, trackFrontCount: 20}))(
    makeRay(), ambiguousDiagnostic), null);

  // Check the occluded-layer fallback using two independent synthetic
  // depth clouds. The rear median is valid only as a weak fallback.
  function ring(depth, half = false) {
    const samples = [];
    for (let i = 0; i < 32; i++) {
      const angle = i * Math.PI * (half ? .75 : 2) / 32;
      samples.push(-depth, .02*Math.cos(angle), .02*Math.sin(angle), 4, .04);
    }
    return new Float32Array(samples);
  }
  const agreementSource = extractFunction(source, 'foregroundAgreement');
  const gapSource = extractFunction(source, 'angularGap');
  function agreement(coarse, fine, overrides = {}) {
    const build = new Function('stereoPoints', 'detailPoints', 'indexFor', 'visitRay',
      `${gapSource}\n${agreementSource}; return foregroundAgreement;`);
    const pick = build(coarse, fine, () => null, (_, length, stride, origin, direction, radius, fn) => {
      for (let i = 0; i < length; i += stride) fn(i);
    });
    const diagnostic = {occluded:true, fit:{median:true}, ...overrides};
    return pick({origin:{x:0,y:0,z:0}, direction:{x:-1,y:0,z:0}}, 60, diagnostic);
  }
  assert.equal(agreement(ring(40), ring(40)), 40);
  assert.equal(agreement(ring(40, true), ring(40)), null, 'one-sided samples');
  assert.equal(agreement(ring(40), ring(40.5)), null, 'independent scales disagree');
  assert.equal(agreement(ring(40), null), null, 'missing second resolution');
  assert.equal(agreement(ring(40), ring(40), {hiddenForeground:true}), null, 'nearer conflict');
  assert.equal(agreement(ring(40), ring(40), {fit:{strong:true}}), null, 'keep strong fit');
  assert.equal(agreement(ring(40), ring(40), {layers:[{depth:34, strong:true}]}), null,
    'a nearer strong surface takes precedence');
  const observed = makePanel('2'.repeat(12*12));
  function directWall(support, flags = {}) {
    const direct = new Function('tileset','stereoPoints','detailPoints','cylinderSupport',
      `${panelSource}; return panelSolution;`)(tileset, {}, {}, support);
    return direct(ray, null, {surface:null, occluded:true, layers:[{depth:2}], ...flags}, [observed]);
  }
  assert.equal(directWall(supportStub()).depth, 1);
  assert.equal(directWall(supportStub({fineCount:3})), null);
  assert.equal(directWall(supportStub(), {layers:[{depth:.9}]}), null);
  assert.equal(directWall(supportStub(), {foreground:{depth:.6}}), null);

  console.log('panel synthetic checks: OK');
}

main().catch(error => {
  console.error(error.stack || error);
  process.exitCode = 1;
});
