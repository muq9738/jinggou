'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

// Keep this test independent of a browser and of Cesium's WebGL renderer.  It
// loads the production measurement module in a tiny VM and drives its public
// installMeasure/DOM event boundary, so the fit, layer selection, and world
// coordinate conversion are tested without opening a 3D Tiles reference.
class Cartesian3 {
  constructor(x = 0, y = 0, z = 0) {
    this.x = x;
    this.y = y;
    this.z = z;
  }

  static clone(value, result = new Cartesian3()) {
    result.x = value.x;
    result.y = value.y;
    result.z = value.z;
    return result;
  }

  static add(left, right, result = new Cartesian3()) {
    result.x = left.x + right.x;
    result.y = left.y + right.y;
    result.z = left.z + right.z;
    return result;
  }

  static multiplyByScalar(value, scalar, result = new Cartesian3()) {
    result.x = value.x * scalar;
    result.y = value.y * scalar;
    result.z = value.z * scalar;
    return result;
  }

  static dot(left, right) {
    return left.x * right.x + left.y * right.y + left.z * right.z;
  }

  static cross(left, right, result = new Cartesian3()) {
    result.x = left.y * right.z - left.z * right.y;
    result.y = left.z * right.x - left.x * right.z;
    result.z = left.x * right.y - left.y * right.x;
    return result;
  }

  static magnitudeSquared(value) {
    return Cartesian3.dot(value, value);
  }

  static magnitude(value) {
    return Math.sqrt(Cartesian3.magnitudeSquared(value));
  }

  static normalize(value, result = new Cartesian3()) {
    const length = Cartesian3.magnitude(value);
    result.x = value.x / length;
    result.y = value.y / length;
    result.z = value.z / length;
    return result;
  }

  static distance(left, right) {
    return Cartesian3.magnitude(new Cartesian3(
      left.x - right.x,
      left.y - right.y,
      left.z - right.z,
    ));
  }
}

class Matrix4 {
  constructor(values) {
    this.values = values ? Array.from(values) : [
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ];
  }

  static multiplyByPoint(matrix, point, result = new Cartesian3()) {
    const m = matrix.values;
    result.x = m[0] * point.x + m[4] * point.y + m[8] * point.z + m[12];
    result.y = m[1] * point.x + m[5] * point.y + m[9] * point.z + m[13];
    result.z = m[2] * point.x + m[6] * point.y + m[10] * point.z + m[14];
    return result;
  }

  static multiplyByPointAsVector(matrix, point, result = new Cartesian3()) {
    const m = matrix.values;
    result.x = m[0] * point.x + m[4] * point.y + m[8] * point.z;
    result.y = m[1] * point.x + m[5] * point.y + m[9] * point.z;
    result.z = m[2] * point.x + m[6] * point.y + m[10] * point.z;
    return result;
  }

  static inverseTransformation(matrix, result = new Matrix4()) {
    const m = matrix.values;
    // All test frames are rigid, matching Cesium's root transform contract.
    const r00 = m[0], r01 = m[4], r02 = m[8];
    const r10 = m[1], r11 = m[5], r12 = m[9];
    const r20 = m[2], r21 = m[6], r22 = m[10];
    const tx = m[12], ty = m[13], tz = m[14];
    result.values = [
      r00, r01, r02, 0,
      r10, r11, r12, 0,
      r20, r21, r22, 0,
      -(r00 * tx + r10 * ty + r20 * tz),
      -(r01 * tx + r11 * ty + r21 * tz),
      -(r02 * tx + r12 * ty + r22 * tz),
      1,
    ];
    return result;
  }
}

Matrix4.IDENTITY = new Matrix4();

class Element {
  constructor(id) {
    this.id = id;
    this.hidden = false;
    this.disabled = false;
    this.textContent = '';
    this.dataset = {};
    this.style = {};
    this.listeners = new Map();
    this.attributes = new Map();
    this.classList = { toggle: (name, force) => {
      this.attributes.set(`class:${name}`, force === undefined ? true : Boolean(force));
    } };
    this.clientWidth = 1000;
    this.clientHeight = 1000;
    this.line = null;
  }

  addEventListener(type, listener) {
    this.listeners.set(type, listener);
  }

  removeEventListener(type, listener) {
    if (this.listeners.get(type) === listener) this.listeners.delete(type);
  }

  dispatch(type, event = {}) {
    return this.listeners.get(type)?.(event);
  }

  setAttribute(name, value) {
    this.attributes.set(name, String(value));
  }

  removeAttribute(name) {
    this.attributes.delete(name);
  }

  querySelector(selector) {
    return selector === 'line' ? this.line : null;
  }
}

function zFrame(translation) {
  const angle = Math.PI / 2;
  return new Matrix4([
    Math.cos(angle), Math.sin(angle), 0, 0,
    -Math.sin(angle), Math.cos(angle), 0, 0,
    0, 0, 1, 0,
    translation[0], translation[1], translation[2], 1,
  ]);
}

function makePlane(z, radius = .09) {
  const values = [];
  for (const x of [-radius, -radius / 2, 0, radius / 2, radius]) {
    for (const y of [-radius, -radius / 2, 0, radius / 2, radius]) {
      values.push([x, y, z]);
    }
  }
  return values;
}

function flatten(points) {
  const values = new Float32Array(points.length * 3);
  points.forEach((point, index) => values.set(point, index * 3));
  return values;
}

function createHarness(points, gaussianSplatPrimitive, stereo, detail, wide, exposeVisibility = false) {
  const elements = new Map();
  for (const id of [
    'measure', 'measure-panel', 'measure-status', 'measure-value', 'measure-reset',
    'measure-svg', 'measure-point-a', 'measure-point-b', 'measure-source', 'viewport',
  ]) elements.set(id, new Element(id));
  elements.get('measure-svg').line = new Element('line');
  elements.get('viewport').clientWidth = 1000;
  elements.get('viewport').clientHeight = 1000;
  const document = {
    querySelector(selector) {
      return elements.get(selector.replace(/^#/, '')) || null;
    },
  };

  let currentHandler;
  class ScreenSpaceEventHandler {
    constructor() {
      currentHandler = this;
      this.destroyed = false;
      this.action = null;
    }

    setInputAction(action) {
      this.action = action;
    }

    isDestroyed() {
      return this.destroyed;
    }

    destroy() {
      this.destroyed = true;
    }
  }

  const rootTransform = zFrame([100, 200, 300]);
  const translation = new Cartesian3(100, 200, 300);
  const worldPoints = [];
  const fetchURLs = [];
  const data = flatten(points).buffer;
  const context = {
    Cesium: {
      Cartesian2: class Cartesian2 {
        constructor(x, y) { this.x = x; this.y = y; }
      },
      Cartesian3,
      Matrix4,
      SceneTransforms: {
        worldToWindowCoordinates(_scene, point) {
          worldPoints.push(Cartesian3.clone(point));
          return { x: point.x, y: point.y };
        },
      },
      ScreenSpaceEventHandler,
      ScreenSpaceEventType: { LEFT_CLICK: 'left-click' },
    },
    document,
    location: { origin: 'https://photo-measure.test' },
    URL,
    fetch: async url => {
      const text = String(url);
      fetchURLs.push(text);
      const rows = text.endsWith('/stereo.bin') ? stereo :
        text.endsWith('/stereo-detail.bin') ? detail :
        text.endsWith('/stereo-wide.bin') ? wide?.rows : null;
      if (rows) {
        const buffer = new Float32Array(rows.flat()).buffer;
        return { ok: true, headers: { get: () => String(buffer.byteLength) }, arrayBuffer: async () => buffer };
      }
      if (!text.endsWith('/measure.bin')) {
        throw new Error(`unexpected non-photo measurement read: ${text}`);
      }
      return {
        ok: true,
        headers: { get: name => name.toLowerCase() === 'content-length' ? String(data.byteLength) : null },
        arrayBuffer: async () => data,
      };
    },
  };
  // Frozen builds put scripts/ next to the viewer module.
  const modulePath = path.basename(__dirname) === 'scripts' ?
    path.join(__dirname, '../viewer-measure.js') : path.join(__dirname, '../../web/viewer-measure.js');
  let source = fs.readFileSync(modulePath, 'utf8')
    .replace("import { pickSemanticFromBuffer } from './semantic-logic.js';", 'const pickSemanticFromBuffer = () => null;')
    .replace(/\bexport function /g, 'function ') +
    '\nglobalThis.__installMeasure = installMeasure;';
  if (exposeVisibility) {
    // Expose the production closures only in this VM, without a public test API.
    source = source.replace('return controller;',
      'globalThis.__visibility = { depthEvidence, resolveVisibility }; return controller;');
  }
  vm.runInNewContext(source, context, { filename: 'viewer-measure.js' });

  const scene = {
    drawingBufferWidth: 1000,
    drawingBufferHeight: 1000,
    pickPositionSupported: true,
    postRender: { addEventListener() {}, removeEventListener() {} },
    requestRender() {},
    camera: {
      frustum: { fovy: Math.PI / 3 },
      // The root frame rotates local +Y to world -X and local +X to world +Y.
      upWC: new Cartesian3(-1, 0, 0),
      rightWC: new Cartesian3(0, 1, 0),
      getPickRay(pixel) {
        // Encode local X in the click while keeping the local ray in the XZ
        // plane.  The ray origin is the transformed local camera origin.
        const slope = (pixel.x - 500.5) / 5000;
        const localDirection = Cartesian3.normalize(new Cartesian3(slope, 0, 1));
        const direction = Matrix4.multiplyByPointAsVector(rootTransform, localDirection);
        return { origin: Cartesian3.clone(translation), direction };
      },
    },
  };
  const viewer = { isDestroyed: () => false };
  const tileset = {
    asset: stereo || wide ? { extras: { stereoPoints: stereo?.length, detailPoints: detail?.length,
      widePoints: wide?.count ?? wide?.rows?.length, wideSpacing: wide?.spacing } } : {},
    gaussianSplatPrimitive,
    root: { transform: rootTransform, computedTransform: rootTransform },
    boundingSphere: { radius: 20 },
    tilesLoaded: true,
    maximumScreenSpaceError: 16,
    dynamicScreenSpaceError: true,
    foveatedScreenSpaceError: true,
  };
  const controller = context.__installMeasure({
    viewer,
    scene,
    tileset,
    canvas: elements.get('viewport'),
    gaussian: true,
    tilesetURL: 'https://photo-measure.test/model/tileset.json',
    metersEnabled: true,
  });

  return {
    controller,
    visibility: context.__visibility,
    button: elements.get('measure'),
    status: elements.get('measure-status'),
    value: elements.get('measure-value'),
    worldPoints,
    fetchURLs,
    click(position) {
      currentHandler.action({ position: { x: position, y: 500 } });
    },
  };
}

async function activate(harness) {
  harness.controller.setReady(true);
  harness.button.dispatch('click');
  await new Promise(resolve => setImmediate(resolve));
}

test('photo measurement selects the supported foreground layer over a second surface', async () => {
  const points = [
    ...makePlane(5),
    ...makePlane(10),
    [0, 0, 4.2], // isolated foreground outlier must not become a surface
  ];
  const harness = createHarness(points);
  await activate(harness);
  harness.click(500);

  assert.equal(harness.fetchURLs.length, 1);
  assert.match(harness.fetchURLs[0], /\/measure\.bin$/);
  assert.equal(harness.worldPoints.length, 1);
  assert.ok(Math.abs(harness.worldPoints[0].x - 100) < 0.02);
  assert.ok(Math.abs(harness.worldPoints[0].y - 200) < 0.02);
  assert.ok(Math.abs(harness.worldPoints[0].z - 305) < 0.03,
    `picked ${JSON.stringify(harness.worldPoints[0])}, expected foreground z=305`);
  harness.controller.destroy();
});

test('photo measurement applies the root world transform and reports transformed distance', async () => {
  const harness = createHarness(makePlane(5));
  await activate(harness);
  harness.click(500);
  const first = harness.worldPoints.at(-1);
  harness.click(590); // local x≈0.09 at z=5, rotated into world +Y
  const second = harness.worldPoints.at(-1);

  assert.ok(Math.abs(first.x - 100) < 0.02);
  assert.ok(Math.abs(first.y - 200) < 0.02);
  assert.ok(Math.abs(first.z - 305) < 0.03);
  assert.ok(second.y > first.y + 0.03,
    `root rotation was not applied: first=${JSON.stringify(first)} second=${JSON.stringify(second)}`);
  const measured = Number(harness.value.dataset.meters);
  assert.ok(Number.isFinite(measured));
  assert.ok(Math.abs(measured - Cartesian3.distance(first, second)) < 0.02);
  harness.controller.destroy();
});

test('unsupported blank photo area is rejected instead of reading a mesh sidecar', async () => {
  const harness = createHarness(makePlane(5));
  await activate(harness);
  harness.click(5000);

  assert.equal(harness.worldPoints.length, 0);
  assert.match(harness.status.textContent, /照片支持不足/);
  assert.deepEqual(harness.fetchURLs.map(url => url.split('/').at(-1)), ['measure.bin']);
  harness.controller.destroy();
});

function splatsAt(depths, opacities) {
  // Cesium recentres the render buffer two metres above the photo frame.
  return {
    _rootTransform: zFrame([100, 200, 302]),
    _positions: flatten(depths.map(d => [0, 0, d - 2])),
    _scales: flatten(depths.map(() => [.06, .06, .01])),
    _rotations: new Float32Array(depths.flatMap(() => [0, 0, 0, 1])),
    _colors: new Uint8Array(opacities.flatMap(alpha => [100, 100, 100, alpha])),
  };
}

test('the recentered photo layer blocks a background plane behind a roof', async () => {
  const layer = splatsAt([5, 5.01, 5.02], [245, 245, 245]);
  const harness = createHarness(makePlane(10), layer);
  await activate(harness);
  harness.click(500);
  assert.equal(harness.worldPoints.length, 0);
  const both = createHarness([...makePlane(5), ...makePlane(10)], layer);
  await activate(both);
  both.click(500);
  assert.ok(Math.abs(both.worldPoints[0].z - 305) < .02);
  harness.controller.destroy();
  both.controller.destroy();
});

test('translucent foreground prevents an unsupported snap to distant ground', async () => {
  const layer = splatsAt([5, 5.02, 10, 10.02], [45, 45, 245, 245]);
  const harness = createHarness(makePlane(10), layer);
  await activate(harness);
  harness.click(500);
  assert.equal(harness.worldPoints.length, 0);
  harness.controller.destroy();
});

test('stereo resolves an observed surface where the sparse track layer has a hole', async () => {
  const foreground = splatsAt([5, 5.01, 5.02], [240, 240, 240]);
  const stereo = makePlane(5).map(([x,y,z]) => [x,y,z + x*.35, 4, .012]);
  const harness = createHarness(makePlane(10), foreground, stereo);
  await activate(harness);
  harness.click(500);
  assert.deepEqual(harness.fetchURLs.map(url => url.split('/').at(-1)), ['measure.bin','stereo.bin']);
  assert.equal(harness.worldPoints.length, 1);
  assert.ok(Math.abs(harness.worldPoints[0].z - 305) < .01);
  harness.controller.destroy();
});

test('a hidden stereo plane cannot pass through a foreground roof', async () => {
  const foreground = splatsAt([5, 5.01, 5.02], [245, 245, 245]);
  const harness = createHarness(makePlane(10), foreground, makePlane(10).map(p => [...p, 7, .01]));
  await activate(harness);
  harness.click(500);
  assert.equal(harness.worldPoints.length, 0);
  harness.controller.destroy();
});

test('invalid stereo values fall back to original calibrated tracks', async () => {
  for (const invalid of [[0, 0, NaN, 3, 0], [0, 0, 3, 1, .01], [0, 0, 3, 5, -.1]]) {
    const harness = createHarness(makePlane(10), undefined, [invalid]);
    await activate(harness);
    harness.click(500);
    assert.ok(Math.abs(harness.worldPoints[0].z - 310) < .01);
    harness.controller.destroy();
  }
});

test('a gap in rendered splats must not snap through a measured foreground', async () => {
  const layer = splatsAt([10, 10.01, 10.02], [245, 245, 245]);
  const stereo = makePlane(5).map(p => [...p, 4, .01]);
  const harness = createHarness(makePlane(10), layer, stereo);
  await activate(harness);
  harness.click(500);
  assert.equal(harness.worldPoints.length, 0);
  assert.match(harness.status.textContent, /立体前景/);
  harness.controller.destroy();
});

test('a biased silhouette and a distinct opaque background remain ambiguous', async () => {
  const layer = splatsAt([5, 5.01, 10, 10.01], [170, 170, 245, 245]);
  const stereo = makePlane(5, .06).map(p => [...p, 4, .01]);
  for (let i = 0; i < 40; i++) {
    stereo.push([.13 + (i % 5) * .015, ((i % 8) - 4) * .02, 5, 3, .015]);
  }
  stereo.push([.01, .01, 10, 3, .01]);
  const harness = createHarness(makePlane(10), layer, stereo);
  await activate(harness);
  harness.click(500);
  assert.equal(harness.worldPoints.length, 0);
  assert.match(harness.status.textContent, /轮廓/);
  harness.controller.destroy();
});

test('stereo support labels describe both endpoints', async () => {
  const layer = splatsAt([5, 5.01, 5.02], [245, 245, 245]);
  const stereo = makePlane(5).map(p => [...p, 5, .01]);
  const harness = createHarness(makePlane(10), layer, stereo);
  await activate(harness);
  harness.click(500);
  harness.click(515);
  assert.match(harness.status.textContent, /多视图强 .*多视图强/);
  harness.controller.destroy();
});

test('a coherent thin foreground takes precedence over a strong stereo background', async () => {
  const depths = [...Array.from({length: 10}, (_,i) => 5 + .003 * i), 10, 10.02];
  const front = splatsAt(depths, [...Array(10).fill(10), 240, 240]);
  const harness = createHarness(makePlane(10), front, makePlane(10).map(p => [...p, 6, .01]));
  await activate(harness);
  harness.click(500);
  assert.equal(harness.worldPoints.length, 1);
  assert.ok(Math.abs(harness.worldPoints[0].z - 305.014) < .02);
  harness.controller.destroy();
});

test('a narrow patch requires a local ring of calibrated support', async () => {
  const small = Array.from({length: 6}, (_, i) => {
    const angle = Math.PI * i / 3;
    return [.035 * Math.cos(angle), .035 * Math.sin(angle), 5, 3, .035];
  });
  const front = splatsAt(Array(12).fill(5), Array(12).fill(16));
  const harness = createHarness(makePlane(10), front, small);
  await activate(harness);
  harness.click(500);
  assert.equal(harness.worldPoints.length, 1);
  assert.ok(Math.abs(harness.worldPoints[0].z - 305) < .02);
  harness.controller.destroy();
});

test('a well sampled foreground stays in front of a denser plane', async () => {
  const front = makePlane(5, .055);
  const back = [...makePlane(10, .12), ...makePlane(10, .08), ...makePlane(10, .06)];
  const layer = splatsAt([5, 5.01, 5.02, 10, 10.01, 10.02], [130, 140, 160, 235, 240, 245]);
  const harness = createHarness(back, layer, [...front, ...back].map(p => [...p, 5, .015]));
  await activate(harness);
  harness.click(500);
  assert.equal(harness.worldPoints.length, 1);
  assert.ok(Math.abs(harness.worldPoints[0].z - 305) < .01);
  harness.controller.destroy();
});

test('short unsupported optical fringe is labelled when a calibrated wall is picked', async () => {
  const wall = [...makePlane(8, .07), ...makePlane(8, .12)];
  const layer = splatsAt([7.25, 7.27, 7.29, 8, 8.02, 8.03], [120, 125, 120, 235, 240, 245]);
  const harness = createHarness(wall, layer, wall.map(p => [...p, 6, .02]));
  await activate(harness);
  harness.click(500);
  assert.equal(harness.worldPoints.length, 1);
  assert.ok(Math.abs(harness.worldPoints[0].z - 308) < .01);
  harness.click(504);
  assert.match(harness.status.textContent, /换角度复核/);
  harness.controller.destroy();
});

test('a second depth estimate can fill a hole without replacing a valid pick', async () => {
  const wall = makePlane(5).map(p => [...p, 5, .02]);
  const gap = makePlane(5).map(([x, y, z]) => [x + 3, y, z, 5, .02]);
  const other = makePlane(8).map(p => [...p, 5, .02]);
  const layer = splatsAt([5, 5.01, 5.02], [245, 245, 245]);
  for (const [first, second] of [[gap, wall], [wall, other]]) {
    const h = createHarness(makePlane(10), layer, first, second);
    await activate(h);
    h.click(500);
    assert.equal(h.worldPoints.length, 1);
    assert.ok(Math.abs(h.worldPoints[0].z - 305) < .01);
    assert.deepEqual(h.fetchURLs.map(u => u.split('/').at(-1)),
      ['measure.bin', 'stereo.bin', 'stereo-detail.bin']);
    h.controller.destroy();
  }
});

test('fine stereo cannot pierce an explicitly occluding measured foreground', async () => {
  const foreground = makePlane(5).map(p => [...p, 5, .02]);
  const behind = makePlane(10).map(p => [...p, 6, .02]);
  const layer = splatsAt([10, 10.01, 10.02], [245, 245, 245]);
  const h = createHarness(makePlane(10), layer, foreground, behind);
  await activate(h);
  h.click(500);
  assert.equal(h.worldPoints.length, 0);
  assert.match(h.status.textContent, /立体前景/);
  h.controller.destroy();
});

// The three passes reconstruct the same photographs. Repeated samples do not add independent votes.
function wideCloud(depth, pairs = 5, scatter = .01) {
  return makePlane(depth, .07).map(p => [...p, pairs, scatter]);
}

async function widePick({ rows, spacing = .04, count, layer = splatsAt([5, 5.01, 5.02], [245, 245, 245]),
  tracks = makePlane(10), main = wideCloud(10), detail } = {}) {
  const h = createHarness(tracks, layer, main, detail, { rows, count, spacing });
  try {
    await activate(h);
    h.click(500);
    return {
      depth: h.worldPoints.length ? h.worldPoints[0].z - 300 : null,
      files: h.fetchURLs.map(url => url.split('/').at(-1)),
      text: h.status.textContent,
    };
  } finally {
    h.controller.destroy();
  }
}

test('wide stereo restores an observed sloping foreground in a hole without a background snap', async () => {
  const gap = [[3, 0, 5, 4, .01]];
  const near = wideCloud(5, 17).map(([x, y, z, n, s]) => [x, y, z + .3 * x, n, s]);
  const background = wideCloud(10, 12);
  const before = await widePick({ main: gap, detail: gap });
  assert.equal(before.depth, null);
  assert.deepEqual(before.files, ['measure.bin', 'stereo.bin', 'stereo-detail.bin']);
  for (const rows of [[...near, ...background], [...background, ...near]]) {
    const after = await widePick({ main: gap, detail: gap, rows });
    assert.deepEqual(after.files, [...before.files, 'stereo-wide.bin']);
    assert.ok(Math.abs(after.depth - 5) < .01);
  }
});

test('independent wide stereo is available when ordinary rectification failed', async () => {
  const pick = await widePick({main: null, rows: wideCloud(5, 17)});
  assert.deepEqual(pick.files, ['measure.bin', 'stereo-wide.bin']);
  assert.ok(Math.abs(pick.depth - 5) < .01);
});

test('a trusted front layer survives a competing wide estimate and invalid optional files', async () => {
  const main = wideCloud(5);
  for (const extra of [{ rows: wideCloud(10, 14) }, { count: 3 }, { rows: [[0, 0, 3, 3, NaN]] }]) {
    const pick = await widePick({ main, ...extra });
    assert.ok(Math.abs(pick.depth - 5) < .01);
  }
});

test('wide samples cannot borrow votes from two rectifications of the same photographs', async () => {
  const patch = wideCloud(5).filter(([x, y]) => Math.abs(x) === .035 && Math.abs(y) === .035);
  assert.equal(patch.length, 4);
  const pick = await widePick({ main: patch, detail: patch, rows: patch });
  assert.deepEqual(pick.files, ['measure.bin', 'stereo.bin', 'stereo-detail.bin', 'stereo-wide.bin']);
  assert.equal(pick.depth, null);
});

test('sparse, coincident, one-sided or high-scatter wide samples cannot define a surface', async () => {
  const near = wideCloud(5, 12);
  for (const rows of [near.slice(0, 2), Array(6).fill([0, 0, 5, 12, .01]),
    near.filter(([x]) => x > 0), wideCloud(5, 12, .16)]) {
    const pick = await widePick({ main: [[3, 0, 5, 4, .01]], rows });
    assert.equal(pick.depth, null);
  }
});

test('wide stereo cannot infer a surface without optical support or skip a weak measured front layer', async () => {
  const gap = { main: [[3, 0, 5, 4, .01]], tracks: [[1, 0, 3]] };
  const weak = wideCloud(5).filter(([x, y]) => Math.abs(x) === .035 && Math.abs(y) === .035);
  const back = splatsAt([10, 10.01, 10.02], [245, 245, 245]);
  const far = wideCloud(10, 12);
  assert.equal((await widePick({ ...gap, layer: null, rows: wideCloud(5) })).depth, null);
  assert.equal((await widePick({ ...gap, layer: back, rows: [...weak, ...far] })).depth, null);
  assert.equal((await widePick({ layer: back, main: wideCloud(5), rows: far })).depth, null);
  assert.equal((await widePick({ ...gap, rows: far })).depth, null);
});

test('a translucent foreground blocks a newly proposed wide background', async () => {
  const layer = splatsAt([5, 5.02, 10, 10.02], [45, 45, 245, 245]);
  const gap = { layer, main: [[3, 0, 5, 4, .01]] };
  for (const rows of [undefined, wideCloud(10, 12)]) {
    const pick = await widePick({ ...gap, rows });
    assert.equal(pick.depth, null);
    assert.match(pick.text, /前景遮挡/);
  }
});

test('wide metadata and payload failures cannot unlock unsupported measurements', async () => {
  const rows = wideCloud(5, 12);
  for (const count of [0, -1, 4.5, 1450001]) {
    const pick = await widePick({ rows, count });
    assert.equal(pick.depth, null);
    assert.deepEqual(pick.files, ['measure.bin', 'stereo.bin']);
  }
  for (const spacing of [null, 0, -1, '0.05', NaN, Infinity]) {
    assert.equal((await widePick({ rows, spacing })).depth, null);
  }
  for (const count of [rows.length - 1, rows.length + 1]) {
    assert.equal((await widePick({ rows, count })).depth, null);
  }
  for (const invalid of [[0, 0, NaN, 3, 0], [0, 0, 5, 1, 0], [0, 0, 5, 2.5, 0],
    [0, 0, 5, 18, .01], [0, 0, 5, 4, -.01], [0, 0, 5, 4, Infinity]]) {
    assert.equal((await widePick({ rows: [...rows, invalid] })).depth, null);
  }
});

test('a point on the ray has no azimuth and cannot close one-sided angular support', async () => {
  const main = [[3, 0, 5, 4, .01]];
  for (const side of [(x, y) => x, (x, y) => -x, (x, y) => y, (x, y) => -y]) {
    const rows = wideCloud(5, 12).filter(([x, y]) => side(x, y) > 0 || (x === 0 && y === 0));
    assert.equal((await widePick({ main, rows })).depth, null);
  }
});

// Keep the click column empty. Both a continuous ramp and two adjacent
// half-planes exhibit a depth change across that same unsampled column.
const wideGap = { main: [[3, 0, 5, 4, .01]], tracks: [[1, 0, 3]], spacing: .066 };
const widePatch = dz => makePlane(5, .14).filter(([x]) => x !== 0)
  .map(([x, y, z]) => [x, y, z + dz(x, y), 8, .01]);

test('two unsupported half-planes cannot create a fictitious wide intersection at a step', async () => {
  const step = widePatch(x => x < 0 ? 0 : .18);
  for (const rows of [step.filter(([x]) => x < 0), step.filter(([x]) => x > 0), step, [...step].reverse()]) {
    const pick = await widePick({ ...wideGap, rows });
    assert.deepEqual(pick.files, ['measure.bin', 'stereo.bin', 'stereo-wide.bin']);
    assert.equal(pick.depth, null);
  }
});

test('continuous oblique wide planes retain their true intersection in either sample order', async () => {
  for (const slope of [(x, y) => .65 * x - .2 * y, x => 1.2 * x]) {
    const ramp = widePatch(slope);
    for (const rows of [ramp, [...ramp].reverse()]) {
      const pick = await widePick({ ...wideGap, rows });
      assert.ok(Math.abs(pick.depth - 5) < .01);
    }
  }
});

test('a thin optical sheet rejects wide planes on either side but permits a common translation', async () => {
  for (const shift of [-.35, .35]) {
    const rows = widePatch(() => shift);
    assert.equal((await widePick({ ...wideGap, rows })).depth, null);
    const z = 5 + shift;
    const layer = splatsAt([z, z + .01, z + .02], [245, 245, 245]);
    assert.ok(Math.abs((await widePick({ ...wideGap, rows, layer })).depth - z) < .01);
  }
});

function visibilityAPI(t) {
  const h = createHarness([], null, null, null, null, true);
  t.after(() => h.controller.destroy());
  assert.ok(h.visibility);
  return h.visibility;
}

// A 100 px focal length and 1 m baseline give 20 px of disparity at 5 m.
const visibilityRay = { origin: { x: 0, y: 0, z: 0 }, direction: { x: 0, y: 0, z: 1 } };
function disparityMap(pair, disparity, overrides = {}) {
  return { pair, center: [0, 0, 0], rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    f: 100, baseline: 1, cx: 0, cy: 0, width: 1, height: 1, step: 1,
    values: Uint16Array.of(Math.round(disparity * 32)), ...overrides };
}

test('disparity sampling uses the rectified camera frame, stride and row-major cell', t => {
  const { depthEvidence } = visibilityAPI(t);
  // The hit is 4 m down the camera axis and projects to cell (2, 1).
  const camera = disparityMap([1, 2], 0, { center: [-4, -.04, 5.12],
    rotation: [[0, 0, -1], [0, 1, 0], [1, 0, 0]], cx: .6, cy: .6, step: 2, width: 3, height: 2,
    values: Uint16Array.of(0, 0, 0, 0, 0, 25 * 32) });
  const maps = [camera, disparityMap([3, 4], 0), disparityMap([5, 6], 20, { cx: -1 }),
    disparityMap([7, 8], 10, { center: [0, 0, 6] })];
  assert.deepEqual({ ...depthEvidence(visibilityRay, 5, maps) }, { pos: 1, neg: 0 });
});

test('a nearer occluder is neutral and only a farther observation can contradict a hit', t => {
  const { depthEvidence } = visibilityAPI(t);
  for (const [disparity, pos, neg] of [[20.75, 1, 0], [19.25, 1, 0], [19, 0, 0],
    [18.5, 0, 0], [18.5 - 1 / 32, 0, 1], [30, 0, 0]]) {
    const result = depthEvidence(visibilityRay, 5, [disparityMap([1, 2], disparity)]);
    assert.deepEqual({ ...result }, { pos, neg }, 'disparity ' + disparity);
  }
});

test('support and free-space votes each require disjoint camera pairs in either order', t => {
  const { depthEvidence } = visibilityAPI(t);
  const maps = [disparityMap([1, 2], 20), disparityMap([2, 1], 20), disparityMap([2, 3], 20.5),
    disparityMap([1, 4], 20.5), disparityMap([5, 6], 20), disparityMap([7, 8], 10),
    disparityMap([8, 7], 10), disparityMap([9, 7], 10)];
  for (const order of [maps, [...maps].reverse()]) {
    assert.deepEqual({ ...depthEvidence(visibilityRay, 5, order) }, { pos: 2, neg: 1 });
  }
});

const frontPlane = { depth: 5, inc: .87, rms: .04 };
const frontTrace = [{ d: 5, weight: .8 }, { d: 10, weight: .9 }];
const frontMaps = [disparityMap([1, 2], 20), disparityMap([3, 4], 20)];

test('a visible foreground with independent stereo support can replace a weaker rear hit', t => {
  const { resolveVisibility } = visibilityAPI(t);
  const pick = resolveVisibility(visibilityRay, 10, [frontPlane], frontTrace, 1000, frontMaps);
  assert.equal(pick.depth, 5);
  assert.equal(pick.plane, frontPlane);
  const { original, selected } = pick;
  assert.deepEqual([original.pos, original.neg, selected.pos, selected.neg], [0, 0, 2, 0]);
  assert.ok(Math.abs(original.alpha - .18) < 1e-12);
  assert.ok(Math.abs(original.score - .09) < 1e-12);
  assert.ok(Math.abs(selected.score - .6) < 1e-12);
});

test('a widely observed background cannot occlude a measured foreground', t => {
  const { resolveVisibility } = visibilityAPI(t);
  const rear = {depth: 10, inc: .8, rms: .03};
  const maps = [...frontMaps, ...[[5, 6], [7, 8], [9, 10]].map(pair => disparityMap(pair, 10))];
  const trace = [{d: 5, weight: .3}, {d: 10, weight: .97}];
  assert.equal(resolveVisibility(visibilityRay, 5, [rear], trace, 1000, maps), null);
});

test('occlusion requires a local majority after transmission and a fitted foreground', t => {
  const { resolveVisibility } = visibilityAPI(t);
  // The nearer sheet itself has high opacity but only 45% reaches the eye.
  const trace = [{d: 2, weight: .4}, {d: 5, weight: .75}, {d: 10, weight: .9}];
  assert.equal(resolveVisibility(visibilityRay, 10, [frontPlane], trace, 1000, frontMaps), null);
  const pick = resolveVisibility(visibilityRay, 10, [frontPlane], frontTrace, 1000, frontMaps);
  assert.ok(Math.abs(pick.selected.absorbed - .8) < 1e-12);
});

test('repeated cameras or an additional free-space contradiction prevent a layer switch', t => {
  const { resolveVisibility } = visibilityAPI(t);
  for (const maps of [[frontMaps[0], disparityMap([2, 3], 20), disparityMap([2, 1], 20)],
    [...frontMaps, disparityMap([5, 6], 20), disparityMap([7, 8], 10)]]) {
    assert.equal(resolveVisibility(visibilityRay, 10, [frontPlane], frontTrace, 1000, maps), null);
  }
});

test('visibility cannot recover a missing hit, perturb a nearby hit or consume an invalid trace', t => {
  const { resolveVisibility } = visibilityAPI(t);
  for (const depth of [null, undefined, NaN, 0, -1, 5.4]) {
    assert.equal(resolveVisibility(visibilityRay, depth, [frontPlane], frontTrace, 1000, frontMaps), null);
  }
  for (const trace of [[], [...frontTrace].reverse(), [{ d: 5, weight: 1.1 }]]) {
    assert.equal(resolveVisibility(visibilityRay, 10, [frontPlane], trace, 1000, frontMaps), null);
  }
  assert.equal(resolveVisibility(visibilityRay, 10, [frontPlane], frontTrace, 1000, []), null);
});
