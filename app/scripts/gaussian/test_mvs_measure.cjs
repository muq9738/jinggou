'use strict';

const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

// Production loader, click handler and picker with a rigid root frame. This
// test harness also accepts measured local-space rays for offline replay.
class Cartesian3 {
  constructor(x, y, z) { Object.assign(this, {x, y, z}); }
  static magnitudeSquared(p) { return p.x**2 + p.y**2 + p.z**2; }
  static normalize(p, out) {
    const len = Math.sqrt(this.magnitudeSquared(p));
    return Object.assign(out, {x: p.x/len, y: p.y/len, z: p.z/len});
  }
  static distance(a, b) { return Math.hypot(a.x-b.x, a.y-b.y, a.z-b.z); }
}

class Matrix4 {
  static inverseTransformation() { return {inverse: true}; }
  static multiplyByPoint(m, {x,y,z}, out) {
    return Object.assign(out, m.inverse ? {x: y-200, y: 100-x, z: z-300} : {x: 100-y, y: 200+x, z: 300+z});
  }
  static multiplyByPointAsVector(m, {x,y,z}, out) {
    return Object.assign(out, m.inverse ? {x:y, y:-x, z} : {x:-y, y:x, z});
  }
}

async function createMvsHarness(input, options = {}) {
  const buffer = input.byteOffset || input.buffer.byteLength !== input.byteLength
    ? input.buffer.slice(input.byteOffset, input.byteOffset + input.byteLength) : input.buffer;
  const spec = 'spec' in options ? options.spec : {version:1, count: buffer.byteLength/36};
  const root = {};
  const elements = new Map();
  const element = name => {
    if (!elements.has(name)) {
      elements.set(name, {
        textContent: '', style: {}, dataset: {}, clientWidth: 1000, clientHeight: 1000,
        classList: {toggle() {}}, setAttribute() {}, removeAttribute() {}, querySelector: element,
        addEventListener(name, fn) { this[name] = fn; }, removeEventListener(name) { delete this[name]; },
      });
    }
    return elements.get(name);
  };
  const requests = [], notices = [];
  let click, ray;
  const scene = {
    camera: {getPickRay: () => ray, frustum: {fovy: options.fovy ?? Math.PI/3}},
    drawingBufferWidth: 1000, drawingBufferHeight: options.height ?? 1000,
    postRender: {addEventListener() {}, removeEventListener() {}}, requestRender() {},
    pickPosition() { throw Error('Unexpected mesh fallback'); },
  };
  const context = {
    Cesium: {
      Cartesian3, Matrix4,
      Cartesian2: class { constructor(x,y) { this.x=x; this.y=y; } },
      SceneTransforms: {worldToWindowCoordinates: () => ({x:20,y:20})},
      ScreenSpaceEventType: {LEFT_CLICK: 0},
      ScreenSpaceEventHandler: class {
        setInputAction(f) { click = f; }
        destroy() { click = null; }
        isDestroyed() { return !click; }
      },
    },
    document: {querySelector: element}, location: {origin: 'https://test.invalid'}, URL,
    fetch: async (url, init) => {
      requests.push({url, headers: init.headers});
      if (!url.endsWith('/surface.bin')) throw Error('Unexpected legacy data request');
      return {ok: !options.missing, headers: {get: () => String(buffer.byteLength)}, arrayBuffer: async () => buffer};
    },
    Math, Number, Float32Array, Int32Array, ArrayBuffer,
  };
  const source = fs.readFileSync(path.join(__dirname, '../../web/viewer-measure.js'), 'utf8')
    .replace("import { pickSemanticFromBuffer } from './semantic-logic.js';", 'const pickSemanticFromBuffer = () => null;')
    .replace(/\bexport function /g, 'function ')
    .replace('return controller;', 'globalThis.probe = {ensureGaussianPoints,pickGaussian}; return controller;');
  vm.runInNewContext(source, context, {filename: 'viewer-measure.js'});
  const controller = context.installMeasure({
    viewer:{isDestroyed: () => false}, scene, canvas:element('#viewport'),
    tileset:{
      asset:{extras:{mvsSurface:spec, stereoPoints:10}},
      get gaussianSplatPrimitive() { throw Error('Unexpected Gaussian fallback'); },
      root:{computedTransform:root}, tilesLoaded:true,
    },
    gaussian:options.gaussian ?? true,
    metersEnabled:options.metric ?? true,
    tilesetURL:'models/tileset.json', authHeaders:{'X-Session':'test'},
    notify: message => notices.push(message),
  });
  controller.setReady(true);
  element('#measure').click();
  await new Promise(resolve => setImmediate(resolve));

  const position = {x:500,y:500};
  function setRay(origin, direction, overrides={}) {
    scene.drawingBufferHeight = overrides.height ?? options.height ?? 1000;
    scene.camera.frustum.fovy = overrides.fovy ?? options.fovy ?? Math.PI/3;
    ray = {
      origin:Matrix4.multiplyByPoint(root,new Cartesian3(...origin),{}),
      direction:Matrix4.multiplyByPointAsVector(root,new Cartesian3(...direction),{}),
    };
  }
  return {
    requests, notices, element, destroy: () => controller.destroy(),
    pick(origin,direction,diagnostic={},overrides) {
      setRay(origin,direction,overrides);
      const p = context.probe.pickGaussian(position,diagnostic);
      if (!p) return null;
      const {x,y,z} = Matrix4.multiplyByPoint({inverse:true},p,{});
      return [x,y,z];
    },
    click(origin,direction) {
      setRay(origin,direction);
      click({position});
    },
  };
}

module.exports = {createMvsHarness};

if (require.main === module) {
  const test = require('node:test');
  const assert = require('node:assert/strict');
  const zero = [0,0,0], forward = [0,0,1];
  const surface = rows => new Float32Array(rows.flat());
  function plane(z, slope=0) {
    const rows = [], c = 1 / Math.hypot(1,slope);
    for (let x=-4; x<=4; x++) for (let y=-4; y<=4; y++) {
      rows.push([x*.03,y*.03,z+slope*x*.03,-slope*c,0,c,.055,5,.008]);
    }
    return rows;
  }
  // Deterministic scatter with an exactly known axial RMS about the ray, so
  // the same sheet can be built at any thickness across its own normal. The
  // row RMS is the per point measurement noise reported in surface.bin.
  function bumpy(z, slope, rms, noise) {
    const base = [], c = 1 / Math.hypot(1,slope);
    let mass = 0;
    for (let x=-4; x<=4; x++) for (let y=-4; y<=4; y++) {
      const k = (x+4)*9+(y+4)*7;
      const v = Math.sin(k*2.399)+Math.sin(k*.791+1.3)+Math.sin(k*4.117+2.7);
      base.push([x,y,v]);
      mass += v*v;
    }
    const scale = rms*Math.sqrt(base.length/mass);
    return base.map(([x,y,v]) =>
      [x*.03,y*.03,z+slope*x*.03+v*scale,-slope*c,0,c,.055,5,noise]);
  }

  test('front slanted discs, rigid model transform and metric distance use no visual fallback', async t => {
    const h = await createMvsHarness(surface([...plane(10),...plane(5,.75)]));
    t.after(h.destroy);
    const diagnostic = {};
    const p = h.pick(zero,[.06,0,5.045],diagnostic);
    assert.ok(p && Math.hypot(p[0]-.06,p[1],p[2]-5.045) < 1e-5);
    assert.equal(diagnostic.fit.views,5);
    assert.ok(diagnostic.fit.neighbours >= 3);
    assert.equal(h.element('#measure-source').textContent,'多视角稠密表面');
    h.click(zero,forward);
    h.click(zero,[.06,0,5.045]);
    assert.ok(Math.abs(Number(h.element('#measure-value').dataset.meters)-.075) < 1e-5);
    assert.match(h.element('#measure-status').textContent,/5 个视角/);
    assert.deepEqual(h.requests,[{url:'https://test.invalid/models/surface.bin',headers:{'X-Session':'test'}}]);
  });

  test('unsupported front hit, grazing surface, unresolved layers and foreground holes block distance', async t => {
    for (const [rows,reason] of [
      [[[0,0,4,0,0,1,.04,3,.01]],/环绕/],
      [plane(4).filter(([x]) => x>=0),/环绕/],
      [plane(4,10),/角度/],
      [plane(4).map(r => [...r.slice(0,8),.5]),/精度/],
      [[...plane(4.1),...plane(4)],/冲突/],
      [plane(4).filter(([x,y]) => Math.hypot(x,y)>.06),/缺口/],
      [[[.005,0,4,0,0,1,.004,3,.01],[0,.005,4,0,0,1,.004,3,.01]],/遮挡/],
    ]) {
      const h = await createMvsHarness(surface([...rows,...plane(10)]));
      t.after(h.destroy);
      const d = {};
      assert.equal(h.pick(zero,forward,d),null);
      assert.match(d.reason,reason);
    }
  });

  test('a solid ridge or wall corner measured at full depth is a complete ring', async t => {
    // Two facets meeting at 90 degrees: the click side is a half plane, so the
    // plane fit alone looks one sided even though the corner is solid.
    const c = 1 / Math.hypot(1,1), ridge = [];
    for (let x=-4; x<=4; x++) for (let y=-4; y<=4; y++) {
      const side = x <= 0 ? -c : c;
      ridge.push([x*.03,y*.03,5-Math.abs(x)*.03,side,0,c,.055,5,.008]);
    }
    const h = await createMvsHarness(surface([...ridge,...plane(10)]));
    t.after(h.destroy);
    const diagnostic = {};
    const p = h.pick(zero,forward,diagnostic);
    assert.ok(p && Math.abs(p[2]-5) < .02);
    assert.equal(diagnostic.method,'多视角稠密表面');
    // A floating sheet cut along the ray stays one sided and is refused.
    const side = await createMvsHarness(surface([
      ...ridge.filter(([x]) => x>=0),...plane(10)]));
    t.after(side.destroy);
    const d = {};
    assert.equal(side.pick(zero,forward,d),null);
    assert.match(d.reason,/环绕/);
  });

  test('a sloped roof is judged by its normal thickness, not by the ray spread', async t => {
    const slope = 2.5, n = Math.hypot(1,slope), c = 1/n;
    // Deterministic scatter with an exactly known axial RMS, so the same roof
    // can be built as a thin sheet and as a genuinely thick layer.
    function roof(rms) {
      const rows = [], base = [];
      let mass = 0;
      for (let x=-4; x<=4; x++) for (let y=-4; y<=4; y++) {
        const k = (x+4)*9+(y+4)*7;
        const v = Math.sin(k*2.399)+Math.sin(k*.791+1.3)+Math.sin(k*4.117+2.7);
        base.push([x,y,v]);
        mass += v*v;
      }
      const scale = rms*Math.sqrt(base.length/mass);
      for (const [x,y,v] of base) {
        rows.push([x*.03,y*.03,5+slope*x*.03+v*scale,-slope*c,0,c,.055,5,.05]);
      }
      return rows;
    }
    // 9.4 cm of axial spread is only 3.5 cm across the roof normal.
    const thin = await createMvsHarness(surface([...roof(.094),...plane(20)]));
    t.after(thin.destroy);
    const d = {};
    const p = thin.pick(zero,forward,d);
    assert.ok(p && Math.abs(p[2]-5) < .03);
    assert.ok(d.fit.planeRms > .08,`axial RMS ${d.fit.planeRms}`);
    // The same spread is 6.5 cm across the normal, which is a thick layer.
    const thick = await createMvsHarness(surface([...roof(.175),...plane(20)]));
    t.after(thick.destroy);
    const t2 = {};
    assert.equal(thick.pick(zero,forward,t2),null);
    assert.match(t2.reason,/过厚/);
  });

  test('a near frontal sheet keeps its 7.5 cm allowance, an oblique one its normal one', async t => {
    // Head on (slope 0, normal scale 1): 6.5 cm of axial spread is 6.5 cm
    // across the normal, inside the 5.5-7.5 cm band a frontal sheet keeps.
    const micro = await createMvsHarness(surface([...bumpy(5,0,.08,.08),...plane(20)]));
    t.after(micro.destroy);
    const d = {};
    const p = micro.pick(zero,forward,d);
    assert.ok(p && Math.abs(p[2]-5) < .05,`${d.reason}`);
    assert.equal(d.method,'多视角稠密表面');
    assert.ok(d.fit.planeRms > .055 && d.fit.planeRms < .075,`axial RMS ${d.fit.planeRms}`);
    // The allowance is still a gate: 16 cm of axial spread is thick.
    const thick = await createMvsHarness(surface([...bumpy(5,0,.16,.14),...plane(20)]));
    t.after(thick.destroy);
    const t1 = {};
    assert.equal(thick.pick(zero,forward,t1),null);
    assert.match(t1.reason,/过厚/);
    // An oblique sheet is still judged across its normal: 10.8 cm of axial
    // spread is only 4 cm on a slope 2.5 roof.
    const oblique = await createMvsHarness(surface([...bumpy(5,2.5,.108,.05),...plane(20)]));
    t.after(oblique.destroy);
    const d2 = {};
    const p2 = oblique.pick(zero,forward,d2);
    assert.ok(p2 && Math.abs(p2[2]-5) < .05,`${d2.reason}`);
    assert.ok(d2.fit.planeRms > .1,`axial RMS ${d2.fit.planeRms}`);
  });

  test('only a cluster of reliable foreground points can veto a measured surface', async t => {
    // A disc whose centre misses the ray by a fifth of its radius: the ray
    // passes through it, but it is not the hit that starts the front sheet.
    const front = (z,...rest) => [[.005,0,z,0,0,1,rest[0] ?? .004,3,rest[1] ?? .01]];
    const measured = [
      front(4),
      front(4,.002),
      [...front(4,.004,.5),...front(4.1,.004,.5)],
    ];
    for (const rows of measured) {
      const h = await createMvsHarness(surface([...rows,...plane(10)]));
      t.after(h.destroy);
      const d = {};
      const p = h.pick(zero,forward,d);
      assert.ok(p && Math.abs(p[2]-10) < .02,`${d.reason}`);
    }
    // Two reliable foreground discs on the ray are a genuine occluder.
    const h = await createMvsHarness(surface([
      ...front(4),[.006,.004,4,0,0,1,.004,3,.01],...plane(10)]));
    t.after(h.destroy);
    const d = {};
    assert.equal(h.pick(zero,forward,d),null);
    assert.match(d.reason,/遮挡/);
  });

  test('an unsupported measurement cannot use mesh depth or old Gaussian data', async t => {
    const h = await createMvsHarness(surface(plane(5)), {gaussian:false});
    t.after(h.destroy);
    h.click(zero,[1,1,1]);
    assert.match(h.element('#measure-status').textContent,/没有稠密表面/);
    assert.equal(h.element('#measure-value').dataset.meters,undefined);
    assert.equal(h.requests.length,1);
  });

  test('a small sampling gap requires surrounding measured plane support', async t => {
    const ring = plane(5, .25).filter(([x,y]) => Math.hypot(x,y) > .06);
    const h = await createMvsHarness(surface(ring));
    t.after(h.destroy);
    const d = {};
    assert.ok(Math.abs(h.pick(zero,forward,d)[2] - 5) < 1e-5);
    assert.equal(d.fit.interpolated, true);
    assert.ok(d.fit.planeRms < 1e-5);
    const side = await createMvsHarness(surface(ring.filter(([x]) => x > 0)));
    t.after(side.destroy);
    assert.equal(side.pick(zero,forward,{}),null);
  });

  test('a very narrow foreground edge with a distant sheet must cover the pixel', async t => {
    const edge = plane(5).filter(([x]) => x>=0).map(([x,...rest]) => [x-.0001,...rest]);
    const h = await createMvsHarness(surface([...edge,...plane(10)]));
    t.after(h.destroy);
    const d = {};
    assert.equal(h.pick(zero,forward,d), null);
    assert.match(d.reason,/轮廓/);
  });

  test('metric navigation gate stays closed for unreferenced reconstructions', async t => {
    const h = await createMvsHarness(surface(plane(5)), {metric:false});
    t.after(h.destroy);
    assert.ok(h.element('#measure').disabled);
    assert.match(h.element('#measure-status').textContent,/地理尺度/);
    assert.equal(h.pick(zero,forward),null);
    assert.equal(h.requests.length,0);
  });

  test('corrupt metadata, truncated files, invalid rows and missing data fail closed', async t => {
    const valid = surface(plane(5));
    const cases = [
      [valid,{spec:null}], [valid,{spec:{version:2,count:81}}],
      [valid,{spec:{version:1,count:1500001}}], [valid,{spec:{version:1,count:0}}],
      [valid,{spec:{version:1,count:80}}], [valid,{spec:{version:1,count:82}}],
      [valid,{missing:true}],
    ];
    for (const [i,v] of [[0,NaN],[1,Infinity],[5,.5],[6,0],[6,Infinity],[7,2],[7,4.5],[8,-1],[8,NaN]]) {
      const a = valid.slice();
      a[i] = v;
      cases.push([a,{}]);
    }
    for (const [data,options] of cases) {
      const h = await createMvsHarness(data,options);
      t.after(h.destroy);
      assert.equal(h.notices.length,1);
      assert.match(h.element('#measure-status').textContent,/加载失败/);
      assert.equal(h.pick(zero,forward),null);
      assert.ok(h.requests.every(r => r.url.endsWith('/surface.bin')));
    }
  });

  test('spatial index handles varying radii, oblique rays, reverse normals and unordered points', async t => {
    const rows = plane(5,.25).map(r => [...r.slice(0,3),...r.slice(3,6).map(x => -x),...r.slice(6)]);
    for (let i=0; i<21000; i++) rows.push([2+i%100,3+i%11,i%40,0,0,1,.01,3,0]);
    const h = await createMvsHarness(surface(rows.reverse()));
    t.after(h.destroy);
    const result = h.pick([-2,-1,0],[2,1,5]);
    assert.ok(result && Math.hypot(result[0],result[1],result[2]-5)<1e-5);
    assert.equal(h.pick(zero,[0,0,0]),null);
  });
}
