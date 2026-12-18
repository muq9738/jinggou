'use strict';
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const context = { Cesium: {} };
const source = readFileSync(join(__dirname, '../../web/viewer-measure.js'), 'utf8')
  .replace("import { pickSemanticFromBuffer } from './semantic-logic.js';", 'const pickSemanticFromBuffer = () => null;')
  .replace(/\bexport function /g, 'function ');
vm.runInNewContext(source, context);

test('spatial filtering includes every exact hit on oblique rays and outlying splats', () => {
  const n = 30000;
  let seed = 173;
  function random() {
    seed = seed * 48271 % 2147483647;
    return seed / 2147483647;
  }
  for (const type of ['gaussian', 'stereo', 'track']) {
    const stride = type === 'stereo' ? 5 : 3;
    const points = new Float32Array(n * stride);
    const axes = type === 'gaussian' ? new Float32Array(n * 3) : null;
    for (let p = 0; p < n; p++) {
      points.set([random()*20 - 10, random()*25 - 12, random()*42 - 9], p * stride);
      if (axes) axes.set([.01, .03, p % 997 === 0 ? 10 : random() * .3], p * stride);
    }
    // Guarantee a real near-axis sample in each direction.
    const directions = [[0, 0, 1], [1, .01, -.3], [-1, .41, .6], [-.3, -.5, -.89]];
    directions.forEach(([a,b,c], p) => points.set([-1 + a, 1 + b, 3 + c], (p + 1) * stride));
    const original = points.slice();
    const grid = context.buildPickGrid(points, stride, axes);
    assert.ok(grid);
    const bound = type === 'gaussian' ? (d, s) => 3 * Math.hypot(Math.max(.01, 1.15 * d / 500), s) :
      type === 'track' ? d => Math.min(.8, Math.max(.03, d / 50)) : () => .33;
    for (const [a, b, c] of directions) {
      const len = Math.hypot(a, b, c);
      const dir = {x:a/len, y:b/len, z:c/len};
      const o = {x:-1, y:1, z:3};
      const seen = new Set();
      context.visitRay(grid, points.length, stride, o, dir, bound, i => {
        assert.equal(i % stride, 0);
        assert.ok(!seen.has(i));
        seen.add(i);
      });
      let count = 0;
      for (let i = 0; i < points.length; i += stride) {
        const x = points[i] - o.x, y = points[i+1] - o.y, z = points[i+2] - o.z;
        const d = x*dir.x + y*dir.y + z*dir.z;
        const outer = axes ? Math.max(axes[i], axes[i+1], axes[i+2]) : 0;
        if (d < .01 || x*x + y*y + z*z - d*d > bound(d, outer)**2) continue;
        assert.ok(seen.has(i), type + ' candidate missed');
        count++;
      }
      assert.ok(count > 0 && seen.size < n);
    }
    assert.deepEqual(points, original);
  }
});

test('small, non-finite and degenerate buffers keep the exact scan', () => {
  for (const points of [new Float32Array(30), new Float32Array(90000), new Float32Array(90000).fill(NaN)]) {
    assert.equal(context.buildPickGrid(points, 3), null);
    let count = 0;
    context.visitRay(null, points.length, 3, null, null, null, i => assert.equal(i, 3 * count++));
    assert.equal(count, points.length / 3);
  }
});
