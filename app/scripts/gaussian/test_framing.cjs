const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');

test('perspective navigation fits the visible sphere in both dimensions', async () => {
  const file = join(__dirname, '../../web/viewer-camera.js');
  const script = 'const Cesium = {Math: {toRadians: a => a * Math.PI/180}};\n' + readFileSync(file, 'utf8');
  const { framingRange } = await import('data:text/javascript;base64,' + Buffer.from(script).toString('base64'));
  for (const aspectRatio of [0.45, 1, 1.67, 2.5]) {
    const fovy = 2 * Math.atan(Math.tan(Math.PI/6)/Math.max(1, aspectRatio));
    const range = framingRange({ fovy, aspectRatio }, 1.75);
    const tangent = 1 / Math.sqrt(range**2 - 1);
    assert.ok(tangent <= Math.min(1, aspectRatio) * Math.tan(fovy/2));
    assert.ok(range >= 1.75);
  }
  assert.equal(framingRange({}, 1.75), 1.75);
  assert.equal(framingRange({fovy: 1, aspectRatio: NaN}, 1.65), 1.65);
  assert.equal(framingRange({fovy: 2, aspectRatio: 2}, 1.75), 1.75);
});
