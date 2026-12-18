#!/usr/bin/env node
// Lightweight synthetic checks for decode_reference.cjs.  This test does not
// read a real tileset or GLB; it exercises the CLI contract and the bounded,
// deterministic reservoir used only by --sample-large.
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');

const {
  MAX_TRIANGLES,
  createReservoirSampler,
  samplingMetadata,
  parseArguments,
} = require('./decode_reference.cjs');

function expectThrows(callback, pattern) {
  assert.throws(callback, (error) => pattern.test(error.message), `expected error matching ${pattern}`);
}

function sampleIds(count, capacity = 4, seed = 123) {
  const sampler = createReservoirSampler(capacity, seed);
  for (let id = 0; id < count; ++id) {
    const triangle = new Float32Array([id, 0, 0, id, 1, 0, id, 0, 1]);
    sampler.addTriangle(triangle, 0);
  }
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'decode-reference-test-'));
  const output = path.join(directory, 'sample.f32');
  try {
    const fd = fs.openSync(output, 'w');
    sampler.write(fd);
    fs.closeSync(fd);
    const bytes = fs.readFileSync(output);
    const values = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    return { sampler, ids: Array.from({ length: sampler.retained }, (_, index) => values[index * 9]) };
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
}

// Default argument parsing remains the old two-positional form, while the
// explicit switch is accepted in either position.
assert.deepStrictEqual(parseArguments(['tileset.json', 'out']), {
  tilesetFileArg: 'tileset.json', outputDirArg: 'out', sampleLarge: false,
});
assert.deepStrictEqual(parseArguments(['--sample-large', 'tileset.json', 'out']), {
  tilesetFileArg: 'tileset.json', outputDirArg: 'out', sampleLarge: true,
});
assert.deepStrictEqual(parseArguments(['tileset.json', '--sample-large', 'out']), {
  tilesetFileArg: 'tileset.json', outputDirArg: 'out', sampleLarge: true,
});

// Boundary metadata: exactly the cap is retained without sampling; one over
// the cap uses the uniform reservoir and still records the original count.
assert.deepStrictEqual(samplingMetadata(true, MAX_TRIANGLES), {
  originalTriangles: MAX_TRIANGLES,
  retainedTriangles: MAX_TRIANGLES,
  samplingScheme: 'none-below-limit',
  samplingSeed: null,
});
assert.deepStrictEqual(samplingMetadata(true, MAX_TRIANGLES + 1), {
  originalTriangles: MAX_TRIANGLES + 1,
  retainedTriangles: MAX_TRIANGLES,
  samplingScheme: 'uniform-reservoir-v1',
  samplingSeed: 0x6d2b79f5,
});
assert.strictEqual(samplingMetadata(false, MAX_TRIANGLES + 1), null);

// Same seed and source traversal must produce byte-for-byte equivalent
// sampled triangle IDs, while never retaining more than the requested cap.
const first = sampleIds(8);
const second = sampleIds(8);
assert.strictEqual(first.sampler.seen, 8);
assert.strictEqual(first.sampler.retained, 4);
assert.deepStrictEqual(first.ids, second.ids);

// With a five-item stream and capacity four, the fixed synthetic seed keeps
// both the first and last source triangles: this guards against accidental
// head-only truncation of a large leaf stream.
const headTail = sampleIds(5);
assert(headTail.ids.includes(0));
assert(headTail.ids.includes(4));

// Existing argument and sampler validation must remain active.
expectThrows(() => parseArguments(['--unknown', 'tileset.json', 'out']), /unknown option/);
expectThrows(() => parseArguments(['--sample-large', '--sample-large', 'tileset.json', 'out']), /usage/);
expectThrows(() => parseArguments(['tileset.json']), /usage/);
expectThrows(() => createReservoirSampler(0), /capacity/);
expectThrows(() => createReservoirSampler(4, -1), /seed/);
expectThrows(() => samplingMetadata(true, -1), /triangle count/);

console.log(JSON.stringify({
  ok: true,
  maxTriangles: MAX_TRIANGLES,
  deterministicSampleIds: first.ids,
  headTailSampleIds: headTail.ids,
}));
