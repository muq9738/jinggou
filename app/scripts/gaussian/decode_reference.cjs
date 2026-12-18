#!/usr/bin/env node
// Decode 景构's local highest-detail leaf GLBs into triangle vertices.
//
// The supported frame is the same one used by the native exporter:
// - the tileset root transform is retained in reference_meta.json and is not
//   applied here;
// - each leaf GLB has flat mesh nodes with a glTF matrix;
// - glTF Y-up is converted to the local Z-up frame as (x, -z, y).
//
// Only this offline helper needs the draco3d Node module.
// The default mode retains its historical hard limit.  The explicit
// --sample-large mode instead walks every leaf/triangle and writes a
// deterministic uniform reservoir capped at MAX_TRIANGLES for post-hoc
// registration/coverage only; raw GLBs remain the measurement source.
const fs = require('fs');
const path = require('path');

const MAX_TRIANGLES = 1_000_000;
// This is a reproducibility seed, not a content digest.  The same source
// leaf order and triangle order therefore produce the same post-hoc sample.
const RESERVOIR_SEED = 0x6d2b79f5;
const UINT32_RANGE = 0x100000000;
const IDENTITY = [
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
];
const JSON_CHUNK = 0x4e4f534a; // ASCII JSON, little-endian integer.
const BIN_CHUNK = 0x004e4942; // ASCII BIN, little-endian integer.

function fail(message) {
  throw new Error(message);
}

function createReservoirSampler(capacity = MAX_TRIANGLES, seed = RESERVOIR_SEED) {
  if (!Number.isInteger(capacity) || capacity <= 0) {
    fail(`reservoir capacity must be a positive integer: ${capacity}`);
  }
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
    fail(`reservoir seed must be a uint32: ${seed}`);
  }
  let randomState = seed >>> 0;
  // A zero xorshift state never leaves zero.  Keep the public/default seed
  // fixed while making the helper safe for focused synthetic tests.
  if (randomState === 0) randomState = 0x9e3779b9;
  const reservoir = new Float32Array(capacity * 9);
  const sampler = {
    capacity,
    seed,
    seen: 0,
    retained: 0,
    nextUint32() {
      let value = randomState;
      value ^= value << 13;
      value ^= value >>> 17;
      value ^= value << 5;
      randomState = value >>> 0;
      return randomState;
    },
    randomIndex(bound) {
      if (!Number.isSafeInteger(bound) || bound <= 0 || bound > UINT32_RANGE) {
        fail(`reservoir bound is outside uint32 range: ${bound}`);
      }
      // Rejection removes modulo bias for every bound up to 2^32.
      const limit = UINT32_RANGE - (UINT32_RANGE % bound);
      let value;
      do {
        value = sampler.nextUint32();
      } while (value >= limit);
      return value % bound;
    },
    addTriangle(block, offset) {
      if (!(block instanceof Float32Array) || !Number.isInteger(offset) ||
          offset < 0 || offset + 9 > block.length) {
        fail('reservoir triangle must be a 9-float block slice');
      }
      sampler.seen++;
      let slot = -1;
      if (sampler.seen <= capacity) {
        slot = sampler.seen - 1;
        sampler.retained = sampler.seen;
      } else {
        slot = sampler.randomIndex(sampler.seen);
        if (slot >= capacity) return;
      }
      reservoir.set(block.subarray(offset, offset + 9), slot * 9);
    },
    write(fd) {
      if (sampler.retained === 0) return;
      const bytes = sampler.retained * 9 * Float32Array.BYTES_PER_ELEMENT;
      fs.writeFileSync(fd, Buffer.from(reservoir.buffer, reservoir.byteOffset, bytes));
    },
  };
  return sampler;
}

function samplingMetadata(sampleLarge, triangles) {
  if (!sampleLarge) return null;
  if (!Number.isSafeInteger(triangles) || triangles < 0) {
    fail(`triangle count must be a non-negative safe integer: ${triangles}`);
  }
  return {
    originalTriangles: triangles,
    retainedTriangles: Math.min(triangles, MAX_TRIANGLES),
    samplingScheme: triangles > MAX_TRIANGLES ? 'uniform-reservoir-v1' : 'none-below-limit',
    samplingSeed: triangles > MAX_TRIANGLES ? RESERVOIR_SEED : null,
  };
}

function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

function validateAffineMatrix(matrix, label) {
  if (!Array.isArray(matrix) || matrix.length !== 16 || !matrix.every(isFiniteNumber)) {
    fail(`${label} must be a finite 4x4 matrix`);
  }
  // glTF and 3D Tiles use affine column-major matrices. Perspective matrices
  // are outside the exporter format and would make the local-frame contract
  // ambiguous.
  if (Math.abs(matrix[3]) > 1e-7 || Math.abs(matrix[7]) > 1e-7 ||
      Math.abs(matrix[11]) > 1e-7 || Math.abs(matrix[15] - 1) > 1e-7) {
    fail(`${label} has an unsupported non-affine transform`);
  }
  return matrix;
}

function validateIndex(value, count, label) {
  if (!Number.isInteger(value) || value < 0 || value >= count) {
    fail(`${label} index ${value} is outside POSITION count ${count}`);
  }
}

function matrixPoint(matrix, p) {
  return [
    matrix[0] * p[0] + matrix[4] * p[1] + matrix[8] * p[2] + matrix[12],
    matrix[1] * p[0] + matrix[5] * p[1] + matrix[9] * p[2] + matrix[13],
    matrix[2] * p[0] + matrix[6] * p[1] + matrix[10] * p[2] + matrix[14],
  ];
}

function yUpToZUp(p) {
  return [p[0], -p[2], p[1]];
}

function readGlb(file) {
  const data = fs.readFileSync(file);
  if (data.length < 20 || data.toString('ascii', 0, 4) !== 'glTF') {
    fail(`bad GLB magic: ${file}`);
  }
  const version = data.readUInt32LE(4);
  if (version !== 2) fail(`unsupported GLB version ${version}: ${file}`);
  const declaredLength = data.readUInt32LE(8);
  if (declaredLength !== data.length) {
    fail(`GLB length mismatch in ${file}: header ${declaredLength}, file ${data.length}`);
  }

  let offset = 12;
  let jsonBuffer = null;
  let binBuffer = null;
  while (offset < data.length) {
    if (offset + 8 > data.length) fail(`truncated GLB chunk header: ${file}`);
    const length = data.readUInt32LE(offset);
    const type = data.readUInt32LE(offset + 4);
    offset += 8;
    if (length > data.length - offset) fail(`truncated GLB chunk: ${file}`);
    const chunk = data.subarray(offset, offset + length);
    offset += length;
    if (type === JSON_CHUNK) {
      if (jsonBuffer) fail(`GLB has multiple JSON chunks: ${file}`);
      jsonBuffer = chunk;
    } else if (type === BIN_CHUNK) {
      if (binBuffer) fail(`GLB has multiple BIN chunks: ${file}`);
      binBuffer = chunk;
    } else {
      fail(`unsupported GLB chunk 0x${type.toString(16)}: ${file}`);
    }
  }
  if (!jsonBuffer) fail(`GLB has no JSON chunk: ${file}`);
  if (!binBuffer) fail(`GLB has no BIN chunk: ${file}`);

  let json;
  try {
    json = JSON.parse(jsonBuffer.toString('utf8'));
  } catch (error) {
    fail(`invalid GLB JSON in ${file}: ${error.message}`);
  }
  return { json, bin: binBuffer };
}

function checkedInteger(value, label, minimum = 0) {
  if (!Number.isInteger(value) || value < minimum) fail(`${label} must be an integer >= ${minimum}`);
  return value;
}

function checkedRange(start, length, total, label) {
  if (!Number.isInteger(start) || !Number.isInteger(length) || start < 0 || length < 0 ||
      start > total || length > total - start) {
    fail(`${label} is outside the GLB BIN chunk`);
  }
}

function getBufferView(doc, bin, id, label) {
  checkedInteger(id, `${label} bufferView`);
  const view = doc.bufferViews && doc.bufferViews[id];
  if (!view) fail(`${label} references missing bufferView ${id}`);
  const start = view.byteOffset === undefined ? 0 : checkedInteger(view.byteOffset, `${label} byteOffset`);
  const length = checkedInteger(view.byteLength, `${label} byteLength`);
  checkedRange(start, length, bin.length, `${label} bufferView`);
  return { view, start, length };
}

function getAccessor(doc, bin, id, label) {
  checkedInteger(id, `${label} accessor`);
  const accessor = doc.accessors && doc.accessors[id];
  if (!accessor) fail(`${label} references missing accessor ${id}`);
  if (accessor.sparse) fail(`${label} uses unsupported sparse accessor`);
  if (accessor.bufferView === undefined) fail(`${label} has no bufferView`);
  const viewInfo = getBufferView(doc, bin, accessor.bufferView, label);
  const accessorOffset = accessor.byteOffset === undefined ? 0 : checkedInteger(accessor.byteOffset, `${label} byteOffset`);
  if (accessorOffset > viewInfo.length) fail(`${label} byteOffset exceeds bufferView`);
  const count = checkedInteger(accessor.count, `${label} count`);
  return { accessor, viewInfo, accessorOffset, count };
}

function readUncompressedPositions(doc, bin, accessorId, file) {
  const info = getAccessor(doc, bin, accessorId, `${file} POSITION`);
  const { accessor, viewInfo, accessorOffset, count } = info;
  if (accessor.componentType !== 5126 || accessor.type !== 'VEC3' || accessor.normalized) {
    fail(`${file} POSITION must be an uncompressed float VEC3`);
  }
  const stride = viewInfo.view.byteStride === undefined ? 12 : checkedInteger(viewInfo.view.byteStride, `${file} POSITION byteStride`, 12);
  if (stride < 12) fail(`${file} POSITION byteStride is smaller than VEC3`);
  const start = viewInfo.start + accessorOffset;
  const required = count === 0 ? 0 : (count - 1) * stride + 12;
  if (accessorOffset + required > viewInfo.length) fail(`${file} POSITION accessor exceeds bufferView`);
  const positions = new Array(count);
  for (let i = 0; i < count; ++i) {
    const row = start + i * stride;
    const p = [bin.readFloatLE(row), bin.readFloatLE(row + 4), bin.readFloatLE(row + 8)];
    if (!p.every(isFiniteNumber)) fail(`${file} POSITION contains a non-finite value`);
    positions[i] = p;
  }
  return positions;
}

function readUncompressedIndices(doc, bin, accessorId, positionCount, file) {
  const info = getAccessor(doc, bin, accessorId, `${file} indices`);
  const { accessor, viewInfo, accessorOffset, count } = info;
  if (accessor.type !== 'SCALAR' || accessor.normalized ||
      (accessor.componentType !== 5123 && accessor.componentType !== 5125)) {
    fail(`${file} indices must be an uncompressed uint16 or uint32 SCALAR`);
  }
  const componentBytes = accessor.componentType === 5123 ? 2 : 4;
  const stride = viewInfo.view.byteStride === undefined ? componentBytes :
    checkedInteger(viewInfo.view.byteStride, `${file} indices byteStride`, componentBytes);
  const start = viewInfo.start + accessorOffset;
  const required = count === 0 ? 0 : (count - 1) * stride + componentBytes;
  if (accessorOffset + required > viewInfo.length) fail(`${file} indices accessor exceeds bufferView`);
  const indices = new Array(count);
  for (let i = 0; i < count; ++i) {
    const offset = start + i * stride;
    const index = accessor.componentType === 5123 ? bin.readUInt16LE(offset) : bin.readUInt32LE(offset);
    validateIndex(index, positionCount, `${file} indices`);
    indices[i] = index;
  }
  if (indices.length % 3 !== 0) fail(`${file} triangle index count is not divisible by 3`);
  return indices;
}

function decodeDraco(doc, bin, primitive, file, decoderModule) {
  const extension = primitive.extensions && primitive.extensions.KHR_draco_mesh_compression;
  if (!extension || extension.bufferView === undefined) fail(`${file} has invalid Draco extension`);
  const viewInfo = getBufferView(doc, bin, extension.bufferView, `${file} Draco`);
  if (!extension.attributes || extension.attributes.POSITION === undefined) {
    fail(`${file} Draco primitive has no POSITION attribute`);
  }

  let decoder;
  let buffer;
  let mesh;
  let values;
  let face;
  try {
    decoder = new decoderModule.Decoder();
    buffer = new decoderModule.DecoderBuffer();
    buffer.Init(new Int8Array(bin.subarray(viewInfo.start, viewInfo.start + viewInfo.length)), viewInfo.length);
    mesh = new decoderModule.Mesh();
    const status = decoder.DecodeBufferToMesh(buffer, mesh);
    if (!status.ok()) fail(`Draco decode failed for ${file}: ${status.error_msg()}`);
    const attributeId = decoder.GetAttributeId(mesh, decoderModule.POSITION);
    if (attributeId < 0) fail(`Draco mesh has no POSITION attribute: ${file}`);
    const attribute = decoder.GetAttribute(mesh, attributeId);
    values = new decoderModule.DracoFloat32Array();
    decoder.GetAttributeFloatForAllPoints(mesh, attribute, values);
    const positions = new Array(mesh.num_points());
    for (let i = 0; i < positions.length; ++i) {
      const p = [values.GetValue(i * 3), values.GetValue(i * 3 + 1), values.GetValue(i * 3 + 2)];
      if (!p.every(isFiniteNumber)) fail(`Draco POSITION contains a non-finite value: ${file}`);
      positions[i] = p;
    }
    const indices = [];
    face = new decoderModule.DracoInt32Array();
    for (let i = 0; i < mesh.num_faces(); ++i) {
      decoder.GetFaceFromMesh(mesh, i, face);
      const a = face.GetValue(0);
      const b = face.GetValue(1);
      const c = face.GetValue(2);
      validateIndex(a, positions.length, `${file} Draco face`);
      validateIndex(b, positions.length, `${file} Draco face`);
      validateIndex(c, positions.length, `${file} Draco face`);
      indices.push(a, b, c);
    }
    return { positions, indices };
  } finally {
    if (face) decoderModule.destroy(face);
    if (values) decoderModule.destroy(values);
    if (mesh) decoderModule.destroy(mesh);
    if (buffer) decoderModule.destroy(buffer);
    if (decoder) decoderModule.destroy(decoder);
  }
}

function decodePrimitive(doc, bin, primitive, file, decoderModule) {
  if (primitive.mode !== undefined && primitive.mode !== 4) {
    fail(`${file} uses primitive mode ${primitive.mode}; only TRIANGLES (4) is supported`);
  }
  if (!primitive.attributes || primitive.attributes.POSITION === undefined) {
    fail(`${file} primitive has no POSITION attribute`);
  }
  const draco = primitive.extensions && primitive.extensions.KHR_draco_mesh_compression;
  if (draco) {
    const extensions = Object.keys(primitive.extensions || {});
    if (extensions.some((name) => name !== 'KHR_draco_mesh_compression')) {
      fail(`${file} uses unsupported primitive extension(s): ${extensions.filter((name) => name !== 'KHR_draco_mesh_compression').join(', ')}`);
    }
    return decodeDraco(doc, bin, primitive, file, decoderModule);
  }
  if (primitive.extensions && Object.keys(primitive.extensions).length) {
    fail(`${file} uses unsupported primitive extension(s): ${Object.keys(primitive.extensions).join(', ')}`);
  }
  if (primitive.indices === undefined) fail(`${file} primitive has no index accessor`);
  const positions = readUncompressedPositions(doc, bin, primitive.attributes.POSITION, file);
  const indices = readUncompressedIndices(doc, bin, primitive.indices, positions.length, file);
  return { positions, indices };
}

function validateDocument(doc, bin, file) {
  if (!doc || !doc.asset || doc.asset.version !== '2.0') fail(`${file} is not a glTF 2.0 asset`);
  if (!Array.isArray(doc.buffers) || doc.buffers.length !== 1) fail(`${file} must contain exactly one GLB buffer`);
  const buffer = doc.buffers[0];
  if (buffer.uri !== undefined) fail(`${file} uses an external buffer URI, which is not allowed`);
  if (!Number.isInteger(buffer.byteLength) || buffer.byteLength < 0 || buffer.byteLength > bin.length) {
    fail(`${file} buffer byteLength exceeds the GLB BIN chunk`);
  }
  if (!Array.isArray(doc.nodes) || !Array.isArray(doc.meshes)) fail(`${file} has no node/mesh arrays`);
  if (!Array.isArray(doc.bufferViews) || !Array.isArray(doc.accessors)) fail(`${file} has no accessor tables`);
  // Material/texture extensions are harmless because this tool never reads
  // them. Geometry-changing extensions are rejected at the primitive/accessor
  // level below, where they could otherwise change POSITION semantics.
  for (let i = 0; i < doc.nodes.length; ++i) {
    const node = doc.nodes[i];
    if (node.children !== undefined && (!Array.isArray(node.children) || node.children.length)) {
      fail(`${file} has unsupported nested GLTF nodes at node ${i}`);
    }
    if (node.translation !== undefined || node.rotation !== undefined || node.scale !== undefined) {
      fail(`${file} uses unsupported node TRS at node ${i}; use the exporter matrix form`);
    }
    if (node.matrix !== undefined) validateAffineMatrix(node.matrix, `${file} node ${i}`);
  }
}

function sceneNodeIds(doc, file) {
  if (!Array.isArray(doc.scenes) || doc.scenes.length === 0) {
    return doc.nodes.map((_, index) => index);
  }
  const sceneId = doc.scene === undefined ? 0 : checkedInteger(doc.scene, `${file} default scene`);
  const scene = doc.scenes[sceneId];
  if (!scene || !Array.isArray(scene.nodes)) fail(`${file} has an invalid default scene`);
  const ids = [];
  for (const id of scene.nodes) {
    checkedInteger(id, `${file} scene node`);
    if (id >= doc.nodes.length) fail(`${file} scene references missing node ${id}`);
    ids.push(id);
  }
  return ids;
}

function appendPrimitive(fd, doc, bin, primitive, nodeMatrix, file, decoderModule, triangleState) {
  const decoded = decodePrimitive(doc, bin, primitive, file, decoderModule);
  if (decoded.indices.length % 3 !== 0) fail(`${file} has a non-triangular index stream`);
  const primitiveTriangles = decoded.indices.length / 3;
  if (!triangleState.sampleLarge && triangleState.triangles + primitiveTriangles > MAX_TRIANGLES) {
    fail(`triangle limit exceeded (${MAX_TRIANGLES}) while decoding ${file}`);
  }
  if (triangleState.sampleLarge) {
    // Keep only one transformed triangle in addition to the bounded
    // reservoir.  This makes --sample-large stream a very large primitive
    // instead of allocating a second full primitive-sized output block.
    const triangle = new Float32Array(9);
    for (let index = 0; index < decoded.indices.length; index += 3) {
      for (let corner = 0; corner < 3; ++corner) {
        const p = yUpToZUp(matrixPoint(nodeMatrix, decoded.positions[decoded.indices[index + corner]]));
        if (!p.every(isFiniteNumber)) fail(`${file} produced a non-finite transformed POSITION`);
        const offset = corner * 3;
        triangle[offset] = p[0];
        triangle[offset + 1] = p[1];
        triangle[offset + 2] = p[2];
      }
      triangleState.sampler.addTriangle(triangle, 0);
    }
  } else {
    const block = new Float32Array(decoded.indices.length * 3);
    for (let i = 0; i < decoded.indices.length; ++i) {
      const p = yUpToZUp(matrixPoint(nodeMatrix, decoded.positions[decoded.indices[i]]));
      if (!p.every(isFiniteNumber)) fail(`${file} produced a non-finite transformed POSITION`);
      block[i * 3] = p[0];
      block[i * 3 + 1] = p[1];
      block[i * 3 + 2] = p[2];
    }
    fs.writeSync(fd, Buffer.from(block.buffer, block.byteOffset, block.byteLength));
  }
  triangleState.triangles += primitiveTriangles;
  return primitiveTriangles;
}

function decodeLeaf(file, fd, decoderModule, triangleState) {
  const { json, bin } = readGlb(file);
  validateDocument(json, bin, file);
  const ids = sceneNodeIds(json, file);
  let primitives = 0;
  for (const id of ids) {
    const node = json.nodes[id];
    if (node.mesh === undefined) continue;
    checkedInteger(node.mesh, `${file} node mesh`);
    const mesh = json.meshes[node.mesh];
    if (!mesh || !Array.isArray(mesh.primitives) || mesh.primitives.length === 0) {
      fail(`${file} node ${id} references an invalid mesh`);
    }
    const matrix = node.matrix || IDENTITY;
    for (let primitiveId = 0; primitiveId < mesh.primitives.length; ++primitiveId) {
      appendPrimitive(fd, json, bin, mesh.primitives[primitiveId], matrix,
        `${file} node ${id} primitive ${primitiveId}`, decoderModule, triangleState);
      primitives++;
    }
  }
  return { triangles: triangleState.triangles, primitives };
}

function decodeUri(rootDir, uri, label) {
  if (typeof uri !== 'string' || uri.length === 0) fail(`${label} must have a non-empty relative URI`);
  let decoded;
  try {
    decoded = decodeURIComponent(uri);
  } catch (error) {
    fail(`${label} has an invalid URI escape: ${error.message}`);
  }
  if (decoded.includes('\0') || decoded.includes('\\') || decoded.includes('?') || decoded.includes('#')) {
    fail(`${label} has an unsupported URI: ${uri}`);
  }
  if (/^[A-Za-z][A-Za-z0-9+.-]*:/.test(decoded) || path.posix.isAbsolute(decoded) || path.win32.isAbsolute(decoded)) {
    fail(`${label} points outside the input directory: ${uri}`);
  }
  const parts = decoded.split('/');
  if (parts.some((part) => part === '.' || part === '..' || part === '')) {
    fail(`${label} has an unsafe relative URI: ${uri}`);
  }
  const candidate = path.resolve(rootDir, ...parts);
  const rootReal = fs.realpathSync(rootDir);
  const fileReal = fs.realpathSync(candidate);
  const relative = path.relative(rootReal, fileReal);
  if (relative === '..' || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative)) {
    fail(`${label} resolves outside the input directory: ${uri}`);
  }
  return fileReal;
}

function collectLeafUris(tileset, rootDir) {
  if (!tileset || !tileset.root || typeof tileset.root !== 'object') fail('tileset has no root tile');
  const rootTransform = tileset.root.transform || IDENTITY;
  validateAffineMatrix(rootTransform, 'tileset root transform');
  const uris = [];
  function visit(tile, depth, label) {
    if (!tile || typeof tile !== 'object') fail(`${label} is not an object`);
    if (depth > 0 && tile.transform !== undefined) {
      fail(`${label} has an unsupported nested tile transform; only the root transform is supported`);
    }
    if (tile.content !== undefined) {
      if (!tile.content || typeof tile.content !== 'object' || typeof tile.content.uri !== 'string') {
        fail(`${label} uses unsupported content; only a relative URI is supported`);
      }
      const file = decodeUri(rootDir, tile.content.uri, `${label} content`);
      if (!Array.isArray(tile.children) || tile.children.length === 0) uris.push(file);
    }
    if (tile.children !== undefined && !Array.isArray(tile.children)) fail(`${label} children must be an array`);
    for (let i = 0; i < (tile.children || []).length; ++i) visit(tile.children[i], depth + 1, `${label}.children[${i}]`);
  }
  visit(tileset.root, 0, 'tileset.root');
  if (uris.length === 0) fail('tileset has no leaf GLB content');
  return { uris, rootTransform };
}

function removeTree(directory) {
  if (directory) fs.rmSync(directory, { recursive: true, force: true });
}

function parseArguments(argv) {
  const positional = [];
  let sampleLarge = false;
  for (const arg of argv) {
    if (arg === '--sample-large') {
      if (sampleLarge) fail('usage: decode_reference.cjs [--sample-large] TILESET OUTPUT_DIR');
      sampleLarge = true;
    } else if (arg.startsWith('--')) {
      fail(`unknown option ${arg}; usage: decode_reference.cjs [--sample-large] TILESET OUTPUT_DIR`);
    } else {
      positional.push(arg);
    }
  }
  if (positional.length !== 2) {
    fail('usage: decode_reference.cjs [--sample-large] TILESET OUTPUT_DIR');
  }
  return { tilesetFileArg: positional[0], outputDirArg: positional[1], sampleLarge };
}

async function main(decoderModule) {
  const { tilesetFileArg, outputDirArg, sampleLarge } = parseArguments(process.argv.slice(2));
  const tilesetFile = path.resolve(tilesetFileArg);
  const outputDir = path.resolve(outputDirArg);
  if (!fs.existsSync(tilesetFile) || !fs.statSync(tilesetFile).isFile()) fail(`tileset is not a file: ${tilesetFileArg}`);
  if (fs.existsSync(outputDir)) fail(`output directory already exists; choose a new directory: ${outputDirArg}`);

  let tileset;
  try {
    tileset = JSON.parse(fs.readFileSync(tilesetFile, 'utf8'));
  } catch (error) {
    fail(`invalid tileset JSON: ${error.message}`);
  }
  const inputDir = fs.realpathSync(path.dirname(tilesetFile));
  const { uris, rootTransform } = collectLeafUris(tileset, inputDir);

  const parentDir = path.dirname(outputDir);
  fs.mkdirSync(parentDir, { recursive: true });
  let stagingDir = fs.mkdtempSync(path.join(parentDir, `.${path.basename(outputDir)}.tmp-`));
  let committed = false;
  try {
    const outputFile = path.join(stagingDir, 'reference_triangles_local.f32');
    const fd = fs.openSync(outputFile, 'w');
    const triangleState = {
      sampleLarge,
      sampler: sampleLarge ? createReservoirSampler() : null,
      triangles: 0,
    };
    let primitives = 0;
    try {
      for (const uri of uris) {
        const result = decodeLeaf(uri, fd, decoderModule, triangleState);
        primitives += result.primitives;
      }
      if (sampleLarge) triangleState.sampler.write(fd);
    } finally {
      fs.closeSync(fd);
    }
    const originalTriangles = triangleState.triangles;
    const retainedTriangles = sampleLarge ? triangleState.sampler.retained : originalTriangles;
    if (originalTriangles === 0) fail('leaf GLBs contain no triangles');
    const metadata = {
      source: tilesetFile,
      leafContents: uris.length,
      primitives,
      // Downstream decoders use this field as the number of float32 triangles
      // physically present in the stream.  Keep the full source count in the
      // explicit field below when --sample-large is enabled.
      triangles: retainedTriangles,
      rootTransform,
    };
    const sampling = samplingMetadata(sampleLarge, originalTriangles);
    if (sampling) Object.assign(metadata, sampling);
    fs.writeFileSync(path.join(stagingDir, 'reference_meta.json'), JSON.stringify(metadata, null, 2) + '\n', 'utf8');
    fs.renameSync(stagingDir, outputDir);
    committed = true;
    stagingDir = null;
    const summary = {
      leafContents: uris.length,
      primitives,
      triangles: retainedTriangles,
      outputFile: path.join(outputDirArg, 'reference_triangles_local.f32'),
    };
    if (sampleLarge) {
      summary.originalTriangles = originalTriangles;
      summary.retainedTriangles = metadata.retainedTriangles;
      summary.samplingScheme = metadata.samplingScheme;
      summary.samplingSeed = metadata.samplingSeed;
    }
    console.log(JSON.stringify(summary));
  } finally {
    if (!committed) removeTree(stagingDir);
  }
}

async function runCli() {
  try {
    const draco3d = require('draco3d');
    const decoderModule = await draco3d.createDecoderModule({});
    await main(decoderModule);
  } catch (error) {
    console.error(error.stack || error);
    process.exitCode = 1;
  }
}

if (require.main === module) runCli();

module.exports = {
  MAX_TRIANGLES,
  RESERVOIR_SEED,
  createReservoirSampler,
  samplingMetadata,
  parseArguments,
};
