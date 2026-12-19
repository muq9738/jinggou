import { t } from './i18n.js';
/* global Cesium */

// Photo-only Gaussian measurement.  A splat is a rendering primitive rather
// than a surface, so the click is reconstructed from nearby photo samples in
// the same local frame as the tileset.  Ordinary mesh picking stays on the
// Cesium depth buffer and is deliberately independent of this path.
import { pickSemanticFromBuffer } from './semantic-logic.js';

const C = Cesium;
const MAX_MEASURE_POINTS = 400000;
const MAX_MVS_POINTS = 1500000;
const MVS_STRIDE = 9; // XYZ, unit normal, radius, view count, depth RMS

function finitePoint(x, y, z) {
  return Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z);
}

function formatDistance(value) {
  if (!Number.isFinite(value)) return '—';
  if (value < 1) return `${(value * 100).toFixed(1)} cm`;
  if (value < 10) return `${value.toFixed(3)} m`;
  return `${value.toFixed(2)} m`;
}

// The Cesium buffers are immutable until the tileset replaces them. Keep
// indices into the original buffers, never a second copy of point data.
export function buildPickGrid(xyz, stride, axes, radiusIndex = null) {
  if (!ArrayBuffer.isView(xyz) || xyz.length % stride || xyz.length / stride < 20000 ||
      (axes && axes.length !== xyz.length)) return null;
  let x0 = Infinity, y0 = Infinity, z0 = Infinity;
  let x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i < xyz.length; i += stride) {
    const x = xyz[i], y = xyz[i + 1], z = xyz[i + 2];
    x0 = Math.min(x0, x); y0 = Math.min(y0, y); z0 = Math.min(z0, z);
    x1 = Math.max(x1, x); y1 = Math.max(y1, y); z1 = Math.max(z1, z);
  }
  const size = Math.max(x1 - x0, y1 - y0, z1 - z0) / 48;
  if (!Number.isFinite(size) || size < 1e-9) return null;
  const nx = Math.ceil((x1 - x0) / size) + 1;
  const ny = Math.ceil((y1 - y0) / size) + 1;
  const nz = Math.ceil((z1 - z0) / size) + 1;
  const cells = new Array(nx * ny * nz);
  const occupied = [];
  const next = new Int32Array(xyz.length / stride);
  for (let i = 0, point = 0; i < xyz.length; i += stride, point++) {
    const x = xyz[i], y = xyz[i + 1], z = xyz[i + 2];
    const a = Math.floor((x - x0) / size);
    const b = Math.floor((y - y0) / size);
    const c = Math.floor((z - z0) / size);
    const index = (c * ny + b) * nx + a;
    let cell = cells[index];
    if (!cell) {
      cell = {x: x0 + (a + .5) * size, y: y0 + (b + .5) * size,
        z: z0 + (c + .5) * size, first: -1, outer: 0, radius: 0};
      occupied.push(cell);
      cells[index] = cell;
    }
    next[point] = cell.first;
    cell.first = point;
    cell.radius = Math.max(cell.radius, (x - cell.x)**2 + (y - cell.y)**2 + (z - cell.z)**2);
    if (axes) cell.outer = Math.max(cell.outer, Math.abs(axes[i]), Math.abs(axes[i + 1]), Math.abs(axes[i + 2]));
    if (radiusIndex !== null) cell.outer = Math.max(cell.outer, xyz[i + radiusIndex]);
  }
  for (const cell of occupied) {
    if (!Number.isFinite(cell.outer)) return null;
    cell.radius = Math.sqrt(cell.radius) + 1e-6;
  }
  return {occupied, next, discs: radiusIndex !== null};
}

// Radius is a conservative bound for all samples in a cell. Original
// point offsets break equal-depth ties after the exact intersection test.
export function visitRay(grid, length, stride, o, d, radius, visit) {
  if (!grid) {
    for (let i = 0; i < length; i += stride) visit(i);
    return;
  }
  for (const cell of grid.occupied) {
    const x = cell.x - o.x, y = cell.y - o.y, z = cell.z - o.z;
    const t = x*d.x + y*d.y + z*d.z;
    const far = t + cell.radius;
    if (grid.discs ? far + cell.outer <= 0 : far < .01) continue;
    const extent = cell.radius + radius(far, cell.outer);
    if ((x - t*d.x)**2 + (y - t*d.y)**2 + (z - t*d.z)**2 > extent * extent) continue;
    for (let p = cell.first; p >= 0; p = grid.next[p]) visit(p * stride);
  }
}

export function installMeasure({
  viewer,
  scene,
  tileset,
  canvas,
  gaussian: isGaussian = false,
  tilesetURL,
  authHeaders = {},
  metersEnabled = false,
  notify = () => {},
}) {
  // A declared surface is authoritative, even when its descriptor is malformed.
  const useMvs = Object.prototype.hasOwnProperty.call(tileset.asset?.extras ?? {}, 'mvsSurface');
  const gaussian = isGaussian || useMvs;
  const button = document.querySelector('#measure');
  const panel = document.querySelector('#measure-panel');
  const status = document.querySelector('#measure-status');
  const value = document.querySelector('#measure-value');
  const reset = document.querySelector('#measure-reset');
  const svg = document.querySelector('#measure-svg');
  const firstMarker = document.querySelector('#measure-point-a');
  const secondMarker = document.querySelector('#measure-point-b');
  if (!button || !panel || !status || !value || !reset || !svg || !firstMarker || !secondMarker) {
    return { setReady() {}, destroy() {} };
  }

  const viewport = document.querySelector('#viewport');
  const handler = new C.ScreenSpaceEventHandler(canvas);
  let ready = false;
  let active = false;
  let destroyed = false;
  let gaussianPoints = null;
  let mvsSurface = null;
  let stereoPoints = null;
  let detailPoints = null;
  let widePoints = null;
  let depthMaps = [];
  const opticalTrace = new WeakMap();
  let loadingPoints = null;
  let loading = false;
  let generation = 0;
  let previousDetail = null;
  let selected = [];
  let supportLabels = [];
  const grids = new Map();
  function indexFor(name, xyz, stride, axes) {
    const cached = grids.get(name);
    if (cached && cached.xyz === xyz && cached.axes === axes && cached.length === xyz.length) {
      return cached.grid;
    }
    let grid;
    try {
      grid = buildPickGrid(xyz, stride, axes);
    } catch {
      // On memory-constrained clients keep the original exact scan.
      grid = null;
    }
    grids.set(name, {xyz, axes, length: xyz.length, grid});
    return grid;
  }
  const line = svg.querySelector('line');

  const setStatus = message => { status.textContent = message; };
  const requestRender = () => {
    if (!destroyed && viewer && !viewer.isDestroyed()) scene.requestRender();
  };

  function measurementURL(name) {
    return new URL(name, new URL(tilesetURL, location.origin)).href;
  }

  function modelFrame() {
    return tileset.root?.computedTransform || tileset.root?.transform || C.Matrix4.IDENTITY;
  }

  function inverseModelFrame() {
    return C.Matrix4.inverseTransformation(modelFrame(), new C.Matrix4());
  }

  function measurementDetail(enabled) {
    if (gaussian) return;
    const quality = document.querySelector('#quality');
    if (enabled && !previousDetail) {
      previousDetail = {
        maximumScreenSpaceError: tileset.maximumScreenSpaceError,
        dynamicScreenSpaceError: tileset.dynamicScreenSpaceError,
        foveatedScreenSpaceError: tileset.foveatedScreenSpaceError,
      };
      tileset.maximumScreenSpaceError = Math.min(1, tileset.maximumScreenSpaceError);
      tileset.dynamicScreenSpaceError = false;
      tileset.foveatedScreenSpaceError = false;
      if (quality) quality.disabled = true;
    } else if (!enabled && previousDetail) {
      Object.assign(tileset, previousDetail);
      previousDetail = null;
      if (quality) quality.disabled = false;
    }
  }

  function setSourceLabel() {
    const sourceLabel = document.querySelector('#measure-source');
    if (sourceLabel) sourceLabel.textContent = useMvs ? t('meas.src.mvs') : gaussian ? t('meas.src.gaussian') : t('meas.src.mesh');
  }

  function markerPosition(point, marker) {
    const position = C.SceneTransforms.worldToWindowCoordinates(scene, point);
    if (!position) {
      marker.hidden = true;
      return null;
    }
    const visible = position.x >= -20 && position.y >= -20 &&
      position.x <= viewport.clientWidth + 20 && position.y <= viewport.clientHeight + 20;
    marker.hidden = !visible;
    if (visible) {
      marker.style.left = `${position.x}px`;
      marker.style.top = `${position.y}px`;
    }
    return visible ? position : null;
  }

  function updateOverlay() {
    if (destroyed || !selected.length) return;
    const positions = selected.map((point, index) =>
      markerPosition(point, index ? secondMarker : firstMarker));
    if (positions.length === 2 && positions[0] && positions[1]) {
      line.setAttribute('x1', String(positions[0].x));
      line.setAttribute('y1', String(positions[0].y));
      line.setAttribute('x2', String(positions[1].x));
      line.setAttribute('y2', String(positions[1].y));
      line.removeAttribute('hidden');
    } else {
      line.setAttribute('hidden', '');
    }
  }

  async function stereoFile(name, count, maxPoints = MAX_MEASURE_POINTS, maxPairs = 9) {
    if (!Number.isInteger(count) || count <= 0 || count > maxPoints) return null;
    const data = await fetch(measurementURL(name), { headers: authHeaders });
    if (!data.ok || Number(data.headers.get('Content-Length')) > count * 20) {
      throw new Error(t('meas.err.stereoUnavailable'));
    }
    const points = new Float32Array(await data.arrayBuffer());
    if (points.length !== count * 5) throw new Error(t('meas.err.stereoCount'));
    for (let i = 0; i < points.length; i += 5) {
      if (!finitePoint(points[i], points[i+1], points[i+2]) ||
          !Number.isInteger(points[i+3]) || points[i+3] < 2 || points[i+3] > maxPairs ||
          !Number.isFinite(points[i+4]) || points[i+4] < 0) throw new Error(t('meas.err.stereoPoint'));
    }
    return points;
  }

  async function loadMvsSurface() {
    const spec = tileset.asset.extras.mvsSurface;
    if (spec?.version !== 1 || !Number.isInteger(spec.count) ||
        spec.count <= 0 || spec.count > MAX_MVS_POINTS) {
      throw new Error(t('meas.err.mvsHeader'));
    }
    const bytes = spec.count * MVS_STRIDE * 4;
    const response = await fetch(measurementURL('surface.bin'), { headers: authHeaders });
    if (!response.ok || Number(response.headers.get('Content-Length')) > bytes) {
      throw new Error(t('meas.err.mvsMissing'));
    }
    const buffer = await response.arrayBuffer();
    if (buffer.byteLength !== bytes) throw new Error(t('meas.err.mvsLen'));
    const a = new Float32Array(buffer);
    if (!new Uint8Array(new Uint16Array([1]).buffer)[0]) {
      const view = new DataView(buffer);
      for (let i = 0; i < a.length; i++) a[i] = view.getFloat32(4*i, true);
    }
    for (let i = 0; i < a.length; i += MVS_STRIDE) {
      const n2 = a[i+3]**2 + a[i+4]**2 + a[i+5]**2;
      if (!finitePoint(a[i], a[i+1], a[i+2]) || !(Math.abs(n2 - 1) < .001) ||
          !Number.isFinite(a[i+6]) || a[i+6] <= 0 ||
          !Number.isSafeInteger(a[i+7]) || a[i+7] < 3 ||
          !Number.isFinite(a[i+8]) || a[i+8] < 0) {
        throw new Error(t('meas.err.mvsRecord'));
      }
    }
    return { points: a, grid: buildPickGrid(a, MVS_STRIDE, null, 6) };
  }

  async function ensureGaussianPoints() {
    if (!gaussian) return true;
    if (useMvs ? mvsSurface : gaussianPoints) return true;
    if (loadingPoints) return loadingPoints;
    loadingPoints = (async () => {
      try {
        if (useMvs) {
          const surface = await loadMvsSurface();
          if (destroyed) return false;
          mvsSurface = surface;
          return true;
        }
        const response = await fetch(measurementURL('measure.bin'), { headers: authHeaders });
        if (!response.ok) throw new Error(`measure.bin ${response.status}`);
        const length = Number(response.headers.get('Content-Length'));
        if (Number.isFinite(length) && length > MAX_MEASURE_POINTS * 12) {
          throw new Error(t('meas.err.ptsLimit'));
        }
        const buffer = await response.arrayBuffer();
        if (buffer.byteLength < 12 || buffer.byteLength % 12 !== 0) {
          throw new Error(t('meas.err.ptsFormat'));
        }
        const values = new Float32Array(buffer);
        if (values.length > MAX_MEASURE_POINTS * 3) throw new Error(t('meas.err.ptsLimit'));
        for (let i = 0; i < values.length; i += 3) {
          if (!finitePoint(values[i], values[i + 1], values[i + 2])) {
            throw new Error(t('meas.err.ptsCoord'));
          }
        }
        const extras = tileset.asset?.extras;
        try {
          stereoPoints = await stereoFile('stereo.bin', extras?.stereoPoints);
        } catch {
          notify(t('meas.notice.stereoFallback'));
        }
        if (stereoPoints && !destroyed) {
          try {
            detailPoints = await stereoFile('stereo-detail.bin', extras?.detailPoints);
          } catch {
            notify(t('meas.notice.hiResFallback'));
          }
        }
        if (extras?.widePoints && !destroyed) {
          try {
            widePoints = await stereoFile('stereo-wide.bin', extras.widePoints, 1450000, 17);
          } catch {
            notify(stereoPoints ? t('meas.notice.wideFallbackBase') : t('meas.notice.wideFallbackPts'));
          }
        }
        if (widePoints && extras?.depthMaps && !destroyed) {
          try {
            depthMaps = await loadDepthMaps(extras.depthMaps);
          } catch {
            notify(t('meas.notice.mvDepthFallback'));
          }
        }
        if (destroyed) return false;
        gaussianPoints = values;
        return true;
      } catch (error) {
        if (destroyed) return false;
        setStatus(useMvs ? t('meas.err.mvsLoadFail') : t('meas.err.noPhotoPts'));
        notify(String(error?.message || error));
        return false;
      } finally {
        loadingPoints = null;
      }
    })();
    return loadingPoints;
  }

  // Use the centre of the actual depth-buffer pixel, including on Retina
  // screens.  Cesium receives CSS pixels here, not drawing-buffer pixels.
  function pixelCenter(position) {
    const sx = scene.drawingBufferWidth / canvas.clientWidth;
    const sy = scene.drawingBufferHeight / canvas.clientHeight;
    return new C.Cartesian2(
      (Math.floor(position.x * sx) + .5) / sx,
      (Math.ceil(position.y * sy) - .5) / sy,
    );
  }

  function pickMesh(position) {
    if (!scene.pickPositionSupported) {
      setStatus(t('meas.err.unsupported'));
      return null;
    }
    try {
      const picked = scene.pickPosition(pixelCenter(position));
      return picked && finitePoint(picked.x, picked.y, picked.z)
        ? C.Cartesian3.clone(picked) : null;
    } catch {
      return null;
    }
  }

  function rayInModel(position) {
    const worldRay = scene.camera.getPickRay(pixelCenter(position));
    if (!worldRay) return null;
    const inverse = inverseModelFrame();
    const origin = C.Matrix4.multiplyByPoint(inverse, worldRay.origin, new C.Cartesian3());
    const direction = C.Matrix4.multiplyByPointAsVector(
      inverse, worldRay.direction, new C.Cartesian3(),
    );
    if (!finitePoint(origin.x, origin.y, origin.z) ||
        !finitePoint(direction.x, direction.y, direction.z) ||
        C.Cartesian3.magnitudeSquared(direction) < 1e-12) return null;
    C.Cartesian3.normalize(direction, direction);
    return { worldRay, origin, direction };
  }

  function solveSurface(hits, anchor, radius, keepInliers = false, shape = null) {
    let current = hits;
    let fit = null;
    // Fit depth over the click ray's image plane. Three short robust passes
    // reject isolated fringe points without removing complete surroundings.
    for (let pass = 0; pass < 3; pass++) {
      if (current.length < 4) return null;
      let weight = 0;
      let meanU = 0;
      let meanV = 0;
      let meanDepth = 0;
      for (const hit of current) {
        const w = Math.exp(-8 * hit.r2 / (radius * radius));
        weight += w;
        meanU += w * hit.u;
        meanV += w * hit.v;
        meanDepth += w * hit.depth;
      }
      meanU /= weight;
      meanV /= weight;
      meanDepth /= weight;
      let suu = 0;
      let svv = 0;
      let suv = 0;
      let sud = 0;
      let svd = 0;
      for (const hit of current) {
        const w = Math.exp(-8 * hit.r2 / (radius * radius));
        const u = hit.u - meanU;
        const v = hit.v - meanV;
        const d = hit.depth - meanDepth;
        suu += w * u * u;
        svv += w * v * v;
        suv += w * u * v;
        sud += w * u * d;
        svd += w * v * d;
      }
      const determinant = suu * svv - suv * suv;
      const slopeU = determinant > 1e-10
        ? (sud * svv - svd * suv) / determinant : 0;
      const slopeV = determinant > 1e-10
        ? (svd * suu - sud * suv) / determinant : 0;
      const intercept = meanDepth - slopeU * meanU - slopeV * meanV;
      if (!Number.isFinite(intercept)) return null;
      fit = { intercept, slopeU, slopeV };
      if (pass === 2) break;
      const residuals = current.map(hit => Math.abs(
        hit.depth - (intercept + slopeU * hit.u + slopeV * hit.v),
      )).sort((a, b) => a - b);
      const median = residuals[Math.floor(residuals.length / 2)] || 0;
      const limit = Math.max(.025, Math.min(radius * .7, median * 3.5 + .018));
      const filtered = current.filter(hit =>
        Math.abs(hit.depth - (intercept + slopeU * hit.u + slopeV * hit.v)) <= limit);
      if (filtered.length === current.length) break;
      current = filtered;
    }
    if (!fit || fit.intercept <= 0 || Math.abs(fit.intercept - anchor) > Math.max(.35, radius * 1.5)) {
      return null;
    }
    // A noisy depth layer or a sample entirely on one side of the ray is
    // ambiguous at silhouettes. Do not extrapolate the fit over these gaps.
    // The residuals below are measured along the ray, so a sloped surface
    // inflates them by the factor that maps depth onto its normal. Callers
    // that know the surface orientation ask for the vertical thickness, which
    // is the same measurement for a fronto-parallel sheet and a fair one for
    // a roof or floor.
    const slope = Math.hypot(fit.slopeU, fit.slopeV);
    const normalScale = Math.hypot(1, fit.slopeU, fit.slopeV);
    const residuals = [];
    let nearest = Infinity;
    let u = 0, v = 0;
    for (const hit of current) {
      const residual = Math.abs(hit.depth - fit.intercept - fit.slopeU * hit.u - fit.slopeV * hit.v);
      residuals.push(residual);
      nearest = Math.min(nearest, hit.r2);
      u += hit.u;
      v += hit.v;
    }
    residuals.sort((a, b) => a - b);
    const tolerance = Math.max(.075, radius * .31);
    const spread = residuals[Math.floor(current.length * .65)] /
      (shape?.vertical ? normalScale : 1);
    if (slope > (shape?.maxSlope ?? 5) || spread > tolerance) return null;
    if (nearest > (.70 * radius) ** 2 || Math.hypot(u, v) > current.length * radius * .82) return null;
    fit.rms = Math.sqrt(residuals.reduce((sum,x) => sum + x*x, 0) / residuals.length);
    fit.count = current.length;
    if (keepInliers) fit.inliers = current;
    return fit;
  }

  // Evaluate the thickness and effective number of independent
  // splats in each narrow depth band. A thin, translucent foreground
  // can hide an otherwise convincing but much farther stereo surface.
  function compactForeground(hits, far, pixelsPerRadian) {
    let start = 0, total = 0, squared = 0, first = 0, second = 0;
    let candidate = null;
    for (let i = 0; i < hits.length; i++) {
      const hit = hits[i];
      if (hit.d >= far) break;
      const width = Math.max(.14, Math.min(.32, 5 * hit.d / pixelsPerRadian));
      while (start < i && hit.d - hits[start].d > width) {
        const {d, weight} = hits[start++];
        total -= weight;
        squared -= weight * weight;
        first -= d * weight;
        second -= d * d * weight;
      }
      total += hit.weight;
      squared += hit.weight * hit.weight;
      first += hit.d * hit.weight;
      second += hit.d * hit.d * hit.weight;
      if (total < .32 || i - start < 8 || total * total < 3 * squared) continue;
      const depth = first / total;
      const deviation = Math.sqrt(Math.max(0, second / total - depth * depth));
      if (deviation > width * .24) continue;
      if (candidate && candidate.depth + width < depth) break;
      if (!candidate || candidate.weight < total) {
        candidate = {depth, weight: total, count: i + 1 - start, deviation};
      }
    }
    return candidate;
  }

  // Cesium recentres its unpacked positions independently of the tileset
  // transform. Use that local frame for occlusion, keeping the original
  // photo tracks in their own frame for the metric fit.
  function visiblePhotoSurface(ray, pixelsPerRadian, diagnostic) {
    const primitive = tileset.gaussianSplatPrimitive;
    const xyz = primitive?._positions;
    const sizes = primitive?._scales;
    const rgba = primitive?._colors;
    const rotation = primitive?._rotations;
    if (!primitive?._rootTransform || !xyz?.length || sizes?.length !== xyz.length ||
        rgba?.length !== xyz.length / 3 * 4 || rotation?.length !== rgba.length) return undefined;
    const inv = C.Matrix4.inverseTransformation(primitive._rootTransform, new C.Matrix4());
    const origin = C.Matrix4.multiplyByPoint(inv, ray.origin, new C.Cartesian3());
    const dir = C.Matrix4.multiplyByPointAsVector(inv, ray.direction, new C.Cartesian3());
    C.Cartesian3.normalize(dir, dir);
    const contributions = [];
    const grid = indexFor('splats', xyz, 3, sizes);
    const bound = (d, axis) => 3 * Math.sqrt(Math.max(.01, 1.15 * d / pixelsPerRadian)**2 + axis**2);
    visitRay(grid, xyz.length, 3, origin, dir, bound, i => {
      const j = i / 3 * 4 + 3;
      if (rgba[j] < 8) return;
      const x = xyz[i] - origin.x;
      const y = xyz[i + 1] - origin.y;
      const z = xyz[i + 2] - origin.z;
      const d = x * dir.x + y * dir.y + z * dir.z;
      if (d < .01) return;
      const r2 = x*x + y*y + z*z - d*d;
      const pixel = Math.max(.01, 1.15 * d / pixelsPerRadian);
      const a = sizes[i], b = sizes[i + 1], c = sizes[i + 2];
      const outer = Math.max(a, b, c);
      if (r2 > 9 * (pixel * pixel + outer * outer)) return;
      // Inverse quaternion rotates the ray into the ellipsoid frame. Minimise
      // squared Mahalanobis distance along it, with a pixel-sized blur floor.
      const qx = -rotation[j - 3], qy = -rotation[j - 2], qz = -rotation[j - 1], qw = rotation[j];
      const rx = x - d * dir.x, ry = y - d * dir.y, rz = z - d * dir.z;
      const tx = 2 * (qy * rz - qz * ry), ty = 2 * (qz * rx - qx * rz), tz = 2 * (qx * ry - qy * rx);
      const px = rx + qw * tx + qy * tz - qz * ty;
      const py = ry + qw * ty + qz * tx - qx * tz;
      const pz = rz + qw * tz + qx * ty - qy * tx;
      const ux = 2 * (qy * dir.z - qz * dir.y), uy = 2 * (qz * dir.x - qx * dir.z);
      const uz = 2 * (qx * dir.y - qy * dir.x);
      const dx = dir.x + qw * ux + qy * uz - qz * uy;
      const dy = dir.y + qw * uy + qz * ux - qx * uz;
      const dz = dir.z + qw * uz + qx * uy - qy * ux;
      const va = a*a + pixel*pixel, vb = b*b + pixel*pixel, vc = c*c + pixel*pixel;
      const ix = dx / va, iy = dy / vb, iz = dz / vc;
      const denom = dx*ix + dy*iy + dz*iz;
      if (!(denom > 0) || !Number.isFinite(denom)) return;
      const offset = (px*ix + py*iy + pz*iz) / denom;
      if (!Number.isFinite(offset) || d + offset <= 0) return;
      const distance = (px - offset*dx)**2 / va + (py - offset*dy)**2 / vb + (pz - offset*dz)**2 / vc;
      if (distance > 10) return;
      const area = Math.sqrt(((dx*b*c)**2 + (dy*c*a)**2 + (dz*a*b)**2) / (va*vb*vc*denom));
      const weight = rgba[j] / 255 * Math.exp(-.5 * distance) * area;
      if (weight > .001 && Number.isFinite(weight)) contributions.push({ d: d + offset, weight, i });
    });
    if (!contributions.length) return null;
    contributions.sort((a, b) => a.d - b.d || a.i - b.i);
    diagnostic.contributions = contributions;
    if (depthMaps.length) opticalTrace.set(diagnostic, {contributions, pixelsPerRadian});
    // A coherent front layer hides the background. A few low-opacity
    // floaters cannot establish a surface by themselves.
    let start = 0, weight = 0;
    for (let i = 0; i < contributions.length; i++) {
      const hit = contributions[i];
      const span = Math.max(.20, Math.min(.6, hit.d * 7 / pixelsPerRadian));
      weight += hit.weight;
      while (hit.d - contributions[start].d > span) {
        weight -= contributions[start++].weight;
      }
      if (weight < .42) continue;
      // Faint points spread over several metres often indicate a window or
      // the silhouette of an occluded building. Never pick the ground through it.
      let foreground = 0;
      for (let k = 0; k < start && hit.d - contributions[k].d > Math.max(.85, 2 * span); k++) {
        foreground += contributions[k].weight;
      }
      if (foreground > .24) {
        diagnostic.occluded = true;
        diagnostic.obscured = compactForeground(contributions, hit.d + .5 * span, pixelsPerRadian);
        diagnostic.foreground = compactForeground(contributions, hit.d - Math.max(.85, 2 * span), pixelsPerRadian);
        return null;
      }
      const center = hit.d;
      let sum = 0, depth = 0, depth2 = 0, count = 0;
      for (let k = start; k < contributions.length; k++) {
        const h = contributions[k];
        if (h.d > center + span * .55) break;
        sum += h.weight;
        depth += h.weight * h.d;
        depth2 += h.weight * h.d * h.d;
        count++;
      }
      depth /= sum;
      return {depth, weight: sum, count, deviation: Math.sqrt(Math.max(0, depth2 / sum - depth * depth))};
    }
    return null;
  }

  function angularGap(hits) {
    const angles = hits.map(hit => Math.atan2(hit.u, hit.v)).sort((a, b) => a - b);
    let gap = angles[0] + 2 * Math.PI - angles.at(-1);
    for (let i = 1; i < angles.length; i++) gap = Math.max(gap, angles[i] - angles[i - 1]);
    return gap;
  }

  // Independent of splat scale and opacity. Each row stores the result of
  // reprojection across at least two distinct, calibrated stereo pairs.
  // Check for a grazing front face before accepting a single strong
  // background layer. A steep slope spreads depth samples and can merge
  // consecutive strata in a larger footprint. Both spatial resolutions
  // must separately fit a surrounding patch with nearly the same normal.
  function grazingSurface(ray, right, up, first, surface, radius) {
    if (!surface || !first?.strong || !detailPoints || !stereoPoints ||
        surface.weight >= 1 || first.depth - surface.depth < .4) return null;
    const inner = Math.min(radius, Math.max(.14, first.depth * .0032));
    const near = first.depth - Math.max(.68, 3 * inner);
    const low = Math.max(.01, surface.depth - 2);
    function fit(name, cloud) {
      const hits = [];
      visitRay(indexFor(name, cloud, 5), cloud.length, 5, ray.origin, ray.direction, () => inner, i => {
        const x = cloud[i] - ray.origin.x, y = cloud[i + 1] - ray.origin.y, z = cloud[i + 2] - ray.origin.z;
        const depth = x * ray.direction.x + y * ray.direction.y + z * ray.direction.z;
        if (depth < low || depth > near || cloud[i + 4] > .16) return;
        const u = x * right.x + y * right.y + z * right.z;
        const v = x * up.x + y * up.y + z * up.z;
        const r2 = u*u + v*v;
        if (r2 < inner*inner) hits.push({depth, u, v, r2, i});
      });
      if (hits.length < 9 || angularGap(hits) >= .9 * Math.PI) return null;
      hits.sort((a,b) => a.depth - b.depth || a.i - b.i);
      const candidate = solveSurface(hits, hits[Math.floor(hits.length / 2)].depth, 2 * inner);
      if (!candidate || candidate.rms > .105 || candidate.count < .70 * hits.length ||
          candidate.count < 8 || Math.hypot(candidate.slopeU, candidate.slopeV) < 1) return null;
      return candidate;
    }
    const primary = fit('stereo', stereoPoints);
    if (!primary) return null;
    const fine = fit('detail', detailPoints);
    if (!fine || Math.abs(primary.intercept - fine.intercept) > .12 ||
        Math.hypot(primary.slopeU - fine.slopeU, primary.slopeV - fine.slopeV) > .75) return null;
    const depth = (primary.intercept + fine.intercept) / 2;
    if (depth > near || depth > surface.depth + .30 || depth < low) return null;
    return {depth, n: Math.min(primary.count, fine.count), rms: Math.max(primary.rms, fine.rms),
      primary, fine, grazing: true, strong: false};
  }

  function stereoSurface(ray, right, up, pixelsPerRadian, surface, diagnostic, samples) {
    if (!samples) {
      delete diagnostic.contributions;
      return null;
    }
    const dir = ray.direction;
    const layers = [];
    const hits = [];
    const radius = Math.min(.48, Math.max(.24, tileset.boundingSphere.radius * .0068));
    const grid = indexFor(samples === detailPoints ? 'detail' : 'stereo', samples, 5);
    visitRay(grid, samples.length, 5, ray.origin, dir, () => radius, i => {
      const x = samples[i] - ray.origin.x;
      const y = samples[i + 1] - ray.origin.y;
      const z = samples[i + 2] - ray.origin.z;
      const u = x * right.x + y * right.y + z * right.z;
      if (Math.abs(u) > radius) return;
      const v = x * up.x + y * up.y + z * up.z;
      const r2 = u * u + v * v;
      if (r2 > radius * radius) return;
      const depth = x * dir.x + y * dir.y + z * dir.z;
      if (depth > .01) hits.push({i, u, v, r2, depth, pairs: samples[i + 3], scatter: samples[i + 4]});
    });
    hits.sort((a, b) => a.depth - b.depth || a.i - b.i);
    diagnostic.stereoHits = hits.length;
    for (let i = 0; i < hits.length;) {
      let end = i + 1;
      while (end < hits.length && hits[end].depth - hits[end - 1].depth < radius * .65) end++;
      const layer = hits.slice(i, end).sort((a, b) => a.r2 - b.r2);
      i = end;
      if (layer.length < 8 || layer[0].r2 > (.38 * radius)**2) continue;
      const center = layer.slice(0, Math.min(14, layer.length));
      const z = center.map(h => h.depth).sort((a, b) => a - b);
      const anchor = z[Math.floor(z.length / 2)];
      const support = layer.filter(h => Math.abs(h.depth - anchor) < .18 + 2.7 * Math.sqrt(h.r2));
      const fit = solveSurface(support, anchor, radius);
      if (!fit) continue;
      const residual = h => Math.abs(h.depth - fit.intercept - h.u * fit.slopeU - h.v * fit.slopeV);
      const close = support.filter(h => residual(h) < .15);
      if (close.length < 8 || close[0].r2 > (.33 * radius)**2) continue;
      const core = close.slice(0, 14);
      const rms = Math.sqrt(core.reduce((s, h) => s + residual(h)**2, 0) / core.length);
      const pairs = core.reduce((s, h) => s + h.pairs, 0) / core.length;
      const scatter = core.reduce((s, h) => s + h.scatter, 0) / core.length;
      const gap = angularGap(core);
      const centered = gap < Math.PI * 1.05;
      const strong = pairs >= 2.65 && rms < .09 && close.length >= 14 && centered;
      const depth = fit.intercept;
      const bias = Math.hypot(close.reduce((s, h) => s + h.u, 0),
        close.reduce((s, h) => s + h.v, 0)) / (close.length * radius);
      // A truncated neighbourhood at the eave can still cover the central
      // pixel. Check for a distant second surface within its pixel footprint.
      const distant = hits.filter(h => h.depth > depth * 1.10 &&
        h.r2 < Math.max(.07, h.depth * 2.5 / pixelsPerRadian)**2).length;
      const visible = surface && Math.abs(surface.depth - depth) < .65;
      layers.push({depth, pairs, rms, scatter, bias, distant, strong, centered, visible, n: close.length,
        nearest: Math.sqrt(close[0].r2), gap});
    }
    // Test the same pixels against rendered opacity before accepting
    // geometry. A background visible through a weak silhouette is ambiguous.
    const weights = diagnostic.contributions || [];
    delete diagnostic.contributions;
    for (const layer of layers) {
      let transmittance = 1, behind = 1;
      const width = Math.max(.32, 9 * layer.depth / pixelsPerRadian);
      for (const hit of weights) {
        if (Math.abs(hit.d - layer.depth) < width) transmittance *= 1 - hit.weight;
        if (hit.d > layer.depth + 3 * width) behind *= 1 - hit.weight;
      }
      layer.opacity = 1 - transmittance;
      layer.background = 1 - behind;
    }
    diagnostic.layers = layers;
    if (samples === stereoPoints && layers.length === 1 && !diagnostic.foreground &&
        !diagnostic.occluded) {
      const sloping = grazingSurface(ray, right, up, layers[0], surface, radius);
      if (sloping) return sloping;
    }
    // At a silhouette an oblique wall can be dense on one side of a
    // pixel, but the plane fit discards exactly those off-axis samples.
    // Inspect the untrimmed sheets in depth order before trusting a fit.
    // A rear sheet needs all-around support, much larger opacity mass and
    // no centred nearer sheet. Never infer a hit in a depth gap.
    if (hits.length >= 36 && weights.length) {
      const sheets = [];
      for (let i = 0; i < hits.length;) {
        let end = i + 1;
        while (end < hits.length && hits[end].depth - hits[end - 1].depth < .82 * radius) end++;
        const pts = hits.slice(i, end);
        i = end;
        if (pts.length < 8) continue;
        const mid = pts[Math.floor(pts.length / 2)].depth;
        const spread = pts.at(-1).depth - pts[0].depth;
        const bias = Math.hypot(pts.reduce((a, h) => a + h.u, 0),
          pts.reduce((a, h) => a + h.v, 0)) / (radius * pts.length);
        const core = pts.filter(h => h.r2 < (.36 * radius)**2);
        const n = core.length;
        const centroid = n ? core[Math.floor(n / 2)].depth : mid;
        const support = core.reduce((a, h) => a + h.pairs, 0) / Math.max(1, n);
        const scatter = core.reduce((a, h) => a + h.scatter, 0) / Math.max(1, n);
        const width = Math.max(.34, mid * .008);
        const mass = weights.filter(h => Math.abs(h.d - centroid) < width)
          .reduce((a, h) => a + h.weight, 0);
        sheets.push({depth: centroid, bias, n, mass, spread, support, scatter, pts,
          gap: n ? angularGap(core) : 2 * Math.PI});
      }
      if (sheets.length > 1) {
        const back = sheets.at(-1);
        const near = sheets.slice(0, -1);
        const first = near[0];
        const separated = back.depth - near.at(-1).depth > 1.1;
        const biased = near.every(p => p.bias > .245 && p.mass < back.mass * .6);
        const central = back.n >= 6 && back.pts.length >= 48 && back.bias < .16 &&
          back.gap < Math.PI * .91 && back.support >= 3 && back.scatter < .16 &&
          back.mass > 1.5 && back.spread < 2.5;
        if (central && separated && biased && !diagnostic.foreground) {
          const fit = layers.find(h => h.strong && h.bias < .14 && h.opacity > .75 &&
            h.background < .15 && Math.abs(h.depth - back.depth) < .28);
          const occluding = layers.some(h => h.visible && h.n >= 12 &&
            ((h.bias < .2 && h.gap < .75 * Math.PI) ||
             (h.strong && h.rms < .05 && h.pairs >= 4 && h.nearest < radius * .20)));
          const rim = first.bias > .28 && first.spread > .6 && !occluding &&
            first.mass > .25 && first.n >= 3 && back.bias < .085;
          const faint = first.n <= 3 && first.mass < 1 && first.pts.length < back.pts.length * .4;
          if (fit && (rim || faint)) {
            diagnostic.silhouette = {frontBias: first.bias, backBias: back.bias};
            return fit;
          }
          const offAxis = near.every(p => p.bias > .4 && (p.n < 3 || p.gap > Math.PI));
          const diffuse = first.mass < 1 && first.spread > radius * 2 &&
            first.scatter > .10 && first.mass * 3 < back.mass && back.bias < .12 &&
            back.depth - first.depth < back.depth * .03 && back.support >= 4;
          if (!fit && (offAxis || diffuse) && back.mass > 2 && back.pts.length >= 64 &&
              back.n >= 8 && (!occluding || diffuse)) {
            const core = back.pts.filter(h => h.r2 < (.36 * radius)**2);
            const rms = Math.sqrt(core.reduce((a, h) => a + (h.depth - back.depth)**2, 0) / core.length);
            if (rms < Math.min(.32, back.depth * .003) && back.support >= 3.5) {
              diagnostic.silhouette = {frontBias: first.bias, backBias: back.bias};
              return {depth: back.depth, rms, pairs: back.support, n: back.n,
                scatter: back.scatter, strong: false, depthRing: true};
            }
          }
        }
      }
    }
    // Check coherence in a world-space disc corresponding to the
    // central few pixels. Depth clusters alone can join the foreground
    // to a nearly tangent wall at an occluding edge.
    function footprint(depth) {
      const extent = Math.min(radius, Math.max(.14, depth * 6 / pixelsPerRadian));
      const near = hits.filter(h => h.r2 < extent * extent &&
        Math.abs(h.depth - depth) < .125 + 1.6 * Math.sqrt(h.r2)).sort((a, b) => a.r2 - b.r2);
      if (!near.length) return {count: 0};
      const core = near.slice(0, 18);
      const gap = angularGap(core);
      const bias = Math.hypot(near.reduce((a, h) => a + h.u, 0),
        near.reduce((a, h) => a + h.v, 0)) / (near.length * extent);
      return {count: near.length, distance: Math.sqrt(near[0].r2), gap, bias};
    }
    // If the first optical layer has no calibrated depth support,
    // prefer a dense enclosing patch at a slightly greater distance.
    const first = surface || diagnostic.foreground;
    if (first) {
      const front = footprint(first.depth);
      diagnostic.frontFootprint = front;
      for (const layer of layers) {
        const gap = layer.depth - first.depth;
        if (gap < .50 || !layer.strong || layer.opacity < .78 ||
            layer.bias > .14 || layer.pairs < 3 || layer.rms > .08) continue;
        if (gap < Math.max(.8, layer.depth * .022) && front.count < 3 &&
            layer.gap < Math.PI * .75 && layer.n >= 24) {
          diagnostic.shortGap = true;
          return layer;
        }
        // A vertical silhouette has points on only one side, while the
        // continuous surface beyond is sampled all around the centre.
        const nearPlane = layers.some(h => h.visible && h.gap < Math.PI * .75 &&
          h.bias < .20 && h.n >= 12);
        if (!nearPlane && front.gap < Math.PI && gap > 1.2 && layer.background < .12 && layer.n >= 32 &&
            layer.bias < .09 && layer.gap < Math.PI * .68 && front.count >= 6 &&
            front.gap > Math.PI * .60 && front.bias > .14 && front.distance < .12) {
          const back = footprint(layer.depth);
          if (back.count > front.count * 2.3 && back.bias < .13 &&
              back.gap < Math.PI * .6 && back.distance < .09) {
            diagnostic.silhouette = {front, back};
            return layer;
          }
        }
        break;
      }
    }
    for (const layer of layers) {
      if (surface && surface.depth < layer.depth - .65) {
        // A faint ellipsoid can trigger the early opacity test before an
        // opaque, well-surrounded patch. Require a continuous surface behind
        // it at very close range, never a jump to a distant background.
        const isolatedPatch = layer.distant === 0 && layer.rms < .05 &&
          layer.opacity > .93 && layer.bias < .25 && layer.n >= 20;
        const maxWeight = isolatedPatch ? 1.15 : .7;
        if (surface.weight >= maxWeight || layer.depth - surface.depth > 1.10 ||
            !layer.centered || layer.pairs < 2.5 || layer.rms > .07 || layer.opacity < .85) break;
        return layer;
      }
      if (layer.opacity < .08 && !layer.visible) {
        // An opening in the splats alone cannot disprove a foreground
        // stereo surface. Do not snap through such a hole to distant ground.
        if (layer.centered && layer.n >= 16 && layer.rms < .07 &&
            surface && surface.depth > layer.depth * 1.10) {
          diagnostic.hiddenForeground = true;
          return null;
        }
        continue;
      }
      if (layer.centered && layer.bias > .27 && layer.distant > 0 && layer.background > .85) {
        diagnostic.edge = true;
        return null;
      }
      // Only exempt a well-surrounded patch from the translucent
      // foreground ambiguity check. Opacity does not define stereo support.
      const complete = (!diagnostic.occluded || (layer.n >= 40 && layer.bias < .10)) &&
        layer.strong && layer.pairs >= 4 &&
        layer.bias < .18 && layer.gap < Math.PI * .75;
      if (!complete && layer.opacity < .7 && layer.background > .85 && layers.some(
        other => other.centered && other.depth > layer.depth + 1 && other.opacity > .55
      )) {
        diagnostic.ambiguous = true;
        break;
      }
      if (layer.strong || (layer.visible && layer.centered && layer.rms < .09) ||
          (layer.centered && layer.opacity > .70 && layer.background < .25 &&
           layer.rms < .06 && layer.n >= 18 && layer.nearest < .18 * radius)) {
        return layer;
      }
      if (layer.centered && layer.n >= 12) break;
    }
    // A compact optical patch and several calibrated samples can
    // agree even when the area is too small for a sloped-plane fit.
    // Keep a finite footprint in world and screen units and test for
    // an angularly one-sided cluster before accepting its median.
    const patch = surface || diagnostic.obscured;
    if (patch && !diagnostic.ambiguous && patch.weight >= .55 && patch.count >= 8 &&
        patch.deviation < .12) {
      const inner = Math.min(radius * .81, Math.max(.11, 4 * patch.depth / pixelsPerRadian));
      const agreement = hits.filter(h => h.r2 < inner * inner &&
        Math.abs(h.depth - patch.depth) < .20).sort((a, b) => a.r2 - b.r2).slice(0, 16);
      if (agreement.length >= 5 && agreement[0].r2 < (.55 * inner)**2 &&
          angularGap(agreement) < Math.PI * 1.1) {
        const depths = agreement.map(h => h.depth).sort((a, b) => a - b);
        const depth = depths[Math.floor(depths.length / 2)];
        const rms = Math.sqrt(agreement.reduce((s, h) => s + (h.depth - depth)**2, 0) / agreement.length);
        const pairs = agreement.reduce((s, h) => s + h.pairs, 0) / agreement.length;
        const scatter = agreement.reduce((s, h) => s + h.scatter, 0) / agreement.length;
        if (rms < .11 && Math.abs(depth - patch.depth) < .12 && scatter < .12) {
          return {depth, rms, pairs, scatter, n: agreement.length, strong: false, median: true};
        }
      }
    }
    // Narrow continuous features sometimes share a depth cluster
    // with the surrounding wall. Inspect the neighbours intersected
    // by the same small image footprint before using Gaussian depth.
    if (surface && !diagnostic.ambiguous && surface.count >= 5) {
      const closest = hits.filter(h => h.r2 < (.65 * radius)**2 &&
        Math.abs(h.depth - surface.depth) < Math.max(.8, surface.depth * .012))
        .sort((a, b) => a.r2 - b.r2).slice(0, 9);
      if (closest.length >= 7 && angularGap(closest) < Math.PI &&
          closest[0].r2 < (.29 * radius)**2) {
        const depths = closest.map(h => h.depth).sort((a, b) => a - b);
        const depth = depths[Math.floor(depths.length / 2)];
        const rms = Math.sqrt(closest.reduce((s, h) => s + (h.depth - depth)**2, 0) / closest.length);
        const pairs = closest.reduce((s, h) => s + h.pairs, 0) / closest.length;
        const scatter = closest.reduce((s, h) => s + h.scatter, 0) / closest.length;
        const weight = weights.filter(h => Math.abs(h.d - depth) < .28).reduce((s, h) => s + h.weight,0);
        if (rms < .085 && pairs >= 3 && scatter < .10 && weight > .30) {
          return {depth, rms, pairs, scatter, n: closest.length, strong: false, narrowMedian: true};
        }
      }
    }
    // Diffuse foreground scatter can cross the optical threshold
    // without a stereo plane. Look for a dominant nearby optical mode
    // that also has a ring of calibrated depths. Never cross a fitted
    // plane or a genuine foreground/background discontinuity.
    if (surface && surface.weight < 1 && surface.deviation > .085 &&
        layers.every(h => h.opacity < .55 && h.background > .85 && h.scatter > .10)) {
      const span = Math.max(.22, Math.min(.5, 8 * surface.depth / pixelsPerRadian));
      const limit = Math.min(surface.depth * .03, 3);
      const inner = Math.min(radius * .86, Math.max(.12, .003 * surface.depth));
      const samples = hits.filter(h => h.r2 < inner * inner &&
        Math.abs(h.depth - surface.depth) <= limit);
      const modes = weights.filter(h => h.d > surface.depth + span && h.d < surface.depth + limit);
      let best;
      let area = 0, weightedDepth = 0;
      for (let i = 0, begin = 0; i < modes.length; i++) {
        area += modes[i].weight;
        weightedDepth += modes[i].d * modes[i].weight;
        while (modes[i].d - modes[begin].d > span) {
          area -= modes[begin].weight;
          weightedDepth -= modes[begin].d * modes[begin].weight;
          begin++;
        }
        if (area < Math.max(1.1, surface.weight * 2) || area <= (best?.area || 0)) continue;
        const d = weightedDepth / area;
        const near = samples.filter(h => Math.abs(h.depth - d) < span * .5);
        if (near.length < 8 || angularGap(near) > Math.PI) continue;
        const pairs = near.reduce((a, h) => a + h.pairs, 0) / near.length;
        const scatter = near.reduce((a, h) => a + h.scatter, 0) / near.length;
        const rms = Math.sqrt(near.reduce((a, h) => a + (h.depth - d)**2, 0) / near.length);
        if (pairs >= 3 && scatter < .15 && rms < .16 && near.length >= .45 * samples.length) {
          best = {depth: d, area, pairs, rms, scatter, n: near.length, strong: false, opticalMode: true};
        }
      }
      if (best) return best;
    }
    // A thin corner can join two surfaces in a coarse depth cluster.
    // Use the visible depth to seed a second, smaller support plane.
    if (surface && !diagnostic.ambiguous && surface.count >= 5) {
      const inner = hits.filter(h => h.r2 < (.72 * radius)**2 &&
        Math.abs(h.depth - surface.depth) < .22 + Math.sqrt(h.r2));
      if (inner.length >= 8) {
        const fit = solveSurface(inner, surface.depth, radius * .72);
        const pairs = inner.reduce((sum, h) => sum + h.pairs, 0) / inner.length;
        const scatter = inner.reduce((sum, h) => sum + h.scatter, 0) / inner.length;
        // Turbulent depth and an optically weak layer are not
        // independent confirmations of a surface.
        const supported = surface.weight >= .60 || surface.deviation < .085 ||
          (scatter < .09 && angularGap(inner) < Math.PI);
        if (fit && supported && fit.rms < .09 && pairs >= 3 && Math.abs(fit.intercept - surface.depth) < .18) {
          return {depth: fit.intercept, pairs, scatter, rms: fit.rms, n: fit.count,
            strong: false, visible: true, refined: true};
        }
      }
    }
    // Fallback for narrow facets in a depth cluster. Look for the closest
    // coherent patch within the optically visible slab. Neighbours must
    // surround the ray and agree with the rendered surface.
    if (!diagnostic.ambiguous && surface && surface.weight >= .78) {
      const slab = hits.filter(h => Math.abs(h.depth - surface.depth) < .35 &&
        h.r2 < (.85 * radius)**2).sort((a, b) => a.r2 - b.r2);
      if (slab.length >= 6 && slab[0].r2 < (.28 * radius)**2) {
        const fit = solveSurface(slab, surface.depth, radius * .85);
        const pairs = slab.reduce((sum, h) => sum + h.pairs, 0) / slab.length;
        const scatter = slab.reduce((sum, h) => sum + h.scatter, 0) / slab.length;
        const gap = angularGap(slab);
        if (fit && fit.count >= 6 && pairs >= 2.25 && fit.rms < .10 &&
            gap < Math.PI && Math.abs(fit.intercept - surface.depth) < .22) {
          return {depth: fit.intercept, pairs, scatter, rms: fit.rms, n: fit.count,
            strong: false, visible: true, narrow: true};
        }
      }
    }
    return null;
  }

  // An optical lobe can spill over a roof edge even when its centre
  // belongs to a real surface. The dot products below are independent of
  // the orientation of the camera axes in the plane perpendicular to the ray.
  function beyondSilhouette(ray, diagnostic) {
    const front = diagnostic.surface;
    if (!front || diagnostic.hits !== 0 || diagnostic.frontFootprint?.count !== 0 ||
        diagnostic.track || diagnostic.fit || diagnostic.foreground || diagnostic.occluded ||
        diagnostic.ambiguous || !stereoPoints || !detailPoints) return null;
    const far = diagnostic.layers?.find(layer => layer.depth > front.depth + 2 &&
      layer.strong && layer.pairs >= 4 && layer.n >= 40 && layer.opacity > .40 &&
      layer.bias < .14 && layer.gap < .7 * Math.PI && layer.background < .20);
    if (!far) return null;
    const r = Math.max(.18, Math.min(.35, front.depth * .008));
    const d = ray.direction;
    const axis = Math.abs(d.z) < .95 ? {x: d.y, y: -d.x, z: 0} : {x: 0, y: d.z, z: -d.y};
    const h = Math.hypot(axis.x, axis.y, axis.z);
    const u = {x: axis.x / h, y: axis.y / h, z: axis.z / h};
    const v = {x: d.y*u.z - d.z*u.y, y: d.z*u.x - d.x*u.z, z: d.x*u.y - d.y*u.x};
    function oneSide(name, samples) {
      const hits = [];
      let x = 0, y = 0;
      visitRay(indexFor(name, samples, 5), samples.length, 5, ray.origin, d, () => r, i => {
        const a = samples[i] - ray.origin.x, b = samples[i+1] - ray.origin.y, c = samples[i+2] - ray.origin.z;
        if (Math.abs(a*d.x + b*d.y + c*d.z - front.depth) > .35 || samples[i+4] > .16) return;
        const du = a*u.x + b*u.y + c*u.z, dv = a*v.x + b*v.y + c*v.z;
        if (du*du + dv*dv > r*r) return;
        hits.push({u:du, v:dv});
        x += du; y += dv;
      });
      const radius = Math.hypot(x, y);
      if (hits.length < 8 || radius < .40 * r * hits.length || angularGap(hits) <= Math.PI) return null;
      return {x:x / radius, y:y / radius, count:hits.length};
    }
    const coarse = oneSide('stereo', stereoPoints);
    if (!coarse) return null;
    const fine = oneSide('detail', detailPoints);
    if (!fine || coarse.x * fine.x + coarse.y * fine.y < .85) return null;
    const support = cylinderSupport(ray, 'tracks', gaussianPoints, 3, far.depth, r);
    const check = cylinderSupport(ray, 'detail', detailPoints, 5, far.depth, r);
    if (support.count < 5 || support.nearest > r * .60 || check.count < 16 ||
        check.nearest > r * .25 || Math.abs(check.median - far.depth) > .12) return null;
    diagnostic.contour = {coarse, fine, support, check};
    diagnostic.initialDepth = front.depth;
    diagnostic.fit = far;
    diagnostic.method = t('meas.m.dualOuter');
    diagnostic.confidence = t('meas.c.edgeCheck');
    return far.depth;
  }

  // Test the same metric cylinder in each cloud. Stereo passes share
  // cameras, so each must agree on its own and their counts never add.
  function cylinderSupport(ray, name, cloud, stride, depth, radius) {
    const grid = indexFor(name, cloud, stride);
    const z = [];
    let nearest = Infinity;
    visitRay(grid, cloud.length, stride, ray.origin, ray.direction, () => radius, i => {
      const x = cloud[i] - ray.origin.x, y = cloud[i + 1] - ray.origin.y, h = cloud[i + 2] - ray.origin.z;
      const d = ray.direction;
      const t = x * d.x + y * d.y + h * d.z;
      if (Math.abs(t - depth) > .35) return;
      if (stride === 5 && cloud[i + 4] > .16) return;
      const r2 = (x - t * d.x)**2 + (y - t * d.y)**2 + (h - t * d.z)**2;
      if (r2 > radius * radius) return;
      nearest = Math.min(r2, nearest);
      z.push(t);
    });
    if (!z.length) return {count: 0};
    z.sort((a, b) => a - b);
    return {count: z.length, median: z[Math.floor(z.length / 2)], nearest: Math.sqrt(nearest)};
  }

  function corroboratedSurface(ray, diagnostic) {
    const front = diagnostic.surface, track = diagnostic.track;
    if (!front || !stereoPoints || !detailPoints || diagnostic.foreground || diagnostic.occluded ||
        diagnostic.hiddenForeground || diagnostic.ambiguous || diagnostic.edge) return null;
    const weak = front.count < 9 && front.weight < .60 && diagnostic.frontFootprint?.bias > .40;
    const useTrack = weak && track && track.count >= 16 && track.rms < .055 &&
      track.intercept > front.depth && track.intercept - front.depth < Math.min(1.8, front.depth * .025);
    const useFront = front.count >= 16 && front.weight >= .60 && front.deviation < .18 &&
      diagnostic.frontFootprint?.gap < Math.PI && diagnostic.frontFootprint.count >= 10;
    if (!useTrack && !useFront) return null;
    const z = useTrack ? track.intercept : front.depth;
    const radius = Math.min(.25, z * .0045);
    const sparse = cylinderSupport(ray, 'tracks', gaussianPoints, 3, z, radius);
    if (sparse.count < (useTrack ? 12 : 4) || sparse.nearest > .5 * radius) return null;
    if (useTrack && cylinderSupport(ray, 'tracks', gaussianPoints, 3, front.depth, radius).count) return null;
    const coarse = cylinderSupport(ray, 'stereo', stereoPoints, 5, z, radius);
    const fine = cylinderSupport(ray, 'detail', detailPoints, 5, z, radius);
    const good = p => p.count >= 12 && p.nearest < .55 * radius && Math.abs(p.median - z) < .16;
    if (!good(coarse) || !good(fine) || Math.abs(coarse.median - fine.median) > .12) return null;
    diagnostic.support = {sparse, coarse, fine};
    diagnostic.method = useTrack ? t('meas.m.dualPlane') : t('meas.m.dualVis');
    diagnostic.confidence = t('meas.c.localCheck');
    diagnostic.firstReason = diagnostic.reason;
    delete diagnostic.reason;
    return z;
  }

  // Test bounded, camera-facing patches. Empty cells and the space past a
  // silhouette never create a new surface. Adjacent walls need not be coplanar.
  function panelSolution(ray, depth, diagnostic, panels) {
    if (!Array.isArray(panels) || !panels.length || panels.length > 64) return null;
    const {origin, direction} = ray;
    const flags = [];
    for (const panel of panels) {
      if (!panel || !Array.isArray(panel.n) || !Array.isArray(panel.t) ||
          !Array.isArray(panel.origin) || !Array.isArray(panel.shape)) continue;
      const {n, t, a, step, shape, mask} = panel;
      const [nu, nv] = shape;
      if (!Number.isInteger(nu) || !Number.isInteger(nv) || nu < 1 || nv < 1 ||
          nu > 300 || nv > 300 || typeof mask !== 'string' || mask.length !== nu * nv ||
          /[^0-3]/.test(mask) || !/[1-3]/.test(mask) ||
          !Number.isFinite(step) || step < .08 || step > .30 || !Number.isFinite(a) ||
          ![n, t, panel.origin].every(v => v.length === 2 && v.every(Number.isFinite)) ||
          Math.abs(n[0] * t[0] + n[1] * t[1]) > .001 ||
          Math.abs(Math.hypot(...n) - 1) > .001 || Math.abs(Math.hypot(...t) - 1) > .001) continue;
      const incidence = direction.x * n[0] + direction.y * n[1];
      if (incidence > -.16) continue;
      const z = (a - origin.x * n[0] - origin.y * n[1]) / incidence;
      if (!Number.isFinite(z) || z <= .01 || z > tileset.boundingSphere.radius * 5) continue;
      const u = ((origin.x + z * direction.x) * t[0] + (origin.y + z * direction.y) * t[1] -
        panel.origin[0]) / step;
      const v = (origin.z + z * direction.z - panel.origin[1]) / step;
      const margin = Math.min(u, nu - 1 - u);
      if (margin < -7 || v < 0 || v > nv - 1) continue;
      const i = Math.round(u), j = Math.round(v);
      const support = i >= 0 && i < nu ? Number(mask[i * nv + j]) : 0;
      flags.push({depth: z, margin, vMargin: Math.min(v, nv - 1 - v), support, step, incidence});
    }
    flags.sort((a, b) => a.depth - b.depth);
    const surface = diagnostic.surface;
    const fit = diagnostic.fit;
    const limit = surface?.depth ?? diagnostic.foreground?.depth;
    for (const plane of flags) {
      const {depth: z, margin, vMargin, support, step} = plane;
      if (margin < 0 || !support || support > 3) continue;
      // A supported wall can project into a featureless gap. Its interior
      // requires surrounding tracks, nearby measured depths and agreement
      // in at least three originals wherever a stereo cell is missing.
      const interior = support === 1 || support === 3;
      const behind = !depth || depth > z + .65;
      const near = limit && Math.abs(limit - z) < .38;
      const competing = diagnostic.foreground || diagnostic.hiddenForeground;
      const open = (!limit || limit > z - .40) && !competing;
      if (interior && open && behind && (diagnostic.occluded ||
          surface && surface.depth > z - .25 || diagnostic.ambiguous)) {
        return {depth: z, plane, method: t('meas.m.mvFacade')};
      }
      if (support === 2 && !depth && !surface && diagnostic.occluded && !competing &&
          margin > 2 && vMargin > 2 && stereoPoints && detailPoints &&
          diagnostic.layers?.length && diagnostic.layers.every(p => p.depth > z + .5)) {
        const fine = cylinderSupport(ray, 'detail', detailPoints, 5, z, 1.5 * step);
        const coarse = cylinderSupport(ray, 'stereo', stereoPoints, 5, z, 1.5 * step);
        const inside = p => p.count >= 8 && p.nearest < step && Math.abs(p.median-z) < step;
        if (inside(fine) && inside(coarse)) {
          diagnostic.support = {fine, coarse};
          return {depth: z, plane, method: t('meas.m.dualFacade')};
        }
      }
      // Do not move an independent, well-centred stereo fit to a facade
      // just because a wall lies somewhere behind it.
      if (!depth && surface && !competing && (near && surface.count >= 8 ||
          support === 3 && Math.abs(limit - z) < 1 && surface.weight < .8 &&
          diagnostic.layers?.some(h => Math.abs(h.depth - z) < .25 && h.opacity > .75))) {
        return {depth: z, plane, method: t('meas.m.visFacade')};
      }
      if (depth && surface && !competing && support >= 2 &&
          Math.abs(z - depth) < 1 && Math.abs(z - depth) > .19 &&
          ((near && (!fit || fit.bias > .35) && surface.count >= 12) ||
           (interior && !fit && diagnostic.frontFootprint?.gap > Math.PI))) {
        return {depth: z, plane, method: t('meas.m.facadeHit')};
      }
    }
    // Identify optical leakage past a wall end. A second surface has
    // to be observed by stereo, opaque and surrounded on all sides.
    if (fit && depth && surface && diagnostic.layers?.length > 1) {
      for (const plane of flags) {
        const {depth: z, margin, vMargin, step} = plane;
        if (vMargin < 3) continue;
        if (margin < -2.5 && Math.abs(z - depth) < 4.5 * step &&
            fit.distant && fit.background > .9 && !diagnostic.foreground && !diagnostic.hiddenForeground) {
          const back = diagnostic.layers.find(h => h.depth > depth + 1 && h.strong &&
            h.n >= 2 * fit.n && h.bias < .12 && h.gap < Math.PI * .63 &&
            h.opacity > .85 && h.background < .13 && h.rms < .09);
          // A broad rear sheet with substantially lower centroid bias
          // can disambiguate a much smaller, displaced boundary cluster.
          if (back && (diagnostic.frontFootprint?.bias > .20 ||
              back.n >= 3 * fit.n && back.bias * 3 < fit.bias)) {
            return {depth: back.depth, plane, fit: back, method: t('meas.m.facadeOuter')};
          }
        }
        if (margin >= -2 && Math.abs(z - surface.depth) < 1.5 * step &&
            depth > surface.depth + .35 && depth < surface.depth + 1.1 &&
            surface.count >= 12 && surface.deviation < .085 &&
            diagnostic.frontFootprint?.count >= 8 && diagnostic.frontFootprint.gap < .7 * Math.PI) {
          return {depth: surface.depth, plane, method: t('meas.m.optFacade')};
        }
      }
    }
    return null;
  }

  // Project each alternative into the calibrated stereo views. Invalid
  // samples and foreground occluders cannot provide free-space evidence.
  function depthEvidence(ray, depth, maps) {
    const support = [], free = [];
    const {origin, direction} = ray;
    for (const m of maps) {
      const x = origin.x + depth * direction.x - m.center[0];
      const y = origin.y + depth * direction.y - m.center[1];
      const z = origin.z + depth * direction.z - m.center[2];
      const [u, v, w] = m.rotation;
      const distance = w[0] * x + w[1] * y + w[2] * z;
      if (distance <= 0) continue;
      const scale = m.f / distance;
      const a = Math.floor(((u[0] * x + u[1] * y + u[2] * z) * scale + m.cx + .5) / m.step);
      const b = Math.floor(((v[0] * x + v[1] * y + v[2] * z) * scale + m.cy + .5) / m.step);
      if (a < 0 || b < 0 || a >= m.width || b >= m.height) continue;
      const code = m.values[b * m.width + a];
      if (!code) continue;
      const delta = scale * m.baseline - code / 32;
      if (Math.abs(delta) <= .75) support.push([Math.abs(delta), ...m.pair]);
      else if (delta > 1.5) free.push([delta, ...m.pair]);
    }
    // Conservatively count mutually disjoint pairs in each set. Reusing
    // a photograph multiple times cannot increase the count.
    function independent(pairs) {
      const used = new Set();
      pairs.sort((a,b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
      for (const [,a,b] of pairs) {
        if (used.has(a) || used.has(b)) continue;
        used.add(a);
        used.add(b);
      }
      return used.size / 2;
    }
    return {pos: independent(support), neg: independent(free)};
  }

  async function loadDepthMaps(records) {
    const vector = v => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
    if (!Array.isArray(records) || !records.length || records.length > 160) return [];
    let length = 0;
    for (const m of records) {
      if (!m || !Array.isArray(m.pair) || m.pair.length !== 2 ||
          !m.pair.every(Number.isSafeInteger) || m.pair[0] === m.pair[1] ||
          !vector(m.center) || !Array.isArray(m.rotation) || m.rotation.length !== 3 ||
          !m.rotation.every(vector) || ![m.f,m.cx,m.cy,m.baseline].every(Number.isFinite) ||
          m.f <= 0 || m.baseline <= 0 || ![m.width,m.height,m.step].every(
            x => Number.isInteger(x) && x > 0 && x <= 4096)) return [];
      length += m.width * m.height;
    }
    if (length > 64 * 1024 * 1024) return [];
    const response = await fetch(measurementURL('visibility.bin'), {headers: authHeaders});
    if (!response.ok || Number(response.headers.get('Content-Length')) > length * 2) return [];
    const buffer = await response.arrayBuffer();
    if (buffer.byteLength !== length * 2 || destroyed) return [];
    let offset = 0;
    return records.map(m => {
      const values = new Uint16Array(buffer, offset, m.width * m.height);
      offset += values.byteLength;
      return {...m, values};
    });
  }

  function candidatePlanes(ray, cloud, grid) {
    if (!cloud || cloud.length < 35 || cloud.length % 5) return [];
    const {origin: o, direction: d} = ray;
    // Cross the unit ray with its least aligned coordinate axis.
    const dx = Math.abs(d.x), dy = Math.abs(d.y), dz = Math.abs(d.z);
    const axis = dx <= dy && dx <= dz ? [0, d.z, -d.y]
      : dy <= dz ? [-d.z, 0, d.x] : [d.y, -d.x, 0];
    const norm = Math.hypot(...axis);
    if (!(norm > 0)) return [];
    const [ax, ay, az] = axis.map(x => x / norm);
    const bx = d.y*az - d.z*ay, by = d.z*ax - d.x*az, bz = d.x*ay - d.y*ax;
    const hits = [];
    visitRay(grid, cloud.length, 5, o, d, () => .45, i => {
      const x = cloud[i] - o.x, y = cloud[i + 1] - o.y, z = cloud[i + 2] - o.z;
      const t = x*d.x + y*d.y + z*d.z;
      if (!(t > .01)) return;
      const u = x*ax + y*ay + z*az, v = x*bx + y*by + z*bz;
      const r = Math.hypot(u, v);
      if (r < .45) hits.push({i, t, u, v, r, votes: cloud[i + 3], scatter: cloud[i + 4]});
    });
    hits.sort((a, b) => a.t - b.t || a.i - b.i);

    function fit(layer) {
      layer.sort((a, b) => a.r - b.r || a.i - b.i);
      if (layer[0].r > .16) return null;
      const near = layer.slice(0, 14).map(p => p.t).sort((a, b) => a - b);
      const base = (near[(near.length - 1) >> 1] + near[near.length >> 1]) / 2;
      const radius = Math.min(.33, Math.max(.16, layer[Math.min(35, layer.length - 1)].r));
      for (const h of layer) {
        h.y = h.t - base;
        h.prior = Math.sqrt(h.votes) / (1 + (h.scatter / .11)**2) / (1 + (h.r / radius)**2)**1.5;
      }

      let a = 0, b = 0, c = 0;
      for (const scale of [.22, .14, .10, .075]) {
        const width = scale * Math.hypot(a, b, 1);
        let mass = 0, u = 0, v = 0, y = 0, uu = .001, vv = .001, uv = 0, uy = 0, vy = 0;
        for (const h of layer) {
          const error = h.y - (a*h.u + b*h.v + c);
          const w = h.prior / (1 + (error / width)**2);
          h.weight = w;
          mass += w;
          u += w*h.u; v += w*h.v; y += w*h.y;
          uu += w*h.u*h.u; vv += w*h.v*h.v; uv += w*h.u*h.v;
          uy += w*h.u*h.y; vy += w*h.v*h.y;
        }
        // Eliminate the unpenalized intercept before solving for the two slopes.
        uu -= u*u/mass; vv -= v*v/mass; uv -= u*v/mass;
        uy -= u*y/mass; vy -= v*y/mass;
        const det = uu*vv - uv*uv;
        if (!(det > 0)) return null;
        a = (uy*vv - vy*uv) / det;
        b = (vy*uu - uy*uv) / det;
        c = (y - a*u - b*v) / mass;
      }

      const inc = 1 / Math.hypot(a, b, 1);
      if (inc < .25) return null;
      const core = [];
      let mass = 0, sum = 0, u = 0, v = 0, r = 0, votes = 0, scatter = 0;
      for (const h of layer) {
        if (h.r >= radius) break;
        const error = h.y - (a*h.u + b*h.v + c);
        if (Math.abs(error)*inc >= .14) continue;
        core.push(h);
        mass += h.weight;
        sum += h.weight*error*error;
        u += h.u; v += h.v; r += h.r;
        votes += h.votes; scatter += h.scatter;
      }
      const count = core.length;
      if (count < 5 || !(r > 0)) return null;
      const gap = angularGap(core), bias = Math.hypot(u, v) / r, rms = Math.sqrt(sum / mass);
      votes = Math.fround(votes / count);
      if (!(gap < Math.PI && bias < .60 && rms <= .18 && votes >= 2.3)) return null;
      return {depth: base + c, inc, rms, near: core[0].r, count, gap, bias, votes, scatter: scatter / count};
    }

    // Keep separated sheets independent. Visibility is evaluated by the caller.
    const planes = [];
    for (let i = 0; i < hits.length;) {
      let end = i + 1;
      while (end < hits.length && hits[end].t - hits[end - 1].t <= .24) end++;
      if (end - i >= 7) {
        const plane = fit(hits.slice(i, end));
        if (plane) planes.push(plane);
      }
      i = end;
    }
    return planes;
  }

  // Evaluate only accepted rays. Contributions must be front-to-back, in
  // metres along this ray. Planes have already passed the local fit checks.
  // Returning null leaves the point and its original diagnostic untouched.
  function resolveVisibility(ray, depth, planes, contributions, pixelsPerRadian, maps) {
    if (!Number.isFinite(depth) || depth <= 0 || !Number.isFinite(pixelsPerRadian) ||
        pixelsPerRadian <= 0 || !planes?.length || !contributions?.length || !maps?.length ||
        !ray?.origin || !ray?.direction) return null;
    const { origin, direction } = ray;
    if (![origin.x, origin.y, origin.z, direction.x, direction.y, direction.z].every(Number.isFinite) ||
        !(direction.x || direction.y || direction.z)) return null;

    // Sort order determines how much transmittance reaches each primitive.
    // Reject an inconsistent trace instead of mutating a shared render list.
    let previous = 0;
    for (const { d, weight } of contributions) {
      if (!Number.isFinite(d) || d < previous || !Number.isFinite(weight) ||
          weight < 0 || weight > 1) return null;
      previous = d;
    }

    function at(z) {
      const width = Math.max(.10, 4 * z / pixelsPerRadian);
      let trans = 1, alpha = 0, absorbed = 0;
      for (const { d, weight } of contributions) {
        const residual = (d - z) / width;
        if (Math.abs(residual) <= 2) absorbed += trans * weight;
        alpha += trans * weight * Math.exp(-.5 * (residual ** 2));
        trans *= 1 - weight;
      }
      const evidence = depthEvidence(ray, z, maps);
      if (!evidence) return null;
      const { pos, neg } = evidence;
      if (!Number.isSafeInteger(pos) || pos < 0 || !Number.isSafeInteger(neg) || neg < 0) return null;
      return { alpha, absorbed, pos, neg, score: alpha * (pos + 1) / (pos + neg + 2) };
    }

    const original = at(depth);
    if (!original) return null;
    let selected = original;
    let plane = null;
    for (const candidate of planes) {
      if (!Number.isFinite(candidate?.depth) || candidate.depth <= 0) return null;
      const result = at(candidate.depth);
      if (!result) return null;
      // Python max keeps the first equal score, including the current hit.
      if (result.score > selected.score) {
        selected = result;
        plane = candidate;
      }
    }
    // More cameras can see a distant wall than an occluding edge. Only a
    // nearer fitted sheet can invalidate an existing hit by occlusion. It
    // must absorb a majority of the viewing ray within its own depth band.
    if (!plane || depth - plane.depth < .5 || selected.pos < 2 || selected.pos <= selected.neg ||
        selected.neg > original.neg || selected.alpha <= original.alpha || selected.absorbed <= .5) return null;
    return { depth: plane.depth, original, selected, plane };
  }

  // The measured and rendered representations share only their rigid
  // coordinate frame. A missing or uncertain front hit is never retried on
  // a more distant layer, on the rendered splats, or on the depth buffer.
  function pickMvsSurface(position, diagnostic) {
    const reject = message => {
      diagnostic.reason = message;
      return null;
    };
    if (!metersEnabled || !mvsSurface) return reject(t('meas.r.mvsUnavail'));
    const ray = rayInModel(position);
    if (!ray) return reject(t('meas.r.noRay'));
    const {origin:o, direction:d} = ray;
    const {points:a, grid} = mvsSurface;
    const fovy = scene.camera.frustum?.fovy;
    const pitch = fovy > 0 && fovy < Math.PI && scene.drawingBufferHeight > 0
      ? 2 * Math.tan(fovy / 2) / scene.drawingBufferHeight : 0;
    // Include the local supporting patch and a two-pixel silhouette guard
    // in the same pass. A grid cell stores its largest contained disc.
    const patchLimit = .6;
    const extent = (t, r) => Math.max(patchLimit, 2 * r, t * pitch * 2);
    const near = [];
    const directHits = [];
    // Bound scratch space for pathological buffers with coincident discs.
    const maxNear = 16384;
    visitRay(grid, a.length, MVS_STRIDE, o, d, extent, i => {
      if (near.length >= maxNear) return;
      const x = a[i]-o.x, y = a[i+1]-o.y, z = a[i+2]-o.z;
      const t = x*d.x + y*d.y + z*d.z;
      const r = a[i+6];
      if (t + r <= 0) return;
      const u = x-t*d.x, v = y-t*d.y, w = z-t*d.z;
      const dist2 = u*u + v*v + w*w;
      if (dist2 > extent(t,r)**2) return;
      const nx = a[i+3], ny = a[i+4], nz = a[i+5];
      const cosine = nx*d.x + ny*d.y + nz*d.z;
      const delta = (nx*u + ny*v + nz*w) / cosine;
      const depth = t + delta;
      const direct = depth > 0 && dist2 + delta*delta <= r*r;
      const hit = {i, t, r, u, v, w, dist2, nx, ny, nz, cosine, depth, direct,
        views:a[i+7], rms:a[i+8]};
      near.push(hit);
      if (direct) directHits.push(hit);
    });
    if (near.length >= maxNear) return reject(t('meas.r.tooMany'));
    // Fit the measured front sheet at the exact ray. Depth dispersion on a
    // sloped roof is not itself evidence of two distinct surfaces.
    const interpolate = !directHits.length;
    // Interpolate only for a sampling gap, with measured support around the
    // pixel. A real disc behind a hole is still checked for obstruction.
    if (interpolate) {
      for (const h of near) {
        if (h.depth > 0 && h.dist2 + (h.depth-h.t)**2 <= (2*h.r)**2) directHits.push(h);
      }
    }
    if (!directHits.length) return reject(t('meas.r.noDense'));
    directHits.sort((a,b) => a.depth-b.depth || a.i-b.i);
    const first = directHits[0];
    const reliable = h => Math.abs(h.cosine) >= .2 && h.rms <= .15 && h.r <= patchLimit;

    const ax = Math.abs(d.z) < .9 ? -d.y : 0;
    const ay = Math.abs(d.z) < .9 ? d.x : -d.z;
    const az = Math.abs(d.z) < .9 ? 0 : d.y;
    const span = Math.hypot(ax, ay, az);
    const project = h => ({
      u: (ax*h.u + ay*h.v + az*h.w) / span,
      v: ((d.y*az-d.z*ay)*h.u + (d.z*ax-d.x*az)*h.v + (d.x*ay-d.y*ax)*h.w) / span,
      r2: h.dist2, depth: h.t,
    });
    const spread = h => Math.max(.015, Math.min(.075, h.rms / Math.abs(h.cosine)));
    const sheet = [first];
    for (let i = 1; i < directHits.length; i++) {
      const h = directHits[i], prev = directHits[i-1];
      const gap = h.depth - prev.depth;
      const noise = spread(h) + spread(prev);
      if (gap > noise) {
        if (gap < .2 && directHits.length - i >= 2 && gap > 2 * noise) {
          return reject(t('meas.r.conflict'));
        }
        break;
      }
      sheet.push(h);
    }
    if (!sheet.some(reliable)) return reject(t('meas.r.weakAngle'));
    const weight = h => reliable(h) ? Math.abs(h.cosine) * Math.sqrt(h.views) /
      ((.01 + h.rms) * (1 + h.dist2 / (h.r*h.r))) : 0;
    let balance = sheet.reduce((s,h) => s + weight(h), 0) * .5;
    const front = sheet.find(h => (balance -= weight(h)) <= 0);
    const radius = Math.min(patchLimit, Math.max(.10, 4 * front.r, 3 * pitch * front.depth,
                                                 4 * front.rms / Math.abs(front.cosine)));
    const patch = [], solid = [], obstruction = [];
    // Unreliable points never veto a measurement, and one stray disc in front
    // of the ray is not evidence of an occluding contour: only a cluster is.
    let foreground = 0;
    for (const h of near) {
      const offset = h.t - front.depth;
      const error = Math.abs(front.nx*h.u + front.ny*h.v + front.nz*h.w + front.cosine*offset);
      const band = Math.min(.15, Math.max(.03, 2 * Math.hypot(front.rms, h.rms)));
      if (offset < -radius && error > band) {
        if (reliable(h) && h.dist2 <= Math.max(h.r, 2 * pitch * h.t)**2) foreground++;
        if (h.dist2 <= (2*h.r)**2) obstruction.push(project(h));
      }
      // The fit stays on one plane orientation, but the surrounding support
      // must count the adjoining solid faces: a ridge, wall corner or stair
      // edge is a full ring of measured surface, not a floating contour.
      if (h.dist2 + offset*offset <= radius*radius && Math.abs(offset) <= radius &&
          h.dist2 > 1e-12) solid.push(project(h));
      if (!reliable(h) || error > band || h.dist2 + offset*offset > radius*radius ||
          Math.abs(front.nx*h.nx + front.ny*h.ny + front.nz*h.nz) < .75) continue;
      if (h.dist2 > 1e-12) patch.push(project(h));
    }
    if (foreground >= 2) {
      return reject(t('meas.r.nearEdge'));
    }
    if (obstruction.length >= 3 && angularGap(obstruction) <= Math.PI) {
      return reject(t('meas.r.fgGap'));
    }
    // Check the extent of the measured support around the ray.
    const surrounds = hits => hits.length >= 4 && angularGap(hits) < Math.PI;
    const fit = solveSurface(patch, front.depth, radius, true, {vertical:true, maxSlope:6});
    if (!fit || !surrounds(solid)) {
      return reject(t('meas.r.noRing'));
    }
    // A single sample near the silhouette can have many supporting cameras
    // and still represent only one side of the pixel.
    const second = directHits.at(-1).depth - front.depth > radius;
    const margin = .5 * front.depth * pitch;
    if (second || interpolate) {
      for (const [du,dv] of [[margin,0],[-margin,0],[0,margin],[0,-margin]]) {
        if (angularGap(solid.map(h => ({u:h.u+du, v:h.v+dv}))) >= Math.PI) {
          return reject(t('meas.r.fgCross'));
        }
      }
    }
    const {views, rms} = front;
    const depth = fit.intercept;
    const normalScale = Math.hypot(1, fit.slopeU, fit.slopeV);
    // A near frontal sheet keeps its 7.5 cm allowance; an oblique one is
    // compared against its normal thickness, so a steep roof is not judged
    // by the depth spread the angle alone produces.
    if (Math.abs(depth-front.depth) > Math.min(.15,radius) ||
        fit.rms > Math.max(.055 * normalScale, .075)) {
      return reject(t('meas.r.thick'));
    }
    diagnostic.method = t('meas.m.mvDense');
    diagnostic.confidence = t('meas.c.views', { views });
    diagnostic.fit = {depth, views, rms, count:sheet.length, neighbours:fit.count, interpolated:interpolate, planeRms:fit.rms};
    return C.Matrix4.multiplyByPoint(modelFrame(), new C.Cartesian3(
      o.x + depth*d.x, o.y + depth*d.y, o.z + depth*d.z,
    ), new C.Cartesian3());
  }

  function pickGaussian(position, diagnostic = {}) {
    if (useMvs) return pickMvsSurface(position, diagnostic);
    const point = initialPhotoPoint(position, diagnostic);
    const trace = opticalTrace.get(diagnostic);
    if (!point || !trace || !depthMaps.length) return point;
    const ray = rayInModel(position);
    if (!ray) return point;
    const z = C.Cartesian3.distance(point, ray.worldRay.origin);
    const planes = [];
    for (const [key, cloud] of [['wide', widePoints], ['detail', detailPoints], ['stereo', stereoPoints]]) {
      if (cloud) planes.push(...candidatePlanes(ray, cloud, indexFor(key, cloud, 5)));
    }
    const visibility = resolveVisibility(ray, z, planes, trace.contributions, trace.pixelsPerRadian, depthMaps);
    if (!visibility) return point;
    diagnostic.initialDepth = z;
    diagnostic.initialFit = diagnostic.fit;
    diagnostic.visibility = visibility;
    diagnostic.fit = visibility.plane;
    diagnostic.method = t('meas.m.mvVis');
    diagnostic.confidence = t('meas.c.competing');
    return C.Cartesian3.add(ray.worldRay.origin,
      C.Cartesian3.multiplyByScalar(ray.worldRay.direction, visibility.depth, new C.Cartesian3()),
      new C.Cartesian3());
  }

  function initialPhotoPoint(position, diagnostic) {
    const point = pickPhoto(position, diagnostic);
    const panels = tileset.asset?.extras?.facadePatches;
    if (!Array.isArray(panels) || !panels.length) return point;
    const frame = rayInModel(position);
    if (!frame) return point;
    const ray = frame.worldRay;
    const depth = point ? C.Cartesian3.distance(point, ray.origin) : null;
    const selection = panelSolution(frame, depth, diagnostic, panels);
    if (!selection) return point;
    // Keep the competing stereo fit available for inspection. It must not
    // be reported as the fitted depth when the wall intersection prevailed.
    diagnostic.firstReason ||= diagnostic.reason;
    delete diagnostic.reason;
    diagnostic.initialFit = diagnostic.fit;
    diagnostic.initialDepth = depth;
    if (selection.fit) diagnostic.fit = selection.fit;
    else delete diagnostic.fit;
    diagnostic.panel = selection.plane;
    diagnostic.method = selection.method;
    diagnostic.confidence = t('meas.c.facadeCheck');
    return C.Cartesian3.add(ray.origin,
      C.Cartesian3.multiplyByScalar(ray.direction, selection.depth, new C.Cartesian3()),
      new C.Cartesian3());
  }

  // A narrow foreground surface may be under-represented in opacity or
  // absent in the triangulated tracks. In a weak fallback, check the
  // nearest depth sheet independently at each matching resolution.
  function foregroundAgreement(ray, depth, diagnostic) {
    const occluded = diagnostic.occluded && diagnostic.fit?.median;
    const track = diagnostic.track && !diagnostic.fit &&
      diagnostic.layers?.some(f => f.strong && f.depth < depth - 1);
    if ((!occluded && !track) || !detailPoints || !stereoPoints || diagnostic.foreground ||
        diagnostic.hiddenForeground || diagnostic.ambiguous || diagnostic.edge) return null;
    const {origin, direction: d} = ray;
    const r = Math.min(.25, depth * .004);
    const a = Math.abs(d.z) < .95 ? [d.y, -d.x, 0] : [0, d.z, -d.y];
    const s = Math.hypot(...a);
    const [x,y,z] = a.map(t => t / s);
    function front(name, samples) {
      const points = [];
      visitRay(indexFor(name, samples, 5), samples.length, 5, origin, d, () => r, i => {
        if (samples[i+4] > .16) return;
        const X = samples[i]-origin.x, Y = samples[i+1]-origin.y, Z = samples[i+2]-origin.z;
        const t = X*d.x + Y*d.y + Z*d.z;
        if (t < .01 || t > depth - 1) return;
        const u = X*x + Y*y + Z*z;
        const v = X*(d.y*z-d.z*y) + Y*(d.z*x-d.x*z) + Z*(d.x*y-d.y*x);
        if (u*u+v*v <= r*r) points.push({u,v,t,i});
      });
      points.sort((a,b) => a.t - b.t || a.i - b.i);
      // Keep the first connected sheet. A scatter of closer observations
      // is a conflict, not permission to use an arbitrary deeper cluster.
      const end = points.findIndex((p,i) => i && p.t > points[i-1].t + r * 1.5);
      const group = end < 0 ? points : points.slice(0,end);
      if (group.length < (occluded ? 24 : 12) || angularGap(group) >= .65*Math.PI ||
          group.at(-1).t - group[0].t > 4*r) return null;
      const pairs = group.reduce((n,p) => n + samples[p.i+3], 0) / group.length;
      const nearest = group.reduce((m,p) => Math.min(m, Math.hypot(p.u,p.v)), Infinity);
      if (pairs < (occluded ? 3.5 : 2.5) || nearest > r*.45) return null;
      return {count: group.length, median: group[Math.floor(group.length/2)].t, nearest, pairs};
    }
    const coarse = front('stereo', stereoPoints);
    if (!coarse) return null;
    const fine = front('detail', detailPoints);
    if (!fine || Math.abs(coarse.median-fine.median) > .14 ||
        Math.min(coarse.nearest,fine.nearest) > .2*r) return null;
    const z0 = (coarse.median+fine.median)/2;
    if (track && !diagnostic.layers.some(f=>f.strong && Math.abs(f.depth-z0)<.15)) return null;
    if (occluded && diagnostic.layers?.some(f=>f.depth < z0-.4 && f.strong)) return null;
    diagnostic.initialDepth = depth;
    diagnostic.initialFit = diagnostic.fit;
    delete diagnostic.fit;
    diagnostic.support = {coarse,fine};
    diagnostic.method = t('meas.m.dualFront');
    diagnostic.confidence = t('meas.c.occCheck');
    return z0;
  }

  // Accumulate calibrated samples in a narrow metric cylinder, ordered
  // front to back. A separate check against the rendered photo layers
  // prevents filling an unobserved gap with a plausible rear plane.
  function visibleDepth(ray, cloud, grid, contributors, pitch) {
    const { origin: o, direction: d } = ray;
    const points = [];
    const axis = Math.abs(d.z) < 0.95 ? [d.y, -d.x, 0] : [0, d.z, -d.y];
    const norm = Math.hypot(...axis);
    const [ax, ay, az] = axis.map((value) => value / norm);
    const radius = Math.min(0.28, Math.max(0.1, 3 * pitch));
    visitRay(
      grid,
      cloud.length,
      5,
      o,
      d,
      () => radius,
      (i) => {
        const x = cloud[i] - o.x,
          y = cloud[i + 1] - o.y,
          z = cloud[i + 2] - o.z;
        const t = x * d.x + y * d.y + z * d.z;
        if (t <= 0.01) return;
        const r2 = (x - t * d.x) ** 2 + (y - t * d.y) ** 2 + (z - t * d.z) ** 2;
        if (r2 > radius * radius) return;
        const pairs = cloud[i + 3],
          delta = cloud[i + 4];
        const w = (Math.exp((-3 * r2) / (radius * radius)) * Math.sqrt(pairs)) / (1 + (delta / radius) ** 2);
        const u = x * ax + y * ay + z * az;
        const v = x * (d.y * az - d.z * ay) + y * (d.z * ax - d.x * az) + z * (d.x * ay - d.y * ax);
        points.push({ t, depth: t, r2, w, pairs, delta, i, u, v });
      },
    );
    points.sort((a, b) => a.t - b.t || a.i - b.i);

    for (let i = 0; i < points.length;) {
      let j = i + 1;
      while (
        j < points.length &&
        points[j].t - points[j - 1].t < radius &&
        points[j].t - points[i].t < 4 * radius
      )
        j++;
      const group = points.slice(i, j);
      i = j;
      if (group.length < 3) continue;
      // A single connected depth interval can still contain two sides
      // of a step. Fit the surface in the click plane. Test its residual
      // against the reprojected scatter *before* discarding any outlier.
      const mass = group.reduce((s, p) => s + p.w, 0);
      const mean = group.reduce((s, p) => s + p.t * p.w, 0) / mass;
      const fit = solveSurface(group, mean, radius);
      if (!fit) return null;
      const center = fit.intercept;
      let energy = 0;
      const ring = [];
      for (const p of group) {
        const residual = p.t - center - fit.slopeU * p.u - fit.slopeV * p.v;
        const variance = p.delta ** 2 + (pitch / 6) ** 2;
        const normalized = residual ** 2 / variance;
        energy += normalized;
        if (normalized <= 4 && p.r2 > 1e-12) ring.push(p);
      }
      if (energy > 4 * (group.length - 3) || ring.length < 3 || angularGap(ring) >= Math.PI) return null;
      const rms = fit.rms;
      const scatter = group.reduce((s, p) => s + p.w * p.delta, 0) / mass;
      const pairs = group.reduce((s, p) => s + p.w * p.pairs, 0) / mass;
      const nearest = Math.sqrt(group.reduce((r, p) => Math.min(r, p.r2), Infinity));
      const width = Math.min(radius, 2 * Math.hypot(scatter, rms, pitch / 2));
      let trans = 1,
        front = 1,
        back = 1;
      for (const g of contributors) {
        if (g.d < center - width) front *= 1 - g.weight;
        else if (g.d > center + width) back *= 1 - g.weight;
        else trans *= 1 - g.weight;
      }
      const opacity = 1 - trans;
      // Never skip a weak foreground in order to reach a dense rear sheet.
      return {
        depth: center,
        mass,
        pairs,
        nearest,
        rms,
        scatter,
        opacity,
        front: 1 - front,
        background: 1 - back,
        n: group.length,
      };
    }
    return null;
  }

  function wideSurface(depth, diagnostic) {
    const pitch = tileset.asset?.extras?.wideSpacing;
    if ((!depth && diagnostic.occluded) || !widePoints || !Number.isFinite(pitch) || pitch <= 0 ||
        diagnostic.edge || diagnostic.ambiguous || diagnostic.hiddenForeground ||
        diagnostic.silhouette || diagnostic.panel) return null;
    const front = diagnostic.wideLayer;
    if (!front || front.n < 6 || front.mass < 2 || front.nearest > 1.6*pitch ||
        front.rms > 3*pitch || front.scatter > 2*pitch || front.opacity < .5 || front.front > .5) return null;
    if (depth && !(depth > front.depth + Math.max(1, 12*pitch) &&
        (diagnostic.occluded || (diagnostic.surface && Math.abs(diagnostic.surface.depth - front.depth)<.5)))) return null;
    return front;
  }

  function pickPhoto(position, diagnostic = {}) {
    const original = pickLayers(position, diagnostic);
    if (!detailPoints && !widePoints) return original;
    const ray = rayInModel(position);
    if (!ray) return original;
    const previous = original ? C.Cartesian3.distance(original, ray.worldRay.origin) : null;
    const front = wideSurface(previous, diagnostic);
    if (front) {
      diagnostic.initialDepth = previous;
      diagnostic.initialFit = diagnostic.fit;
      diagnostic.firstReason ||= diagnostic.reason;
      delete diagnostic.reason;
      diagnostic.fit = front;
      diagnostic.method = t('meas.m.wideVis');
      diagnostic.confidence = t('meas.c.edgeCheck');
      return C.Cartesian3.add(ray.worldRay.origin,
        C.Cartesian3.multiplyByScalar(ray.worldRay.direction, front.depth, new C.Cartesian3()),
        new C.Cartesian3());
    }
    if (!detailPoints || (!original && !diagnostic.surface)) return original;
    const depth = original ? (foregroundAgreement(ray, previous, diagnostic) ??
      (diagnostic.hits === 0 ? beyondSilhouette(ray, diagnostic) : null)) : corroboratedSurface(ray, diagnostic);
    if (!depth) return original;
    return C.Cartesian3.add(ray.worldRay.origin,
      C.Cartesian3.multiplyByScalar(ray.worldRay.direction, depth, new C.Cartesian3()),
      new C.Cartesian3());
  }

  function pickLayers(position, diagnostic = {}) {
    const hit = photoIntersection(position, diagnostic, stereoPoints);
    if (hit || !detailPoints || diagnostic.edge || diagnostic.hiddenForeground ||
        diagnostic.ambiguous || diagnostic.foreground) return hit;

    // Rectifying the same photographs at higher resolution creates an
    // alternative estimate. Never sum its support with the first pass.
    const other = {};
    const detail = photoIntersection(position, other, detailPoints);
    if (!detail || !other.fit || other.fit.n < 8 || other.fit.rms > .14 ||
        other.fit.scatter > .15 || other.silhouette) return null;
    const firstReason = diagnostic.reason;
    for (const key of Object.keys(diagnostic)) delete diagnostic[key];
    Object.assign(diagnostic, other, {firstReason, method: t('meas.m.fineStereo'),
      confidence: t('meas.c.fineCheck')});
    return detail;
  }

  function photoIntersection(position, diagnostic, samples) {
    const localRay = rayInModel(position);
    if (!localRay || !gaussianPoints) return null;
    const camera = scene.camera;
    const pixelsPerRadian = canvas.clientHeight /
      (2 * Math.tan(camera.frustum.fovy / 2));
    const points = gaussianPoints;
    const surface = visiblePhotoSurface(localRay.worldRay, pixelsPerRadian, diagnostic);
    diagnostic.surface = surface;
    const optical = diagnostic.contributions;
    const pitch = tileset.asset?.extras?.wideSpacing;
    if (widePoints && optical && Number.isFinite(pitch) && pitch > 0) {
      diagnostic.wideLayer = visibleDepth(localRay, widePoints, indexFor('wide', widePoints, 5), optical, pitch);
    }
    const hits = [];
    // A 10-pixel footprint gives enough support for sparse facade tracks,
    // while the depth-layer check prevents a foreground fringe from winning.
    const minRadius = Math.max(.025, tileset.boundingSphere.radius * .00045);
    const maxRadius = Math.max(minRadius * 3, Math.min(1.1, tileset.boundingSphere.radius * .012));
    const farLimit = Math.max(tileset.boundingSphere.radius * 4, 100);
    const upWorld = camera.upWC;
    let up = C.Matrix4.multiplyByPointAsVector(inverseModelFrame(), upWorld, new C.Cartesian3());
    const parallel = Math.abs(C.Cartesian3.dot(up, localRay.direction));
    if (parallel > .98) {
      up = C.Matrix4.multiplyByPointAsVector(inverseModelFrame(), camera.rightWC, new C.Cartesian3());
    }
    C.Cartesian3.normalize(up, up);
    const right = C.Cartesian3.cross(localRay.direction, up, new C.Cartesian3());
    if (C.Cartesian3.magnitudeSquared(right) < 1e-12) return null;
    C.Cartesian3.normalize(right, right);
    C.Cartesian3.cross(right, localRay.direction, up);
    C.Cartesian3.normalize(up, up);

    const stereo = stereoSurface(localRay, right, up, pixelsPerRadian, surface, diagnostic, samples);
    if (diagnostic.hiddenForeground) {
      diagnostic.reason = t('meas.r.holeConflict');
      return null;
    }
    if (diagnostic.edge) {
      diagnostic.reason = t('meas.r.sideBias');
      return null;
    }
    if (stereo && diagnostic.foreground && !diagnostic.shortGap &&
        diagnostic.foreground.depth < stereo.depth - .85) {
      const front = diagnostic.foreground;
      diagnostic.method = t('meas.m.compactFront');
      diagnostic.confidence = t('meas.c.frontEdge');
      return C.Cartesian3.add(localRay.worldRay.origin,
        C.Cartesian3.multiplyByScalar(localRay.worldRay.direction, front.depth, new C.Cartesian3()),
        new C.Cartesian3());
    }
    // Check a depth jump against a second, independently constructed
    // neighbourhood. A roof overhang can be thin in the stereo depth maps
    // while still having a dense, compact optical surface and many nearby
    // track-supported points. Do not jump to the ground through that roof.
    if (stereo && diagnostic.silhouette && surface && stereo.depth > surface.depth + .85 &&
        surface.weight >= 1.15 && surface.deviation < .085 && surface.count >= 9) {
      const nearRadius = Math.min(maxRadius, Math.max(.25, surface.depth * 11 / pixelsPerRadian));
      const tracks = indexFor('tracks', points, 3);
      const front = [];
      visitRay(tracks, points.length, 3, localRay.origin, localRay.direction, () => nearRadius, i => {
        const x = points[i] - localRay.origin.x;
        const y = points[i + 1] - localRay.origin.y;
        const z = points[i + 2] - localRay.origin.z;
        const d = localRay.direction;
        const depth = x*d.x + y*d.y + z*d.z;
        if (Math.abs(depth - surface.depth) > .40) return;
        const u = x*right.x + y*right.y + z*right.z;
        const v = x*up.x + y*up.y + z*up.z;
        const r2 = u*u + v*v;
        if (r2 <= nearRadius**2) front.push({i, depth, u, v, r2});
      });
      if (front.length >= 30) {
        front.sort((a, b) => a.depth - b.depth || a.i - b.i);
        const tracked = solveSurface(front, surface.depth, nearRadius);
        if (tracked && tracked.count >= 24 && tracked.rms < .10 &&
            Math.abs(tracked.intercept - surface.depth) < .35) {
          diagnostic.track = tracked;
          diagnostic.method = t('meas.m.trackFront');
          diagnostic.confidence = t('meas.c.frontCheck');
          return C.Cartesian3.add(localRay.worldRay.origin,
            C.Cartesian3.multiplyByScalar(localRay.worldRay.direction, surface.depth, new C.Cartesian3()),
            new C.Cartesian3());
        }
      }
    }
    if (stereo && (!Number.isFinite(stereo.depth) || stereo.depth <= 0)) {
      diagnostic.reason = t('meas.r.behindCam');
      return null;
    }
    if (stereo) {
      diagnostic.method = stereo.grazing ? t('meas.m.dualSlope') : t('meas.m.stereo');
      diagnostic.fit = stereo;
      // A depth discontinuity is informative even if the chosen plane
      // itself is well supported. Mark these picks for a second view.
      const boundary = diagnostic.shortGap || diagnostic.silhouette || stereo.opticalMode ||
        stereo.grazing || diagnostic.occluded || diagnostic.ambiguous ||
        (stereo.distant > 0 && stereo.background > .85) ||
        (stereo.strong && !stereo.visible && stereo.opacity < .70);
      diagnostic.confidence = boundary ? t('meas.c.mvEdge') :
        stereo.median ? t('meas.c.medCheck') :
        stereo.strong ? t('meas.c.mvStrong') : t('meas.c.mv');
      return C.Cartesian3.add(localRay.worldRay.origin,
        C.Cartesian3.multiplyByScalar(localRay.worldRay.direction, stereo.depth, new C.Cartesian3()),
        new C.Cartesian3());
    }
    if (surface === null) {
      diagnostic.reason = diagnostic.occluded ? t('meas.r.fgOcc') : t('meas.r.noLayer');
      return null;
    }
    const grid = indexFor('tracks', points, 3);
    const bound = d => Math.max(minRadius, Math.min(maxRadius, d * 10 / pixelsPerRadian));
    visitRay(grid, points.length, 3, localRay.origin, localRay.direction, bound, i => {
      const dx = points[i] - localRay.origin.x;
      const dy = points[i + 1] - localRay.origin.y;
      const dz = points[i + 2] - localRay.origin.z;
      const depth = dx * localRay.direction.x + dy * localRay.direction.y + dz * localRay.direction.z;
      if (depth <= .01 || depth > farLimit) return;
      if (surface && Math.abs(depth - surface.depth) > Math.max(.65, maxRadius * 1.7)) return;
      const u = dx * right.x + dy * right.y + dz * right.z;
      const v = dx * up.x + dy * up.y + dz * up.z;
      const radius = Math.max(minRadius, Math.min(maxRadius, depth * 10 / pixelsPerRadian));
      const r2 = u * u + v * v;
      if (r2 <= radius * radius) hits.push({ i, u, v, depth, r2 });
    });
    if (!hits.length && !surface) {
      diagnostic.reason = t('meas.r.noPhoto');
      return null;
    }
    diagnostic.hits = hits.length;
    hits.sort((a, b) => a.depth - b.depth || a.i - b.i);

    // Split only where depth jumps. The closest layer with actual 2-D support
    // is the visible photo surface; isolated tracks and distant surroundings
    // cannot become a measurement by being merely nearest to the ray.
    let start = 0;
    let best = null;
    while (start < hits.length) {
      let end = start + 1;
      // Allow a sloped wall/roof to span the footprint; use a larger gap only
      // when the footprint itself is large.  A fixed tiny gap would split one
      // real facade into unsupported one-point layers.
      const layerGap = Math.max(.08, Math.min(.6, Math.max(
        hits[start].depth * .004,
        Math.min(maxRadius * .45, hits[start].depth * 16 / pixelsPerRadian),
      )));
      while (end < hits.length && hits[end].depth - hits[end - 1].depth <= layerGap) end++;
      const layer = hits.slice(start, end);
      if (layer.length >= 4) {
        const nearest = layer.reduce((a, b) => a.r2 < b.r2 ? a : b);
        const layerRadius = Math.max(minRadius, Math.min(maxRadius,
          nearest.depth * 10 / pixelsPerRadian));
        let minU = Infinity, minV = Infinity, maxU = -Infinity, maxV = -Infinity;
        for (const hit of layer) {
          minU = Math.min(minU, hit.u);
          minV = Math.min(minV, hit.v);
          maxU = Math.max(maxU, hit.u);
          maxV = Math.max(maxV, hit.v);
        }
        const spreadU = maxU - minU;
        const spreadV = maxV - minV;
        const centered = nearest.r2 < (.70 * layerRadius) ** 2;
        if (centered && Math.max(spreadU, spreadV) >= Math.min(.04, layerRadius * .35)) {
          const fit = solveSurface(layer, nearest.depth, layerRadius);
          const centerCount = layer.reduce((count, hit) =>
            count + Number(hit.r2 < (.24 * layerRadius) ** 2), 0);
          // At a silhouette a dense wall behind a handful of marginal
          // samples can be much closer to the ray in screen space. In that
          // case neither surface is reliable enough for a distance reading.
          if (best && nearest.depth - best.fit.intercept > 2 * layerRadius) {
            if ((best.centerCount === 0 && nearest.r2 < (.22 * layerRadius) ** 2) ||
                (best.centerCount < 5 && centerCount > best.centerCount * 5)) {
              diagnostic.reason = t('meas.r.competing');
              return null;
            }
          } else if (!best && fit) {
            best = { fit, centerCount };
          } else if (!best && centerCount >= 3) {
            // A compact opaque visible sheet can still be measured if the
            // sparse tracks on it fail the sloped plane fit.
            if (surface && surface.weight >= 1.15 && surface.deviation < .085 &&
                surface.count >= 9 && Math.abs(surface.depth - nearest.depth) < .20) break;
            diagnostic.reason = t('meas.r.noFit');
            return null;
          }
        }
      }
      start = end;
    }
    diagnostic.track = best?.fit;
    let depth = best?.fit.intercept;
    const supportedTrack = surface && best && best.fit.count >= 30 && best.fit.rms < .055 &&
      surface.weight < .7 && Math.abs(depth - surface.depth) < .95;
    if (surface && !supportedTrack) {
      const tolerance = Math.max(.17, Math.min(.44, .12 + surface.deviation * 2));
      if (!best || Math.abs(depth - surface.depth) > tolerance) {
        const nearTrack = hits.some(hit => Math.abs(hit.depth - surface.depth) < tolerance);
        const continuous = surface.deviation < .085 && surface.weight >= 1.15 && surface.count >= 9;
        if (!continuous && (!nearTrack || surface.deviation > .14 ||
            surface.weight < .60 || surface.count < 4)) {
          // At a fence the first accumulated layer can include part of
          // the ground. Require a separate, thin optical peak, a nearby
          // track and a one-sided competing fit. Do not use a broad
          // translucent cluster when the rear plane surrounds the ray.
          if (optical && surface.weight >= 1.1 && surface.count >= 16 &&
              !diagnostic.ambiguous && !diagnostic.foreground &&
              best && best.fit.rms > .09 && best.fit.intercept > surface.depth + .65 &&
              diagnostic.layers?.some(h => h.depth > surface.depth + .4 && h.bias > .32) &&
              !diagnostic.layers.some(h => h.strong && h.bias < .2)) {
            const peak = compactForeground(optical, surface.depth + .28, pixelsPerRadian);
            if (peak && peak.count >= 10 && peak.weight > .75 && peak.deviation < .08 &&
                Math.abs(peak.depth - surface.depth) < .17 &&
                hits.some(h => h.r2 < .26 ** 2 && Math.abs(h.depth - peak.depth) < .22)) {
              diagnostic.peak = peak;
              diagnostic.method = t('meas.m.compactPeak');
              diagnostic.confidence = t('meas.c.thinCheck');
              return C.Cartesian3.add(localRay.worldRay.origin,
                C.Cartesian3.multiplyByScalar(localRay.worldRay.direction, peak.depth, new C.Cartesian3()),
                new C.Cartesian3());
            }
          }
          diagnostic.reason = diagnostic.ambiguous ? t('meas.r.ambig') : best ? t('meas.r.layerConflict') : t('meas.r.frontWeak');
          return null;
        }
        diagnostic.method = t('meas.m.gsVis');
        depth = surface.depth;
      }
    }
    if (!Number.isFinite(depth) || depth <= 0) {
      diagnostic.reason = t('meas.r.noPlane');
      return null;
    }
    diagnostic.method ||= t('meas.m.localPlane');
    diagnostic.confidence = t('meas.c.local');
    const localPoint = C.Cartesian3.add(
      localRay.origin,
      C.Cartesian3.multiplyByScalar(localRay.direction, depth, new C.Cartesian3()),
      new C.Cartesian3(),
    );
    const worldPoint = C.Matrix4.multiplyByPoint(modelFrame(), localPoint, new C.Cartesian3());
    return finitePoint(worldPoint.x, worldPoint.y, worldPoint.z) ? worldPoint : null;
  }

  function clearSelection() {
    selected = [];
    supportLabels = [];
    firstMarker.hidden = true;
    secondMarker.hidden = true;
    line.setAttribute('hidden', '');
    value.textContent = '—';
    delete value.dataset.meters;
    setStatus(active ? t('meas.ui.pickFirst') : t('meas.ui.idle'));
    requestRender();
  }

  async function activatePhoto() {
    const current = ++generation;
    loading = true;
    setStatus(useMvs ? t('meas.ui.loadingMvs') : t('meas.ui.loadingPts'));
    const ok = await ensureGaussianPoints();
    if (current !== generation || destroyed) return;
    loading = false;
    if (ok) setStatus(t('meas.ui.pickFirst'));
  }

  function toggle() {
    if (!ready || !metersEnabled) return;
    active = !active;
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
    panel.hidden = !active;
    clearSelection();
    generation++;
    loading = false;
    measurementDetail(active);
    if (active && gaussian) activatePhoto();
    requestRender();
  }

  function onClick(event) {
    if (!active || !ready || destroyed || loading) return;
    if (!gaussian && !tileset.tilesLoaded) {
      setStatus(t('meas.ui.loadingMesh'));
      return;
    }
    if (gaussian && !(useMvs ? mvsSurface : gaussianPoints)) return;
    const diagnostic = {};
    const point = gaussian ? pickGaussian(event.position, diagnostic) : pickMesh(event.position);
    if (!point) {
      setStatus(gaussian ? (diagnostic.reason || t('meas.ui.pickInner')) : t('meas.ui.pickLoaded'));
      return;
    }
    if (selected.length === 2) clearSelection();
    selected.push(point);
    if (gaussian) supportLabels.push(diagnostic.confidence || t('meas.c.local'));
    updateOverlay();
    if (selected.length === 1) {
      setStatus(t('meas.ui.pickSecond'));
    } else {
      const distance = C.Cartesian3.distance(selected[0], selected[1]);
      value.dataset.meters = String(distance);
      value.textContent = formatDistance(distance);
      setStatus(gaussian && (useMvs || stereoPoints)
        ? t('meas.ui.doneSupport', { labels: supportLabels.join(' / ') })
        : t('meas.ui.done'));
    }
    requestRender();
  }

  function onPostRender() {
    updateOverlay();
  }

  button.disabled = true;
  button.setAttribute('aria-pressed', 'false');
  panel.hidden = true;
  firstMarker.hidden = true;
  secondMarker.hidden = true;
  line.setAttribute('hidden', '');
  setSourceLabel();
  setStatus(metersEnabled ? t('meas.ui.idle') : t('meas.ui.noScale'));
  handler.setInputAction(onClick, C.ScreenSpaceEventType.LEFT_CLICK);
  reset.addEventListener('click', clearSelection);
  scene.postRender.addEventListener(onPostRender);
  const controller = {
    setReady(valueReady) {
      ready = Boolean(valueReady);
      button.disabled = !ready || !metersEnabled;
      if (!metersEnabled) setStatus(t('meas.ui.noScale'));
    },
    destroy() {
      grids.clear();
      mvsSurface = null;
      depthMaps = [];
      generation++;
      destroyed = true;
      active = false;
      measurementDetail(false);
      if (!handler.isDestroyed()) handler.destroy();
      scene.postRender.removeEventListener(onPostRender);
      reset.removeEventListener('click', clearSelection);
      button.removeEventListener('click', toggle);
    },
  };
  button.addEventListener('click', toggle);
  return controller;
}

// Semantic ray picking over Float32 stride-6 point buffer [x, y, z, class_id, instance_id, confidence]
// reusing buildPickGrid & visitRay in the tileset's local ENU coordinate frame.
export function createSemanticPointPicker({ scene, tileset, canvas }) {
  let cachedBuffer = null;
  let cachedGrid = null;

  function pixelCenter(position) {
    const sx = scene.drawingBufferWidth / canvas.clientWidth;
    const sy = scene.drawingBufferHeight / canvas.clientHeight;
    return new C.Cartesian2(
      (Math.floor(position.x * sx) + .5) / sx,
      (Math.ceil(position.y * sy) - .5) / sy,
    );
  }

  function modelFrame() {
    return tileset?.root?.computedTransform || tileset?.root?.transform || C.Matrix4.IDENTITY;
  }

  function setPoints(pointsFloat32) {
    if (!pointsFloat32 || !pointsFloat32.length) {
      cachedBuffer = null;
      cachedGrid = null;
      return;
    }
    if (cachedBuffer === pointsFloat32) return;
    cachedBuffer = pointsFloat32;
    try {
      cachedGrid = buildPickGrid(pointsFloat32, 6, null);
    } catch {
      cachedGrid = null;
    }
  }

  function pick(position, { hiddenClassIds = [] } = {}) {
    if (!cachedBuffer) return null;
    const worldRay = scene.camera.getPickRay(pixelCenter(position));
    if (!worldRay) return null;
    const frame = modelFrame();
    const inverse = C.Matrix4.inverseTransformation(frame, new C.Matrix4());
    const origin = C.Matrix4.multiplyByPoint(inverse, worldRay.origin, new C.Cartesian3());
    const direction = C.Matrix4.multiplyByPointAsVector(inverse, worldRay.direction, new C.Cartesian3());
    if (!finitePoint(origin.x, origin.y, origin.z) ||
        !finitePoint(direction.x, direction.y, direction.z) ||
        C.Cartesian3.magnitudeSquared(direction) < 1e-12) return null;
    C.Cartesian3.normalize(direction, direction);

    const hiddenSet = hiddenClassIds.length ? new Set(hiddenClassIds.map(Number)) : null;
    const hit = pickSemanticFromBuffer(cachedBuffer, 6, origin, direction, {
      grid: cachedGrid,
      visitRayFn: visitRay,
      hiddenClassSet: hiddenSet,
    });
    if (!hit) return null;
    const localPt = new C.Cartesian3(hit.localPoint[0], hit.localPoint[1], hit.localPoint[2]);
    const worldPoint = C.Matrix4.multiplyByPoint(frame, localPt, new C.Cartesian3());
    return { ...hit, worldPoint };
  }

  return { setPoints, pick };
}
