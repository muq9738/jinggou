/* global Cesium */

import { installModelCamera } from './viewer-camera.js';
import { createRefinementTransition } from './refinement-transition.js';
import { installMeasure } from './viewer-measure.js';
import { installSemanticViewer } from './semantic-viewer.js';
import { initI18n, t, applyI18n, setLang, setTheme, getStagePreset, setStagePreset, onPrefsChange } from './i18n.js';

initI18n();
const __jgEmbedParams = new URLSearchParams(location.search);
if (__jgEmbedParams.get('embed') === '1') {
  document.documentElement.classList.add('jg-embed');
}
window.addEventListener('message', event => {
  if (event.source !== window.parent || event.origin !== location.origin) return;
  const msg = event.data;
  if (!msg || typeof msg !== 'object') return;
  if (msg.type === 'jg:theme' && msg.theme) setTheme(msg.theme);
  if (msg.type === 'jg:lang' && msg.lang) setLang(msg.lang);
});
try {
  if (window.parent && window.parent !== window) {
    window.parent.postMessage({ type: 'jg:ready', jobId: __jgEmbedParams.get('job') || '' }, location.origin);
  }
} catch {}

function applyStageBackdrop(preset = getStagePreset()) {
  document.documentElement.dataset.stageTone = preset.tone;
  for (const btn of document.querySelectorAll('[data-stage]')) {
    const active = btn.dataset.stage === preset.id;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
  }
  if (viewer?.scene) {
    viewer.scene.backgroundColor = C.Color.fromCssColorString(preset.hex);
    viewer.scene.requestRender();
  }
}

document.querySelectorAll('[data-stage]').forEach(btn => {
  btn.addEventListener('click', () => {
    applyStageBackdrop(setStagePreset(btn.dataset.stage));
  });
});

onPrefsChange(() => {
  applyI18n();
  applyStageBackdrop();
  if (gaussian && $('.model-name strong')) $('.model-name strong').textContent = t('viewer.modeGaussian');
  else if (lightweight && $('.model-name strong')) $('.model-name strong').textContent = t('viewer.modeLightCesium');
  if (gaussian && $('#geometry-label')) $('#geometry-label').textContent = t('viewer.splats');
});

const C = Cesium;
const parameters = new URLSearchParams(location.search);
const jobId = parameters.get('job') || '';
const token = parameters.get('token') || '';
const lightweight = parameters.get('mode') === 'light';
const openSemanticOnLoad = parameters.get('semantic') === '1';
const kindParam = parameters.get('kind');
const photoJob = kindParam === 'gaussian' || kindParam === 'mesh';
const gaussian = kindParam === 'gaussian';
const jobURL = `/api/${photoJob ? 'gaussian' : 'conversions'}/jobs/${encodeURIComponent(jobId)}`;
const $ = selector => document.querySelector(selector);

let viewer;
let tileset;
let modelCamera;
let measure;
let semanticViewer;
let refinementTransition;
let ready = false;
let failed = false;
let errorMessage = '';
let warningMessage = '';
let loadedMilliseconds = null;
let activeView = 'orbit';
let noticeTimer;
let anisotropy = 1;
let gaussianSortPromise;
let gaussianDrawCommand;
let renderedFrames = 0;
const loadStarted = performance.now();
const authHeaders = token ? { Authorization: `Bearer ${token}` } : {};
const tilesetURL = `${jobURL}/tiles/${lightweight ? 'preview/' : ''}tileset.json`;

function formatCount(value) {
  const number = value || 0;
  if (number >= 10000) return t('viewer.count.tenThousand', { value: (number / 10000).toFixed(number >= 1000000 ? 0 : 1), raw: number.toLocaleString() });
  return new Intl.NumberFormat('zh-CN').format(number);
}

function setError(error) {
  failed = true;
  ready = false;
  errorMessage = String(error?.message || error || t('viewer.err.unknown'));
  $('#loading').hidden = true;
  $('#error').hidden = false;
  $('#error-message').textContent = errorMessage;
  $('#load-state').textContent = t('viewer.state.failed');
  $('#fit').disabled = true;
}

function showNotice(message) {
  warningMessage = message;
  clearTimeout(noticeTimer);
  $('#notice').textContent = message;
  $('#notice').hidden = false;
  noticeTimer = setTimeout(() => { $('#notice').hidden = true; }, 4200);
}

function closePreview() {
  if (window.parent !== window) {
    window.parent.postMessage({ type: 'close-preview' }, location.origin);
  } else {
    location.href = '/' + (token ? `?token=${encodeURIComponent(token)}` : '');
  }
}

function markActiveView(view) {
  activeView = view;
  document.querySelectorAll('[data-view]').forEach(button => {
    const active = button.dataset.view === view;
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
  });
}

async function setView(view) {
  if (!modelCamera || failed) return;
  markActiveView(view);
  await modelCamera.flyTo(view);
}

async function toggleFullscreen() {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    showNotice(t('viewer.notice.noFullscreen'));
  }
}

async function loadJobName() {
  if (!jobId) return;
  try {
    const response = await fetch(jobURL, { headers: authHeaders });
    if (!response.ok) return;
    const job = await response.json();
    const generic = new Set(['out', 'output', '3dtiles', 'tiles', 'photos', 'jinggou_out', 'mesh', 'gaussian', 'models', 'pc']);
    const clean = s => String(s || '').trim().replace(/-(?:prepared|frames)-[0-9a-f]{16,}$/i, '').trim();
    const pick = p => String(p || '').split(/[\\/]+/).map(clean).filter(Boolean).reverse().find(seg => !generic.has(seg.toLowerCase()) && !/^\d+$/.test(seg) && !/^[a-z]:$/i.test(seg));
    const explicit = clean(job.spec?.name);
    $('#job-name').textContent = (explicit && !generic.has(explicit.toLowerCase())) ? explicit : (pick(job.spec?.output) || pick(job.spec?.input) || job.id);
  } catch {
    $('#job-name').textContent = jobId;
  }
}

// Cesium 1.136 discards splats below two pixels. A continuous ground surface
// then vanishes in a band as the camera pulls back. Keep its subpixel samples
// in this isolated viewer, without changing any of the shared vendor sources.
function preserveSmallSplats() {
  const builder = C.ShaderBuilder?.prototype;
  if (!builder) return;
  const add = builder.addVertexLines;
  builder.addVertexLines = function (lines) {
    if (typeof lines === 'string' && lines.includes('a_splatIndex')) {
      const threshold = 'dot(covVectors.xy, covVectors.xy) < 4.0 && dot(covVectors.zw, covVectors.zw) < 4.0';
      lines = lines.replace(threshold, 'false');
    }
    return add.call(this, lines);
  };
}

// The bundled splat sorter does not request frames when its worker finishes.
// Wake it on completion, then draw the newly created command once.
function wakeGaussianRender() {
  if (!gaussian || failed || !tileset) return;
  const primitive = tileset.gaussianSplatPrimitive;
  if (!primitive || !tileset.statistics.selected) return;
  const promise = primitive._sorterPromise;
  if (promise && promise !== gaussianSortPromise) {
    gaussianSortPromise = promise;
    const wake = () => {
      if (!failed && viewer && !viewer.isDestroyed()) viewer.scene.requestRender();
    };
    promise.then(wake, wake);
  }
  const changed = gaussianDrawCommand !== primitive._drawCommand;
  gaussianDrawCommand = primitive._drawCommand;
  // IDLE=0, WAITING=1, SORTING=2, SORTED=3, ERROR=4 in Cesium 1.136.
  const state = primitive._sorterState;
  if (changed || primitive._needsGaussianSplatTexture || primitive._gaussianSplatTexturePending ||
      state === 1 || state === 3 || state === 4 || (primitive._dirty && !promise)) {
    viewer.scene.requestRender();
  }
}

function updateStatistics() {
  if (!tileset || failed) return;
  const activeTS = semanticViewer?.activeTileset || tileset;
  const stats = activeTS.statistics;
  const pending = stats.numberOfPendingRequests || 0;
  const processing = stats.numberOfTilesProcessing || 0;
  const count = (gaussian ? stats.numberOfPointsSelected : stats.numberOfTrianglesSelected) || 0;
  const visible = count > 0 && (!gaussian || gaussianDrawCommand);
  $('#selected').textContent = formatCount(stats.selected);
  $('#triangles').textContent = formatCount(count);
  if (!ready) {
    $('#loading-detail').textContent = pending + processing > 0
      ? t('viewer.progress.tiles', { pending, processing })
      : t('viewer.progress.firstFrame');
    $('#loading-progress').style.width = `${Math.min(92, 18 + stats.numberOfTilesWithContentReady * 2)}%`;
  }
  if (!ready && visible && stats.selected > 0) {
    ready = true;
    loadedMilliseconds = Math.round(performance.now() - loadStarted);
    if (lightweight) viewer.scene.requestRenderMode = true;
    $('#loading-progress').style.width = '100%';
    $('#loading').hidden = true;
    $('#stats').classList.add('ready');
    $('#fit').disabled = false;
    document.querySelectorAll('[data-view]').forEach(button => { button.disabled = false; });
    measure?.setReady(tileset.asset?.extras?.visualLayers?.mode !== 'combined');
    $('#layer-switch').disabled = false;
    modelCamera?.refreshCenter();
  }
  if (tileset.tilesLoaded && visible && pending === 0 && processing === 0) {
    $('#load-state').textContent = t('viewer.state.ready');
  } else {
    $('#load-state').textContent = pending + processing > 0 ? t('viewer.state.loadingCount', { count: pending + processing }) : t('viewer.state.loading');
  }
  wakeGaussianRender();
}

function patchTextureSampling() {
  const util = C.GltfLoaderUtil;
  if (!util || typeof util.createSampler !== 'function' || util.__modelPreviewAnisotropy) return;
  util.__modelPreviewAnisotropy = true;
  const original = util.createSampler.bind(util);
  util.createSampler = options => {
    const sampler = original(options);
    const supported = Number(C.ContextLimits.maximumTextureFilterAnisotropy || 1);
    anisotropy = Math.min(4, Math.max(1, supported));
    if (anisotropy <= 1) return sampler;
    return new C.Sampler({
      wrapS: sampler.wrapS,
      wrapT: sampler.wrapT,
      minificationFilter: sampler.minificationFilter,
      magnificationFilter: sampler.magnificationFilter,
      maximumAnisotropy: anisotropy,
    });
  };
}

function tilesetOptions(maximumScreenSpaceError) {
  return {
    maximumScreenSpaceError,
    cacheBytes: 800 * 1024 * 1024,
    maximumCacheOverflowBytes: 200 * 1024 * 1024,
    // Traverse REPLACE parents before requesting fine levels on a cold approach.
    skipLevelOfDetail: false,
    foveatedScreenSpaceError: true,
    foveatedConeSize: .25,
    foveatedMinimumScreenSpaceErrorRelaxation: 4,
    foveatedTimeDelay: .1,
    dynamicScreenSpaceError: true,
    dynamicScreenSpaceErrorDensity: .04,
    dynamicScreenSpaceErrorFactor: 4,
    dynamicScreenSpaceErrorHeightFalloff: .25,
    cullWithChildrenBounds: true,
    cullRequestsWhileMoving: false,
    preloadFlightDestinations: true,
    preloadWhenHidden: false,
    enablePick: !lightweight && !gaussian,
    enableShowOutline: false,
    enableDebugWireframe: false,
    backFaceCulling: false,
  };
}

// 自动化与验收只读这份快照，不依赖模型自评或截图猜测。
window.__OSGB_PREVIEW__ = {
  get state() {
    const stats = tileset?.statistics;
    const camera = viewer?.camera;
    return {
      jobId,
      cesiumVersion: C.VERSION,
      ready,
      failed,
      error: errorMessage || null,
      warning: warningMessage || null,
      loadedMilliseconds,
      renderedFrames,
      tilesLoaded: Boolean(tileset?.tilesLoaded),
      selected: stats?.selected || 0,
      triangles: stats?.numberOfTrianglesSelected || 0,
      splats: gaussian ? stats?.numberOfPointsSelected || 0 : 0,
      pending: stats?.numberOfPendingRequests || 0,
      processing: stats?.numberOfTilesProcessing || 0,
      contentReady: stats?.numberOfTilesWithContentReady || 0,
      maximumScreenSpaceError: tileset?.maximumScreenSpaceError || null,
      mode: gaussian ? 'gaussian' : lightweight ? 'light' : 'faithful',
      enablePick: !lightweight && !gaussian,
      resolutionScale: viewer?.resolutionScale || 1,
      activeView,
      anisotropy,
      msaaSamples: viewer?.scene.msaaSamples || 1,
      targetFrameRate: viewer?.targetFrameRate || null,
      semantic: semanticViewer?.state || null,
      camera: camera ? {
        position: [camera.position.x, camera.position.y, camera.position.z],
        heading: camera.heading,
        pitch: camera.pitch,
      } : null,
    };
  },
};

function navigationSphere() {
  const hint = tileset.asset?.extras?.navigationSphere;
  if (!gaussian || !Array.isArray(hint) || hint.length !== 4 || !hint.every(Number.isFinite) ||
      hint[3] <= 0 || hint[3] >= tileset.boundingSphere.radius) return;
  const local = new C.Cartesian3(hint[0], hint[1], hint[2]);
  const center = C.Matrix4.multiplyByPoint(tileset.root.transform, local, new C.Cartesian3());
  if (C.Cartesian3.distance(center, tileset.boundingSphere.center) > tileset.boundingSphere.radius) return;
  return new C.BoundingSphere(center, hint[3]);
}

function bindModel(scene, visible) {
  const layer = tileset.asset?.extras?.visualLayers;
  const combined = layer?.mode === 'combined';
  $('#visual-layers').hidden = !gaussian || !layer;
  if (gaussian && layer) {
    $('#visual-layers').dataset.mode = layer.mode;
    $('#layer-state').textContent = combined ? t('viewer.layer.combined') : t('viewer.layer.photoFit');
    $('#layer-switch').textContent = combined ? t('viewer.layer.switchToPhoto') : t('viewer.layer.switchToCombined');
    $('#measure').title = combined ? t('viewer.measure.disabledCombined') : t('viewer.measure.enabledHint');
  }
  const suppliedRootTransform = tileset.root?.transform;
  const metersEnabled = Boolean(suppliedRootTransform &&
    !C.Matrix4.equals(suppliedRootTransform, C.Matrix4.IDENTITY));
  if (!metersEnabled) {
    tileset.root.transform = C.Transforms.eastNorthUpToFixedFrame(C.Cartesian3.fromDegrees(0, 0));
  }
  measure = installMeasure({
    viewer, scene, tileset, canvas: scene.canvas, gaussian, tilesetURL, authHeaders,
    metersEnabled: metersEnabled && !combined, notify: showNotice,
  });
  semanticViewer?.destroy();
  semanticViewer = null;
  installSemanticViewer({
    viewer, scene, tileset, jobURL, authHeaders, token, gaussian, openOnLoad: openSemanticOnLoad, notify: showNotice,
  }).then(ctrl => { semanticViewer = ctrl; });
  if (lightweight) window.__lightTileset = tileset;
  tileset.tileVisible.addEventListener(tile => visible.add(tile));
  scene.primitives.add(tileset);
  modelCamera = installModelCamera(viewer, tileset, {
    navigationSphere: navigationSphere(),
    onActivity(activity) {
      $('#orbit-reticle').hidden = !activity;
      if (activity) $('#viewport').classList.add('has-interacted');
    },
  });
  tileset.initialTilesLoaded.addEventListener(() => modelCamera?.refreshCenter());
  tileset.tileFailed.addEventListener(error => gaussian
    ? setError(error.message || t('viewer.err.gsLoad'))
    : showNotice(t('viewer.notice.partialTiles')));
  tileset.loadProgress.addEventListener(updateStatistics);
}

function loadModel(url) {
  const resource = new C.Resource({
    url: new URL(url, location.origin).href, headers: authHeaders, retryAttempts: 3,
  });
  return C.Cesium3DTileset.fromUrl(resource, tilesetOptions(Number($('#quality').value)));
}

async function switchLayer(scene, visible) {
  if (!ready || failed || !gaussian || !tileset.asset?.extras?.visualLayers) return;
  const button = $('#layer-switch');
  if (button.disabled) return;
  button.disabled = true;
  const observed = tileset.asset.extras.visualLayers.mode === 'combined';
  const url = observed ? tilesetURL.replace(/tileset\.json$/, 'observed.json') : tilesetURL;
  try {
    const next = await loadModel(url);
    const extras = next.asset?.extras;
    if (extras?.visualLayers?.mode !== (observed ? 'observed' : 'combined') ||
        !extras.mvsSurface || extras.mvsSurface.count !== tileset.asset.extras.mvsSurface?.count ||
        !C.Matrix4.equals(next.root.transform, tileset.root.transform)) {
      next.destroy();
      throw new Error(t('viewer.err.layerMismatch'));
    }
    ready = false;
    $('#loading').hidden = false;
    $('#loading-progress').style.width = '0%';
    measure.destroy();
    modelCamera.destroy();
    scene.primitives.remove(tileset);
    visible.clear();
    gaussianDrawCommand = gaussianSortPromise = undefined;
    tileset = next;
    bindModel(scene, visible);
    scene.requestRender();
  } catch (error) {
    if (!ready) return setError(error);
    button.disabled = false;
    showNotice(error.message || t('viewer.err.layerSwitch'));
  }
}

async function start() {
  if (!jobId) {
    setError(t('viewer.err.missingJobId'));
    return;
  }
  loadJobName();
  try {
    if (gaussian) preserveSmallSplats();
    viewer = new C.Viewer('cesium', {
      animation: false,
      timeline: false,
      baseLayer: false,
      baseLayerPicker: false,
      geocoder: false,
      homeButton: false,
      infoBox: false,
      sceneModePicker: false,
      navigationHelpButton: false,
      fullscreenButton: false,
      selectionIndicator: false,
      requestRenderMode: true,
      maximumRenderTimeChange: Infinity,
      scene3DOnly: true,
      useBrowserRecommendedResolution: false,
      msaaSamples: 4,
      // 保真页的相机交互跟随显示刷新率，停稳后由 requestRenderMode 按需绘制。
      targetFrameRate: lightweight ? 30 : undefined,
      contextOptions: {
        allowTextureFilterAnisotropic: true,
        webgl: { alpha: false, antialias: true, depth: true, powerPreference: 'high-performance' },
      },
    });
    viewer.resolutionScale = 1;
    if (gaussian) {
      $('.model-name strong').textContent = t('viewer.modeGaussian');
      $('#geometry-label').textContent = t('viewer.splats');
      $('.quality').hidden = true;
    }
    if (lightweight) {
      $('.model-name strong').textContent = t('viewer.modeLightCesium');
      $('.quality').hidden = true;
      // 首帧就绪前必须连续渲染，才能完成根节点遍历、GLB/KTX2 解码与首次相机飞行；
      // 就绪后由 updateStatistics 恢复 requestRenderMode 的按需渲染。
      viewer.scene.requestRenderMode = false;
    }
    const scene = viewer.scene;
    scene.globe.show = false;
    scene.globe.showGroundAtmosphere = false;
    scene.skyBox.show = false;
    scene.skyAtmosphere.show = false;
    scene.sun.show = false;
    scene.moon.show = false;
    scene.fog.enabled = false;
    scene.highDynamicRange = false;
    scene.logarithmicDepthBuffer = true;
    scene.postProcessStages.fxaa.enabled = true;
    applyStageBackdrop();
    scene.screenSpaceCameraController.minimumZoomDistance = .5;
    // Photo heights can be below the hidden reference ellipsoid.
    scene.screenSpaceCameraController.enableCollisionDetection = !gaussian;
    // 保留 Cesium 默认日光；固定 ECEF 方向光会让部分地理区域逆光的模型整体偏暗。
    viewer.shadows = false;
    viewer.camera.frustum.near = .05;
    viewer.camera.percentageChanged = .01;
    viewer.cesiumWidget.screenSpaceEventHandler.removeInputAction(C.ScreenSpaceEventType.LEFT_DOUBLE_CLICK);
    Object.assign(scene.canvas.style, {
      userSelect: 'none', webkitUserSelect: 'none', touchAction: 'none',
      webkitTouchCallout: 'none', outline: 'none', webkitTapHighlightColor: 'transparent',
    });
    patchTextureSampling();
    scene.renderError.addEventListener((_, error) => setError(error));
    scene.postRender.addEventListener(() => { renderedFrames++; updateStatistics(); });

    tileset = await loadModel(tilesetURL);
    refinementTransition = createRefinementTransition(scene.canvas);
    const visible = new Set();
    scene.preRender.addEventListener(() => visible.clear());
    scene.postRender.addEventListener(() => {
      refinementTransition.afterRender(visible, scene.camera.viewMatrix, scene.camera.frustum.projectionMatrix);
    });
    bindModel(scene, visible);
    $('#layer-switch').addEventListener('click', () => switchLayer(scene, visible));
    if (lightweight || gaussian || !tileset.root?.transform || C.Matrix4.equals(tileset.root.transform, C.Transforms.eastNorthUpToFixedFrame(C.Cartesian3.fromDegrees(0, 0)))) {
      // 等首个实际渲染帧，确保根节点包围体已参与相机定位，再执行首次飞行。
      await new Promise(resolve => {
        scene.postRender.addEventListener(function once() {
          scene.postRender.removeEventListener(once);
          resolve();
        });
        scene.requestRender();
      });
    }
    await modelCamera.flyTo('orbit');
    scene.requestRender();
  } catch (error) {
    setError(error);
  }
}

$('#close').addEventListener('click', closePreview);
$('#fit').addEventListener('click', () => setView(gaussian ? 'all' : 'orbit'));
$('#fullscreen').addEventListener('click', toggleFullscreen);
$('#retry').addEventListener('click', () => location.reload());
document.querySelectorAll('[data-view]').forEach(button => {
  button.addEventListener('click', () => setView(button.dataset.view));
});
$('#quality').addEventListener('input', event => {
  const value = Number(event.target.value);
  if (tileset) {
    tileset.maximumScreenSpaceError = value;
    tileset.dynamicScreenSpaceErrorFactor = value <= 8 ? 2 : value >= 24 ? 6 : 4;
    viewer?.scene.requestRender();
  }
});
window.addEventListener('keydown', event => {
  if (event.target instanceof HTMLSelectElement || event.target instanceof HTMLInputElement) return;
  if (event.key.toLowerCase() === 'h') setView(gaussian ? 'all' : 'orbit');
  if (event.key.toLowerCase() === 'f') toggleFullscreen();
  if (event.key === '2') setView('top');
  if (event.key === 'Escape' && !document.fullscreenElement && window.parent !== window) closePreview();
});
window.addEventListener('beforeunload', () => {
  clearTimeout(noticeTimer);
  refinementTransition?.dispose();
  modelCamera?.destroy();
  measure?.destroy();
  semanticViewer?.destroy();
  if (tileset && !tileset.isDestroyed()) tileset.trimLoadedTiles();
  if (viewer && !viewer.isDestroyed()) viewer.destroy();
});

start();
