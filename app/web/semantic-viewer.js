/* global Cesium */

import {
  SEMANTIC_CLASSES,
  buildAssetTree,
  buildCesiumSemanticStyleSpec,
  buildOverridePayload,
  colorForSemanticPoint,
  computeInstanceMetrics,
  computeSceneSummary,
  getClassInfo,
  className,
  indexManifestInstances,
} from './semantic-logic.js';
import { createSemanticPointPicker } from './viewer-measure.js';
import { t, localeCode } from './i18n.js';

const C = Cesium;

function stageLabelFor(stage) {
  const key = `sem.stage.${stage}`;
  const val = t(key);
  return val === key ? '' : val;
}

export async function installSemanticViewer({
  viewer,
  scene,
  tileset,
  jobURL,
  authHeaders = {},
  token = '',
  gaussian = false,
  openOnLoad = false,
  notify = () => {},
}) {
  const toggleBtn = document.querySelector('#semantic-toggle');
  const panel = document.querySelector('#semantic-panel');
  if (!toggleBtn || !panel) return { active: false, destroy() {} };

  const $ = sel => panel.querySelector(sel);
  const onboardEl = $('#semantic-onboard');
  const studioEl = $('#semantic-studio');
  const presetSel = $('#semantic-preset');
  const runtimeHintEl = $('#semantic-runtime-hint');
  const startBtn = $('#semantic-start-btn');
  const progressBoxEl = $('#semantic-progress-box');
  const progressStageEl = $('#semantic-progress-stage');
  const progressElapsedEl = $('#semantic-progress-elapsed');
  const progressBarEl = $('#semantic-progress-bar');

  const covPillEl = $('#semantic-coverage-pill');
  const undoBtn = $('#semantic-undo-btn');
  const resetBtn = $('#semantic-reset-btn');
  const tabButtons = [...panel.querySelectorAll('.sem-tab')];
  const tabPanels = {
    overview: $('#sem-tab-overview'),
    tree: $('#sem-tab-tree'),
    export: $('#sem-tab-export'),
  };

  const kpiGridEl = $('#semantic-kpi-grid');
  const modeSegButtons = [...panel.querySelectorAll('#semantic-mode-seg button')];
  const modeSel = $('#semantic-mode');
  const hideMovablesBtn = $('#semantic-hide-movables');
  const showAllBtn = $('#semantic-show-all');
  const classListEl = $('#semantic-class-list');

  const pickBtn = $('#semantic-pick-mode');
  const multiChk = $('#semantic-multi-select');
  const searchInput = $('#semantic-instance-search');
  const cutBannerEl = $('#semantic-cut-banner');
  const cutHintEl = $('#semantic-cut-hint');
  const cutCancelBtn = $('#semantic-cut-cancel');
  const instListEl = $('#semantic-instance-list');
  const selCardEl = $('#semantic-selection-card');
  const reclassSel = $('#semantic-reclassify-class');
  const reclassBtn = $('#semantic-reclassify-btn');
  const cutLineBtn = $('#semantic-cutline-btn');
  const mergeBtn = $('#semantic-merge-btn');
  const splitMethodSel = $('#semantic-split-method');
  const splitBtn = $('#semantic-split-btn');

  const exportSurveyBtn = $('#semantic-export-survey');
  const exportCleanBtn = $('#semantic-export-clean');
  const exportSelBtn = $('#semantic-export-selected');
  const exportClassBtn = $('#semantic-export-classes');
  const exportAllBtn = $('#semantic-export-all');
  const exportResultsEl = $('#semantic-export-results');
  const statusEl = $('#semantic-status');

  let destroyed = false;
  let manifest = null;
  let index = indexManifestInstances(null);
  let statusInfo = null;
  let activeTab = 'overview';
  let mode = 'true-color';
  let pickActive = false;
  let multiSelect = false;
  let isolatedClassId = null;
  const hiddenClassIds = new Set();
  let selectedIds = [];
  let searchQuery = '';
  let busy = false;
  let cutLineMode = false;
  let cutLineP0 = null;
  let pollTimer = null;
  let pollStartedAt = 0;

  let semanticTileset = null;
  let semanticTilesetLoading = null;
  let pointsBuffer = null;
  let pointsLoading = null;
  let pointCollection = null;
  let overlayLines = null;
  const pointPicker = createSemanticPointPicker({ scene, tileset, canvas: scene.canvas });
  const handler = new C.ScreenSpaceEventHandler(scene.canvas);

  reclassSel.replaceChildren(
    ...SEMANTIC_CLASSES.map(c => new Option(`${c.id}: ${className(c, t)}`, String(c.id))),
  );
  reclassSel.value = '5';

  function withDownloadToken(url) {
    const sep = url.includes('?') ? '&' : '?';
    let next = `${url}${sep}download=1`;
    if (token) next += `&token=${encodeURIComponent(token)}`;
    return next;
  }

  function setStatus(text, isError = false) {
    if (!statusEl) return;
    statusEl.textContent = text || '';
    statusEl.classList.toggle('error', Boolean(isError));
  }

  function requestRender() {
    if (!destroyed && viewer && !viewer.isDestroyed()) scene.requestRender();
  }

  function modelTransform() {
    return tileset.root?.computedTransform || tileset.root?.transform || C.Matrix4.IDENTITY;
  }

  function localToWorld(pt) {
    return C.Matrix4.multiplyByPoint(
      modelTransform(),
      new C.Cartesian3(pt[0], pt[1], pt[2]),
      new C.Cartesian3(),
    );
  }

  function worldToLocal(cartesian) {
    const inv = C.Matrix4.inverse(modelTransform(), new C.Matrix4());
    const local = C.Matrix4.multiplyByPoint(inv, cartesian, new C.Cartesian3());
    return [local.x, local.y, local.z];
  }

  function ensureOverlayLines() {
    if (!overlayLines) {
      overlayLines = new C.PolylineCollection();
      scene.primitives.add(overlayLines);
    }
    return overlayLines;
  }

  function updateOverlayWireframes() {
    if (destroyed) return;
    if (!overlayLines && selectedIds.length === 0 && !cutLineP0) return;
    const lines = ensureOverlayLines();
    lines.removeAll();
    const boxColor = C.Color.fromCssColorString('#fff13b').withAlpha(0.95);
    const cutColor = C.Color.fromCssColorString('#ff4d3d').withAlpha(0.98);

    for (const iid of selectedIds) {
      const rec = index.byId.get(iid);
      const m = computeInstanceMetrics(rec);
      if (!m) continue;
      const bot = m.bottomCorners.map(localToWorld);
      const top = m.topCorners.map(localToWorld);
      lines.add({
        positions: [...bot, bot[0]],
        width: 2,
        material: C.Material.fromType('Color', { color: boxColor }),
      });
      lines.add({
        positions: [...top, top[0]],
        width: 2,
        material: C.Material.fromType('Color', { color: boxColor }),
      });
      for (let i = 0; i < 4; i++) {
        lines.add({
          positions: [bot[i], top[i]],
          width: 1.5,
          material: C.Material.fromType('Color', { color: boxColor }),
        });
      }
    }

    if (cutLineMode && cutLineP0) {
      const zLo = cutLineP0[2] - 2.0;
      const zHi = cutLineP0[2] + 4.0;
      lines.add({
        positions: [
          localToWorld([cutLineP0[0], cutLineP0[1], zLo]),
          localToWorld([cutLineP0[0], cutLineP0[1], zHi]),
        ],
        width: 3,
        material: C.Material.fromType('Color', { color: cutColor }),
      });
    }
    requestRender();
  }

  function flyToInstance(rec) {
    const m = computeInstanceMetrics(rec);
    if (!m || !viewer || viewer.isDestroyed()) return;
    const center = localToWorld(m.centerLocal);
    const sphere = new C.BoundingSphere(center, m.radius);
    const range = Math.max(m.radius * 2.8, 14.0);
    viewer.camera.flyToBoundingSphere(sphere, {
      duration: 0.65,
      offset: new C.HeadingPitchRange(viewer.camera.heading, -0.68, range),
    });
  }

  function switchTab(name) {
    activeTab = name;
    for (const btn of tabButtons) {
      const on = btn.dataset.semTab === name;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-selected', String(on));
    }
    for (const [key, el] of Object.entries(tabPanels)) {
      if (el) el.hidden = key !== name;
    }
  }

  function setMode(nextMode) {
    mode = nextMode;
    if (modeSel) modeSel.value = nextMode;
    for (const btn of modeSegButtons) {
      btn.classList.toggle('active', btn.dataset.mode === nextMode);
    }
    applyVisualStyle();
  }

  function exitCutLineMode() {
    cutLineMode = false;
    cutLineP0 = null;
    if (cutBannerEl) cutBannerEl.hidden = true;
    if (cutLineBtn) cutLineBtn.classList.remove('active');
    updateOverlayWireframes();
  }

  async function ensurePointsBuffer(forceReload = false) {
    if (pointsBuffer && !forceReload) return pointsBuffer;
    if (pointsLoading && !forceReload) return pointsLoading;
    pointsLoading = (async () => {
      try {
        setStatus(t('sem.status.loadingPoints'));
        const target = gaussian ? 'auto' : 'points';
        const resp = await fetch(`${jobURL}/semantic/points?target=${target}&maxPoints=400000`, {
          headers: authHeaders,
        });
        if (!resp.ok) throw new Error(t('sem.status.pointsReqErr', { status: resp.status }));
        const raw = await resp.arrayBuffer();
        const arr = new Float32Array(raw);
        if (arr.length % 6 !== 0) throw new Error(t('sem.status.pointsLenErr'));
        if (destroyed) return null;
        pointsBuffer = arr;
        pointPicker.setPoints(arr);
        setStatus('');
        return arr;
      } catch (err) {
        setStatus(err.message || t('sem.status.pointsLoadErr'), true);
        return null;
      } finally {
        pointsLoading = null;
      }
    })();
    return pointsLoading;
  }

  async function ensureSemanticTileset() {
    const rel = manifest?.bindings?.tileset_mesh_3d?.tileset_json;
    if (gaussian || !rel) return null;
    if (semanticTileset) return semanticTileset;
    if (semanticTilesetLoading) return semanticTilesetLoading;
    semanticTilesetLoading = (async () => {
      try {
        setStatus(t('sem.status.loadingTiles'));
        const url = new URL(`${jobURL}/semantic/files/${rel}`, location.origin).href;
        const resource = new C.Resource({ url, headers: authHeaders, retryAttempts: 2 });
        const next = await C.Cesium3DTileset.fromUrl(resource, {
          maximumScreenSpaceError: tileset.maximumScreenSpaceError || 16,
          enablePick: true,
          backFaceCulling: false,
        });
        if (destroyed) {
          next.destroy();
          return null;
        }
        const semTransform = next.root?.transform;
        if (!semTransform || C.Matrix4.equals(semTransform, C.Matrix4.IDENTITY)) {
          next.root.transform = C.Matrix4.clone(modelTransform());
        }
        semanticTileset = next;
        scene.primitives.add(semanticTileset);
        setStatus('');
        return semanticTileset;
      } catch (err) {
        setStatus(t('sem.status.tilesFallback', { err: err.message || err }), true);
        return null;
      } finally {
        semanticTilesetLoading = null;
      }
    })();
    return semanticTilesetLoading;
  }

  function rebuildPointCollection(arr) {
    if (!arr) return;
    if (!pointCollection) {
      pointCollection = new C.PointPrimitiveCollection();
      scene.primitives.add(pointCollection);
    }
    pointCollection.removeAll();
    const frame = modelTransform();
    const selectedSet = new Set(selectedIds);
    const local = new C.Cartesian3();
    for (let i = 0; i < arr.length; i += 6) {
      const cid = Math.round(arr[i + 3]);
      if (hiddenClassIds.has(cid)) continue;
      const iid = Math.round(arr[i + 4]);
      const conf = arr[i + 5];
      local.x = arr[i];
      local.y = arr[i + 1];
      local.z = arr[i + 2];
      const world = C.Matrix4.multiplyByPoint(frame, local, new C.Cartesian3());
      const [r, g, b, a] = colorForSemanticPoint({
        classId: cid,
        instanceId: iid,
        confidence: conf,
        mode: mode === 'true-color' ? 'instance' : mode,
        selectedSet,
      });
      const isSelected = iid > 0 && selectedSet.has(iid);
      pointCollection.add({
        position: world,
        pixelSize: isSelected ? 6 : 4,
        color: C.Color.fromBytes(r, g, b, a),
      });
    }
  }

  async function applyVisualStyle() {
    if (destroyed || !manifest) return;
    const styleSpec = buildCesiumSemanticStyleSpec({
      mode,
      hiddenClassIds: [...hiddenClassIds],
      selectedInstanceIds: selectedIds,
    });
    const useSemanticMesh = Boolean(!gaussian && manifest?.bindings?.tileset_mesh_3d?.tileset_json && styleSpec);
    if (useSemanticMesh) {
      const sTiles = await ensureSemanticTileset();
      if (sTiles && !destroyed) {
        tileset.show = false;
        sTiles.show = true;
        sTiles.style = new C.Cesium3DTileStyle(styleSpec);
        if (pointCollection) pointCollection.show = false;
        updateOverlayWireframes();
        requestRender();
        return;
      }
    }

    if (semanticTileset) {
      semanticTileset.show = false;
      semanticTileset.style = undefined;
    }
    tileset.show = true;

    if (!styleSpec) {
      if (pointCollection) pointCollection.show = false;
      updateOverlayWireframes();
      requestRender();
      return;
    }

    const arr = await ensurePointsBuffer();
    if (arr && !destroyed) {
      rebuildPointCollection(arr);
      if (pointCollection) pointCollection.show = true;
    }
    updateOverlayWireframes();
    requestRender();
  }

  function renderOverviewKpis() {
    const sum = computeSceneSummary(manifest);
    if (covPillEl) {
      covPillEl.textContent = t('sem.covPill', { pct: (sum.labeledRatio * 100).toFixed(1), count: sum.totalInstances });
    }
    if (undoBtn) undoBtn.disabled = busy || sum.revisionsCount === 0;
    if (resetBtn) resetBtn.disabled = busy || sum.revisionsCount === 0;
    if (undoBtn) {
      undoBtn.textContent = sum.revisionsCount > 0 ? t('sem.undoCount', { count: sum.revisionsCount }) : t('sem.undo');
    }
    if (!kpiGridEl) return;
    const cards = [
      [t('sem.kpi.buildings'), t('sem.kpi.buildingsCount', { count: sum.buildingCount }), `${sum.buildingAreaM2.toFixed(0)} m²`],
      [t('sem.kpi.roofs'), t('sem.kpi.roofsCount', { count: sum.roofCount }), `${sum.roofAreaM2.toFixed(1)} m²`],
      [t('sem.kpi.solar'), t('sem.kpi.solarCount', { count: sum.solarCount }), `${sum.solarAreaM2.toFixed(1)} m²`],
      [t('sem.kpi.treesVehicles'), `${sum.treeCount} / ${sum.vehicleCount}`, t('sem.kpi.courtyardCount', { count: sum.courtyardCount })],
    ];
    kpiGridEl.replaceChildren(...cards.map(([label, val, sub]) => {
      const el = document.createElement('div');
      el.className = 'sem-kpi';
      el.innerHTML = `<span>${label}</span><b>${val}</b><small>${sub}</small>`;
      return el;
    }));
  }

  function renderClassList() {
    const classCounts = manifest?.coverage_summary?.class_counts || {};
    const rows = SEMANTIC_CLASSES.filter(c => Number(classCounts[String(c.id)] || 0) > 0 || [5, 6, 7, 8, 2, 1].includes(c.id));
    if (hideMovablesBtn) {
      const movHidden = hiddenClassIds.has(10) && hiddenClassIds.has(11);
      hideMovablesBtn.classList.toggle('active', movHidden);
    }
    classListEl.replaceChildren(...rows.map(c => {
      const count = Number(classCounts[String(c.id)] || 0);
      const visible = !hiddenClassIds.has(c.id);
      const row = document.createElement('div');
      row.className = 'sem-class-row';

      const label = document.createElement('label');
      label.className = 'sem-class-label';
      const chk = document.createElement('input');
      chk.type = 'checkbox';
      chk.checked = visible;
      chk.addEventListener('change', () => {
        isolatedClassId = null;
        if (chk.checked) hiddenClassIds.delete(c.id);
        else hiddenClassIds.add(c.id);
        renderClassList();
        renderInstanceTree();
        applyVisualStyle();
      });
      const swatch = document.createElement('i');
      swatch.className = 'sem-swatch';
      swatch.style.background = c.hex;
      const nameSpan = document.createElement('span');
      nameSpan.textContent = `${className(c, t)}${count ? ` (${count.toLocaleString(localeCode())})` : ''}`;
      label.append(chk, swatch, nameSpan);

      const isoBtn = document.createElement('button');
      isoBtn.type = 'button';
      isoBtn.className = `sem-iso-btn${isolatedClassId === c.id ? ' active' : ''}`;
      isoBtn.textContent = isolatedClassId === c.id ? t('sem.btn.cancelIso') : t('sem.btn.isolate');
      isoBtn.addEventListener('click', () => {
        if (isolatedClassId === c.id) {
          isolatedClassId = null;
          hiddenClassIds.clear();
        } else {
          isolatedClassId = c.id;
          hiddenClassIds.clear();
          for (const item of SEMANTIC_CLASSES) {
            if (item.id !== c.id) hiddenClassIds.add(item.id);
          }
          if (mode === 'true-color') setMode('semantic-class');
        }
        renderClassList();
        renderInstanceTree();
        applyVisualStyle();
      });

      row.append(label, isoBtn);
      return row;
    }));
  }

  function selectInstance(iid, { append = false, fly = false } = {}) {
    const num = Number(iid);
    if (!Number.isFinite(num) || num <= 0) return;
    exitCutLineMode();
    if (append || multiSelect) {
      if (selectedIds.includes(num)) {
        selectedIds = selectedIds.filter(id => id !== num);
      } else {
        selectedIds = [...selectedIds, num];
      }
    } else {
      selectedIds = [num];
    }
    renderInstanceTree();
    renderSelectionCard();
    applyVisualStyle();
    if (fly) {
      const rec = index.byId.get(num);
      if (rec) flyToInstance(rec);
    }
  }

  function renderInstanceTree() {
    const groups = buildAssetTree(manifest, {
      hiddenClassIds: [...hiddenClassIds],
      query: searchQuery,
    });
    if (groups.length === 0) {
      instListEl.innerHTML = `<div class="sem-empty">${t('sem.emptyMatch')}</div>`;
      return;
    }

    const fragment = document.createDocumentFragment();
    let renderedCount = 0;
    const renderNode = (node, container) => {
      if (renderedCount >= 180) return;
      renderedCount++;
      const rec = node.record;
      const iid = Number(rec.instance_id);
      const cls = getClassInfo(rec.semantic_class_id);

      const row = document.createElement('div');
      row.className = 'sem-tree-row';
      row.style.paddingLeft = `${node.depth * 14}px`;

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `sem-inst-item${selectedIds.includes(iid) ? ' selected' : ''}`;
      const dot = document.createElement('i');
      dot.className = 'sem-swatch';
      dot.style.background = cls.hex;
      const title = document.createElement('span');
      title.className = 'sem-inst-title';
      title.textContent = `${rec.object_id || `#${iid}`} · ${className(cls, t)}`;
      const meta = document.createElement('small');
      meta.textContent = `${Number(rec.area_m2 || 0).toFixed(1)}m²`;
      btn.append(dot, title, meta);
      btn.addEventListener('click', event => {
        const append = event.shiftKey || event.metaKey || event.ctrlKey;
        selectInstance(iid, { append, fly: !append });
      });

      const flyBtn = document.createElement('button');
      flyBtn.type = 'button';
      flyBtn.className = 'sem-fly-btn';
      flyBtn.textContent = t('sem.btn.fly');
      flyBtn.title = t('sem.btn.flyTitle', { id: rec.object_id });
      flyBtn.addEventListener('click', event => {
        event.stopPropagation();
        selectInstance(iid, { append: false, fly: true });
      });

      row.append(btn, flyBtn);
      container.append(row);

      for (const child of node.children) {
        renderNode(child, container);
      }
    };

    for (const grp of groups) {
      const box = document.createElement('div');
      box.className = 'sem-tree-group';
      const head = document.createElement('div');
      head.className = 'sem-tree-group-head';
      head.innerHTML = `<span>${grp.title}</span><span>${grp.nodes.length}</span>`;
      box.append(head);
      for (const n of grp.nodes) renderNode(n, box);
      fragment.append(box);
    }
    instListEl.replaceChildren(fragment);
  }

  function notifyParentSelection() {
    if (typeof window === 'undefined' || !window.parent || window.parent === window) return;
    try {
      let selection = null;
      if (selectedIds.length === 1) {
        const rec = index.byId.get(selectedIds[0]);
        const cls = rec ? getClassInfo(rec.semantic_class_id) : null;
        selection = {
          count: 1,
          ids: [...selectedIds],
          objectId: rec?.object_id || `#${selectedIds[0]}`,
          classKey: cls?.key || '',
          classLabel: cls ? className(cls, t) : '',
          areaM2: Number(rec?.area_m2 || 0),
          confidence: Number(rec?.confidence || 0),
        };
      } else if (selectedIds.length > 1) {
        selection = {
          count: selectedIds.length,
          ids: [...selectedIds],
          objectId: selectedIds.map(id => index.byId.get(id)?.object_id || `#${id}`).slice(0, 4).join(', '),
        };
      }
      window.parent.postMessage({ type: 'jg:selection', jobId, selection }, location.origin);
    } catch {}
  }

  function clearSelection() {
    if (!selectedIds.length) return;
    selectedIds = [];
    renderInstanceTree();
    renderSelectionCard();
    applyVisualStyle();
  }

  function renderSelectionCard() {
    notifyParentSelection();
    const hasOne = selectedIds.length === 1;
    const hasAny = selectedIds.length > 0;
    const sum = computeSceneSummary(manifest);
    reclassBtn.disabled = busy || !hasAny;
    mergeBtn.disabled = busy || selectedIds.length < 2;
    splitBtn.disabled = busy || !hasOne;
    cutLineBtn.disabled = busy || !hasOne;
    exportSelBtn.disabled = busy || !hasAny;
    if (undoBtn) undoBtn.disabled = busy || sum.revisionsCount === 0;
    if (resetBtn) resetBtn.disabled = busy || sum.revisionsCount === 0;

    if (!hasAny) {
      selCardEl.innerHTML = `<p class="sem-hint">${t('sem.sel.hint')}</p>`;
      return;
    }
    if (!hasOne) {
      const labels = selectedIds.map(id => index.byId.get(id)?.object_id || `#${id}`).join('、');
      selCardEl.innerHTML = `<div class="sem-sel-head"><strong>${t('sem.sel.multi', { count: selectedIds.length })}</strong></div><p class="sem-sel-meta">${labels}</p>`;
      return;
    }
    const h = index.getHierarchy(selectedIds[0]);
    if (!h) {
      selCardEl.innerHTML = `<div class="sem-sel-head"><strong>${t('sem.sel.single', { id: selectedIds[0] })}</strong></div>`;
      return;
    }
    const rec = h.instance;
    const cls = getClassInfo(rec.semantic_class_id);
    const metrics = computeInstanceMetrics(rec);
    selCardEl.replaceChildren();

    const head = document.createElement('div');
    head.className = 'sem-sel-head';
    const titleEl = document.createElement('strong');
    titleEl.textContent = `${rec.object_id} · ${className(cls, t)}`;
    const flyNow = document.createElement('button');
    flyNow.type = 'button';
    flyNow.className = 'sem-link-btn';
    flyNow.textContent = t('sem.btn.flyNow');
    flyNow.addEventListener('click', () => flyToInstance(rec));
    head.append(titleEl, flyNow);

    const meta = document.createElement('div');
    meta.className = 'sem-sel-meta';
    meta.textContent = metrics
      ? t('sem.sel.metricsFull', { area: metrics.areaM2, height: metrics.heightM, length: metrics.lengthM, width: metrics.widthM, conf: (Number(rec.confidence || 0) * 100).toFixed(0) })
      : t('sem.sel.metricsShort', { area: rec.area_m2 ?? 0, conf: (Number(rec.confidence || 0) * 100).toFixed(0) });

    selCardEl.append(head, meta);

    if (h.parent || h.children.length > 0) {
      const chips = document.createElement('div');
      chips.className = 'sem-sel-chips';
      if (h.parent) {
        const pb = document.createElement('button');
        pb.type = 'button';
        pb.className = 'sem-hier-chip';
        pb.textContent = t('sem.sel.parent', { id: h.parent.object_id });
        pb.addEventListener('click', () => selectInstance(h.parent.instance_id, { fly: true }));
        chips.append(pb);
      }
      for (const ch of h.children.slice(0, 6)) {
        const cb = document.createElement('button');
        cb.type = 'button';
        cb.className = 'sem-hier-chip';
        cb.textContent = `↓ ${ch.object_id}`;
        cb.addEventListener('click', () => selectInstance(ch.instance_id, { fly: true }));
        chips.append(cb);
      }
      selCardEl.append(chips);
    }

    reclassSel.value = String(rec.semantic_class_id);
  }

  async function applyOverrideAction(action, extra = {}) {
    if (busy || !manifest) return;
    let payload;
    try {
      payload = buildOverridePayload({
        action,
        selectedIds,
        targetClassId: Number(reclassSel.value),
        splitMethod: extra.splitMethod || splitMethodSel.value,
        splitParts: 2,
        lineP0: extra.lineP0 || null,
        lineP1: extra.lineP1 || null,
      });
    } catch (err) {
      notify(err.message);
      return;
    }
    exitCutLineMode();
    busy = true;
    renderSelectionCard();
    setStatus(action === 'undo' ? t('sem.status.undoing') : action === 'reset' ? t('sem.status.resetting') : t('sem.status.saving'));
    try {
      const resp = await fetch(`${jobURL}/semantic/overrides`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || t('sem.err.overrideHttp', { status: resp.status }));
      if (data.manifest) {
        manifest = data.manifest;
        index = indexManifestInstances(manifest);
      }
      if (action === 'split' && Array.isArray(data.operation?.summary?.result_instance_ids)) {
        selectedIds = data.operation.summary.result_instance_ids;
      } else if (action === 'merge' && data.operation?.summary?.merged_into_instance_id) {
        selectedIds = [data.operation.summary.merged_into_instance_id];
      } else {
        selectedIds = selectedIds.filter(id => index.byId.has(id));
      }
      pointsBuffer = null;
      renderOverviewKpis();
      renderClassList();
      renderInstanceTree();
      renderSelectionCard();
      await applyVisualStyle();
      const actionMsg = action === 'undo'
        ? t('sem.done.undo')
        : action === 'reset'
          ? t('sem.done.reset')
          : action === 'merge'
            ? t('sem.done.merge')
            : action === 'split'
              ? t('sem.done.split')
              : t('sem.done.reclassify');
      setStatus(t('sem.done.overrideSummary', { action: actionMsg, count: manifest.instances.length }));
      notify(actionMsg);
    } catch (err) {
      setStatus(err.code ? t(err.code, err.args) : (err.message || t('sem.err.override')), true);
      notify(err.code ? t(err.code, err.args) : (err.message || t('sem.err.override')));
    } finally {
      busy = false;
      renderOverviewKpis();
      renderSelectionCard();
    }
  }

  async function runExport(body, label = t('sem.status.exporting')) {
    if (busy || !manifest) return;
    busy = true;
    renderSelectionCard();
    setStatus(label);
    exportResultsEl.replaceChildren();
    try {
      const resp = await fetch(`${jobURL}/semantic/export`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || t('sem.err.exportHttp', { status: resp.status }));
      if (data.manifest) {
        manifest = data.manifest;
        index = indexManifestInstances(manifest);
      }
      const filesBase = data.filesBaseUrl || `${jobURL}/semantic/files/`;
      const links = [];

      if (data.survey) {
        if (data.survey.csv) links.push({ label: t('sem.export.csv'), rel: data.survey.csv });
        if (data.survey.geojson) links.push({ label: t('sem.export.geojson'), rel: data.survey.geojson });
        if (data.survey.dxf) links.push({ label: t('sem.export.dxf'), rel: data.survey.dxf });
      }
      if (data.clean_scene) {
        const cs = data.clean_scene;
        if (cs.gaussian_spz) links.push({ label: t('sem.export.cleanSpz'), rel: cs.gaussian_spz });
        if (cs.gaussian_ply) links.push({ label: t('sem.export.cleanPly'), rel: cs.gaussian_ply });
        if (cs.mesh_glb) links.push({ label: t('sem.export.cleanGlb'), rel: cs.mesh_glb });
        if (cs.points_ply) links.push({ label: t('sem.export.cleanPtsPly'), rel: cs.points_ply });
        if (cs.points_pcd) links.push({ label: t('sem.export.cleanPtsPcd'), rel: cs.points_pcd });
      }
      if (body.instances?.length) {
        for (const rec of manifest.instances || []) {
          if (body.instances[0] !== 'all' && !body.instances.includes(rec.object_id)) continue;
          for (const [key, title] of [
            ['mesh_glb', t('sem.export.meshGlb')],
            ['gaussian_spz', '3DGS SPZ'],
            ['gaussian_ply', '3DGS PLY'],
            ['points_ply', t('sem.export.ptsPly')],
            ['points_pcd', t('sem.export.ptsPcd')],
          ]) {
            const rel = rec.exports?.[key];
            if (rel) links.push({ label: `${rec.object_id} · ${title}`, rel });
          }
        }
      }
      if (body.classes?.length) {
        for (const [clsKey, cRec] of Object.entries(manifest.class_exports || {})) {
          if (body.classes[0] !== 'all' && !body.classes.includes(clsKey)) continue;
          for (const key of ['mesh_glb', 'gaussian_spz', 'points_ply']) {
            if (cRec[key]) links.push({ label: t('sem.export.classItem', { cls: clsKey, fmt: key }), rel: cRec[key] });
          }
        }
      }
      if (data.full_scene?.points_ply) links.push({ label: t('sem.export.fullPly'), rel: data.full_scene.points_ply });
      if (data.full_scene?.points_pcd) links.push({ label: t('sem.export.fullPcd'), rel: data.full_scene.points_pcd });
      if (data.tileset_mesh_3d?.tileset_json) links.push({ label: t('sem.export.tiles3d'), rel: data.tileset_mesh_3d.tileset_json });

      if (links.length === 0) {
        exportResultsEl.innerHTML = `<div class="sem-empty">${t('sem.export.empty')}</div>`;
      } else {
        exportResultsEl.replaceChildren(...links.slice(0, 24).map(item => {
          const a = document.createElement('a');
          a.className = 'sem-download-link';
          a.href = withDownloadToken(`${filesBase}${item.rel}`);
          a.textContent = item.label;
          a.target = '_blank';
          a.rel = 'noopener';
          return a;
        }));
      }
      setStatus(t('sem.export.doneTime', { sec: data.export_runtime_seconds ?? 0 }));
      notify(t('sem.export.doneToast'));
    } catch (err) {
      setStatus(err.message || t('sem.err.export'), true);
      notify(err.message || t('sem.err.export'));
    } finally {
      busy = false;
      renderSelectionCard();
    }
  }

  async function pickLocalPointAt(windowPosition) {
    if (!gaussian) {
      const world = scene.pickPosition(windowPosition);
      if (world && C.defined(world)) {
        return worldToLocal(world);
      }
    }
    const arr = await ensurePointsBuffer();
    if (arr && !destroyed) {
      const hit = pointPicker.pick(windowPosition, { hiddenClassIds: [...hiddenClassIds] });
      if (hit?.localPoint) return hit.localPoint;
    }
    const ray = viewer.camera.getPickRay(windowPosition);
    if (ray) {
      const targetRec = index.byId.get(selectedIds[0]);
      const metrics = computeInstanceMetrics(targetRec);
      const planeZ = metrics ? metrics.centerLocal[2] : 0;
      const origin = worldToLocal(ray.origin);
      const p1 = worldToLocal(C.Cartesian3.add(ray.origin, ray.direction, new C.Cartesian3()));
      const dz = p1[2] - origin[2];
      if (Math.abs(dz) > 1e-5) {
        const t = (planeZ - origin[2]) / dz;
        if (t > 0) return [origin[0] + (p1[0] - origin[0]) * t, origin[1] + (p1[1] - origin[1]) * t, planeZ];
      }
    }
    return null;
  }

  handler.setInputAction(async event => {
    if (destroyed || !manifest) return;

    // Two-point 3D cut line workflow
    if (cutLineMode) {
      const pt = await pickLocalPointAt(event.position);
      if (!pt) {
        setStatus(t('sem.cut.pickSurface'), true);
        return;
      }
      if (!cutLineP0) {
        cutLineP0 = pt;
        cutHintEl.textContent = t('sem.cut.step2');
        updateOverlayWireframes();
        setStatus(t('sem.cut.step1Done'));
      } else {
        const p0 = cutLineP0;
        await applyOverrideAction('split', { splitMethod: 'cut_line', lineP0: p0, lineP1: pt });
      }
      return;
    }

    const shiftMulti = Boolean(window.event?.shiftKey || window.event?.ctrlKey || window.event?.metaKey);
    if (!pickActive && !shiftMulti) return;

    let hitInstanceId = 0;
    let hitClassId = 0;
    if (!gaussian) {
      const picked = scene.pick(event.position);
      if (picked && typeof picked.getProperty === 'function') {
        const iid = Number(picked.getProperty('instance_id'));
        const cid = Number(picked.getProperty('class_id'));
        if (Number.isFinite(iid)) hitInstanceId = iid;
        if (Number.isFinite(cid)) hitClassId = cid;
      }
    }
    if (hitInstanceId <= 0) {
      const arr = await ensurePointsBuffer();
      if (arr && !destroyed) {
        const hit = pointPicker.pick(event.position, { hiddenClassIds: [...hiddenClassIds] });
        if (hit) {
          hitInstanceId = hit.instanceId;
          hitClassId = hit.classId;
        }
      }
    }
    if (hitInstanceId > 0) {
      selectInstance(hitInstanceId, { append: shiftMulti, fly: false });
      switchTab('tree');
      const rec = index.byId.get(hitInstanceId);
      setStatus(t('sem.pick.selected', { id: rec?.object_id || `#${hitInstanceId}`, cls: className(getClassInfo(hitClassId || rec?.semantic_class_id), t) }));
    } else if (hitClassId > 0) {
      clearSelection();
      setStatus(t('sem.pick.background', { cls: className(getClassInfo(hitClassId), t) }));
    } else {
      clearSelection();
      setStatus(t('sem.pick.miss'));
    }
  }, C.ScreenSpaceEventType.LEFT_CLICK);

  function activateStudioWithManifest(nextManifest) {
    manifest = nextManifest;
    index = indexManifestInstances(manifest);
    onboardEl.hidden = true;
    studioEl.hidden = false;
    toggleBtn.classList.add('has-data');
    toggleBtn.classList.remove('running');
    renderOverviewKpis();
    renderClassList();
    renderInstanceTree();
    renderSelectionCard();
  }

  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  function startPollingSemanticJob(semJobId) {
    stopPolling();
    pollStartedAt = Date.now();
    progressBoxEl.hidden = false;
    startBtn.disabled = true;
    toggleBtn.classList.add('running');

    const pollOnce = async () => {
      if (destroyed) return stopPolling();
      const elapsedSec = Math.max(0, Math.round((Date.now() - pollStartedAt) / 1000));
      progressElapsedEl.textContent = `${elapsedSec}s`;
      try {
        const resp = await fetch(`/api/gaussian/jobs/${encodeURIComponent(semJobId)}`, { headers: authHeaders });
        if (!resp.ok) return;
        const job = await resp.json();
        const stg = job.progress?.stage || '';
        progressStageEl.textContent = stageLabelFor(stg) || (job.state === 'queued' ? t('sem.progress.queued') : t('sem.progress.running'));
        const stagePct = { prepare: 15, semantic_2d: 48, semantic_3d: 72, semantic_instances: 86, semantic_export: 94, semantic_done: 100 };
        progressBarEl.style.width = `${stagePct[stg] || Math.min(90, 12 + elapsedSec * 1.3)}%`;

        if (job.state === 'succeeded') {
          stopPolling();
          progressBoxEl.hidden = true;
          startBtn.disabled = false;
          const mResp = await fetch(`${jobURL}/semantic/manifest`, { headers: authHeaders });
          if (mResp.ok) {
            const loaded = await mResp.json();
            activateStudioWithManifest(loaded);
            setMode('semantic-class');
            notify(t('sem.done.toast'));
          }
        } else if (job.state === 'failed' || job.state === 'canceled') {
          stopPolling();
          progressBoxEl.hidden = true;
          startBtn.disabled = false;
          toggleBtn.classList.remove('running');
          setStatus(job.error || t('sem.err.runFailed'), true);
          notify(job.error || t('sem.err.runFailedShort'));
        }
      } catch {
        // Ignore transient poll glitches.
      }
    };
    pollOnce();
    pollTimer = setInterval(pollOnce, 1200);
  }

  function renderOnboarding() {
    onboardEl.hidden = false;
    studioEl.hidden = true;
    toggleBtn.classList.remove('has-data');
    if (statusInfo?.runtimeReady) {
      runtimeHintEl.textContent = t('sem.runtime.ready', { detail: statusInfo.runtimeDetail || t('sem.runtime.nativeDefault') });
      startBtn.disabled = false;
    } else {
      runtimeHintEl.textContent = statusInfo?.runtimeDetail
        ? t('sem.runtime.missingDetail', { detail: statusInfo.runtimeDetail })
        : t('sem.runtime.missingDefault');
      startBtn.disabled = true;
    }
    if (statusInfo?.activeJobId) {
      startPollingSemanticJob(statusInfo.activeJobId);
    }
  }

  // Event bindings
  toggleBtn.addEventListener('click', () => {
    panel.hidden = !panel.hidden;
    toggleBtn.classList.toggle('active', !panel.hidden);
    toggleBtn.setAttribute('aria-pressed', String(!panel.hidden));
    if (!panel.hidden && manifest && mode === 'true-color' && activeTab === 'overview') {
      // Keep true-color by default unless user switches, just ensure wireframes are synced.
      updateOverlayWireframes();
    }
  });

  startBtn.addEventListener('click', async () => {
    if (startBtn.disabled) return;
    startBtn.disabled = true;
    setStatus(t('sem.status.submitting'));
    try {
      const resp = await fetch(`${jobURL}/semantic`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders },
        body: JSON.stringify({ backend: presetSel.value || 'balanced', export: true }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || t('sem.err.startHttp', { status: resp.status }));
      setStatus('');
      startPollingSemanticJob(data.id);
    } catch (err) {
      startBtn.disabled = false;
      setStatus(err.message || t('sem.err.startFailed'), true);
      notify(err.message || t('sem.err.startFailed'));
    }
  });

  for (const btn of tabButtons) {
    btn.addEventListener('click', () => switchTab(btn.dataset.semTab));
  }
  for (const btn of modeSegButtons) {
    btn.addEventListener('click', () => setMode(btn.dataset.mode));
  }
  modeSel.addEventListener('change', () => setMode(modeSel.value));

  hideMovablesBtn.addEventListener('click', () => {
    const movHidden = hiddenClassIds.has(10) && hiddenClassIds.has(11);
    if (movHidden) {
      hiddenClassIds.delete(10);
      hiddenClassIds.delete(11);
      hiddenClassIds.delete(12);
    } else {
      hiddenClassIds.add(10);
      hiddenClassIds.add(11);
      hiddenClassIds.add(12);
      if (mode === 'true-color') setMode('semantic-class');
    }
    renderClassList();
    renderInstanceTree();
    applyVisualStyle();
  });

  showAllBtn.addEventListener('click', () => {
    isolatedClassId = null;
    hiddenClassIds.clear();
    renderClassList();
    renderInstanceTree();
    applyVisualStyle();
  });

  pickBtn.addEventListener('click', async () => {
    pickActive = !pickActive;
    pickBtn.classList.toggle('active', pickActive);
    pickBtn.setAttribute('aria-pressed', String(pickActive));
    if (pickActive && (gaussian || !manifest?.bindings?.tileset_mesh_3d?.tileset_json)) {
      await ensurePointsBuffer();
    }
    setStatus(pickActive ? t('sem.pick.enabled') : '');
  });

  multiChk.addEventListener('change', () => { multiSelect = multiChk.checked; });
  searchInput.addEventListener('input', () => {
    searchQuery = searchInput.value;
    renderInstanceTree();
  });

  reclassBtn.addEventListener('click', () => applyOverrideAction('reclassify'));
  mergeBtn.addEventListener('click', () => applyOverrideAction('merge'));
  splitBtn.addEventListener('click', () => applyOverrideAction('split'));
  undoBtn.addEventListener('click', () => applyOverrideAction('undo'));
  resetBtn.addEventListener('click', () => {
    const dlg = document.querySelector('#sem-confirm-dialog');
    if (dlg && typeof dlg.showModal === 'function') {
      const desc = dlg.querySelector('#sem-confirm-desc');
      if (desc) desc.textContent = t('sem.confirm.reset');
      dlg.returnValue = '';
      const onClose = () => {
        dlg.removeEventListener('close', onClose);
        if (dlg.returnValue === 'confirm') applyOverrideAction('reset');
      };
      dlg.addEventListener('close', onClose);
      dlg.showModal();
    } else {
      applyOverrideAction('reset');
    }
  });

  cutLineBtn.addEventListener('click', async () => {
    if (selectedIds.length !== 1) return notify(t('sem.cut.needOne'));
    if (cutLineMode) {
      exitCutLineMode();
      return;
    }
    cutLineMode = true;
    cutLineP0 = null;
    cutBannerEl.hidden = false;
    cutHintEl.textContent = t('sem.cut.step1');
    cutLineBtn.classList.add('active');
    if (gaussian || !manifest?.bindings?.tileset_mesh_3d?.tileset_json) {
      await ensurePointsBuffer();
    }
    setStatus(t('sem.cut.enabled'));
  });
  cutCancelBtn.addEventListener('click', () => {
    exitCutLineMode();
    setStatus(t('sem.cut.canceled'));
  });

  exportSurveyBtn.addEventListener('click', () => {
    runExport({ survey: true }, t('sem.export.surveyMsg'));
  });
  exportCleanBtn.addEventListener('click', () => {
    runExport({ cleanScene: true, tiles3d: false }, t('sem.export.cleanMsg'));
  });
  exportSelBtn.addEventListener('click', () => {
    const oids = selectedIds.map(id => index.byId.get(id)?.object_id).filter(Boolean);
    if (oids.length === 0) return notify(t('sem.export.needSel'));
    runExport({ instances: oids, tiles3d: false }, t('sem.export.instMsg', { count: oids.length }));
  });
  exportClassBtn.addEventListener('click', () => {
    const visibleKeys = SEMANTIC_CLASSES
      .filter(c => c.id > 0 && !hiddenClassIds.has(c.id))
      .map(c => c.key);
    runExport({ classes: visibleKeys, tiles3d: false }, t('sem.export.visMsg'));
  });
  exportAllBtn.addEventListener('click', () => {
    runExport({ classes: ['all'], instances: ['all'], fullCloud: true, tiles3d: true, survey: true }, t('sem.export.allMsg'));
  });

  const onKeyDown = event => {
    if (destroyed || panel.hidden || !manifest) return;
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'z' && !event.shiftKey) {
      const tag = document.activeElement?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (!undoBtn.disabled) {
        event.preventDefault();
        applyOverrideAction('undo');
      }
    } else if (event.key === 'Escape' && cutLineMode) {
      event.preventDefault();
      exitCutLineMode();
    }
  };
  window.addEventListener('keydown', onKeyDown);

  // Initial capability & manifest discovery
  try {
    const stResp = await fetch(`${jobURL}/semantic/status`, { headers: authHeaders });
    if (stResp.ok) statusInfo = await stResp.json();
  } catch {
    // Fallback to direct manifest probe below
  }

  let initialManifest = null;
  if (!statusInfo || statusInfo.hasSemantic) {
    try {
      const mResp = await fetch(`${jobURL}/semantic/manifest`, { headers: authHeaders });
      if (mResp.ok) {
        const parsed = await mResp.json();
        if (parsed && Array.isArray(parsed.instances)) initialManifest = parsed;
      }
    } catch {
      // No manifest yet
    }
  }

  if (!initialManifest && !statusInfo?.canAnalyze) {
    return { active: false, destroy() {} };
  }

  toggleBtn.hidden = false;
  if (initialManifest) {
    activateStudioWithManifest(initialManifest);
    if (openOnLoad) {
      panel.hidden = false;
      toggleBtn.classList.add('active');
      toggleBtn.setAttribute('aria-pressed', 'true');
      setMode('semantic-class');
    }
  } else {
    renderOnboarding();
    if (openOnLoad) {
      panel.hidden = false;
      toggleBtn.classList.add('active');
      toggleBtn.setAttribute('aria-pressed', 'true');
    }
  }

  return {
    active: Boolean(manifest),
    get activeTileset() {
      return (semanticTileset && !semanticTileset.isDestroyed() && semanticTileset.show) ? semanticTileset : null;
    },
    get state() {
      return {
        active: Boolean(manifest),
        hasSemantic: Boolean(manifest),
        canAnalyze: Boolean(statusInfo?.canAnalyze),
        tab: activeTab,
        mode,
        pickActive,
        cutLineMode,
        instancesTotal: index.instances.length,
        selectedIds: [...selectedIds],
        hiddenClassIds: [...hiddenClassIds],
      };
    },
    destroy() {
      destroyed = true;
      stopPolling();
      window.removeEventListener('keydown', onKeyDown);
      if (!handler.isDestroyed()) handler.destroy();
      if (semanticTileset && !semanticTileset.isDestroyed()) {
        scene.primitives.remove(semanticTileset);
      }
      if (pointCollection) {
        scene.primitives.remove(pointCollection);
      }
      if (overlayLines) {
        scene.primitives.remove(overlayLines);
      }
    },
  };
}
