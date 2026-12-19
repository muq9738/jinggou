// Pure semantic visualization, filtering, hierarchy, and picking helpers (shared by Cesium, Three.js, and Node tests).

export const SEMANTIC_CLASSES = [
  { id: 0, key: 'unknown', name: '未知/遮挡', rgb: [45, 45, 50], hex: '#2d2d32', layer: 0, instanceCapable: false }, // i18n-exempt
  { id: 1, key: 'ground_terrain', name: '裸地/地形', rgb: [160, 140, 100], hex: '#a08c64', layer: 0, instanceCapable: false }, // i18n-exempt
  { id: 2, key: 'road_paved', name: '道路/硬化地面', rgb: [140, 145, 165], hex: '#8c91a5', layer: 0, instanceCapable: false }, // i18n-exempt
  { id: 3, key: 'courtyard_wall', name: '院落/围墙', rgb: [215, 185, 130], hex: '#d7b982', layer: 0, instanceCapable: true }, // i18n-exempt
  { id: 4, key: 'water', name: '水体', rgb: [55, 145, 225], hex: '#3791e1', layer: 0, instanceCapable: false }, // i18n-exempt
  { id: 5, key: 'building', name: '建筑物主体', rgb: [225, 100, 65], hex: '#e16441', layer: 1, instanceCapable: true }, // i18n-exempt
  { id: 6, key: 'roof', name: '屋顶', rgb: [250, 170, 20], hex: '#faaa14', layer: 1, instanceCapable: true }, // i18n-exempt
  { id: 7, key: 'solar_panel', name: '光伏板', rgb: [35, 90, 255], hex: '#235aff', layer: 1, instanceCapable: true }, // i18n-exempt
  { id: 8, key: 'tree_canopy', name: '树木/树冠', rgb: [35, 165, 65], hex: '#23a541', layer: 2, instanceCapable: true }, // i18n-exempt
  { id: 9, key: 'shrub_grass', name: '灌木/草地', rgb: [145, 220, 85], hex: '#91dc55', layer: 2, instanceCapable: false }, // i18n-exempt
  { id: 10, key: 'vehicle', name: '车辆', rgb: [245, 55, 195], hex: '#f537c3', layer: 0, instanceCapable: true }, // i18n-exempt
  { id: 11, key: 'person_movable', name: '人员/可移动', rgb: [250, 240, 50], hex: '#faf032', layer: 0, instanceCapable: true }, // i18n-exempt
  { id: 12, key: 'anomaly_low_support', name: '低支持度异常', rgb: [220, 40, 40], hex: '#dc2828', layer: 0, instanceCapable: false }, // i18n-exempt
]

const CLASS_MAP = new Map(SEMANTIC_CLASSES.map(c => [c.id, c]))

const INSTANCE_PALETTE = [
  [230, 85, 70],
  [54, 162, 235],
  [75, 192, 130],
  [255, 175, 50],
  [162, 108, 240],
  [240, 98, 175],
  [52, 201, 204],
  [186, 214, 64],
  [255, 122, 69],
  [92, 124, 250],
  [38, 166, 154],
  [212, 148, 86],
  [140, 158, 255],
  [255, 138, 128],
  [105, 219, 124],
  [255, 212, 59],
]

export function getClassInfo(classId) {
  return CLASS_MAP.get(Number(classId)) || SEMANTIC_CLASSES[0]
}

export function className(cls, translate = null) {
  const info = typeof cls === 'number' ? getClassInfo(cls) : cls
  if (!info) return ''
  if (typeof translate === 'function' && info.key) {
    const key = `sem.class.${info.key}`
    const translated = translate(key)
    if (translated && translated !== key) return translated
  }
  return info.name || info.key || ''
}

export function instanceColorRgb(instanceId) {
  const id = Math.trunc(Number(instanceId) || 0)
  if (id <= 0) return [120, 128, 136]
  const idx = ((id * 2654435761) >>> 0) % INSTANCE_PALETTE.length
  return INSTANCE_PALETTE[idx]
}

export function confidenceColorRgb(confidence) {
  const c = Number(confidence)
  if (!Number.isFinite(c) || c <= 0) return [90, 96, 104]
  if (c >= 0.85) return [46, 184, 92]
  if (c >= 0.65) return [154, 212, 62]
  if (c >= 0.45) return [245, 194, 48]
  return [229, 76, 60]
}

export function colorForSemanticPoint({ classId, instanceId, confidence, mode, selectedSet }) {
  const iid = Math.trunc(Number(instanceId) || 0)
  if (selectedSet && iid > 0 && selectedSet.has(iid)) {
    return [255, 241, 59, 255]
  }
  if (mode === 'instance') {
    const [r, g, b] = instanceColorRgb(iid)
    return [r, g, b, iid > 0 ? 235 : 110]
  }
  if (mode === 'confidence') {
    const [r, g, b] = confidenceColorRgb(confidence)
    return [r, g, b, 235]
  }
  const cls = getClassInfo(classId)
  return [cls.rgb[0], cls.rgb[1], cls.rgb[2], classId === 0 ? 120 : 235]
}

export function buildCesiumSemanticStyleSpec({
  mode = 'true-color',
  hiddenClassIds = [],
  selectedInstanceIds = [],
} = {}) {
  const hidden = [...new Set(hiddenClassIds.map(Number).filter(Number.isFinite))]
  const selected = [...new Set(selectedInstanceIds.map(Number).filter(id => Number.isFinite(id) && id > 0))]

  if (mode === 'true-color' && hidden.length === 0 && selected.length === 0) {
    return null
  }

  const show = hidden.length > 0
    ? hidden.map(cid => `\${class_id} !== ${cid}`).join(' && ')
    : 'true'

  const conditions = []
  for (const iid of selected) {
    conditions.push([`\${instance_id} === ${iid}`, "color('#fff13b', 0.96)"])
  }

  if (mode === 'true-color') {
    conditions.push(['true', "color('#ffffff', 1.0)"])
  } else if (mode === 'semantic-class') {
    for (const cls of SEMANTIC_CLASSES) {
      const alpha = cls.id === 0 ? 0.45 : 0.92
      conditions.push([`\${class_id} === ${cls.id}`, `rgba(${cls.rgb[0]}, ${cls.rgb[1]}, ${cls.rgb[2]}, ${alpha})`])
    }
    conditions.push(['true', 'rgba(45, 45, 50, 0.5)'])
  } else if (mode === 'instance') {
    conditions.push(['${instance_id} <= 0', 'rgba(120, 128, 136, 0.45)'])
    const n = INSTANCE_PALETTE.length
    for (let i = 0; i < n; i++) {
      const [r, g, b] = INSTANCE_PALETTE[i]
      conditions.push([`(\${instance_id} - floor(\${instance_id} / ${n}) * ${n}) === ${i}`, `rgba(${r}, ${g}, ${b}, 0.92)`])
    }
    conditions.push(['true', 'rgba(180, 190, 200, 0.85)'])
  } else if (mode === 'confidence') {
    conditions.push(['${confidence} >= 0.85', 'rgba(46, 184, 92, 0.94)'])
    conditions.push(['${confidence} >= 0.65', 'rgba(154, 212, 62, 0.92)'])
    conditions.push(['${confidence} >= 0.45', 'rgba(245, 194, 48, 0.92)'])
    conditions.push(['${confidence} > 0.0', 'rgba(229, 76, 60, 0.92)'])
    conditions.push(['true', 'rgba(90, 96, 104, 0.5)'])
  }

  return {
    show,
    color: { conditions },
  }
}

export function indexManifestInstances(manifest) {
  const instances = Array.isArray(manifest?.instances) ? manifest.instances : []
  const byId = new Map()
  const byObjectId = new Map()
  for (const rec of instances) {
    const iid = Number(rec.instance_id)
    byId.set(iid, rec)
    if (rec.object_id) byObjectId.set(String(rec.object_id), rec)
  }

  function getHierarchy(instanceId) {
    const rec = byId.get(Number(instanceId))
    if (!rec) return null
    const chain = []
    const seen = new Set()
    let cur = rec
    while (cur && !seen.has(Number(cur.instance_id))) {
      seen.add(Number(cur.instance_id))
      chain.unshift(cur)
      cur = cur.parent_instance_id != null ? byId.get(Number(cur.parent_instance_id)) : null
    }
    const children = (rec.children_instance_ids || [])
      .map(cid => byId.get(Number(cid)))
      .filter(Boolean)
    return {
      instance: rec,
      parent: rec.parent_instance_id != null ? byId.get(Number(rec.parent_instance_id)) || null : null,
      children,
      chain,
      breadcrumb: chain.map(r => r.object_id || `#${r.instance_id}`).join(' → '),
    }
  }

  return { instances, byId, byObjectId, getHierarchy }
}

export function filterInstances(instances, { hiddenClassIds = [], query = '' } = {}) {
  const hidden = new Set(hiddenClassIds.map(Number))
  const q = String(query || '').trim().toLowerCase()
  return (instances || []).filter(rec => {
    if (hidden.has(Number(rec.semantic_class_id))) return false
    if (!q) return true
    const oid = String(rec.object_id || '').toLowerCase()
    const key = String(rec.semantic_class_key || '').toLowerCase()
    const iid = String(rec.instance_id || '')
    const zh = getClassInfo(rec.semantic_class_id).name.toLowerCase()
    return oid.includes(q) || key.includes(q) || iid.includes(q) || zh.includes(q)
  })
}

export function buildOverridePayload({
  action,
  selectedIds = [],
  targetClassId,
  splitMethod = 'principal_axis',
  splitParts = 2,
  splitAxis = 'x',
  bboxMin = null,
  bboxMax = null,
  lineP0 = null,
  lineP1 = null,
}) {
  if (action === 'undo') return { action: 'undo' }
  if (action === 'reset') return { action: 'reset' }
  const ids = [...new Set((selectedIds || []).map(Number).filter(id => Number.isFinite(id) && id > 0))]
  if (action === 'reclassify') {
    const cid = Number(targetClassId)
    if (!CLASS_MAP.has(cid)) throw Object.assign(new Error('Select a valid target class.'), { code: 'sem.err.badClass' })
    if (ids.length === 0) throw Object.assign(new Error('Select at least one instance first.'), { code: 'sem.err.needInstance' })
    return { action: 'reclassify', instance_ids: ids, class_id: cid }
  }
  if (action === 'merge') {
    if (ids.length < 2) throw Object.assign(new Error('Select at least 2 instances to merge.'), { code: 'sem.err.mergeMin' })
    return { action: 'merge', instance_ids: ids, target_instance_id: ids[0] }
  }
  if (action === 'split') {
    if (ids.length !== 1) throw Object.assign(new Error('Select exactly 1 instance to split.'), { code: 'sem.err.splitOne' })
    const payload = {
      action: 'split',
      instance_id: ids[0],
      method: splitMethod || 'principal_axis',
      parts: Math.max(2, Math.min(8, Number(splitParts) || 2)),
    }
    if (payload.method === 'plane') payload.axis = splitAxis || 'x'
    if (payload.method === 'bbox' && bboxMin && bboxMax) {
      payload.split_bbox_min = bboxMin
      payload.split_bbox_max = bboxMax
    }
    if (payload.method === 'cut_line') {
      if (!Array.isArray(lineP0) || lineP0.length < 2 || !Array.isArray(lineP1) || lineP1.length < 2) {
        throw Object.assign(new Error('Pick start and end points on the model to split.'), { code: 'sem.err.cutPoints' })
      }
      const dx = Number(lineP1[0]) - Number(lineP0[0])
      const dy = Number(lineP1[1]) - Number(lineP0[1])
      if (!Number.isFinite(dx) || !Number.isFinite(dy) || dx * dx + dy * dy < 1e-6) {
        throw Object.assign(new Error('Cut line endpoints are too close; pick again.'), { code: 'sem.err.cutTooClose' })
      }
      payload.line_p0 = [Number(lineP0[0]), Number(lineP0[1]), Number(lineP0[2] || 0)]
      payload.line_p1 = [Number(lineP1[0]), Number(lineP1[1]), Number(lineP1[2] || 0)]
    }
    return payload
  }
  throw Object.assign(new Error(`Unsupported override action: ${action}`), { code: 'sem.err.badAction', args: { action } })
}

export function computeSceneSummary(manifest) {
  const instances = Array.isArray(manifest?.instances) ? manifest.instances : []
  const cov = manifest?.coverage_summary || {}
  const summary = {
    totalInstances: instances.length,
    buildingCount: 0,
    buildingAreaM2: 0,
    roofCount: 0,
    roofAreaM2: 0,
    solarCount: 0,
    solarAreaM2: 0,
    treeCount: 0,
    treeAreaM2: 0,
    vehicleCount: 0,
    courtyardCount: 0,
    labeledRatio: Number(cov.labeled_ratio) || 0,
    unknownRatio: Number(cov.unknown_ratio) || 0,
    revisionsCount: Array.isArray(manifest?.overrides_history) ? manifest.overrides_history.length : 0,
  }
  for (const rec of instances) {
    const cid = Number(rec.semantic_class_id)
    const area = Number(rec.area_m2) || 0
    if (cid === 5) { summary.buildingCount++; summary.buildingAreaM2 += area }
    else if (cid === 6) { summary.roofCount++; summary.roofAreaM2 += area }
    else if (cid === 7) { summary.solarCount++; summary.solarAreaM2 += area }
    else if (cid === 8) { summary.treeCount++; summary.treeAreaM2 += area }
    else if (cid === 10) summary.vehicleCount++
    else if (cid === 3) summary.courtyardCount++
  }
  summary.buildingAreaM2 = Math.round(summary.buildingAreaM2 * 10) / 10
  summary.roofAreaM2 = Math.round(summary.roofAreaM2 * 10) / 10
  summary.solarAreaM2 = Math.round(summary.solarAreaM2 * 10) / 10
  summary.treeAreaM2 = Math.round(summary.treeAreaM2 * 10) / 10
  return summary
}

export function computeInstanceMetrics(rec) {
  if (!rec) return null
  const bmin = Array.isArray(rec.bbox_min) && rec.bbox_min.length === 3 ? rec.bbox_min.map(Number) : [0, 0, 0]
  const bmax = Array.isArray(rec.bbox_max) && rec.bbox_max.length === 3 ? rec.bbox_max.map(Number) : [0, 0, 0]
  const zMin = Math.min(bmin[2], bmax[2])
  const zMax = Math.max(bmin[2], bmax[2])
  const heightM = Math.max(0, zMax - zMin)
  const obb = rec.oriented_bbox
  let cx = 0.5 * (bmin[0] + bmax[0])
  let cy = 0.5 * (bmin[1] + bmax[1])
  const cz = 0.5 * (zMin + zMax)
  let lengthM = Math.abs(bmax[0] - bmin[0])
  let widthM = Math.abs(bmax[1] - bmin[1])
  let baseCorners
  if (obb && Array.isArray(obb.center) && obb.center.length >= 2 && Array.isArray(obb.extent) && obb.extent.length >= 2) {
    cx = Number(obb.center[0])
    cy = Number(obb.center[1])
    const ex = Math.max(0.1, Math.abs(Number(obb.extent[0])))
    const ey = Math.max(0.1, Math.abs(Number(obb.extent[1])))
    lengthM = Math.max(ex, ey)
    widthM = Math.min(ex, ey)
    const hx = 0.5 * ex
    const hy = 0.5 * ey
    const yaw = Number(obb.yaw_rad) || 0
    const cos = Math.cos(yaw)
    const sin = Math.sin(yaw)
    baseCorners = [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]].map(([lx, ly]) => [
      cx + lx * cos - ly * sin,
      cy + lx * sin + ly * cos,
    ])
  } else {
    baseCorners = [[bmin[0], bmin[1]], [bmax[0], bmin[1]], [bmax[0], bmax[1]], [bmin[0], bmax[1]]]
  }
  const radius = Math.max(1.5, 0.5 * Math.hypot(lengthM, widthM, heightM))
  return {
    areaM2: Math.round((Number(rec.area_m2) || 0) * 10) / 10,
    heightM: Math.round(heightM * 10) / 10,
    lengthM: Math.round(lengthM * 10) / 10,
    widthM: Math.round(widthM * 10) / 10,
    zMin,
    zMax,
    centerLocal: [cx, cy, cz],
    radius,
    bottomCorners: baseCorners.map(([x, y]) => [x, y, zMin]),
    topCorners: baseCorners.map(([x, y]) => [x, y, zMax]),
  }
}

export function buildAssetTree(manifest, { hiddenClassIds = [], query = '' } = {}) {
  const idx = indexManifestInstances(manifest)
  const hidden = new Set((hiddenClassIds || []).map(Number))
  const q = String(query || '').trim().toLowerCase()

  const matchesSelf = rec => {
    if (hidden.has(Number(rec.semantic_class_id))) return false
    if (!q) return true
    const oid = String(rec.object_id || '').toLowerCase()
    const key = String(rec.semantic_class_key || '').toLowerCase()
    const iid = String(rec.instance_id || '')
    const zh = getClassInfo(rec.semantic_class_id).name.toLowerCase()
    return oid.includes(q) || key.includes(q) || iid.includes(q) || zh.includes(q)
  }

  const visited = new Set()
  const buildNode = (rec, depth = 0) => {
    const iid = Number(rec.instance_id)
    if (visited.has(iid)) return null
    visited.add(iid)
    const childRecs = (rec.children_instance_ids || [])
      .map(cid => idx.byId.get(Number(cid)))
      .filter(Boolean)
      .sort((a, b) => (Number(b.area_m2) || 0) - (Number(a.area_m2) || 0))
    const children = []
    for (const ch of childRecs) {
      const node = buildNode(ch, depth + 1)
      if (node) children.push(node)
    }
    const selfMatch = matchesSelf(rec)
    if (!selfMatch && children.length === 0) return null
    if (hidden.has(Number(rec.semantic_class_id)) && children.length === 0) return null
    return { record: rec, depth, children }
  }

  const groupsMeta = [
    { key: 'buildings', title: 'Buildings & Solar Roofs', titleKey: 'sem.group.buildings', classIds: [5, 6, 7] },
    { key: 'courtyards', title: 'Courtyards & Walls', titleKey: 'sem.group.courtyards', classIds: [3] },
    { key: 'trees', title: 'Trees & Canopy', titleKey: 'sem.group.trees', classIds: [8] },
    { key: 'movables', title: 'Vehicles & Movables', titleKey: 'sem.group.movables', classIds: [10, 11] },
  ]
  const roots = idx.instances
    .filter(rec => rec.parent_instance_id == null || !idx.byId.has(Number(rec.parent_instance_id)))
    .sort((a, b) => {
      const ra = a.semantic_class_id === 5 ? 0 : a.semantic_class_id === 6 ? 1 : 2
      const rb = b.semantic_class_id === 5 ? 0 : b.semantic_class_id === 6 ? 1 : 2
      if (ra !== rb) return ra - rb
      return (Number(b.area_m2) || 0) - (Number(a.area_m2) || 0)
    })

  const nodesByGroup = new Map(groupsMeta.map(g => [g.key, []]))
  for (const rec of roots) {
    const node = buildNode(rec, 0)
    if (!node) continue
    const cid = Number(rec.semantic_class_id)
    const target = groupsMeta.find(g => g.classIds.includes(cid)) || groupsMeta[0]
    nodesByGroup.get(target.key).push(node)
  }

  return groupsMeta
    .map(g => ({ key: g.key, title: g.title, nodes: nodesByGroup.get(g.key) || [] }))
    .filter(g => g.nodes.length > 0)
}

// Ray-to-point-cloud semantic picking over Float32 stride-6 buffer [x, y, z, class_id, instance_id, confidence].
// Designed to work with viewer-measure.js buildPickGrid/visitRay when grid is provided, or direct linear scan.
export function pickSemanticFromBuffer(
  points,
  stride,
  origin,
  direction,
  { grid = null, visitRayFn = null, maxRayRadius = 0.85, hiddenClassSet = null } = {},
) {
  if (!points || points.length < stride) return null
  let bestScore = Infinity
  let bestIdx = -1
  let bestDepth = 0
  let bestPerp = 0

  const inspect = i => {
    const classId = Math.round(points[i + 3])
    if (hiddenClassSet && hiddenClassSet.has(classId)) return
    const dx = points[i] - origin.x
    const dy = points[i + 1] - origin.y
    const dz = points[i + 2] - origin.z
    const depth = dx * direction.x + dy * direction.y + dz * direction.z
    if (depth <= 0.1) return
    const px = dx - depth * direction.x
    const py = dy - depth * direction.y
    const pz = dz - depth * direction.z
    const perp = Math.sqrt(px * px + py * py + pz * pz)
    const radius = Math.min(maxRayRadius, Math.max(0.18, depth * 0.015))
    if (perp > radius) return
    // Balance ray proximity and nearness to camera so foreground instances win cleanly.
    const score = depth + perp * 6.0
    if (score < bestScore) {
      bestScore = score
      bestIdx = i
      bestDepth = depth
      bestPerp = perp
    }
  }

  if (grid && typeof visitRayFn === 'function') {
    visitRayFn(grid, points.length, stride, origin, direction, d => Math.min(maxRayRadius, Math.max(0.25, d * 0.02)), inspect)
  } else {
    for (let i = 0; i < points.length; i += stride) inspect(i)
  }

  if (bestIdx < 0) return null
  return {
    pointIndex: bestIdx / stride,
    localPoint: [points[bestIdx], points[bestIdx + 1], points[bestIdx + 2]],
    classId: Math.round(points[bestIdx + 3]),
    instanceId: Math.round(points[bestIdx + 4]),
    confidence: points[bestIdx + 5],
    depth: bestDepth,
    rayDistance: bestPerp,
  }
}
