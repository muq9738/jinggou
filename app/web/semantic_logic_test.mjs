import test from 'node:test'
import assert from 'node:assert/strict'

import {
  SEMANTIC_CLASSES,
  buildAssetTree,
  buildCesiumSemanticStyleSpec,
  buildOverridePayload,
  colorForSemanticPoint,
  computeInstanceMetrics,
  computeSceneSummary,
  filterInstances,
  getClassInfo,
  indexManifestInstances,
  pickSemanticFromBuffer,
} from './semantic-logic.js'
import {
  isGaussianOnlyJob,
  isMeshJob,
  isSemanticJob,
  jobKindLabel,
  jobMatchesView,
} from './workspace-views.js'

test('taxonomy classes and colors are complete', () => {
  assert.equal(SEMANTIC_CLASSES.length, 13)
  assert.equal(getClassInfo(7).key, 'solar_panel')
  assert.equal(getClassInfo(999).key, 'unknown')
})

test('buildCesiumSemanticStyleSpec handles true-color, semantic-class, instance, confidence and selection', () => {
  assert.equal(buildCesiumSemanticStyleSpec({ mode: 'true-color' }), null)

  const clsStyle = buildCesiumSemanticStyleSpec({
    mode: 'semantic-class',
    hiddenClassIds: [1, 2],
    selectedInstanceIds: [101],
  })
  assert.equal(clsStyle.show, '${class_id} !== 1 && ${class_id} !== 2')
  assert.equal(clsStyle.color.conditions[0][0], '${instance_id} === 101')
  assert.ok(clsStyle.color.conditions.some(([cond]) => cond === '${class_id} === 7'))

  const instStyle = buildCesiumSemanticStyleSpec({ mode: 'instance' })
  assert.ok(instStyle.color.conditions.some(([cond]) => cond.includes('floor(${instance_id}')))

  const confStyle = buildCesiumSemanticStyleSpec({ mode: 'confidence' })
  assert.ok(confStyle.color.conditions.some(([cond]) => cond === '${confidence} >= 0.85'))
})

test('colorForSemanticPoint highlights selected instances and switches modes', () => {
  const selectedSet = new Set([101])
  assert.deepEqual(
    colorForSemanticPoint({ classId: 5, instanceId: 101, confidence: 0.9, mode: 'semantic-class', selectedSet }),
    [255, 241, 59, 255],
  )
  const clsColor = colorForSemanticPoint({ classId: 7, instanceId: 301, confidence: 0.9, mode: 'semantic-class' })
  assert.deepEqual(clsColor.slice(0, 3), [35, 90, 255])
  const confLow = colorForSemanticPoint({ classId: 5, instanceId: 102, confidence: 0.2, mode: 'confidence' })
  assert.deepEqual(confLow.slice(0, 3), [229, 76, 60])
})

test('indexManifestInstances builds parent->child hierarchy and filterInstances filters cleanly', () => {
  const manifest = {
    instances: [
      { instance_id: 101, object_id: 'building_001', semantic_class_id: 5, semantic_class_key: 'building', parent_instance_id: null, children_instance_ids: [201] },
      { instance_id: 201, object_id: 'roof_001', semantic_class_id: 6, semantic_class_key: 'roof', parent_instance_id: 101, children_instance_ids: [301] },
      { instance_id: 301, object_id: 'solar_panel_001', semantic_class_id: 7, semantic_class_key: 'solar_panel', parent_instance_id: 201, children_instance_ids: [] },
    ],
  }
  const idx = indexManifestInstances(manifest)
  const h = idx.getHierarchy(301)
  assert.equal(h.parent.object_id, 'roof_001')
  assert.equal(h.breadcrumb, 'building_001 → roof_001 → solar_panel_001')
  assert.equal(idx.getHierarchy(101).children.length, 1)

  const filtered = filterInstances(manifest.instances, { hiddenClassIds: [5], query: 'solar' })
  assert.equal(filtered.length, 1)
  assert.equal(filtered[0].object_id, 'solar_panel_001')
})

test('buildOverridePayload validates reclassify, merge, and split requests', () => {
  assert.deepEqual(
    buildOverridePayload({ action: 'reclassify', selectedIds: [101, 102], targetClassId: 6 }),
    { action: 'reclassify', instance_ids: [101, 102], class_id: 6 },
  )
  assert.deepEqual(
    buildOverridePayload({ action: 'merge', selectedIds: [102, 101] }),
    { action: 'merge', instance_ids: [102, 101], target_instance_id: 102 },
  )
  assert.deepEqual(
    buildOverridePayload({ action: 'split', selectedIds: [101], splitMethod: 'plane', splitAxis: 'y' }),
    { action: 'split', instance_id: 101, method: 'plane', parts: 2, axis: 'y' },
  )
  assert.throws(() => buildOverridePayload({ action: 'merge', selectedIds: [101] }))
  assert.throws(() => buildOverridePayload({ action: 'split', selectedIds: [101, 102] }))
})

test('pickSemanticFromBuffer returns nearest hit and respects hiddenClassSet', () => {
  const buf = new Float32Array([
    0, 0, 10, 5, 101, 0.9,
    0, 0, 20, 6, 201, 0.8,
  ])
  const hit1 = pickSemanticFromBuffer(buf, 6, { x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 1 })
  assert.equal(hit1.instanceId, 101)
  assert.equal(hit1.classId, 5)

  const hit2 = pickSemanticFromBuffer(buf, 6, { x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 1 }, {
    hiddenClassSet: new Set([5]),
  })
  assert.equal(hit2.instanceId, 201)
  assert.equal(hit2.classId, 6)
})

test('workspace-views classifies semantic jobs without breaking mesh/gaussian separation', () => {
  const semJob = { spec: { type: 'gaussian', gaussianEngine: 'semantic', sourceJobId: 'abc' } }
  const meshJob = { spec: { type: 'gaussian', gaussianEngine: 'mesh' } }
  const gsJob = { spec: { type: 'gaussian', gaussianEngine: 'brush' } }

  assert.equal(isSemanticJob(semJob), true)
  assert.equal(isMeshJob(semJob), false)
  assert.equal(isGaussianOnlyJob(semJob), false)
  assert.equal(jobKindLabel(semJob), '3D Semantic')
  assert.equal(jobMatchesView(semJob, 'tasks'), true)
  assert.equal(jobMatchesView(semJob, 'mesh'), true)
  assert.equal(jobMatchesView(meshJob, 'mesh'), true)
  assert.equal(jobMatchesView(gsJob, 'gaussian'), true)
})

test('cut_line split, undo/reset payloads, scene KPI summary, asset tree, and instance metrics', () => {
  assert.deepEqual(buildOverridePayload({ action: 'undo' }), { action: 'undo' })
  assert.deepEqual(buildOverridePayload({ action: 'reset' }), { action: 'reset' })
  assert.deepEqual(
    buildOverridePayload({
      action: 'split',
      selectedIds: [101],
      splitMethod: 'cut_line',
      lineP0: [0, -5, 1],
      lineP1: [0, 5, 1],
    }),
    {
      action: 'split',
      instance_id: 101,
      method: 'cut_line',
      parts: 2,
      line_p0: [0, -5, 1],
      line_p1: [0, 5, 1],
    },
  )
  assert.throws(() => buildOverridePayload({
    action: 'split', selectedIds: [101], splitMethod: 'cut_line', lineP0: [1, 1, 0], lineP1: [1, 1, 5],
  }))

  const manifest = {
    coverage_summary: { labeled_ratio: 0.95, unknown_ratio: 0.05 },
    overrides_history: [{ op_id: '1' }],
    instances: [
      {
        instance_id: 101, object_id: 'building_001', semantic_class_id: 5, semantic_class_key: 'building',
        parent_instance_id: null, children_instance_ids: [201], area_m2: 120.4,
        bbox_min: [0, 0, 0], bbox_max: [12, 10, 6.5],
        oriented_bbox: { center: [6, 5, 3.25], extent: [12, 10, 6.5], yaw_rad: 0 },
      },
      {
        instance_id: 201, object_id: 'roof_001', semantic_class_id: 6, semantic_class_key: 'roof',
        parent_instance_id: 101, children_instance_ids: [301], area_m2: 118.0,
        bbox_min: [0, 0, 6], bbox_max: [12, 10, 7],
      },
      {
        instance_id: 301, object_id: 'solar_panel_001', semantic_class_id: 7, semantic_class_key: 'solar_panel',
        parent_instance_id: 201, children_instance_ids: [], area_m2: 34.5,
      },
      {
        instance_id: 401, object_id: 'vehicle_001', semantic_class_id: 10, semantic_class_key: 'vehicle',
        parent_instance_id: null, children_instance_ids: [], area_m2: 8.2,
      },
    ],
  }
  const sum = computeSceneSummary(manifest)
  assert.equal(sum.buildingCount, 1)
  assert.equal(sum.roofAreaM2, 118.0)
  assert.equal(sum.solarAreaM2, 34.5)
  assert.equal(sum.vehicleCount, 1)
  assert.equal(sum.revisionsCount, 1)

  const tree = buildAssetTree(manifest)
  assert.equal(tree.length, 2)
  assert.equal(tree[0].key, 'buildings')
  assert.equal(tree[0].nodes[0].children[0].children[0].record.object_id, 'solar_panel_001')
  assert.equal(tree[1].key, 'movables')

  const filteredTree = buildAssetTree(manifest, { query: 'solar' })
  assert.equal(filteredTree.length, 1)
  assert.equal(filteredTree[0].nodes[0].record.object_id, 'building_001')

  const m = computeInstanceMetrics(manifest.instances[0])
  assert.equal(m.heightM, 6.5)
  assert.equal(m.lengthM, 12)
  assert.equal(m.widthM, 10)
  assert.equal(m.bottomCorners.length, 4)
  assert.equal(m.topCorners.length, 4)
})
