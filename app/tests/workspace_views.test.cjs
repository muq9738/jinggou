'use strict';
const assert = require('node:assert/strict');
const test = require('node:test');
const fs = require('node:fs');
const path = require('node:path');

const source = fs.readFileSync(path.join(__dirname, '../web/workspace-views.js'), 'utf8');
const views = import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'));

test('hash routing distinguishes mesh, gaussian, settings, and tasks', async () => {
  const { resolveViewFromHash } = await views;
  assert.equal(resolveViewFromHash('#mesh'), 'mesh');
  assert.equal(resolveViewFromHash('#gaussian'), 'gaussian');
  assert.equal(resolveViewFromHash('#settings'), 'settings');
  assert.equal(resolveViewFromHash(''), 'tasks');
  assert.equal(resolveViewFromHash('#unknown'), 'tasks');
});

test('mesh and gaussian jobs are cleanly separated across views and labels', async () => {
  const {
    isSemanticJob,
    isMeshJob,
    isGaussianOnlyJob,
    filterJobsForView,
    jobKindLabel,
    gaussianOnlyEngines,
    hasMeshEngine,
    hasGaussianOnlyEngine,
  } = await views;

  const meshBySpec = { id: 'j1', spec: { type: 'gaussian', gaussianEngine: 'mesh' } };
  const meshByReport = { id: 'j2', spec: { type: 'gaussian' }, report: { engine: 'mesh' } };
  const cudaJob = { id: 'j3', spec: { type: 'gaussian', gaussianEngine: 'cuda' } };
  const brushJob = { id: 'j4', spec: { type: 'gaussian', gaussianEngine: 'brush' } };
  const legacyGaussian = { id: 'j5', spec: { type: 'gaussian' } };
  const convJob = { id: 'j6', spec: { type: '' } };
  const videoJob = { id: 'j7', spec: { type: 'video-frames' } };
  const photoJob = { id: 'j8', spec: { type: 'photo-params' } };
  const semJob = { id: 'j9', spec: { type: 'gaussian', gaussianEngine: 'semantic', sourceJobId: 'j1' } };
  const all = [meshBySpec, meshByReport, cudaJob, brushJob, legacyGaussian, convJob, videoJob, photoJob, semJob];

  assert.equal(isSemanticJob(semJob), true);
  assert.equal(isMeshJob(meshBySpec), true);
  assert.equal(isMeshJob(meshByReport), true);
  assert.equal(isMeshJob(cudaJob), false);
  assert.equal(isMeshJob(semJob), false);
  assert.equal(isGaussianOnlyJob(cudaJob), true);
  assert.equal(isGaussianOnlyJob(legacyGaussian), true);
  assert.equal(isGaussianOnlyJob(meshBySpec), false);
  assert.equal(isGaussianOnlyJob(semJob), false);

  assert.deepEqual(filterJobsForView(all, 'tasks').map(j => j.id), ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'j7', 'j8', 'j9']);
  assert.deepEqual(filterJobsForView(all, 'mesh').map(j => j.id), ['j1', 'j2', 'j9']);
  assert.deepEqual(filterJobsForView(all, 'gaussian').map(j => j.id), ['j3', 'j4', 'j5', 'j9']);
  assert.deepEqual(filterJobsForView(all, 'conversions').map(j => j.id), ['j6']);
  assert.deepEqual(filterJobsForView(all, 'video-frames').map(j => j.id), ['j7']);
  assert.deepEqual(filterJobsForView(all, 'photo-params').map(j => j.id), ['j8']);

  assert.equal(jobKindLabel(meshBySpec), 'Textured Mesh');
  assert.equal(jobKindLabel(cudaJob), '3D Gaussian');
  assert.equal(jobKindLabel(semJob), '3D Semantic');
  assert.equal(jobKindLabel(convJob), 'Conversion');
  assert.equal(jobKindLabel(videoJob), 'Video Frames');
  assert.equal(jobKindLabel(photoJob), 'Photo Poses');

  const meshOnlyCfg = { gaussianAvailable: true, gaussianEngines: ['mesh'] };
  assert.equal(hasMeshEngine(meshOnlyCfg), true);
  assert.equal(hasGaussianOnlyEngine(meshOnlyCfg), false);
  assert.deepEqual(gaussianOnlyEngines(meshOnlyCfg), []);

  const fullCfg = { gaussianAvailable: true, gaussianEngines: ['mesh', 'cuda', 'brush', 'semantic'] };
  assert.equal(hasMeshEngine(fullCfg), true);
  assert.equal(hasGaussianOnlyEngine(fullCfg), true);
  assert.deepEqual(gaussianOnlyEngines(fullCfg), ['cuda', 'brush']);
});

test('projectKeyOfJob and groupJobsByProject group and sort jobs cleanly', async () => {
  const { projectKeyOfJob, groupJobsByProject } = await import('../web/workspace-views.js');
  const j1 = { id: '1', spec: { input: '/data/site-a/photos' }, state: 'succeeded', updatedAt: '2026-12-19T01:00:00Z' };
  const j2 = { id: '2', spec: { input: '/data/site-a/drone.mp4' }, state: 'running', updatedAt: '2026-12-19T02:00:00Z' };
  const j3 = { id: '3', spec: { name: 'CustomSite', input: '/x/y' }, state: 'succeeded', updatedAt: '2026-12-19T03:00:00Z' };
  assert.equal(projectKeyOfJob(j1), 'photos');
  assert.equal(projectKeyOfJob(j2), 'site-a');
  assert.equal(projectKeyOfJob(j3), 'CustomSite');

  const collapsed = new Set(['CustomSite']);
  const groups = groupJobsByProject([j1, j2, j3], collapsed);
  assert.equal(groups.length, 3);
  assert.equal(groups[0].key, 'site-a');
  assert.equal(groups[0].activeCount, 1);
  const custom = groups.find(g => g.key === 'CustomSite');
  assert.equal(custom.collapsed, true);
});
