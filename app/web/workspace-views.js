// 工作空间视图路由、任务归类与过滤逻辑（实景网格与高斯泼溅独立分区）。

export function resolveViewFromHash(hash) {
  switch (String(hash || '').trim()) {
    case '#settings': return 'settings'
    case '#mesh': return 'mesh'
    case '#gaussian': return 'gaussian'
    default: return 'tasks'
  }
}

// Resolve Codex 5-tab workspace navigation from URL hash while preserving
// backward compatibility with legacy #mesh / #gaussian / #settings links.
export function resolveWorkspaceRoute(hash) {
  switch (String(hash || '').trim()) {
    case '#viewport': return { tab: 'viewport', pipeline: 'conversions' }
    case '#runs': return { tab: 'runs', pipeline: 'conversions' }
    case '#runtime': return { tab: 'runtime', pipeline: 'conversions' }
    case '#settings': return { tab: 'settings', pipeline: 'conversions' }
    case '#mesh': return { tab: 'studio', pipeline: 'mesh' }
    case '#gaussian': return { tab: 'studio', pipeline: 'gaussian' }
    case '#video-frames': return { tab: 'studio', pipeline: 'video-frames' }
    case '#photo-params': return { tab: 'studio', pipeline: 'photo-params' }
    default: return { tab: 'studio', pipeline: 'conversions' }
  }
}

export function isGaussianQueueJob(job) {
  return job?.spec?.type === 'gaussian'
}

export function isSemanticJob(job) {
  return isGaussianQueueJob(job) && job.spec?.gaussianEngine === 'semantic'
}

export function isMeshJob(job) {
  return isGaussianQueueJob(job) && !isSemanticJob(job) && (job.spec?.gaussianEngine === 'mesh' || job.report?.engine === 'mesh' || job.report?.productType === 'mesh-3dtiles')
}

export function isGaussianOnlyJob(job) {
  return isGaussianQueueJob(job) && !isMeshJob(job) && !isSemanticJob(job)
}

export function queueOfJob(job) {
  return job?.spec?.type || 'conversions'
}

export function gaussianOnlyEngines(config) {
  return (config?.gaussianEngines || []).filter(engine => engine !== 'mesh' && engine !== 'semantic')
}

export function hasMeshEngine(config) {
  return Boolean(config?.gaussianAvailable && (config?.gaussianEngines || []).includes('mesh'))
}

export function hasGaussianOnlyEngine(config) {
  return Boolean(config?.gaussianAvailable && gaussianOnlyEngines(config).length > 0)
}

export function jobMatchesView(job, view) {
  if (view === 'tasks') return true
  if (isSemanticJob(job)) return view === 'mesh' || view === 'gaussian'
  if (view === 'mesh') return isMeshJob(job)
  if (view === 'gaussian') return isGaussianOnlyJob(job)
  return view === queueOfJob(job)
}

export function filterJobsForView(jobs, view) {
  return (jobs || []).filter(job => jobMatchesView(job, view))
}

export function jobKindLabel(job, tFn) {
  const label = (key, fallback) => (typeof tFn === 'function' ? tFn(key) : fallback)
  if (isSemanticJob(job)) return label('kind.semantic', '3D Semantic')
  if (isGaussianQueueJob(job)) return isMeshJob(job) ? label('kind.mesh', 'Textured Mesh') : label('kind.gaussian', '3D Gaussian')
  switch (queueOfJob(job)) {
    case 'video-frames': return label('kind.video', 'Video Frames')
    case 'photo-params': return label('kind.photoParams', 'Photo Poses')
    default: return label('kind.conversion', 'Conversion')
  }
}

// Compute the project grouping key from a job's explicit name or input path.
// Video/file inputs group by parent directory basename; directories group by their own basename.
export function projectKeyOfJob(job) {
  const explicit = String(job?.spec?.name || '').trim()
  if (explicit) return explicit
  const raw = String(job?.spec?.input || '').trim().replace(/[\\/]+$/, '')
  if (!raw) return 'ungrouped'
  const parts = raw.split(/[\\/]+/).filter(Boolean)
  if (!parts.length) return 'ungrouped'
  const last = parts[parts.length - 1]
  const isFile = /\.(mp4|mov|m4v|avi|mkv|osgb|obj|ply|zip|jpg|jpeg|png|tif|tiff)$/i.test(last)
  if (isFile && parts.length > 1) return parts[parts.length - 2]
  return last
}

// Group jobs into collapsible Project -> Runs buckets sorted by latest activity.
export function groupJobsByProject(jobs, collapsedSet = new Set()) {
  const groups = new Map()
  for (const job of jobs || []) {
    const key = projectKeyOfJob(job)
    let bucket = groups.get(key)
    if (!bucket) {
      bucket = {
        key,
        jobs: [],
        activeCount: 0,
        latestTime: 0,
        collapsed: collapsedSet instanceof Set ? collapsedSet.has(key) : false,
      }
      groups.set(key, bucket)
    }
    bucket.jobs.push(job)
    if (['queued', 'running', 'pausing', 'paused'].includes(job?.state)) bucket.activeCount++
    const ts = Date.parse(job?.updatedAt || job?.finishedAt || job?.startedAt || job?.createdAt || '') || 0
    if (ts > bucket.latestTime) bucket.latestTime = ts
  }
  return Array.from(groups.values()).sort((a, b) => {
    if (a.activeCount > 0 !== b.activeCount > 0) return b.activeCount - a.activeCount
    if (b.latestTime !== a.latestTime) return b.latestTime - a.latestTime
    return a.key.localeCompare(b.key)
  })
}
