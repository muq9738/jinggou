// Blend the last textured parent frame into the live frame only at the same camera pose.
// The renderer owns tile selection, depth, picking and eviction throughout the handoff.
export function createRefinementTransition(canvas) {
  const layer = document.createElement('canvas');
  layer.className = 'refinement-transition';
  layer.hidden = true;
  layer.setAttribute('aria-hidden', 'true');
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const matrices = new Float64Array(32);
  let width = 0, height = 0;
  let captured = null;
  let animation = null;

  function clear() {
    if (animation) {
      animation.onfinish = null;
      animation.cancel();
      animation = null;
    }
    layer.hidden = true;
    captured = null;
  }

  function afterRender(visible, view, projection) {
    let moved = width !== canvas.width || height !== canvas.height;
    width = canvas.width;
    height = canvas.height;
    for (let i = 0; i < 16; i++) {
      if (Math.abs(matrices[i] - view[i]) > 1e-8 || Math.abs(matrices[16 + i] - projection[i]) > 1e-8) moved = true;
    }
    if (moved) {
      for (let i = 0; i < 16; i++) {
        matrices[i] = view[i];
        matrices[16 + i] = projection[i];
      }
    }
    if (moved || reducedMotion.matches || !visible.size) {
      clear();
      return;
    }
    if (animation) return;
    if (captured) {
      for (const tile of visible) {
        if (captured.has(tile)) continue;
        for (let parent = tile.parent; parent; parent = parent.parent) {
          if (captured.has(parent) && !visible.has(parent)) {
            layer.hidden = false;
            animation = layer.animate([{ opacity: 1 }, { opacity: 0 }], {
              duration: 180, easing: 'ease-out',
            });
            animation.onfinish = clear;
            return;
          }
        }
      }
      if (visible.size === captured.size && [...visible].every(tile => captured.has(tile))) return;
      captured = null;
    }
    if (![...visible].some(tile => tile.children?.length)) return;
    if (!layer.isConnected) canvas.after(layer);
    if (layer.width !== width) layer.width = width;
    if (layer.height !== height) layer.height = height;
    const context = layer.getContext('2d', { alpha: false });
    if (context) {
      context.drawImage(canvas, 0, 0);
      captured = new Set(visible);
    }
  }

  reducedMotion.addEventListener('change', clear);
  function dispose() {
    clear();
    reducedMotion.removeEventListener('change', clear);
    layer.remove();
  }
  return { afterRender, dispose };
}
