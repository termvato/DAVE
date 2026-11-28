// Binned surface-area-heuristic BVH over triangles or boxes, flattened for the WGSL traversal.
// Node layout: 8 words = minx, miny, minz, leftFirst (u32), maxx, maxy, maxz, count (u32).
// count > 0: leaf holding items [leftFirst, leftFirst + count); count = 0: children at leftFirst and leftFirst + 1.

const BINS = 12;
const MAX_LEAF = 4;

// lo, hi: Float32Array(3 n) item bounds; returns { nodes: ArrayBuffer, order: Uint32Array (item order), count }.
export function buildBVH(lo, hi, maxLeaf = MAX_LEAF) {
  const n = lo.length / 3;
  if (n === 0) throw new Error('BVH over zero items');
  const cen = new Float32Array(3 * n);
  for (let i = 0; i < 3 * n; i++) cen[i] = 0.5 * (lo[i] + hi[i]);
  const order = new Uint32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  let cap = Math.max(2 * n, 2);
  let f = new Float32Array(8 * cap), u = new Uint32Array(f.buffer);
  let used = 1;
  const bounds = (node, first, count) => {
    let a0 = Infinity, a1 = Infinity, a2 = Infinity, b0 = -Infinity, b1 = -Infinity, b2 = -Infinity;
    for (let k = first; k < first + count; k++) {
      const i = 3 * order[k];
      if (lo[i] < a0) a0 = lo[i]; if (lo[i + 1] < a1) a1 = lo[i + 1]; if (lo[i + 2] < a2) a2 = lo[i + 2];
      if (hi[i] > b0) b0 = hi[i]; if (hi[i + 1] > b1) b1 = hi[i + 1]; if (hi[i + 2] > b2) b2 = hi[i + 2];
    }
    const o = 8 * node;
    f[o] = a0; f[o + 1] = a1; f[o + 2] = a2; u[o + 3] = first;
    f[o + 4] = b0; f[o + 5] = b1; f[o + 6] = b2; u[o + 7] = count;
  };
  const area = (dx, dy, dz) => (dx < 0 ? 0 : dx * dy + dy * dz + dz * dx);
  const binCount = new Uint32Array(BINS);
  const binLo = new Float32Array(3 * BINS), binHi = new Float32Array(3 * BINS);
  const leftArea = new Float32Array(BINS), leftN = new Uint32Array(BINS);
  bounds(0, 0, n);
  const stack = [0];
  while (stack.length) {
    const node = stack.pop();
    const o = 8 * node;
    const first = u[o + 3], count = u[o + 7];
    if (count <= maxLeaf) continue;
    // Centroid bounds pick the split axis range.
    let best = Infinity, bestAxis = -1, bestSplit = 0, cmin = 0, cscale = 0;
    for (let axis = 0; axis < 3; axis++) {
      let mn = Infinity, mx = -Infinity;
      for (let k = first; k < first + count; k++) { const c = cen[3 * order[k] + axis]; if (c < mn) mn = c; if (c > mx) mx = c; }
      if (mx - mn < 1e-9) continue;
      const scale = BINS / (mx - mn);
      binCount.fill(0); binLo.fill(Infinity); binHi.fill(-Infinity);
      for (let k = first; k < first + count; k++) {
        const i = order[k];
        const b = Math.min(BINS - 1, Math.floor((cen[3 * i + axis] - mn) * scale));
        binCount[b]++;
        for (let d = 0; d < 3; d++) {
          if (lo[3 * i + d] < binLo[3 * b + d]) binLo[3 * b + d] = lo[3 * i + d];
          if (hi[3 * i + d] > binHi[3 * b + d]) binHi[3 * b + d] = hi[3 * i + d];
        }
      }
      let l0 = Infinity, l1 = Infinity, l2 = Infinity, h0 = -Infinity, h1 = -Infinity, h2 = -Infinity, sum = 0;
      for (let b = 0; b < BINS - 1; b++) {
        sum += binCount[b];
        if (binCount[b]) {
          l0 = Math.min(l0, binLo[3 * b]); l1 = Math.min(l1, binLo[3 * b + 1]); l2 = Math.min(l2, binLo[3 * b + 2]);
          h0 = Math.max(h0, binHi[3 * b]); h1 = Math.max(h1, binHi[3 * b + 1]); h2 = Math.max(h2, binHi[3 * b + 2]);
        }
        leftN[b] = sum; leftArea[b] = sum ? area(h0 - l0, h1 - l1, h2 - l2) : 0;
      }
      l0 = l1 = l2 = Infinity; h0 = h1 = h2 = -Infinity; sum = 0;
      for (let b = BINS - 1; b > 0; b--) {
        sum += binCount[b];
        if (binCount[b]) {
          l0 = Math.min(l0, binLo[3 * b]); l1 = Math.min(l1, binLo[3 * b + 1]); l2 = Math.min(l2, binLo[3 * b + 2]);
          h0 = Math.max(h0, binHi[3 * b]); h1 = Math.max(h1, binHi[3 * b + 1]); h2 = Math.max(h2, binHi[3 * b + 2]);
        }
        const cost = leftN[b - 1] * leftArea[b - 1] + sum * (sum ? area(h0 - l0, h1 - l1, h2 - l2) : 0);
        if (leftN[b - 1] && sum && cost < best) { best = cost; bestAxis = axis; bestSplit = b; cmin = mn; cscale = scale; }
      }
    }
    const parentCost = count * area(f[o + 4] - f[o], f[o + 5] - f[o + 1], f[o + 6] - f[o + 2]);
    if (bestAxis < 0 || (best >= parentCost && count <= 4 * maxLeaf)) continue;
    // Partition in place.
    let i = first, j = first + count - 1;
    while (i <= j) {
      const b = Math.min(BINS - 1, Math.floor((cen[3 * order[i] + bestAxis] - cmin) * cscale));
      if (b < bestSplit) i++;
      else { const t = order[i]; order[i] = order[j]; order[j] = t; j--; }
    }
    const nLeft = i - first;
    if (nLeft === 0 || nLeft === count) continue;
    if (used + 2 > cap) {
      cap *= 2;
      const g = new Float32Array(8 * cap); g.set(f); f = g; u = new Uint32Array(f.buffer);
    }
    const left = used; used += 2;
    bounds(left, first, nLeft);
    bounds(left + 1, i, count - nLeft);
    u[o + 3] = left; u[o + 7] = 0;
    stack.push(left, left + 1);
  }
  return { nodes: f.buffer.slice(0, 32 * used), order, count: used };
}
