// Loading progress weighted by how long each step really takes. Step durations are measured by
// `node measure_load.mjs` (writes assets/load_weights.json) and the bar advances by those weights; within a step,
// sub(f) moves it by the fraction f (bytes for downloads). With ?measure=1 every step weighs the same, and the
// measured durations are left in window.loadTimes for measure_load.mjs.
export class LoadProgress {
  constructor(weights, onProgress) {
    this.weights = weights;
    this.total = Object.values(weights).reduce((a, b) => a + b, 0);
    this.onProgress = onProgress;
    this.done = 0;
    this.shown = 0;
    this.times = {};
    this.current = null;
  }

  step(name) {
    this.close();
    if (!(name in this.weights)) throw new Error(`loading step '${name}' has no weight: run node measure_load.mjs`);
    this.current = name;
    this.t0 = performance.now();
    this.emit(0);
  }

  sub(f) { this.emit(Math.min(Math.max(f, 0), 1)); }

  close() {
    if (this.current === null) return;
    this.times[this.current] = (performance.now() - this.t0) / 1000;
    this.done += this.weights[this.current];
    this.current = null;
  }

  finish() {
    this.close();
    window.loadTimes = this.times;
    this.onProgress(1, 'ready');
  }

  emit(f) {
    const frac = (this.done + (this.current ? this.weights[this.current] * f : 0)) / this.total;
    this.shown = Math.max(this.shown, frac);  // never moves backwards
    this.onProgress(this.shown, this.current);
  }
}
