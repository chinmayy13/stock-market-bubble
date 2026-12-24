/* LPPLS fitting off the main thread. Message in: { id, y: [log prices], windows: [lengths], opts }.
   Messages out: { id, progress, total } after each window, then { id, done: true, fits }. */
importScripts('lppls.js');
self.onmessage = function (e) {
  const { id, y, windows, opts } = e.data;
  const fits = [];
  const usable = windows.filter((L) => L <= y.length);
  for (const L of usable) {
    const rec = self.LPPLS.fitWindow(y, L, opts);
    rec.qualified = self.LPPLS.qualify(rec);
    rec.checks = self.LPPLS.checks(rec);
    fits.push(rec);
    self.postMessage({ id, progress: fits.length, total: usable.length });
  }
  self.postMessage({ id, done: true, fits });
};
