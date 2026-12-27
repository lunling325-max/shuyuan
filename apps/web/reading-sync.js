// 双栏共用段落编号。按视口上方的阅读线在相邻锚点间插值，首尾强制对齐。
(() => {
  'use strict';
  function mapPosition(y, max, targetMax, anchors) {
    if (max <= 0 || targetMax <= 0 || y <= 0) return 0;
    if (y >= max) return targetMax;
    let a = 0, b = 0;
    for (const [x, z] of anchors) {
      if (x <= a || z <= b || x >= max || z >= targetMax) continue;
      if (y <= x) return b + (y - a) * (z - b) / (x - a);
      a = x;
      b = z;
    }
    return b + (y - a) * (targetMax - b) / (max - a);
  }

  function attach(root) {
    const [left, right] = root.querySelectorAll('.pane');
    const bar = root.querySelector('[role=separator]');
    const toggle = document.getElementById('cmp-sync');
    const panes = [left, right];
    const expected = new WeakMap();
    let pairs = [], anchors = null, frame = 0, active = null;
    function invalidate() { anchors = null; }
    function measure() {
      const origins = panes.map(p => p.getBoundingClientRect().top - p.scrollTop + 32);
      anchors = pairs.map(pair => pair.map((p, i) => p.getBoundingClientRect().top - origins[i]));
    }
    function highlight(index) {
      if (active) active.forEach(p => p.classList.remove('paired'));
      active = pairs[index];
      if (active) active.forEach(p => p.classList.add('paired'));
    }
    function sync(from) {
      if (toggle.getAttribute('aria-pressed') !== 'true') return;
      const to = from === left ? right : left;
      if (!anchors) measure();
      const points = from === left ? anchors : anchors.map(([x,y]) => [y,x]);
      const next = mapPosition(from.scrollTop, from.scrollHeight - from.clientHeight,
        to.scrollHeight - to.clientHeight, points);
      if (Math.abs(to.scrollTop - next) < 1) return;
      to.scrollTop = next;
      expected.set(to, to.scrollTop);
    }
    for (const pane of panes) {
      pane.addEventListener('scroll', () => {
        const last = expected.get(pane);
        expected.delete(pane);
        if (Math.abs(last - pane.scrollTop) < 1) return;
        cancelAnimationFrame(frame);
        frame = requestAnimationFrame(() => sync(pane));
      }, {passive:true});
      pane.addEventListener('pointerover', e => {
        const row = e.target.closest('[data-pair]');
        highlight(row?.dataset.pair);
      });
      pane.addEventListener('pointerleave', () => highlight(null));
      pane.addEventListener('click', e => {
        const row = e.target.closest('[data-pair]');
        if (!row || !getSelection().isCollapsed) return;
        const other = pairs[row.dataset.pair]?.find(p => p !== row);
        if (!other) return;
        const target = other.closest('.pane');
        target.scrollTop += other.getBoundingClientRect().top - target.getBoundingClientRect().top - 32;
        expected.set(target, target.scrollTop);
      });
    }
    const resize = new ResizeObserver(invalidate);
    for (const node of root.querySelectorAll('.pane, #cmp-en, #cmp-zh')) resize.observe(node);
    function width(value) {
      const pct = Math.min(70, Math.max(30, Math.round(value)));
      root.style.setProperty('--left', pct + 'fr');
      root.style.setProperty('--right', (100 - pct) + 'fr');
      bar.setAttribute('aria-valuenow', pct);
      invalidate();
    }
    bar.addEventListener('pointerdown', e => bar.setPointerCapture(e.pointerId));
    bar.addEventListener('pointermove', e => {
      if (!bar.hasPointerCapture(e.pointerId)) return;
      const box = root.getBoundingClientRect();
      width(100 * (e.clientX - box.left) / box.width);
    });
    bar.addEventListener('dblclick', () => width(50));
    bar.addEventListener('keydown', e => {
      const delta = {ArrowLeft:-5, ArrowRight:5, Home:-100, End:100}[e.key];
      if (delta == null) return;
      e.preventDefault();
      width(Number(bar.getAttribute('aria-valuenow')) + delta);
    });
    toggle.addEventListener('click', () => {
      const on = toggle.getAttribute('aria-pressed') !== 'true';
      toggle.setAttribute('aria-pressed', String(on));
      toggle.textContent = '联动滚动 ' + (on ? '开' : '关');
      if (on) sync(left);
    });
    return function rebind(reset = false) {
      cancelAnimationFrame(frame);
      highlight(null);
      const [en, zh] = panes.map(p => [...p.querySelectorAll('p:not(.note)')]);
      pairs = en.length === zh.length ? en.map((p,i) => [p,zh[i]]) : [];
      for (const p of [...en,...zh]) p.removeAttribute('data-pair');
      pairs.forEach((pair, i) => pair.forEach(p => { p.dataset.pair = i; }));
      invalidate();
      if (reset) panes.forEach(p => { p.scrollTop = 0; expected.delete(p); });
      else sync(left);
    };
  }
  if (typeof module !== 'undefined') module.exports = {mapPosition};
  else window.ReadingSync = {attach};
})();
