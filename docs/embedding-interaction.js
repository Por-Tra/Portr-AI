'use strict';

function bindEmbeddingSelection(chart, dimensions, select) {
  function getPoint(event) {
    const point = event.points?.[0];
    if (!point) return;
    const number = point.pointNumber ?? point.pointIndex;
    const trace = point.fullData ?? point.data;
    const index = point.customdata ?? trace?.customdata?.[number];
    if (Number.isInteger(index)) {
      return { index, text: point.text ?? trace?.text?.[number] };
    }
  }

  if (dimensions === 2) {
    chart.on('plotly_click', event => {
      const point = getPoint(event);
      if (point) select(point.index, point.text);
    });
    return;
  }

  // Scatter3d reports presses during render frames, so a quick click can be
  // missed even when Plotly already knows which point the pointer is over.
  const slop = 5;
  let pointer;
  let hovered;
  let press;
  let pending;
  const distance = (a, b) => Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
  const nearby = (a, b) => a && a.pointerId === b.pointerId && distance(a, b) < slop;

  function finishPending(point) {
    if (!pending) return;
    if (performance.now() > pending.deadline || !nearby(pointer, pending.event)) {
      pending = undefined;
    } else if (point) {
      pending = undefined;
      select(point.index, point.text);
    }
  }

  chart.on('plotly_hover', event => {
    const point = getPoint(event);
    hovered = pointer && { pointer, point };
    finishPending(point);
  });
  chart.on('plotly_unhover', () => { hovered = undefined; });
  chart.on('plotly_click', event => {
    const point = getPoint(event);
    if (press) press.point = point;
    else finishPending(point);
  });
  chart.addEventListener('pointermove', event => {
    pointer = event;
    if (press && distance(press.event, event) >= slop) press = undefined;
    if (pending && !nearby(event, pending.event)) pending = undefined;
  }, true);
  chart.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0 || !event.target.closest('.gl-container')) return;
    pending = undefined;
    pointer = event;
    press = { event, point: undefined };
  }, true);
  chart.addEventListener('pointerup', event => {
    const click = press;
    press = undefined;
    if (!click || !nearby(click.event, event)) return;
    pointer = event;
    const point = click.point ?? (hovered && nearby(hovered.pointer, event) ? hovered.point : undefined);
    if (point) select(point.index, point.text);
    else pending = { event, deadline: performance.now() + 500 };
  }, true);
  function resetPointer() {
    press = hovered = pointer = pending = undefined;
  }
  chart.addEventListener('pointercancel', resetPointer);
  chart.addEventListener('pointerleave', event => {
    if (event.pointerType === 'mouse') resetPointer();
  });
  chart.addEventListener('wheel', resetPointer, { passive: true });
}

function highlightEmbeddingSelection(chart, data, index, neighbors) {
  const selections = [neighbors, [index]];
  const values = axis => selections.map(indices => indices.map(i => data.coordinates[i][axis]));
  const update = { x: values(0), y: values(1), customdata: selections };
  if (data.dims === 3) update.z = values(2);
  return Plotly.restyle(chart, update, [data.baseTraces, data.baseTraces + 1]);
}
