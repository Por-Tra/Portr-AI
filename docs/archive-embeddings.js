'use strict';

function plotArchivedEmbeddings(id, traces, layout, config) {
  const trace = traces[0];
  const count = trace.text.length;
  const limit = trace.type === 'scatter3d' ? 1000 : 2000;
  if (count > limit && new URLSearchParams(location.search).get('points') !== 'all') {
    const indices = Array.from({ length: limit }, (_, i) => Math.floor(i * count / limit));
    const types = { i2: Int16Array, f4: Float32Array, f8: Float64Array };
    for (const key of ['x', 'y', 'z', 'text', 'customdata']) {
      const values = trace[key];
      if (!values) continue;
      const data = values.bdata
        ? new types[values.dtype](Uint8Array.from(atob(values.bdata), c => c.charCodeAt(0)).buffer)
        : values;
      trace[key] = indices.map(i => data[i]);
    }
    if (trace.type === 'scattergl') trace.type = 'scatter';
    layout.title.text = layout.title.text.replace(`(${count} tokens)`, `(${limit} / ${count} tokens)`);
  }
  return Plotly.newPlot(id, traces, layout, config);
}
