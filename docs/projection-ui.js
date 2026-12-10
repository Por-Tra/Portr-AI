const english = new URLSearchParams(location.search).get('lang') === 'en';
const t = (fr, en) => english ? en : fr;
const get = (id) => document.getElementById(id);
const chart = document.querySelector('.plotly-graph-div');

document.documentElement.lang = t('fr', 'en');

function localizePlot() {
  const waitForPlot = () => {
    if (!chart._fullLayout) return false;

    const layout = chart.layout;
    const plotTitle = layout.title?.text;
    if (plotTitle) {
      const title = english ? plotTitle.replace('Embeddings des tokens', 'Token embeddings') : plotTitle;
      document.title = title + ' — Portr-AI';
      if (title !== plotTitle) Plotly.relayout(chart, {'title.text': title});
    }

    if (english && get('embedding-data')) {
      const labels = {
        Lettres: 'Letters', Chiffres: 'Digits', 'Tokens speciaux': 'Special tokens',
        Ponctuation: 'Punctuation', 'Mixte / espaces': 'Mixed / spaces',
        Voisins: 'Neighbors', Selection: 'Selection',
      };
      const axes = layout.scene ? ['x', 'y', 'z'] : ['x', 'y'];
      const updates = Object.fromEntries(axes.map((axis, i) => [
        (layout.scene ? 'scene.' : '') + axis + 'axis.title.text', 'Axis ' + (i + 1),
      ]));
      Plotly.relayout(chart, updates);
      Plotly.restyle(chart, {name: chart.data.map(trace => labels[trace.name] || trace.name)});
    }
    return true;
  };

  if (!waitForPlot() && typeof chart.once === 'function') chart.once('plotly_afterplot', waitForPlot);
}

function setupExplorer() {
  const data = JSON.parse(get('embedding-data').textContent);
  const formatCount = new Intl.NumberFormat(t('fr-FR', 'en-GB')).format;
  const total = formatCount(data.total ?? data.rows.length);
  const displayed = new Map(data.indices.map((id, i) => [id, i]));
  const search = get('search');
  const results = get('results');
  const live = get('live');
  const neighborList = get('neighbor-list');
  const emptyResults = t('Recherche parmi les points affichés.', 'Search the displayed points.');
  const setText = (selector, text) => { document.querySelector(selector).textContent = text; };

  const back = document.querySelector('.viewer-back');
  back.href = (english ? '../../en/version/v-1-1-1/' : './') + 'index.html#embeddings';
  const badge = document.querySelector('.badge');
  badge.previousSibling.textContent = t('PORTR-AI / EXPLORATEUR ', 'PORTR-AI / EXPLORER ');
  const heading = t('Embeddings des tokens', 'Token embeddings');
  setText('header h1', heading);
  setText('header p', t(
    'Clique sur un point ou recherche un token pour examiner ses voisins.',
    'Click a point or search for a token to inspect its neighbors.',
  ));
  setText('.stats div:nth-child(1) span', t('points affichés / ', 'points shown / ') + total);
  setText('.stats div:nth-child(2) span', t('dimensions d’origine', 'original dimensions'));
  setText('.stats div:nth-child(3) span', t('tokens de contexte', 'context tokens'));
  setText('.stats div:nth-child(1) b', formatCount(data.indices.length));
  setText('.stats div:nth-child(3) b', t('1 024', '1,024'));
  setText('.plot-title b', t('Carte des vecteurs', 'Vector map'));
  const detail = document.querySelector('.plot-title .sub');
  detail.textContent = t(detail.textContent.replace(/(\d)\.(\d)/, '$1,$2'), detail.textContent.replace('de variance', 'variance'));
  document.title = [heading, badge.textContent, detail.textContent.split(' · ')[0], 'Portr-AI v1.1.1'].join(' — ');
  setText('.plot-foot', t(
    'Vecteurs normalisés L2. Survole un point pour l’identifier. Les couleurs indiquent des catégories de tokens.',
    'L2-normalized vectors. Hover over a point to identify it. Colors indicate token categories.',
  ));
  setText('label[for="search"]', t('Rechercher un token', 'Search for a token'));
  search.placeholder = t('Un token ou #ID', 'A token or #ID');
  live.textContent = emptyResults;
  setText('aside .section:nth-child(2) h2', t('Point sélectionné', 'Selected point'));
  get('details').textContent = t('Clique sur la carte pour examiner un vecteur.', 'Click a point on the map to inspect its vector.');
  setText('aside .section:nth-child(3) h2', t('Voisins par similarité cosinus', 'Cosine similarity neighbors'));
  neighborList.textContent = t(
    'Les voisins sont calculés dans les 896 dimensions d’origine, parmi tous les vecteurs du modèle.',
    'Neighbors are computed across all vectors in the original 896 dimensions.',
  );
  setText('aside .section:nth-child(3) p', t('1 = même direction · 0 = orthogonal · −1 = direction opposée.', '1 = same direction · 0 = orthogonal · −1 = opposite direction.'));
  const notice = document.querySelector('.notice');
  notice.firstChild.textContent = t(
    'La PCA réduit le nombre de dimensions. La proximité sur la carte peut différer de la proximité dans l’espace d’origine. Les tokens BPE peuvent être des fragments de mots.',
    'PCA reduces the number of dimensions. Proximity on the map can differ from proximity in the original space. BPE tokens can be word fragments.',
  );
  setText('.notice summary', t('Poids du modèle et lecture de la carte', 'Model weights and map interpretation'));
  const weights = document.querySelector('.notice .path');
  if (english) {
    weights.textContent = weights.textContent.replace('Poids de la release', 'Release weights');
    weights.nextElementSibling.textContent = weights.nextElementSibling.textContent.replace('des poids lus', 'of the model weights');
  }
  notice.querySelector('details').lastChild.textContent = t(
    'Les coordonnées de cartes calculées séparément ne sont pas directement comparables.',
    'Coordinates from separately computed maps are not directly comparable.',
  );

  function resultButton(className, token, meta, metaClass) {
    const button = document.createElement('button');
    const label = document.createElement('span');
    const secondary = document.createElement('span');
    button.type = 'button';
    button.className = className;
    label.className = 'name';
    label.textContent = token;
    secondary.className = metaClass;
    secondary.textContent = meta;
    button.append(label, secondary);
    return button;
  }

  function select(index) {
    if (index < 0 || index >= data.indices.length) return;
    const row = data.rows[data.indices[index]];
    get('selected').textContent = row.token;
    const descriptions = [
      t('ID du token', 'Token ID') + ' : ' + row.token_id,
      t('Norme L2', 'L2 norm') + ' : ' + row.norm.toFixed(4),
    ];
    get('details').replaceChildren(...descriptions.map(text => {
      const line = document.createElement('div');
      line.textContent = text;
      return line;
    }));

    neighborList.replaceChildren();
    const visible = [];
    data.neighbors[index].forEach((id, position) => {
      const neighbor = data.rows[id];
      const target = displayed.get(id);
      const score = data.scores[index][position].toFixed(4);
      const button = resultButton('neighbor', neighbor.token, score, 'score');
      button.title = neighbor.token;
      if (target === undefined) {
        button.disabled = true;
        button.title += t(' (hors échantillon affiché)', ' (outside the displayed sample)');
      } else {
        visible.push(target);
        button.onclick = () => select(target);
      }
      neighborList.append(button);
    });
    if (!data.neighbors[index].length) {
      neighborList.textContent = t('Aucun voisin affichable.', 'No neighbors to display.');
    }
    highlightEmbeddingSelection(chart, data, index, visible);
    live.textContent = t('Sélection : ', 'Selected: ') + row.token;
  }

  bindEmbeddingSelection(chart, data.dims, select);

  search.addEventListener('input', () => {
    const query = search.value.trim().toLocaleLowerCase('fr');
    results.replaceChildren();
    if (!query) {
      live.textContent = emptyResults;
      return;
    }
    const matches = [];
    data.indices.forEach((id, index) => {
      const row = data.rows[id];
      const text = row.token.toLocaleLowerCase('fr');
      if (query.startsWith('#') ? String(row.id) === query.slice(1) : text.includes(query)) {
        matches.push({index, row, exact: text === query});
      }
    });
    matches.sort((a, b) => Number(b.exact) - Number(a.exact));
    for (const {index, row} of matches.slice(0, 30)) {
      const button = resultButton('result', row.token, '#' + row.id, 'small');
      button.onclick = () => select(index);
      results.append(button);
    }
    live.textContent = english
      ? matches.length + ' result(s)' + (matches.length > 30 ? ' · first 30 shown' : '')
      : matches.length + ' résultat(s)' + (matches.length > 30 ? ' · 30 premiers affichés' : '');
  });

  search.addEventListener('keydown', event => {
    if (event.key === 'Enter') results.querySelector('button')?.click();
  });
}

if (chart) localizePlot();
if (get('embedding-data')) setupExplorer();
const archiveSelection = get('archive-selection');
if (archiveSelection) {
  archiveSelection.textContent = t('Clique sur un point pour afficher son token.', 'Click a point to inspect its token.');
  bindEmbeddingSelection(chart, chart.data[0].type === 'scatter3d' ? 3 : 2, (index, token) => {
    archiveSelection.textContent = `${t('Token sélectionné', 'Selected token')} : ${token ?? ''} (#${index})`;
  });
}
