import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const docs = fileURLToPath(new URL('../docs/', import.meta.url));
const repository = 'https://github.com/Por-Tra/Portr-AI';
const versions = [
  {
    number: '1.1.1', tag: 'v1.1.1', directory: 'v-1-1-1', method: 'PCA',
    title: ['Le modèle 200 M', 'The 200M model'],
    summary: [
      'Un nouveau pré-entraînement en français et un kit Windows hors ligne avec les variantes Base et SFT.',
      'A new French pretraining run and an offline Windows kit with Base and SFT variants.',
    ],
    groups: [
      { label: 'Base', files: ['base-2d.html', 'base-3d.html'] },
      { label: 'SFT', files: ['sft-2d.html', 'sft-3d.html'] },
    ],
  },
  {
    number: '1.0.1', tag: 'v1.0.1', directory: 'v-1-0-1', method: 'PCA',
    title: ['Deux modes d’inférence', 'Two inference modes'],
    summary: [
      'Deux archives autonomes pour continuer un texte ou répondre à une consigne. Chacune fournit ses poids, son tokenizer et son lanceur.',
      'Two standalone packages for text completion or instruction following. Each ships with its own weights, tokenizer and launcher.',
    ],
    groups: [{ files: ['V-1-0-1_embeddings_pca_2d.html', 'V-1-0-1_embeddings_pca_3d.html'] }],
  },
  {
    number: '1.0.0', tag: 'model', directory: 'v-1-0-0', method: 'UMAP',
    title: ['Les premières projections', 'The first projections'],
    summary: [
      'Le premier modèle du projet, avec un tokenizer BPE maison, un Transformer entraîné sur du texte français et ses cartes UMAP.',
      'The first model in the project, featuring a custom BPE tokenizer, a Transformer trained on French text and its UMAP projections.',
    ],
    groups: [{ files: ['V-1-0-0_embeddings_umap_2d.html', 'V-1-0-0_embeddings_umap_3d.html'] }],
  },
];

const pagePath = (lang, version) =>
  [lang === 'en' ? 'en' : '', version ? `version/${version.directory}` : '', 'index.html'].filter(Boolean).join('/');
const releaseUrl = (version) => `${repository}/releases/tag/${version.tag}`;
const arrow = (symbol = '↗') => `<span aria-hidden="true">${symbol}</span>`;

function site(lang, version) {
  const local = ([fr, en]) => lang === 'fr' ? fr : en;
  const t = (fr, en) => local([fr, en]);
  const here = pagePath(lang, version);
  const url = (target) => relative(dirname(here), target).replaceAll('\\', '/');
  const current = versions[0];
  const home = url(pagePath(lang));
  const otherLanguage = t('en', 'fr');
  const alternate = url(pagePath(otherLanguage, version));
  const versionsUrl = `${home}#versions`;
  const versionUrl = (entry) => url(pagePath(lang, entry));
  const resource = (file) => url(`version/${version.directory}/${file}`);
  const formatted = (n) => new Intl.NumberFormat(lang === 'fr' ? 'fr-FR' : 'en-GB').format(n);
  const logo = (extra = '') => `<img class="wordmark ${extra}" src="${url('asset/logo.png')}" width="2201" height="378" alt="Portr-AI">`;

  function banner() {
    return `
<header class="site-header">
  <div class="shell nav-inner">
    <a class="brand" href="${home}" aria-label="${t('Accueil Portr-AI', 'Portr-AI home')}">${logo()}</a>
    <nav class="site-nav" aria-label="${t('Navigation principale', 'Main navigation')}">
      <a href="${versionsUrl}"${version ? '' : ' aria-current="page"'}>${t('Les versions', 'Versions')}</a>
      <a href="${repository}">GitHub ${arrow()}</a>
    </nav>
    <nav class="languages" aria-label="${t('Choix de la langue', 'Choose language')}">
      ${['fr', 'en'].map((choice) => choice === lang
        ? `<span aria-current="true" lang="${choice}">${choice.toUpperCase()}</span>`
        : `<a href="${alternate}" lang="${choice}" hreflang="${choice}" aria-label="${choice === 'fr' ? 'Français' : 'English'}">${choice.toUpperCase()}</a>`).join('')}
    </nav>
  </div>
</header>`;
  }

  function footer() {
    return `
<footer class="site-footer">
  <div class="shell footer-inner">
    <a class="brand" href="${home}">${logo()}</a>
    <a href="${versionsUrl}">${t('Toutes les versions', 'All versions')} ${arrow('↗')}</a>
    <a href="${repository}">${t('Code source', 'Source code')} ${arrow()}</a>
    <a href="#top">${t('Haut de page', 'Back to top')} ${arrow('↑')}</a>
  </div>
</footer>`;
  }

  function landing() {
    return `
<main class="shell landing" id="main">
  <div class="context"><span>${t('Documentation du projet', 'Project documentation')}</span><span>Portr-AI / Python + PyTorch</span></div>
  <section class="hero" aria-labelledby="main-title">
    <div class="hero-photo">
      <div class="photo-ticks" aria-hidden="true"></div>
      <div class="hero-copy">
        <h1 class="display" id="main-title">${t('Un GPT<br>français.', 'A French<br>GPT.')}</h1>
        <p>${t('Un modèle de langage construit de zéro, de la tokenisation BPE à la génération de texte.', 'A language model built from scratch, from BPE tokenization to text generation.')}</p>
        <a class="button button-outline" href="#versions">${t('Explorer les versions', 'Explore versions')} ${arrow('↓')}</a>
      </div>
    </div>
    <aside class="hero-feature" aria-labelledby="featured-version">
      <div class="feature-top"><span>${t('Dernière release', 'Latest release')}</span><span class="slashes" aria-hidden="true"></span></div>
      <div class="chip-frame" aria-hidden="true"><img src="${url('asset/processeur-ascii.png')}" width="938" height="817" alt=""></div>
      <div class="feature-model">
        <h2 class="display" id="featured-version">200 M</h2>
        <p>${t('Paramètres', 'Parameters')}</p>
      </div>
      <a class="button button-dark" href="${versionUrl(current)}">${t('Voir la v1.1.1', 'View v1.1.1')} ${arrow()}</a>
    </aside>
  </section>
  <section class="version-index" id="versions" aria-labelledby="version-index-title">
    <header class="section-heading">
      <h2 class="display" id="version-index-title">${t('Versions.', 'Versions.')}</h2>
      <p>${t('Releases, embeddings et mesures du modèle.', 'Releases, embeddings and model benchmarks.')}</p>
    </header>
    <ul class="version-list">
      ${versions.map((entry) => `
      <li id="${entry.directory}">
        <a class="version-row${entry === current ? ' is-latest' : ''}" href="${versionUrl(entry)}">
          <span class="version-number display">v${entry.number}</span>
          <span class="row-description"><strong>${local(entry.title)}</strong><span>${local(entry.summary)}</span></span>
          <span class="row-method">${entry.method} / 2D–3D</span>
          <span class="row-arrow" aria-hidden="true">↗</span>
        </a>
      </li>`).join('')}
    </ul>
  </section>
</main>`;
  }

  function embeddings() {
    const latest = version === current;
    const groups = version.groups.map((group) => `
      <article class="embedding-card">
        <div class="embedding-card-head">
          <h3 class="display">${group.label || t('Tokens', 'Tokens')}</h3>
          <span>${version.method} · ${latest ? '896D' : '16K tokens'}</span>
        </div>
        <p>${latest
          ? group.label === 'Base'
            ? t('Les vecteurs du modèle pré-entraîné pour continuer un texte.', 'Vectors from the pretrained text completion model.')
            : t('Les vecteurs du modèle affiné pour suivre des consignes.', 'Vectors from the fine-tuned instruction-following model.')
          : t('Les vecteurs des tokens de cette version, projetés en deux ou trois dimensions.', 'This version’s token vectors projected into two or three dimensions.')}</p>
        <div class="embedding-actions">
          ${group.files.map((file, i) => {
            const dimension = `${i + 2}D`;
            const name = `v${version.number} / ${group.label ? `${group.label} / ` : ''}${version.method} ${dimension}`;
            return `<a class="button button-outline" href="${resource(file)}?lang=${lang}" data-projection="${name}" aria-label="${t('Projection', 'Projection')} ${name}">${version.method} ${dimension} ${arrow()}</a>`;
          }).join('')}
        </div>
      </article>`).join('');

    return `
<section class="detail-section" id="embeddings" aria-labelledby="embedding-title">
  <header class="section-heading">
    <h2 class="display" id="embedding-title">Embeddings.</h2>
    <p>${latest
      ? t('Les cartes affichent 2 000 tokens en 2D et 1 000 en 3D. Sélectionne un token pour examiner ses voisins calculés sur tout le vocabulaire.', 'The maps show 2,000 tokens in 2D and 1,000 in 3D. Select a token to inspect its neighbors across the full vocabulary.')
      : t('Explore la carte en survolant les points. Utilise la molette pour zoomer et, en 3D, fais glisser la carte pour la faire pivoter.', 'Hover over points to explore. Scroll to zoom and drag to rotate the 3D map.')}</p>
  </header>
  <div class="embedding-grid">${groups}
  </div>
</section>`;
  }

  function figure(slug, title, caption) {
    const src = resource(`benchmark/${slug}-${lang}.png`);
    return `
    <figure class="chart">
      <figcaption class="chart-header"><h4>${local(title)}</h4><a href="${src}" target="_blank" rel="noopener" aria-label="${t('Agrandir', 'Enlarge')} · ${local(title)}">${arrow()}</a></figcaption>
      <img src="${src}" width="864" height="468" loading="lazy" alt="${local(caption)}">
      <p>${local(caption)}</p>
    </figure>`;
  }

  function originals(entries) {
    return `
  <details class="originals">
    <summary>${t('Figures originales du rapport (EN)', 'Original report figures (EN)')}</summary>
    <div class="original-links">
      ${entries.map(([slug, fr, en]) =>
        `<a href="${resource(`benchmark/source-${slug}.png`)}" target="_blank" rel="noopener">${t(fr, en)} ${arrow()}</a>`).join('')}
    </div>
  </details>`;
  }

  function benchmark() {
    if (version !== current) {
      return `
<section class="detail-section archived-benchmark" id="benchmark" aria-labelledby="benchmark-title">
  <header class="section-heading">
    <h2 class="display" id="benchmark-title">Benchmark.</h2>
    <p>${t('Aucun benchmark publié pour cette version.', 'No benchmark is published for this version.')}</p>
  </header>
  <a class="button button-outline" href="${versionUrl(current)}#benchmark">${t('Voir le benchmark v1.1.1', 'View the v1.1.1 benchmark')} ${arrow()}</a>
</section>`;
    }

    return `
<section class="detail-section" id="benchmark" aria-labelledby="benchmark-title">
  <header class="section-heading">
    <h2 class="display" id="benchmark-title">Benchmark.</h2>
    <p>${t('Pré-entraînement de la base, optimisation, débit et évaluation du modèle SFT.', 'Base pretraining, optimization, throughput and SFT evaluation.')}</p>
  </header>
  <nav class="benchmark-nav" aria-label="${t('Sections du benchmark', 'Benchmark sections')}">
    <a href="#pretraining">${t('Pré-entraînement', 'Pretraining')} ${arrow('↓')}</a>
    <a href="#optimization">${t('Optimisation', 'Optimization')} ${arrow('↓')}</a>
    <a href="#throughput">${t('Débit et temps', 'Throughput and timing')} ${arrow('↓')}</a>
    <a href="#sft">${t('SFT et évaluation', 'SFT and evaluation')} ${arrow('↓')}</a>
  </nav>

  <dl class="metrics">
    <div><dt>${t('Pas d’optimisation', 'Optimizer steps')}</dt><dd class="display">${formatted(18851)}</dd></div>
    <div><dt>${t('Tokens traités', 'Tokens processed')}</dt><dd class="display">${formatted(617.7)} M</dd></div>
    <div><dt>${t('Temps mesuré', 'Recorded runtime')}</dt><dd class="display">${formatted(24.59)} h</dd></div>
    <div><dt>${t('Perplexité finale', 'Final perplexity')}</dt><dd class="display">${formatted(23.89)}</dd></div>
  </dl>

  <section class="benchmark-section" id="pretraining" aria-labelledby="pretraining-title">
    <header class="benchmark-heading"><h3 class="display" id="pretraining-title">${t('Pré-entraînement', 'Pretraining')}</h3><span>Base</span></header>
    <div class="chart-grid">
    ${figure('base-validation', ['Cross-entropy de validation', 'Validation cross-entropy'], [
      'Le sous-échantillon passe de 5,3736 à 3,1611. Le losange indique la mesure finale sur la validation complète, à 3,1735.',
      'The validation subset drops from 5.3736 to 3.1611. The diamond marks the final full-validation result of 3.1735.',
    ])}
    ${figure('base-loss', ['Perte d’entraînement', 'Training loss'], [
      'Mesures brutes et moyenne mobile exponentielle sur 100 observations. La perte inclut la régularisation.',
      'Raw measurements and a 100-observation exponential moving average. The loss includes regularization.',
    ])}
    </div>
    <div class="benchmark-resources">
      <a class="button button-outline" href="${resource('validation.csv')}" download>${t('Mesures de validation (CSV)', 'Validation data (CSV)')} ${arrow('↓')}</a>
      ${originals([['overview','Vue d’ensemble','Overview'],['loss','Analyse de la perte','Loss analysis']])}
    </div>
  </section>

  <section class="benchmark-section" id="optimization" aria-labelledby="optimization-title">
    <header class="benchmark-heading"><h3 class="display" id="optimization-title">${t('Optimisation', 'Optimization')}</h3><span>Base</span></header>
    <div class="chart-grid">
    ${figure('learning-rate', ['Taux d’apprentissage', 'Learning rate'], [
      'Montée linéaire jusqu’à 3 × 10⁻⁴, suivie d’une décroissance cosinus.',
      'Linear warm-up to 3 × 10⁻⁴ followed by cosine decay.',
    ])}
    ${figure('gradients', ['Norme des gradients', 'Gradient norm'], [
      'Mesures et moyenne mobile exponentielle de la norme des gradients, sur une échelle logarithmique.',
      'Gradient norm measurements and their exponential moving average on a logarithmic scale.',
    ])}
    </div>
    ${originals([['optimization','Optimisation et gradients','Optimization and gradients'],['stats','Statistiques des résidus','Residual statistics']])}
  </section>

  <section class="benchmark-section" id="throughput" aria-labelledby="throughput-title">
    <header class="benchmark-heading"><h3 class="display" id="throughput-title">${t('Débit et temps', 'Throughput and timing')}</h3><span>Base</span></header>
    <div class="chart-grid">
    ${figure('throughput', ['Débit d’entraînement', 'Training throughput'], [
      'Le débit moyen en régime stable est de 13 213 tokens par seconde sur ce run.',
      'Average steady-state throughput for this run is 13,213 tokens per second.',
    ])}
    ${figure('timings', ['Durée des intervalles', 'Interval duration'], [
      'Temps écoulé par mesure. L’échelle logarithmique conserve les intervalles lents visibles.',
      'Elapsed time per measurement. The logarithmic scale keeps slow intervals visible.',
    ])}
    </div>
    ${originals([['system','Débit et mesures système','Throughput and system measurements']])}
  </section>

  <section class="benchmark-section" id="sft" aria-labelledby="sft-title">
    <header class="benchmark-heading"><h3 class="display" id="sft-title">${t('Ajustement et consignes', 'Fine-tuning and instructions')}</h3><span>SFT</span></header>
    <div class="chart-grid">
    ${figure('sft-loss', ['Perte d’entraînement SFT', 'SFT training loss'], [
      'Perte brute et moyenne mobile exponentielle sur 40 observations, pendant les deux époques du SFT.',
      'Raw loss and its 40-observation exponential moving average across both SFT epochs.',
    ])}
    ${figure('sft-validation', ['Validation SFT', 'SFT validation'], [
      'La cross-entropy de validation atteint 2,2797 après 1 588 pas d’optimisation.',
      'Validation cross-entropy reaches 2.2797 after 1,588 optimizer steps.',
    ])}
    </div>
    <dl class="metrics sft-metrics">
      <div><dt>${t('Contrôles à réponse exacte', 'Exact-answer checks')}</dt><dd class="display">66 / 98</dd></div>
      <div><dt>${t('Réponses ouvertes correctes', 'Correct open-ended answers')}</dt><dd class="display">2 / 10</dd></div>
      <div><dt>${t('Réponses ouvertes partielles', 'Partly correct open-ended answers')}</dt><dd class="display">2 / 10</dd></div>
    </dl>
    <p class="sft-note">${t('Les dix questions ouvertes sont évaluées manuellement. Six réponses sont incorrectes.', 'The ten open-ended responses were scored manually. Six responses are incorrect.')}</p>
  </section>
</section>`;
  }

  function detail() {
    return `
<main class="shell detail-page" id="main">
  <nav class="context breadcrumb" aria-label="${t('Fil d’Ariane', 'Breadcrumb')}">
    <a href="${versionsUrl}">${arrow('←')} ${t('Toutes les versions', 'All versions')}</a>
    <span aria-current="page">Portr-AI / v${version.number}</span>
  </nav>
  <article>
    <header class="version-hero">
      <div class="version-hero-copy">
        <span class="mono">Portr-AI / ${t('Version', 'Version')}</span>
        <h1 class="display version-number">v${version.number}</h1>
        <p class="version-title">${local(version.title)}</p>
        <p class="version-summary">${local(version.summary)}</p>
        <a class="button button-yellow" href="${releaseUrl(version)}">${t('Release sur GitHub', 'GitHub release')} ${arrow()}</a>
      </div>
      <div class="version-hero-art" aria-hidden="true">
        <img src="${url('asset/processeur-ascii.png')}" width="938" height="817" alt="">
      </div>
    </header>
    <nav class="detail-nav" aria-label="${t('Sur cette page', 'On this page')}">
      <a href="#embeddings">Embeddings ${arrow('↓')}</a>
      <a href="#benchmark">Benchmark ${arrow('↓')}</a>
    </nav>
    ${embeddings()}
    ${benchmark()}
  </article>
</main>
<dialog class="explorer" id="explorer" aria-labelledby="explorer-title">
  <div class="explorer-bar">
    <h2 id="explorer-title"></h2>
    <a id="explorer-link" target="_blank" rel="noopener">${t('Ouvrir dans un onglet', 'Open in new tab')} ${arrow()}</a>
    <form method="dialog"><button autofocus>${t('Fermer', 'Close')} ${arrow('×')}</button></form>
  </div>
  <iframe id="explorer-frame" title="${t('Projection des embeddings', 'Embedding projection')}"></iframe>
</dialog>`;
  }

  const title = version ? `Portr-AI v${version.number} — ${local(version.title)}` : t('Portr-AI — Documentation du modèle', 'Portr-AI — Model documentation');
  return `<!doctype html>
<html lang="${lang}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#10120f">
  <meta name="description" content="${version ? local(version.summary) : t('Documentation, versions, embeddings et benchmarks de Portr-AI, un GPT entraîné sur du texte français.', 'Documentation, releases, embeddings and benchmarks for Portr-AI, a GPT trained on French text.')}">
  <title>${title}</title>
  <link rel="alternate" hreflang="${otherLanguage}" href="${alternate}">
  <link rel="stylesheet" href="${url('style.css')}">
  ${version ? `<script src="${url('explorer.js')}" defer></script>` : ''}
</head>
<body id="top">
<a class="skip" href="#main">${t('Aller au contenu', 'Skip to content')}</a>
${banner()}
${version ? detail() : landing()}
${footer()}
</body>
</html>
`;
}

for (const lang of ['fr', 'en']) {
  for (const version of [null, ...versions]) {
    const output = join(docs, pagePath(lang, version));
    await mkdir(dirname(output), { recursive: true });
    await writeFile(output, site(lang, version).replace(/[ \t]+$/gm, ''), 'utf8');
  }
}
