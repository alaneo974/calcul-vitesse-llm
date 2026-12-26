(function () {
  const { TEXTS, MODELS, DEFAULT_MODEL, solve, SHORT_CTX, DROP, contextWindow } = LLM;
  const $ = id => document.getElementById(id);
  const fmt = (v, d = 1) => v.toLocaleString('fr-FR', { minimumFractionDigits: d, maximumFractionDigits: d });
  const speed = v => fmt(v, v < 1000 ? 1 : 0);
  const byId = Object.fromEntries(GPUS.map(g => [g.id, g]));

  const RAM = [['DDR3-1600', 1600], ['DDR3-1866', 1866], ['DDR4-2133', 2133], ['DDR4-2400', 2400], ['DDR4-2666', 2666], ['DDR4-3200', 3200], ['DDR4-3600', 3600], ['DDR4-4000', 4000],
    ['DDR5-4800', 4800], ['DDR5-5200', 5200], ['DDR5-5600', 5600], ['DDR5-6000', 6000], ['DDR5-6400', 6400], ['DDR5-7200', 7200], ['DDR5-8000', 8000], ['MRDIMM-8800', 8800], ['MRDIMM-12800', 12800]];
  const CHANNELS = [[1, '1'], [2, '2 (PC classique)'], [4, '4 (Threadripper)'], [6, '6 (Xeon)'], [8, '8 (Threadripper Pro)'], [12, '12 (EPYC)'], [16, '16 (2 × 8)'], [24, '24 (2 × 12)']];
  const SSD = [['Aucun', 0], ['SATA (0,55 Go/s)', 0.55], ['NVMe 3.0 (3,5 Go/s)', 3.5], ['NVMe 4.0 (7,4 Go/s)', 7.4], ['NVMe 5.0 (14,9 Go/s)', 14.9]];
  const CATS = [['dense', 'Couches denses', ['dense', 'output', 'state', 'embd']], ['experts', 'Experts (MoE)', ['experts']], ['ctx', 'Contexte', ['ctx']], ['table', 'Table engram (n-gram)', ['table']], ['mtp', 'Brouillon', ['mtp']]];
  const WHY = { max: 'Le modèle garde plus de la moitié de sa vitesse jusqu’à sa limite de contexte.',
    drop: 'Au-delà, la vitesse passe sous la moitié de celle d’un contexte court.', memory: 'Au-delà, le contexte ne tient plus en mémoire.' };
  // Un seul composant travaille : le SSD qui ne garde que la table engram ne compte pas.
  const solo = b => { const on = b.alloc.filter(a => a.parts.some(p => p.id !== 'table' && p.size > 1e-4)); return on.length === 1 && on[0].dev.n === 1; };
  const num = v => v.toLocaleString('fr-FR');
  const MODES = { pipeline: 'Cartes en chaîne', gpuparallel: 'Cartes en parallèle', pairs: 'Paires pontées, en chaîne' };
  const modeName = x => {
    const host = x.alloc.some(a => a.dev.kind !== 'gpu' && a.parts.some(p => p.id !== 'table' && p.size > 1e-4));
    if (!x.k) return x.alloc.some(a => a.dev.kind === 'ssd' && a.stored > 1e-4) ? 'RAM, puis SSD' : 'RAM seule';
    return (x.k === 1 ? 'Carte' : MODES[x.mode]) + (host ? (x.overlap ? ', avec la RAM en même temps' : ', puis RAM et SSD') : x.k === 1 ? ' seule' : '');
  };

  const DEFAULT = { model: DEFAULT_MODEL.id, text: 'chat', mtp: true, dflash: true, gpus: [['NVIDIA:RTX 5090', 1]], bridge: true,
    cores: 8, ghz: 5, isa: 32, mts: 6000, ch: 2, ram: 96, ssd: 7.4, ssdN: 1, gen: 5, lanes: 16, vres: 0.5, rres: 4, lp: 3, lc: 33, lb: 1.5, ls: 50 };
  // P : une ou deux configurations (A et B). S : celle que le formulaire modifie.
  const KEY = 'vitesse-llm-v2';
  const clean = s => { const c = { ...structuredClone(DEFAULT), ...s }; if (!MODELS.some(m => m.id === c.model)) c.model = DEFAULT_MODEL.id; if (!TEXTS[c.text]) c.text = 'chat'; c.gpus = c.gpus.filter(([id]) => byId[id]); return c; };
  let P = { on: false, cur: 0, sets: [clean()] };
  try { const p = JSON.parse(localStorage.getItem(KEY)); if (p) P = { on: !!p.on && p.sets.length > 1, cur: p.on && p.cur ? 1 : 0, sets: p.sets.slice(0, 2).map(clean) }; } catch { /* stockage indisponible */ }
  let S = P.sets[P.cur];

  const opts = (el, list) => { el.innerHTML = list.map(([t, v]) => `<option value="${v}">${t}</option>`).join(''); };
  const model = () => MODELS.find(m => m.id === S.model);
  opts($('text'), Object.entries(TEXTS).map(([id, name]) => [name, id]));
  opts($('family'), [...new Map(MODELS.map(m => [m.family, m.name]))].map(([id, name]) => [name, id]));
  function fillModel() {
    const m = model();
    opts($('model'), MODELS.filter(x => x.family === m.family).map(x => [`${x.quant} (${x.bits} bits, ${fmt(x.file)} Go)`, x.id]));
    $('family').value = m.family; $('model').value = m.id;
  }
  opts($('ramP'), [...RAM, ['Personnalisé', '']]);
  opts($('ch'), CHANNELS.map(([v, t]) => [t, v]));
  opts($('ssd'), SSD);

  const NUM = ['cores', 'ghz', 'isa', 'mts', 'ch', 'ram', 'ssd', 'ssdN', 'gen', 'lanes', 'vres', 'rres', 'lp', 'lc', 'lb', 'ls'];
  function fillForm() {
    for (const k of NUM) $(k).value = S[k];
    $('text').value = S.text; $('mtp').checked = S.mtp; $('dflash').checked = S.dflash;
    fillModel();
  }
  for (const k of NUM) {
    $(k).addEventListener('input', () => {
      const el = $(k); let v = parseFloat(el.value);
      if (!isFinite(v)) return;
      if (el.min !== undefined && el.min !== '') v = Math.max(+el.min, v);
      if (el.max !== undefined && el.max !== '') v = Math.min(+el.max, v);
      if (k === 'ssdN') v = Math.round(v);
      S[k] = v; render();
    });
    $(k).addEventListener('change', () => { $(k).value = S[k]; });
  }
  $('bridge').addEventListener('change', () => { S.bridge = $('bridge').checked; render(); });
  for (const k of ['mtp', 'dflash']) $(k).addEventListener('change', () => { S[k] = $(k).checked; render(); });
  $('text').addEventListener('change', () => { S.text = $('text').value; render(); });
  fillForm();
  $('family').addEventListener('change', () => {
    const list = MODELS.filter(m => m.family === $('family').value), q = model().quant;
    S.model = (list.find(m => m.quant === q) || list.find(m => m.quant === 'UD-IQ4_XS') || list.find(m => m.bits === 4)).id;
    fillModel(); render();
  });
  $('model').addEventListener('change', () => { S.model = $('model').value; render(); });
  $('ramP').addEventListener('change', () => { if ($('ramP').value) { S.mts = +$('ramP').value; $('mts').value = S.mts; render(); } });

  const NAMES = ['A', 'B'];
  function edit(i) { P.cur = i; S = P.sets[i]; fillForm(); render(); }
  $('cmpOn').addEventListener('click', () => {
    P.on = !P.on;
    if (P.on && P.sets.length < 2) P.sets.push(structuredClone(P.sets[0]));
    edit(P.on ? 1 : 0);
  });
  NAMES.forEach((n, i) => $('edit' + n).addEventListener('click', () => edit(i)));

  const total = () => S.gpus.reduce((s, [, n]) => s + n, 0);
  function add(id) {
    if (total() >= 8) return;
    const e = S.gpus.find(g => g[0] === id);
    if (e) e[1]++; else S.gpus.push([id, 1]);
    render();
  }
  function fillPick() {
    const list = GPUS.filter(g => (!$('fV').value || g.vendor === $('fV').value) && (!$('fS').value || g.segment === $('fS').value));
    let html = '', fam = '';
    for (const g of list) {
      if (g.family !== fam) { html += (fam ? '</optgroup>' : '') + `<optgroup label="${g.vendor} ${g.family}">`; fam = g.family; }
      html += `<option value="${g.id}">${g.name} : ${g.chips > 1 ? g.chips + ' × ' : ''}${g.mem} Go, ${fmt(g.bw, 0)} Go/s</option>`;
    }
    $('pick').innerHTML = html + '</optgroup>';
  }
  $('fV').addEventListener('change', fillPick); $('fS').addEventListener('change', fillPick); fillPick();
  $('add').addEventListener('click', () => add($('pick').value));
  $('gpus').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    const i = +b.dataset.i;
    if (b.dataset.a === '+') { if (total() < 8) S.gpus[i][1]++; }
    else if (b.dataset.a === '-' && S.gpus[i][1] > 1) S.gpus[i][1]--;
    else S.gpus.splice(i, 1);
    render();
  });

  const cards = s => s.gpus.map(([id, count]) => ({ gpu: byId[id], count }));
  const config = (gpus, S) => ({
    model: MODELS.find(m => m.id === S.model) || DEFAULT_MODEL, ctx: SHORT_CTX, gpus,
    ram: { gib: S.ram, mts: S.mts, channels: S.ch }, cpu: { tflops: S.cores * S.ghz * S.isa / 1000 }, ssd: { bw: S.ssd, count: S.ssdN },
    text: S.text, drafts: { mtp: S.mtp, block: S.dflash },
    sys: { pcieGen: S.gen, pcieLanes: S.lanes, bridge: S.bridge, latPcie: S.lp, latCards: S.lc, latBridge: S.lb, latSsd: S.ls, vramReserve: S.vres, ramReserve: S.rres },
  });

  /* Frein réel : on double chaque caractéristique, une par une, et on mesure le gain. */
  function sensitivity(cfg, tps) {
    const gpus = f => cfg.gpus.map(({ gpu, count }) => ({ gpu: { ...gpu, ...f(gpu) }, count }));
    const tests = [['Bande passante RAM', { ram: { ...cfg.ram, mts: cfg.ram.mts * 2 } }], ['Capacité RAM', { ram: { ...cfg.ram, gib: cfg.ram.gib * 2 } }],
      ['Bande passante SSD', { ssd: { ...cfg.ssd, bw: cfg.ssd.bw * 2 } }]];
    tests.push(['Calcul du processeur', { cpu: { tflops: cfg.cpu.tflops * 2 } }]);
    if (cfg.gpus.length) tests.push(['Calcul des cartes', { gpus: gpus(g => ({ calc: g.calc * 2 })) }]);
    if (cfg.gpus.length) tests.unshift(['Bande passante VRAM', { gpus: gpus(g => ({ bw: g.bw * 2 })) }], ['Capacité VRAM', { gpus: gpus(g => ({ mem: g.mem * 2 })) }]);
    if (cfg.gpus.length) tests.push(['Latence PCIe et pont (divisée par 2)', { sys: { ...cfg.sys, latPcie: cfg.sys.latPcie / 2, latCards: cfg.sys.latCards / 2, latBridge: cfg.sys.latBridge / 2 } }]);
    return tests.map(([name, o]) => ({ name, gain: solve({ ...cfg, ...o }).tps / tps - 1 })).sort((x, y) => y.gain - x.gain);
  }

  /* Part des lectures d'experts trouvées en VRAM (null : pas de carte, ou modèle sans experts). */
  function hitRate(r) {
    const load = r.best.alloc.map(a => [a.dev.kind, a.parts.find(p => p.id === 'experts')?.load || 0]), all = load.reduce((s, x) => s + x[1], 0);
    return r.best.k && all ? load.reduce((s, [k, v]) => s + (k === 'gpu' ? v : 0), 0) / all : null;
  }
  const seconds = t => (t < 1 ? fmt(t * 1000, 0) + ' ms' : fmt(t) + ' s');

  /* La méthode de brouillon retenue, en mots. */
  const draftName = r => (r.draft ? `${r.draft.block ? 'DFlash 2' : 'MTP'}, ${r.draft.n} token${r.draft.n > 1 ? 's' : ''} proposé${r.draft.n > 1 ? 's' : ''}` : 'sans brouillon');

  function compare(w) {
    $('cmpCard').hidden = $('cmpEdit').hidden = !P.on;
    $('cmpOn').textContent = P.on ? 'Arrêter la comparaison' : 'Comparer deux configurations';
    $('cmpOn').setAttribute('aria-pressed', P.on);
    if (!P.on) return;
    NAMES.forEach((n, i) => { $('edit' + n).setAttribute('aria-pressed', P.cur === i); });
    const R = P.sets.map((s, i) => { const x = i === P.cur ? w : contextWindow(config(cards(s), s)); return { s, r: x.base, ctx: x.ctx, full: x.at || x.base }; });
    const [a, b] = R, both = a.r.ok && b.r.ok, q = both ? b.r.tps / a.r.tps : 0;
    $('cmpSay').textContent = !both ? (a.r.ok || b.r.ok ? `Seule la configuration ${a.r.ok ? 'A' : 'B'} peut faire tourner son modèle.` : 'Aucune des deux configurations ne peut faire tourner son modèle.')
      : Math.abs(q - 1) < 0.0005 ? 'Les deux configurations vont à la même vitesse.'
        : `La configuration ${q > 1 ? 'B' : 'A'} écrit ${fmt(Math.max(q, 1 / q), 2)} fois plus vite.`;
    const text = (name, f) => `<tr><td>${name}</td>${R.map(x => `<td class="w">${f(x)}</td>`).join('')}<td></td></tr>`;
    const line = (name, f, show, points) => {
      const v = R.map(x => (x.r.ok ? f(x) : null)), d = v[0] === null || v[1] === null ? null : points ? v[1] - v[0] : v[1] / v[0] - 1;
      return `<tr><td>${name}</td>${v.map((y, i) => `<td class="n">${y === null ? (R[i].r.ok ? 'sans objet' : 'ne tient pas') : show(y)}</td>`).join('')}<td class="n">${d === null ? '' : Math.abs(d) < 0.0005 ? 'identique' : (d > 0 ? '+' : '−') + fmt(Math.abs(d) * 100, Math.abs(d) < 0.1 ? 1 : 0) + (points ? ' points' : ' %')}</td></tr>`;
    };
    $('cmp').innerHTML = `<thead><tr><th></th>${NAMES.map((n, i) => `<th class="n">${n}${P.cur === i ? ' (affichée)' : ''}</th>`).join('')}<th class="n">B par rapport à A</th></tr></thead><tbody>`
      + text('Modèle', ({ s }) => { const m = MODELS.find(x => x.id === s.model); return `${m.name} ${m.quant}`; })
      + text('Type de texte', ({ s }) => TEXTS[s.text]) + text('Brouillon', ({ r }) => (r.ok ? draftName(r) : ''))
      + text('Cartes', ({ s }) => s.gpus.map(([id, n]) => (n > 1 ? n + ' × ' : '') + byId[id].name).join(', ') || 'Aucune')
      + text('RAM', ({ s, r }) => `${num(s.ram)} Go, ${fmt(r.ramBw, 0)} Go/s`)
      + line('Vitesse, contexte court', x => x.r.tps, v => `<b>${speed(v)} tokens/s</b>`)
      + line('Fenêtre maximale', x => x.ctx, v => num(v) + ' tokens')
      + line('Vitesse, fenêtre pleine', x => x.full.tps, v => speed(v) + ' tokens/s')
      + line('Lecture du prompt', x => x.full.prefill.tps, v => fmt(v, 0) + ' tokens/s')
      + line('Experts trouvés en VRAM', x => hitRate(x.r), v => fmt(v * 100) + ' %', true) + '</tbody>';
  }

  function render() {
    try { localStorage.setItem(KEY, JSON.stringify(P)); } catch { /* stockage indisponible */ }
    const cfg = config(cards(S), S), m = cfg.model;
    const w = contextWindow(cfg), r = w.base, full = w.at || r;
    compare(w);

    $('modelInfo').textContent = `Fichier de ${fmt(m.file)} Go. ${fmt(full.total)} Go à loger${w.ok ? ' avec la fenêtre pleine' : ''}.`;
    $('ramP').value = RAM.some(x => x[1] === S.mts) ? S.mts : '';
    // Sections repliées : leur résumé suffit pour lire la configuration.
    $('cpuSum').textContent = `${S.cores} cœurs, ${num(S.ghz)} GHz`;
    $('ramSum').textContent = S.ram ? `${num(S.ram)} Go, ${num(S.mts)} MT/s` : 'aucune';
    $('ssdSum').textContent = `${cfg.ssd.bw ? num(cfg.ssd.bw * cfg.ssd.count) + ' Go/s' : 'sans SSD'}, PCIe ${S.gen}.0`;
    $('cpuInfo').textContent = `Puissance de calcul : ${fmt(cfg.cpu.tflops, 2)} TFLOPS`;
    $('ramInfo').textContent = `Bande passante : ${fmt(r.ramBw)} Go/s`;

    $('gpus').innerHTML = S.gpus.length ? S.gpus.map(([id, n], i) => {
      const g = byId[id];
      return `<div class="gpu"><div><b>${g.name}</b><small>${g.chips > 1 ? g.chips + ' × ' : ''}${g.mem} Go, ${fmt(g.bw, 0)} Go/s</small></div>
        <div class="step"><button data-a="-" data-i="${i}" aria-label="Retirer une ${g.name}">−</button><b>${n}</b><button data-a="+" data-i="${i}" aria-label="Ajouter une ${g.name}" ${total() >= 8 ? 'disabled' : ''}>+</button></div>
        <button class="x" data-a="x" data-i="${i}" aria-label="Supprimer ${g.name}">×</button></div>`;
    }).join('') : '<p class="hint">Aucune carte : le calcul se fait sur le processeur et la RAM.</p>';
    $('gpuInfo').innerHTML = S.gpus.map(([id]) => byId[id]).map(g => `<p class="hint">${g.name} : ${fmt(g.calc, g.calc < 10 ? 1 : 0)} TFLOPS, PCIe ${g.gen}.0 x${g.lanes}</p>`).join('');
    $('gpuBox').hidden = !S.gpus.length;
    $('add').disabled = total() >= 8;

    const chips = cfg.gpus.flatMap(({ gpu, count }) => Array(count * gpu.chips).fill(gpu));
    const g0 = chips.find((g, i) => g.bridge > 0 && chips.indexOf(g) !== i), pair = !!g0;

    $('bridgeRow').hidden = !pair;
    $('bridge').checked = pair && S.bridge;
    if (pair) {
      const other = solve({ ...cfg, sys: { ...cfg.sys, bridge: !S.bridge } });
      const [on, off] = S.bridge ? [r, other] : [other, r];
      const gain = on.ok ? on.tps / off.tps - 1 : 0;
      $('bridgeInfo').textContent = !on.ok ? '' : gain < 0.0005
        ? `Aucun gain du pont ${g0.bridgeName} dans cette configuration.`
        : `${g0.bridgeName} : ${speed(on.tps)} tokens/s avec le pont, ${speed(off.tps)} sans (+${fmt(gain * 100)} %).`;
    } else $('bridgeInfo').textContent = chips.length < 2 ? ''
      : (chips.some(g => g.bridge) ? 'Un pont ne relie que deux cartes identiques.' : 'Ces cartes n’ont pas de pont.')
        + ' Les échanges passent par le PCIe.';
    const { parallel: mp, chain: mc } = r.multi || {};
    $('parInfo').textContent = !mp || !mc ? '' : [mp, mc].map(x => speed(r.tokens / x.time)).reduce((p, c) => mp.time < mc.time
      ? `Pour ce modèle, le parallèle entre cartes est rentable : ${p} tokens/s, contre ${c} à la chaîne.`
      : `Pour ce modèle, le parallèle entre cartes n’est pas rentable : ${p} tokens/s, contre ${c} à la chaîne.`);

    $('moreBox').hidden = $('curveCard').hidden = $('placeCard').hidden = $('sensCard').hidden = $('modeCard').hidden = $('splitCard').hidden = !r.ok;
    // Sans brouillon, le type de texte ne change rien.
    $('textBox').hidden = !S.mtp && !S.dflash; $('textCard').hidden = !r.ok || $('textBox').hidden;
    if (!r.ok) {
      $('hero').innerHTML = `<p class="err">Le modèle ne tient pas dans cette configuration.</p><p>Il faut loger ${fmt(r.total)} Go. Ajoutez de la VRAM, de la RAM ou un SSD.</p>`;
    } else {
      const b = r.best, sens = sensitivity(cfg, r.tps), read = r.items.reduce((s, i) => s + i.read, 0), unused = chips.length - b.k;
      $('hero').innerHTML = `${P.on ? `<h2>Configuration ${NAMES[P.cur]}</h2>` : ''}<div class="heroes"><div><div class="hero">${speed(r.tps)} <span>tokens/s</span></div><p class="hint">Vitesse maximale</p></div>
        <div><div class="hero">${num(w.ctx)} <span>tokens</span></div><p class="hint">Fenêtre maximale</p></div></div>
        <div class="facts"><div><b>${r.draft ? draftName(r) : 'Aucun'}</b><span>décodage spéculatif</span></div>
        <div><b>${sens[0].name.replace(/ \(.*/, '')}</b><span>frein principal</span></div>
        <div><b>${fmt(full.prefill.tps, 0)} tokens/s</b><span>lecture du prompt</span></div></div>`;
      $('more').innerHTML = `<p style="margin:12px 0 0">${!r.draft && (S.mtp || S.dflash) ? 'Aucun brouillon n’accélère cette configuration. ' : ''}La vitesse maximale est donnée pour un contexte court (${num(SHORT_CTX)} tokens). ${WHY[w.reason]} Fenêtre pleine : ${speed(full.tps)} tokens/s (${full.tps / r.tps > 0.9995 ? 'aucune baisse' : '−' + fmt((1 - full.tps / r.tps) * 100) + ' %'}).</p>
        <div class="facts"><div><b>${seconds(full.prefill.time)}</b><span>pour lire la fenêtre pleine</span></div>
        <div><b>${full.prefill.limit}</b><span>frein à la lecture du prompt</span></div></div>
        <div class="facts"><div><b>${fmt(b.time * 1000 / r.tokens, 2)} ms</b><span>par token</span></div>
        <div><b>${fmt(read / r.tokens, 2)} Go</b><span>lus par token</span></div>
        <div><b>${solo(b) ? 'Un seul composant' : modeName(b)}</b><span>répartition retenue</span></div></div>
        ${unused ? `<p class="hint">${unused} puce${unused > 1 ? 's' : ''} graphique${unused > 1 ? 's' : ''} laissée${unused > 1 ? 's' : ''} de côté pour ne pas ralentir le calcul. ${unused > 1 ? 'Leur' : 'Sa'} VRAM libre peut garder la table engram.</p>` : ''}`;
      $('sensSum').textContent = sens[0].gain < 0.0005 ? '' : `${sens[0].name.replace(/ \(.*/, '')} : +${fmt(sens[0].gain * 100, 0)} %`;
      $('splitSum').textContent = `${fmt(b.time * 1000, 2)} ms par ${r.draft ? 'passe' : 'token'}`;
      $('modeSum').textContent = solo(b) ? 'Un seul composant' : modeName(b);

      const texts = [['Sans brouillon', { ...r, tps: r.plain, tokens: 1, draft: null }], ...Object.entries(TEXTS).map(([id, name]) => [name, id === S.text ? r : solve({ ...cfg, text: id }), id])];
      $('textSum').textContent = [Math.min, Math.max].map(f => speed(f(...texts.map(x => x[1].tps)))).join(' à ') + ' tokens/s';
      $('texts').innerHTML = '<thead><tr><th>Type de texte</th><th>Méthode la plus rapide</th><th class="n">Tokens par passe</th><th class="n">Tokens/s</th></tr></thead><tbody>'
        + texts.map(([name, x, id]) => `<tr class="${id === S.text ? 'on' : ''}"><td>${name}</td><td>${id ? draftName(x) : 'un token à la fois'}</td><td class="n">${fmt(x.tokens, 2)}</td><td class="n">${speed(x.tps)}</td></tr>`).join('') + '</tbody>';

      const cats = CATS.filter(([, , ids]) => full.items.some(i => ids.includes(i.id)));
      $('legend').innerHTML = cats.map(([k, t]) => `<span><i class="sw" style="background:var(--c-${k})"></i>${t}</span>`).join('');
      const places = full.best.alloc.map(a => {
        const cap = isFinite(a.dev.cap) ? a.dev.cap : full.total;
        const segs = cats.map(([k, t, ids]) => [k, t, a.parts.filter(p => ids.includes(p.id)).reduce((s, p) => s + p.size, 0)]).filter(s => s[2] > 1e-4);
        const name = (a.dev.n > 1 ? a.dev.n + ' × ' : '') + a.dev.label, desc = segs.map(([, t, v]) => `${t} ${fmt(v, 2)} Go`).join(', ') || 'vide';
        return [`<div class="dev"><div class="dev-h"><b>${name}</b><span>${fmt(a.stored)} Go${isFinite(a.dev.cap) ? ` sur ${fmt(cap)}` : ''}</span></div>
          <div class="bar" role="img" aria-label="${name} : ${desc}">${segs.map(([k, t, v]) => `<i data-tip="${t} : ${fmt(v, 2)} Go" style="width:${v / cap * 100}%;background:var(--c-${k})"></i>`).join('')}</div></div>`,
          `<p class="hint"><b>${name}</b> : ${desc}. ${fmt(a.read, 2)} Go lus par ${r.draft ? 'passe' : 'token'} en ${fmt(a.time * 1000, 2)} ms.</p>`];
      });
      $('place').innerHTML = places.map(x => x[0]).join(''); $('placeInfo').innerHTML = places.map(x => x[1]).join('');

      // Le calcul, composant par composant. Les temps s'additionnent, moins ce que le travail simultané fait gagner.
      const rows = b.alloc.filter(a => a.stored > 1e-4).map(a => ({ name: (a.dev.n > 1 ? a.dev.n + ' × ' : '') + a.dev.label, kind: a.dev.kind, stored: a.stored, read: a.read, time: a.time }));
      const ms = v => `<td class="n">${fmt(v * 1000, 2)} ms</td>`, sum = f => rows.reduce((s, x) => s + f(x), 0);
      const together = sum(x => x.time) - b.memTime;
      $('split').innerHTML = `<thead><tr><th>Composant</th><th class="n">Poids rangés</th><th class="n">Lus par ${r.draft ? 'passe' : 'token'}</th><th class="n">Temps</th></tr></thead><tbody>`
        + rows.map(x => `<tr><td>${x.name}</td><td class="n">${fmt(x.stored)} Go</td><td class="n">${fmt(x.read, 3)} Go</td>${ms(x.time)}</tr>`).join('')
        + `<tr><td>Échanges et latences</td><td></td><td></td>${ms(b.linkTime + b.ssdLat)}</tr>`
        + (together > 5e-6 ? `<tr><td>Gagné en travaillant en même temps</td><td></td><td></td><td class="n">−${fmt(together * 1000, 2)} ms</td></tr>` : '')
        + `<tr class="on"><td>Total : ${r.draft ? fmt(r.tokens, 2) + ' tokens par passe, soit ' : ''}${speed(r.tps)} tokens/s</td><td class="n">${fmt(sum(x => x.stored))} Go</td><td class="n">${fmt(sum(x => x.read), 3)} Go</td>${ms(b.time)}</tr></tbody>`;
      const out = rows.filter(x => x.kind !== 'gpu').reduce((s, x) => s + x.stored, 0);
      $('splitInfo').textContent = !b.k ? '' : out < 1e-3 ? 'Tout est en VRAM : en ajouter n’accélère plus. Il faut une VRAM plus rapide, ou des cartes en parallèle.'
        : m.expertsSize ? 'Les poids laissés en RAM et sur SSD sont les moins demandés : ils occupent beaucoup de place, mais sont peu lus.' : '';

      const hit = hitRate(full);
      $('hitInfo').textContent = hit === null ? '' : hit > 0.9995 ? 'Tous les experts choisis sont trouvés en VRAM.' : `${fmt(hit * 100)} % des experts choisis sont trouvés en VRAM. Le moteur y garde ceux qui ont servi récemment.`;
      $('sens').innerHTML = '<tbody>' + sens.map(x => `<tr><td>${x.name}</td><td class="n">${x.gain < 0.0005 ? 'aucun gain' : '+' + fmt(x.gain * 100) + ' %'}</td></tr>`).join('') + '</tbody>';

      $('modes').innerHTML = `<thead><tr><th>Répartition</th><th class="n">Tokens/s</th><th class="n">Lecture</th><th class="n">Échanges</th></tr></thead><tbody>` +
        Object.values(r.byMode).sort((x, y) => x.time - y.time).filter((x, i, all) => all.findIndex(y => modeName(y) === modeName(x)) === i).map(x => `<tr class="${x === b ? 'on' : ''}"><td>${modeName(x)}${x.k < chips.length ? ` (${x.k} puce${x.k > 1 ? 's' : ''} sur ${chips.length})` : ''}</td><td class="n">${speed(r.tokens / x.time)}</td>${[x.memTime + x.ssdLat, x.linkTime].map(v => `<td class="n">${fmt(v * 1000, 2)} ms</td>`).join('')}</tr>`).join('') + '</tbody>';
    }
    clearTimeout(render.t); clearTimeout(rank.t); render.t = setTimeout(() => { curve(); rank(); }, 120);
  }

  /* Graphique facultatif : calculé seulement quand il est ouvert. */
  function curve() {
    if (!$('curveBox').open || $('curveCard').hidden) return;
    const cfg = config(cards(S), S), w = contextWindow(cfg), max = cfg.model.maxCtx;
    if (!w.ok) return;
    const xs = new Set([SHORT_CTX, w.ctx, Math.min(max, w.ctx + 1024)]);
    for (let i = 1; i <= 64; i++) xs.add(max / 64 * i);
    const pts = [...xs].sort((a, b) => a - b).map(ctx => ({ ctx, r: solve({ ...w.fixed, ctx }) })).filter(p => p.r.ok).map(p => ({ ctx: p.ctx, tps: p.r.tps }));
    const W = Math.max(280, $('curve').clientWidth), H = 270, L = 48, R = 16, T = 28, B = 42, top = pts[0].tps * 1.08;
    const X = c => L + c / max * (W - L - R), Y = v => H - B - v / top * (H - T - B);
    const raw = top / 4, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map(k => k * mag).find(k => k >= raw);
    const yt = []; for (let v = 0; v <= top; v += step) yt.push(v);
    const xt = [0, 1, 2, 3, 4].map(i => max / 4 * i), half = pts[0].tps * DROP, wx = X(w.ctx), last = pts[pts.length - 1];
    const path = pts.map((p, i) => (i ? 'L' : 'M') + X(p.ctx).toFixed(1) + ' ' + Y(p.tps).toFixed(1)).join('');
    const side = wx > W * 0.6 ? 'end' : 'start';
    $('curve').innerHTML = `<svg width="${W}" height="${H}" role="img" aria-label="Vitesse selon la taille du contexte : ${speed(pts[0].tps)} tokens/s au départ, ${speed(last.tps)} à ${num(last.ctx)} tokens. Fenêtre maximale : ${num(w.ctx)} tokens.">
      ${yt.map(v => `<line class="g" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${fmt(v, step % 1 ? 2 : 0)}</text>`).join('')}
      ${xt.map((c, i) => `<text x="${X(c)}" y="${H - B + 18}" text-anchor="${i === 4 ? 'end' : 'middle'}">${c >= 1048576 ? '1M' : c ? c / 1024 + 'k' : '0'}</text>`).join('')}
      <text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">Taille du contexte (1k = 1 024 tokens)</text>
      <line class="ref" x1="${L}" x2="${W - R}" y1="${Y(half)}" y2="${Y(half)}"/><text x="${L + 6}" y="${Y(half) + 16}">Moitié de la vitesse : ${speed(half)}</text>
      <path d="${path}" fill="none" stroke="var(--c-dense)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
      <line class="ref" x1="${wx}" x2="${wx}" y1="${T - 6}" y2="${H - B}"/><text class="strong" x="${wx}" y="${T - 12}" text-anchor="${side}">Fenêtre : ${num(w.ctx)}</text>
      <circle cx="${wx}" cy="${Y(w.at.tps)}" r="5" fill="var(--c-dense)" stroke="var(--card)" stroke-width="2"/>
      <g id="cross" style="display:none"><line class="cr" y1="${T}" y2="${H - B}"/><circle r="4" fill="var(--c-dense)" stroke="var(--card)" stroke-width="2"/></g></svg>`;
    const svg = $('curve').firstElementChild, cross = $('cross');
    svg.addEventListener('pointermove', e => {
      const c = (e.clientX - svg.getBoundingClientRect().left - L) / (W - L - R) * max;
      const p = pts.reduce((a, q) => Math.abs(q.ctx - c) < Math.abs(a.ctx - c) ? q : a);
      svg.dataset.tip = `${speed(p.tps)} tokens/s à ${num(p.ctx)} tokens`;
      cross.style.display = ''; cross.setAttribute('transform', `translate(${X(p.ctx)} 0)`); cross.lastElementChild.setAttribute('cy', Y(p.tps));
    });
    svg.addEventListener('pointerleave', () => { cross.style.display = 'none'; });
    $('curveNote').textContent = last.ctx < max ? `Au-delà de ${num(last.ctx)} tokens environ, le contexte ne tient plus en mémoire.` : '';
    const row = pts.filter((p, i) => !i || p.ctx === w.ctx || p.ctx % (max / 16) === 0);
    $('curveTable').innerHTML = '<thead><tr><th>Contexte</th><th class="n">Tokens/s</th><th class="n">Par rapport au départ</th></tr></thead><tbody>' + row.map(p =>
      `<tr class="${p.ctx === w.ctx ? 'on' : ''}"><td>${num(p.ctx)}${p.ctx === w.ctx ? ' (fenêtre maximale)' : ''}</td><td class="n">${speed(p.tps)}</td><td class="n">${fmt(p.tps / pts[0].tps * 100, 0)} %</td></tr>`).join('') + '</tbody>';
  }
  $('curveBox').addEventListener('toggle', curve);
  addEventListener('resize', () => { clearTimeout(curve.t); curve.t = setTimeout(curve, 150); });

  function rank() {
    clearTimeout(rank.t);
    if (!$('rankBox').open) return;
    // Par morceaux de 30 ms, pour ne pas figer la page ; un réglage changé entre-temps annule et recommence.
    const list = [], cfgs = GPUS.map(g => config([{ gpu: g, count: 1 }], S));
    const step = () => {
      const end = performance.now() + 30;
      while (list.length < GPUS.length && performance.now() < end) { const g = GPUS[list.length], r = solve(cfgs[list.length]); list.push({ g, tps: r.ok ? r.tps : 0, pre: r.ok ? r.prefill.tps : 0 }); }
      if (list.length === GPUS.length) return showRank(list.sort((a, b) => b.tps - a.tps || b.g.bw - a.g.bw));
      $('rank').innerHTML = `<tbody><tr><td>Calcul en cours : ${list.length} cartes sur ${GPUS.length}</td></tr></tbody>`;
      rank.t = setTimeout(step);
    };
    step();
  }

  function showRank(list) {
    const max = list[0].tps;
    $('rank').innerHTML = '<thead><tr><th>Carte</th><th class="n">VRAM</th><th class="n">Go/s</th><th class="n">TFLOPS</th><th class="n">Prompt</th><th class="n">Tokens/s</th><th></th></tr></thead><tbody>' + list.map(({ g, tps, pre }) =>
      `<tr class="${S.gpus.some(x => x[0] === g.id) ? 'on' : ''}"><td>${g.name}</td><td class="n">${g.chips > 1 ? g.chips + ' × ' : ''}${g.mem} Go</td><td class="n">${fmt(g.bw, 0)}</td><td class="n">${fmt(g.calc, g.calc < 10 ? 1 : 0)}</td><td class="n">${pre ? fmt(pre, 0) : ''}</td><td class="n">${tps ? speed(tps) : 'ne tient pas'}</td><td style="width:80px"><i class="mag" style="width:${max ? tps / max * 70 : 0}px"></i></td></tr>`).join('') + '</tbody>';
  }
  $('rankBox').addEventListener('toggle', rank);

  /* Sections dépliées : gardées d'une visite à l'autre. */
  const OPEN = KEY + '-open', boxes = [...document.querySelectorAll('details[id]')];
  try { const open = JSON.parse(localStorage.getItem(OPEN)) || []; for (const d of boxes) d.open = open.includes(d.id); } catch { /* stockage indisponible */ }
  for (const d of boxes) d.addEventListener('toggle', () => { try { localStorage.setItem(OPEN, JSON.stringify(boxes.filter(x => x.open).map(x => x.id))); } catch { /* stockage indisponible */ } });

  const tip = $('tip');
  document.addEventListener('pointermove', e => {
    const t = e.target.closest?.('[data-tip]');
    tip.style.display = t ? 'block' : 'none';
    if (t) { tip.textContent = t.dataset.tip; tip.style.left = Math.min(e.clientX + 12, innerWidth - 230) + 'px'; tip.style.top = e.clientY + 16 + 'px'; }
  });
  render();
})();
