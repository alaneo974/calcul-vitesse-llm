(function () {
  const { TEXTS, MODELS, DEFAULT_MODEL, solve, SHORT_CTX, DROP, contextWindow } = LLM;
  const { TYPES, OPTIONS, cpuFor, genOf, ports, maxRam, maxCh, slots, fit, fromSpec, tidy, covers, typePrice, estimate, slotName, slotList, plural, upgrade, moreRam } = BOARD;
  const { LEVELS } = MESURES, { KINDS } = CONNECTEUR;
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

  const DEFAULT = { model: DEFAULT_MODEL.id, text: 'chat', gpus: [['NVIDIA:RTX 5090', 1]], bridge: false,
    bRam: 'DDR5', bReg: false, bCh: 2, bDimms: 4, bMax: 192, bSock: 1, bPorts: 2, lanes2: 8, split: true, bM2: 2, m2gen: 4, cpus: 1, cores: 8, ghz: 5, isa: 32, mts: 6000, ch: 2, ram: 96, ssd: 7.4, ssdN: 1, gen: 5, lanes: 16, vres: 0.5, rres: 4, lp: 3, lc: 33, lb: 1.5, ls: 50 };
  // P : une ou deux configurations (A et B). S : celle que le formulaire modifie.
  const KEY = 'vitesse-llm-v2';
  const boardOf = s => s.board || fromSpec(s); // board : seulement pendant le calcul d'un achat
  /* Configuration enregistrée avec un ancien modèle de carte mère : on en déduit les caractéristiques. Le pont, coché d'office avant, est à recocher. */
  const migrate = s => { const n = s.cpus > 1 ? 2 : 1, ch = Math.max(2, s.ch / n), many = (s.gpus || []).reduce((t, x) => t + x[1], 0), up = (k, v) => OPTIONS[k].find(x => x >= v) || OPTIONS[k].at(-1);
    return { bRam: genOf(s.mts) === 'DDR5' ? 'DDR5' : 'DDR4', bReg: n > 1 || ch > 4, bCh: up('bCh', ch), bDimms: up('bDimms', Math.max(4, ch * n)), bMax: up('bMax', Math.max(128, s.ram)), bSock: n, bPorts: Math.min(8, Math.max(2, n, many)),
      bM2: Math.min(4, Math.max(2, s.ssdN)), m2gen: s.ssd > 7.4 ? 5 : 4, gen: Math.max(3, s.gen), lanes: OPTIONS.lanes.includes(s.lanes) ? s.lanes : 4, lanes2: OPTIONS.lanes2.includes(s.lanes) ? Math.min(8, s.lanes) : 8, bridge: false }; };
  const clean = s => {
    const c = { ...structuredClone(DEFAULT), ...s }; if (s && !('bPorts' in s)) Object.assign(c, migrate(c));
    delete c.board;
    if (!MODELS.some(m => m.id === c.model)) c.model = DEFAULT_MODEL.id; if (!TEXTS[c.text]) c.text = 'chat'; c.gpus = c.gpus.filter(([id]) => byId[id]);
    return fit(c, fromSpec(tidy(c)));
  };
  let P = { on: false, cur: 0, sets: [clean()] };
  try { const p = JSON.parse(localStorage.getItem(KEY)); if (p) P = { on: !!p.on && p.sets.length > 1, cur: p.on && p.cur ? 1 : 0, sets: p.sets.slice(0, 2).map(clean) }; } catch { /* stockage indisponible */ }
  let S = P.sets[P.cur], view = 'calc'; // view : onglet affiché
  /* Mesures : celles du site (mesures.json), ou un fichier importé, gardé en mémoire seulement. */
  let site = null, data = MESURES.empty(new Date().toISOString().slice(0, 10)), analysed = [], origin = 'site', siteError = [];
  // kind : vitesse du graphique des cartes ('max' ou 'real') ; engine : moteur choisi pour la vitesse réaliste ('' : automatique, '-' : aucun).
  const PREF = KEY + '-real';
  let pref = { kind: 'max', engine: '' };
  try { pref = { ...pref, ...JSON.parse(localStorage.getItem(PREF)) }; } catch { /* stockage indisponible */ }
  const savePref = () => { try { localStorage.setItem(PREF, JSON.stringify(pref)); } catch { /* stockage indisponible */ } };
  const realOf = (cfg, r, textKind) => MESURES.estimate(pref.engine === '-' ? [] : analysed, cfg, r, textKind, { engine: pref.engine });

  const opts = (el, list) => { el.innerHTML = list.map(([t, v]) => `<option value="${v}">${t}</option>`).join(''); };
  const model = () => MODELS.find(m => m.id === S.model);
  opts($('text'), Object.entries(TEXTS).map(([id, name]) => [name, id]));
  opts($('family'), [...new Map(MODELS.map(m => [m.family, m.name]))].map(([id, name]) => [name, id]));
  function fillModel() {
    const m = model();
    const list = MODELS.filter(x => x.family === m.family), option = x => `<option value="${x.id}">${x.quant} (${x.bits} bit${x.bits > 1 ? 's' : ''}, ${fmt(x.file)} Go)</option>`;
    const low = list.filter(x => x.bits === 1);
    $('model').innerHTML = list.filter(x => x.bits > 1).map(option).join('') + (low.length ? `<optgroup label="Hors des choix conseillés">${low.map(option).join('')}</optgroup>` : '');
    $('family').value = m.family; $('model').value = m.id;
  }
  /* Caractéristiques de la carte mère, à cocher. */
  const size = v => (v >= 1024 ? `${v / 1024} To` : `${v} Go`), gens = v => `PCIe ${v}.0`, lanesText = v => `x${v}`;
  const FEATURES = [['RAM', [['bRam', 'Génération'], ['bReg', 'Type de barrettes', v => (v ? 'Serveur (RDIMM)' : 'PC')], ['bDimms', 'Emplacements'], ['bMax', 'Maximum', size], ['bCh', 'Canaux par processeur']]],
    ['Cartes graphiques', [['bPorts', 'Ports'], ['gen', 'Génération', gens], ['lanes', 'Lignes du premier port', lanesText], ['lanes2', 'Lignes des autres ports', lanesText]]],
    ['SSD', [['bM2', 'Emplacements M.2'], ['m2gen', 'Génération', gens]]], ['Processeur', [['bSock', 'Sockets'], ['cpus', 'Processeurs installés']]]];
  const choices = k => OPTIONS[k] || [1, 2];
  $('feat').innerHTML = FEATURES.map(([t, l]) => `<h3>${t}</h3>` + l.map(([k, name, text = v => v]) => `<fieldset class="chips" id="f-${k}"><legend>${name}</legend>${choices(k).map((v, i) => `<label><input type="radio" name="f-${k}" data-k="${k}" value="${i}"><span>${text(v)}</span></label>`).join('')}</fieldset>`).join('')
    + (t === 'Cartes graphiques' ? '<label class="check" id="splitRow"><input type="checkbox" id="splitPorts"><span>Le premier port passe en x8 dès qu’il y a deux cartes</span></label>' : '')).join('');
  function fillBoard() {
    const b = boardOf(S);
    opts($('ramP'), [...RAM.filter(([n, v]) => genOf(v) === b.ram), ['Personnalisé', '']]);
    opts($('ch'), CHANNELS.filter(([v]) => v <= maxCh(b, S.cpus)).map(([v, t]) => [t, v]));
    opts($('ssd'), SSD.filter(([, v]) => v <= 0.55 || (b.m2 && v <= BOARD.SSD_MAX[b.m2gen])));
    $('ssdN').max = S.ssd > 0.55 ? b.m2 : 16;
    $('ram').max = maxRam(b, S.cpus);
    for (const el of $('feat').querySelectorAll('input[type=radio]')) el.checked = choices(el.dataset.k)[+el.value] === S[el.dataset.k];
    $('splitPorts').checked = S.split;
    $('f-lanes2').hidden = S.bPorts < 2; $('splitRow').hidden = S.bPorts < 2 || S.lanes < 16; $('f-m2gen').hidden = !S.bM2; $('f-cpus').hidden = S.bSock < 2;
  }
  $('feat').addEventListener('change', e => {
    const k = e.target.dataset.k, was = S.cpus, kind = boardOf(S).kind;
    if (k) S[k] = choices(k)[+e.target.value]; else S.split = e.target.checked;
    if (k === 'bSock') S.cpus = S.bSock; // deux sockets : tous les ports, donc deux processeurs
    tidy(S, k);
    if (S.cpus !== was) S.cores = Math.max(1, Math.round(S.cores * S.cpus / was));
    const b = boardOf(S);
    fit(S, b, b.kind !== kind || S.cpus !== was); fillForm(); render();
  });

  const NUM = ['cores', 'ghz', 'isa', 'mts', 'ch', 'ram', 'ssd', 'ssdN', 'vres', 'rres', 'lp', 'lc', 'lb', 'ls'];
  function fillForm() {
    fillBoard();
    for (const k of NUM) $(k).value = S[k];
    $('text').value = S.text;
    fillModel();
  }
  for (const k of NUM) {
    $(k).addEventListener('input', () => {
      const el = $(k); let v = parseFloat(el.value);
      if (!isFinite(v)) return;
      if (el.min !== undefined && el.min !== '') v = Math.max(+el.min, v);
      if (el.max !== undefined && el.max !== '') v = Math.min(+el.max, v);
      if (k === 'ssdN') v = Math.round(v);
      S[k] = v; fit(S, boardOf(S)); if (k === 'ssd') $('ssdN').max = S.ssd > 0.55 ? S.bM2 : 16; render();
    });
    $(k).addEventListener('change', () => { $(k).value = S[k]; });
  }
  $('bridge').addEventListener('change', () => { S.bridge = $('bridge').checked; render(); });
  $('text').addEventListener('change', () => { S.text = $('text').value; render(); });
  fillForm();
  $('family').addEventListener('change', () => {
    const list = MODELS.filter(m => m.family === $('family').value), q = model().quant;
    S.model = (list.find(m => m.quant === q) || list.find(m => m.quant === 'UD-IQ4_XS') || list.find(m => m.bits === 4)).id;
    fillModel(); fillSpeed(); render();
  });
  $('model').addEventListener('change', () => { S.model = $('model').value; render(); });
  $('ramP').addEventListener('change', () => { if ($('ramP').value) { S.mts = +$('ramP').value; fit(S, boardOf(S)); $('mts').value = S.mts; render(); } });

  const NAMES = ['A', 'B'];
  function edit(i) { P.cur = i; S = P.sets[i]; fillForm(); render(); drawDetected(); }
  $('cmpOn').addEventListener('click', () => {
    P.on = !P.on;
    if (P.on && P.sets.length < 2) P.sets.push(structuredClone(P.sets[0]));
    edit(P.on ? 1 : 0);
  });
  NAMES.forEach((n, i) => $('edit' + n).addEventListener('click', () => edit(i)));

  const total = () => S.gpus.reduce((s, [, n]) => s + n, 0);
  const limit = () => ports(boardOf(S), S.cpus); // cartes au plus
  function add(id) {
    if (total() >= limit()) return;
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
    if (b.dataset.a === '+') { if (total() < limit()) S.gpus[i][1]++; }
    else if (b.dataset.a === '-' && S.gpus[i][1] > 1) S.gpus[i][1]--;
    else S.gpus.splice(i, 1);
    render();
  });

  const cards = s => s.gpus.map(([id, count]) => ({ gpu: byId[id], count }));
  /* Une carte par port : celles qui n'ont pas de port ne comptent pas. */
  function plug(gpus, S) {
    const b = boardOf(S);
    let left = ports(b, S.cpus);
    const kept = gpus.map(({ gpu, count }) => { const n = Math.min(left, count); left -= n; return { gpu, count: n }; }).filter(c => c.count);
    return { gpus: kept, slots: slots(b, S.cpus, kept.reduce((s, c) => s + c.count, 0)) };
  }
  const config = (gpus, S, on = plug(gpus, S)) => ({
    model: MODELS.find(m => m.id === S.model) || DEFAULT_MODEL, ctx: SHORT_CTX, gpus: on.gpus,
    ram: { gib: S.ram, mts: S.mts, channels: S.ch }, cpu: { tflops: S.cores * S.ghz * S.isa / 1000 }, ssd: { bw: S.ssd, count: S.ssdN },
    text: S.text,
    sys: { pcieGen: S.gen, pcieLanes: S.lanes, slots: on.slots, bridge: S.bridge, latPcie: S.lp, latCards: S.lc, latBridge: S.lb, latSsd: S.ls, vramReserve: S.vres, ramReserve: S.rres },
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
      + text('Carte mère', ({ s }) => { const b = boardOf(s); return `${b.ram}, ${plural(ports(b, s.cpus), 'port')}, ${b.dimms * s.cpus} emplacements de RAM`; })
      + text('RAM', ({ s, r }) => `${num(s.ram)} Go, ${fmt(r.ramBw, 0)} Go/s`)
      + line('Vitesse, contexte court', x => x.r.tps, v => `<b>${speed(v)} tokens/s</b>`)
      + line('Fenêtre maximale', x => x.ctx, v => num(v) + ' tokens')
      + line('Vitesse, fenêtre pleine', x => x.full.tps, v => speed(v) + ' tokens/s')
      + line('Lecture du prompt', x => x.full.prefill.tps, v => fmt(v, 0) + ' tokens/s')
      + line('Experts trouvés en VRAM', x => hitRate(x.r), v => fmt(v * 100) + ' %', true) + '</tbody>';
  }

  function drawBoard() {
    const b = boardOf(S), n = total(), max = limit(), second = S.cpus < b.cpus ? ports(b, b.cpus) - max : 0, price = estimate(b, PRICES);
    $('boardSum').textContent = `${plural(max, 'port')}, ${b.ram}`;
    $('boardInfo').innerHTML = `Lignes utilisées : ${[...new Set([1, 2, max])].filter(i => i <= max).map(i => `${plural(i, 'carte')} : ${slotList(slots(b, S.cpus, i))}`).join(' ; ')}.`
      + (second ? `<br><b>${plural(second, 'port')} et la moitié de la RAM ne marchent qu’avec un second processeur.</b>` : '')
      + `<br>Une carte mère comme celle-ci : <b>environ ${euro(price.price)}</b> d’occasion (estimation${price.rare ? ' très approximative, car cette combinaison est peu courante' : ''}).`;
    const full = n > max ? `<p class="err">${plural(n, 'carte')} pour ${plural(max, 'port')} : ${max > 1 ? `seules les ${max} premières sont comptées` : 'seule la première est comptée'}.</p>`
      : n === max ? `<p class="hint">${max > 1 ? `Les ${max} ports de la carte mère sont occupés.` : 'L’unique port de la carte mère est occupé.'}</p>` : '';
    $('portInfo').innerHTML = full && second ? full + `<p class="hint">Un second processeur ouvre ${plural(second, 'port')} de plus.</p>` : full;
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
    $('ssdSum').textContent = `${cfg.ssd.bw ? num(cfg.ssd.bw * cfg.ssd.count) + ' Go/s' : 'sans SSD'}`;
    drawBoard();
    $('cpuInfo').textContent = `Puissance de calcul : ${fmt(cfg.cpu.tflops, 2)} TFLOPS`;
    const real = boardOf(S).ch * S.cpus;
    $('ramInfo').textContent = `Bande passante : ${fmt(r.ramBw)} Go/s${S.ch > real ? `. Cette carte mère n’a que ${real} canaux : débit théorique.` : ''}`;

    $('gpus').innerHTML = S.gpus.length ? S.gpus.map(([id, n], i) => {
      const g = byId[id];
      return `<div class="gpu"><div><b>${g.name}</b><small>${g.chips > 1 ? g.chips + ' × ' : ''}${g.mem} Go, ${fmt(g.bw, 0)} Go/s</small></div>
        <div class="step"><button data-a="-" data-i="${i}" aria-label="Retirer une ${g.name}">−</button><b>${n}</b><button data-a="+" data-i="${i}" aria-label="Ajouter une ${g.name}" ${total() >= limit() ? 'disabled' : ''}>+</button></div>
        <button class="x" data-a="x" data-i="${i}" aria-label="Supprimer ${g.name}">×</button></div>`;
    }).join('') : '<p class="hint">Aucune carte : le calcul se fait sur le processeur et la RAM.</p>';
    $('gpuInfo').innerHTML = S.gpus.map(([id]) => byId[id]).map(g => `<p class="hint">${g.name} : ${fmt(g.calc, g.calc < 10 ? 1 : 0)} TFLOPS, PCIe ${g.gen}.0 x${g.lanes} au plus</p>`).join('');
    $('gpuBox').hidden = !S.gpus.length;
    $('add').disabled = total() >= limit();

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
      const p = PRICES.bridgeOf(g0.name);
      $('bridgeInfo').textContent += p ? ` Prix d’occasion : environ ${euro(p.pair)} par paire de cartes.` : ' Ce pont est presque introuvable d’occasion : ne le cochez que si vous l’avez déjà.';
      if (p) $('bridgeInfo').textContent += ' Il est rare : peu d’annonces en France.';
    } else $('bridgeInfo').textContent = chips.length < 2 ? ''
      : (chips.some(g => g.bridge) ? 'Un pont ne relie que deux cartes identiques.' : 'Ces cartes n’ont pas de pont.')
        + ' Les échanges passent par le PCIe.';
    const { parallel: mp, chain: mc } = r.multi || {};
    $('parInfo').textContent = !mp || !mc ? '' : [mp, mc].map(x => speed(r.tokens / x.time)).reduce((p, c) => mp.time < mc.time
      ? `Pour ce modèle, le parallèle entre cartes est rentable : ${p} tokens/s, contre ${c} à la chaîne.`
      : `Pour ce modèle, le parallèle entre cartes n’est pas rentable : ${p} tokens/s, contre ${c} à la chaîne.`);

    $('moreBox').hidden = $('curveCard').hidden = $('placeCard').hidden = $('sensCard').hidden = $('modeCard').hidden = $('splitCard').hidden = !r.ok;
    $('textCard').hidden = !r.ok;
    if (!r.ok) {
      $('hero').innerHTML = `<p class="err">Le modèle ne tient pas dans cette configuration.</p><p>Il faut loger ${fmt(r.total)} Go. Ajoutez de la VRAM, de la RAM ou un SSD.</p>`;
    } else {
      const b = r.best, sens = sensitivity(cfg, r.tps), read = r.items.reduce((s, i) => s + i.read, 0), unused = chips.length - b.k;
      $('hero').innerHTML = `${P.on ? `<h2>Configuration ${NAMES[P.cur]}</h2>` : ''}<div class="heroes"><div><div class="hero">${speed(r.tps)} <span>tokens/s</span></div><p class="hint">Vitesse maximale</p></div>
        <div><div class="hero">${num(w.ctx)} <span>tokens</span></div><p class="hint">Fenêtre maximale</p></div></div>
        <p class="hint">Un moteur parfait, une seule conversation : seuls les composants limitent la génération.</p>
        <div class="facts"><div><b>${r.draft ? draftName(r) : 'Aucun'}</b><span>décodage spéculatif</span></div>
        <div><b>${sens[0].name.replace(/ \(.*/, '')}</b><span>frein principal</span></div>
        <div><b>${fmt(full.prefill.tps, 0)} tokens/s</b><span>lecture du prompt, au maximum</span></div></div>`;
      $('more').innerHTML = `<p style="margin:12px 0 0">${!r.draft ? 'Aucun brouillon n’accélère cette configuration. ' : ''}La vitesse maximale est donnée pour un contexte court (${num(SHORT_CTX)} tokens). ${WHY[w.reason]} Fenêtre pleine : ${speed(full.tps)} tokens/s (${full.tps / r.tps > 0.9995 ? 'aucune baisse' : '−' + fmt((1 - full.tps / r.tps) * 100) + ' %'}).</p>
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
    clearTimeout(render.t); for (const f of [rank, market, buy]) clearTimeout(f.t); render.t = setTimeout(() => { curve(); rank(); market(); buy(); }, 120);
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

  /* Longs calculs, par morceaux de 30 ms, pour ne pas figer la page ; un nouvel appel annule le précédent. */
  function chunks(owner, items, job, progress, done) {
    clearTimeout(owner.t);
    const out = [];
    const step = () => {
      const end = performance.now() + 30;
      while (out.length < items.length && performance.now() < end) out.push(job(items[out.length]));
      if (out.length === items.length) return done(out);
      progress(out.length, out); owner.t = setTimeout(step);
    };
    step();
  }

  $('rankSum').textContent = GPUS.length + ' cartes';
  function rank() {
    clearTimeout(rank.t);
    if (!$('rankBox').open || view !== 'calc') return;
    chunks(rank, GPUS, g => { const r = solve(config([{ gpu: g, count: 1 }], S)); return { g, tps: r.ok ? r.tps : 0, pre: r.ok ? r.prefill.tps : 0 }; },
      n => { $('rank').innerHTML = `<tbody><tr><td>Calcul en cours : ${n} cartes sur ${GPUS.length}</td></tr></tbody>`; },
      list => showRank(list.sort((a, b) => b.tps - a.tps || b.g.bw - a.g.bw)));
  }

  function showRank(list) {
    const max = list[0].tps;
    $('rank').innerHTML = '<thead><tr><th>Carte</th><th class="n">VRAM</th><th class="n">Go/s</th><th class="n">TFLOPS</th><th class="n">Prompt</th><th class="n">Tokens/s</th><th></th></tr></thead><tbody>' + list.map(({ g, tps, pre }) =>
      `<tr class="${S.gpus.some(x => x[0] === g.id) ? 'on' : ''}"><td>${g.name}</td><td class="n">${g.chips > 1 ? g.chips + ' × ' : ''}${g.mem} Go</td><td class="n">${fmt(g.bw, 0)}</td><td class="n">${fmt(g.calc, g.calc < 10 ? 1 : 0)}</td><td class="n">${pre ? fmt(pre, 0) : ''}</td><td class="n">${tps ? speed(tps) : 'ne tient pas'}</td><td style="width:80px"><i class="mag" style="width:${max ? tps / max * 70 : 0}px"></i></td></tr>`).join('') + '</tbody>';
  }
  $('rankBox').addEventListener('toggle', rank);

  /* ---- Prix d'occasion ---- */
  const euro = v => fmt(v, 0) + ' €', priceOf = g => PRICES.cards[g.name], vramOf = g => g.mem * g.chips;
  // Forme et anneau : dessinés de la même façon dans les graphiques et dans la légende.
  const mark = (x, y, color, shape, ring, count = 1, r = count > 1 ? 8 : 6) => (ring ? `<circle class="ring" cx="${x}" cy="${y}" r="${r + 4}"/>` : '')
    + (shape === 'square' ? `<rect class="pt" x="${x - r}" y="${y - r}" width="${2 * r}" height="${2 * r}" rx="1.5" fill="${color}"/>`
      : shape === 'diamond' ? `<path class="pt" d="M${x} ${y - r - 2}l${r + 2} ${r + 2}l${-r - 2} ${r + 2}l${-r - 2} ${-r - 2}z" fill="${color}"/>`
        : `<circle class="pt" cx="${x}" cy="${y}" r="${r}" fill="${color}"/>`)
    + (count > 1 ? `<text class="count" x="${x}" y="${y + 4}" text-anchor="middle">${count}</text>` : '');
  const icon = (...m) => `<svg width="26" height="26" aria-hidden="true" class="plot">${mark(13, 13, ...m)}</svg>`;
  function ticks(max, n) {
    const raw = max / n, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map(k => k * mag).find(k => k >= raw);
    const t = []; for (let v = 0; v <= max * 1.0001; v += step) t.push(v);
    return t;
  }

  /* Nuage de points : prix en abscisse, vitesse en ordonnée. pts : { x, y, color, shape, ring, name, tip, dim, rank }.
   * Les noms sont écrits par ordre de rank, tant qu'ils ne se chevauchent pas ; la bulle d'aide donne les autres. line : points reliés. */
  function scatter(el, pts, { label, H = 320, line, xTitle = 'Prix d’occasion (€)' }) {
    const W = Math.max(280, el.clientWidth), L = 52, R = 18, T = 30, B = 44;
    const xm = Math.max(...pts.map(p => p.x), 1) * 1.08, ym = Math.max(...pts.map(p => p.y), 0.1) * 1.1;
    const X = v => L + v / xm * (W - L - R), Y = v => H - B - v / ym * (H - T - B), yt = ticks(ym, 4), xt = ticks(xm, W < 500 ? 3 : 6);
    const hit = (a, b) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
    const taken = pts.map(p => [X(p.x) - 9, Y(p.y) - 9, X(p.x) + 9, Y(p.y) + 9]), names = [];
    for (const p of [...pts].sort((a, b) => a.rank - b.rank)) {
      const w = p.name.length * 7 + 4, x = X(p.x), y = Y(p.y);
      for (const [x0, y0, side] of [[x + 14, y - 8, 'start'], [x - 14 - w, y - 8, 'end'], [x - w / 2, y - 28, 'middle'], [x - w / 2, y + 12, 'middle']]) {
        const box = [x0, y0, x0 + w, y0 + 16];
        if (x0 < L + 2 || x0 + w > W || y0 < 14 || y0 + 16 > H - B || taken.some(t => hit(t, box))) continue;
        taken.push(box); names.push(`<text class="name" x="${side === 'start' ? x0 + 2 : side === 'end' ? x0 + w - 2 : x}" y="${y0 + 12}" text-anchor="${side}">${p.name}</text>`); break;
      }
    }
    el.innerHTML = `<svg width="${W}" height="${H}" role="group" aria-label="${label}">
      ${yt.map(v => `<line class="g" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${fmt(v, yt[1] % 1 ? 1 : 0)}</text>`).join('')}
      ${xt.map(v => `<text x="${X(v)}" y="${H - B + 18}" text-anchor="middle">${fmt(v, 0)}</text>`).join('')}
      <text x="4" y="12">Tokens/s</text><text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">${xTitle}</text>
      ${line && line.length > 1 ? `<path class="best" d="${line.map((p, i) => (i ? 'L' : 'M') + X(p.x).toFixed(1) + ' ' + Y(p.y).toFixed(1)).join('')}"/>` : ''}
      ${[...pts].sort((a, b) => b.rank - a.rank).map(p => `<g class="${p.dim ? 'dim' : ''} ${p.level || ''}" data-tip="${p.tip}" ${p.dim ? '' : `tabindex="0" role="img" aria-label="${p.tip}"`}>${mark(X(p.x), Y(p.y), p.color, p.shape, p.ring, p.count)}<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="13" fill="transparent"/></g>`).join('')}
      ${names.join('')}</svg>`;
  }

  /* Les points qu'aucun autre ne bat : plus rapides que tous ceux qui coûtent autant ou moins. */
  function frontier(pts, gap = 1) {
    let top = 0; const out = [];
    for (const p of [...pts].sort((a, b) => a.x - b.x || b.y - a.y)) if (p.y > top * gap) { out.push(p); top = p.y; }
    return out;
  }

  /* Changements de carte mère possibles, du moins cher au plus cher. */
  function boardMoves() {
    const board = boardOf(S);
    return [board, ...TYPES.filter(t => !covers(board, t))].flatMap(b => Array.from({ length: b.cpus }, (_, i) => i + 1).filter(c => b !== board || c > S.cpus)
      .map(c => ({ b, c, up: upgrade(S, board, b, c, PRICES) })).filter(m => m.up)).sort((x, y) => x.up.price - y.up.price);
  }
  /* Trop de cartes pour les ports : la carte mère la moins chère qui suffit, avec les processeurs et la RAM qu'elle impose (rien si aucune). */
  function roomFor(moves = boardMoves()) {
    const none = { price: 0, sure: true, parts: [], set: {} };
    return n => (n <= limit() ? none : moves.find(m => ports(m.b, m.c) >= n)?.up);
  }
  /* Façons de relier les cartes : avec les ponts déjà possédés, puis, si leur prix est connu, en achetant ceux qui manquent. */
  function bridgeWays(gpus, own = []) {
    const pairs = gpus.filter(c => c.gpu.bridge > 0 && c.count > 1).map(({ gpu, count }) => {
      const all = count >> 1, mine = own.find(c => c.gpu === gpu), have = S.bridge && mine ? Math.min(all, mine.count >> 1) : 0;
      return { gpu, all, have, miss: all - have, p: PRICES.bridgeOf(gpu.name) };
    }), miss = pairs.filter(x => x.miss), map = k => Object.fromEntries(pairs.map(x => [x.gpu.id, x[k]]));
    const ways = [{ bridge: map('have'), price: 0, sure: true, text: '', link: pairs.some(x => x.have) }];
    if (miss.length && miss.every(x => x.p)) ways.push({ bridge: map('all'), link: true, price: miss.reduce((s, x) => s + x.p.pair * x.miss, 0), sure: miss.every(x => x.p.sold || x.p.lbc),
      text: miss.map(({ p, miss: n }) => (n * p.need > 1 ? `${n * p.need} × ` : '') + p.name.replace('Pont', 'pont')).join(', ') });
    return ways;
  }
  const solved = new Map(); // vitesses déjà calculées : changer de budget, de filtre ou de largeur est immédiat
  /* { tps, level, range } : le maximum, ou, si real (graphique des cartes), la vitesse réaliste (valeur du milieu, avec sa fourchette et son niveau de confiance). */
  function speedOf(cfg, real = false) {
    const key = JSON.stringify(cfg, (k, v) => (k === 'model' || k === 'gpu' ? v.id : v)) + (real ? ' r' : '');
    if (!solved.has(key)) {
      if (solved.size > 3000) solved.clear();
      const r = solve(cfg), e = real && r.ok ? realOf(cfg, r, cfg.text) : null;
      solved.set(key, { tps: !r.ok ? 0 : e ? e.mid : r.tps, level: e?.level || '', range: e?.speed });
    }
    return solved.get(key);
  }
  const levelNote = x => (x.level ? ` (réaliste : ${[...new Set(x.range.map(speed))].join(' à ')}, ${LEVELS[x.level]})` : '');
  const levelCell = x => (pref.kind === 'real' ? `<td>${x.level ? `<span class="level ${x.level}">${LEVELS[x.level]}</span>` : ''}</td>` : '');

  /* Onglet des prix : un graphique par quantité de VRAM totale. */
  // Bornes de VRAM totale, sans trou : toute quantité, même avec plusieurs cartes, tombe dans un groupe. Le titre vient des cartes affichées.
  const GROUPS = [[1, 4], [5, 8], [9, 12], [13, 16], [17, 20], [21, 24], [25, 32], [33, 40], [41, 48], [49, 64], [65, 96], [97, 128], [129, 192], [193, Infinity]];
  const BRAND = { NVIDIA: 'var(--s3)', AMD: 'var(--s2)' }, SHAPE = { gamer: 'circle', pro: 'square' };
  const KEYS = [['Marque', [['NVIDIA', 'NVIDIA', icon(BRAND.NVIDIA, 'circle')], ['AMD', 'AMD', icon(BRAND.AMD, 'circle')]]],
    ['Gamme', [['gamer', 'Gamer (rond)', icon('var(--ink2)', 'circle')], ['pro', 'Pro (carré)', icon('var(--ink2)', 'square')]]],
    ['Pont entre deux cartes', [['link', 'Avec pont, ou possible, mais rare (anneau)', icon('var(--ink2)', 'circle', true)], ['nolink', 'Sans pont', icon('var(--ink2)', 'circle')]]],
    ['Multi-GPU : nombre de cartes identiques', [1, 2, 3, 4].map(n => ['n' + n, n > 1 ? `${n} cartes` : '1 carte', icon('var(--ink2)', 'circle', false, n)])]];
  const shown = Object.fromEntries(KEYS.flatMap(([, l]) => l.map(([k]) => [k, !/^n[234]$/.test(k)])));
  $('mktKeys').innerHTML = KEYS.map(([t, l]) => `<fieldset><legend>${t}</legend>${l.map(([k, n, i]) => `<label class="check"><input type="checkbox" data-k="${k}" ${shown[k] ? 'checked' : ''}><span>${i}${n}</span></label>`).join('')}</fieldset>`).join('');
  $('mktKeys').addEventListener('change', e => { const k = e.target.dataset.k; shown[k] = e.target.checked; if (/^n\d$/.test(k)) market(); else drawMarket(); });
  let speeds = null;
  function market() {
    clearTimeout(market.t);
    if (view !== 'price') return;
    const m = model();
    $('mktSay').textContent = `Vitesse ${pref.kind === 'real' ? 'réaliste' : 'maximale'} de ${m.name} ${m.quant} avec les cartes cochées et le reste de votre configuration. Plus un point est haut et à gauche, meilleur est l’achat.`;
    // Plusieurs cartes : seulement celles qui ont un prix, avec une nouvelle carte mère si les ports manquent.
    const room = roomFor(), items = [];
    for (const n of [1, 2, 3, 4]) if (shown['n' + n]) for (const g of GPUS) {
      const p = priceOf(g), up = room(n); if (n > 1 && (!p || !up)) continue;
      const gpus = [{ gpu: g, count: n }];
      for (const way of bridgeWays(gpus)) items.push({ g, n, up, way, link: n > 1 ? way.link : !!PRICES.bridgeOf(g.name), price: p ? p.price * n + up.price + way.price : null, cfg: config(gpus, { ...S, ...up.set, bridge: way.bridge }) });
    }
    let next = performance.now() + 700;
    chunks(market, items, x => ({ ...x, ...speedOf(x.cfg, pref.kind === 'real') }), (n, list) => {
      if (performance.now() > next) { speeds = list; drawMarket(); next = performance.now() + 1500; }
      $('mktState').textContent = `Calcul en cours : ${n} choix sur ${items.length}`;
    }, list => { speeds = list; drawMarket(); });
  }
  const priceText = p => [p.lbc && `Leboncoin ${euro(p.lbc)}`, p.ebay && `eBay ${euro(p.ebay)}${p.sold ? '' : ' (prix demandé)'}`].filter(Boolean).join(', ');
  function drawMarket() {
    if (!speeds || view !== 'price') return;
    const list = speeds.filter(({ g, link }) => shown[g.vendor] && shown[g.segment] && shown[link ? 'link' : 'nolink']), size = x => vramOf(x.g) * x.n, title1 = x => (x.n > 1 ? x.n + ' × ' : '') + x.g.name + (x.n > 1 && x.link ? ' + pont' : '');
    const n = list.filter(x => x.price !== null).length, many = list.some(x => x.n > 1);
    $('mktState').textContent = list.length ? `${n} choix avec un prix. Prix relevés le ${PRICES.date}.${!many ? '' : ' Si les ports manquent, le prix comprend une autre carte mère et ce qu’elle impose.'}${many ? ' Un pont est compté dans le prix quand il est utilisé : il est rare en France. Les ponts introuvables d’occasion ne sont pas proposés.' : ''}` : 'Aucune carte : cochez au moins une case par groupe.';
    $('mkt').innerHTML = $('mktLow').innerHTML = '';
    const draw = [];
    for (const [lo, hi] of GROUPS) {
      const all = list.filter(x => size(x) >= lo && size(x) <= hi); if (!all.length) continue;
      const from = Math.min(...all.map(size)), to = Math.max(...all.map(size)), title = from === to ? `${from} Go` : `${from} à ${to} Go`;
      const priced = all.filter(x => x.price !== null), none = all.filter(x => x.price === null).map(title1), slow = priced.filter(x => !x.tps).map(title1);
      const box = document.createElement(hi < 16 ? 'div' : 'section'); if (hi >= 16) box.className = 'card';
      box.innerHTML = `<h2>${title} de VRAM</h2><div class="plot"></div>${slow.length ? `<p class="hint">Le modèle ne tient pas avec : ${slow.join(', ')}.</p>` : ''}${none.length ? `<p class="hint">Sans prix d’occasion trouvé : ${none.join(', ')}.</p>` : ''}`;
      $(hi < 16 ? 'mktLow' : 'mkt').append(box);
      const pts = priced.filter(x => x.tps).map(({ g, n, tps, level, range, up, way, link, price }) => ({ x: price, y: tps, level, count: n, color: BRAND[g.vendor], shape: SHAPE[g.segment], ring: link, name: title1({ g, n, link }),
        tip: `${title1({ g, n, link })}, ${vramOf(g) * n} Go : ${speed(tps)} tokens/s${levelNote({ level, range })} pour ${euro(price)}.${up.parts.length ? ` Avec ${up.parts.join(', ')} (${euro(up.price)}).` : ''} ${priceText(priceOf(g))}${n > 1 ? ' par carte' : ''}.${!g.bridge ? '' : n === 1 ? (link ? ` Pont ${g.bridgeName} possible, mais rare d’occasion.` : '') : link ? ` Avec ${way.text} (${euro(way.price)}), rare d’occasion.` : PRICES.bridgeOf(g.name) ? ' Sans pont.' : ' Sans pont : il est presque introuvable d’occasion.'}` }));
      const best = new Set(frontier(pts)); for (const p of pts) p.rank = (best.has(p) ? 0 : 1e6) - p.y / p.x;
      if (pts.length) draw.push(() => scatter(box.children[1], pts, { label: `Vitesse selon le prix, cartes de ${title}` }));
      else box.children[1].remove();
    }
    draw.forEach(f => f());
    const rows = [...list].sort((a, b) => size(b) - size(a) || b.tps - a.tps), cell = v => `<td class="n">${v ? euro(v) : ''}</td>`;
    $('mktSum').textContent = `${n} choix sur ${list.length}`;
    $('mktTable').innerHTML = `<thead><tr><th>Carte</th><th>Gamme</th><th>Pont</th><th class="n">VRAM</th><th class="n">Tokens/s</th>${pref.kind === 'real' ? '<th>Confiance</th>' : ''}<th class="n">Leboncoin, une carte</th><th class="n">eBay, une carte</th><th class="n">Prix total</th><th>Source eBay</th></tr></thead><tbody>` + rows.map(({ g, n, up, link, tps, level, price }) => {
      const p = priceOf(g) || {};
      return `<tr><td>${n > 1 ? n + ' × ' : ''}${g.vendor} ${g.name}${up.parts.length ? ' + ' + (up.same ? 'processeurs' : 'carte mère') : ''}</td><td>${g.segment === 'pro' ? 'Pro' : 'Gamer'}</td><td>${n > 1 ? (link ? 'compris' : 'sans') : link ? g.bridgeName + ' (rare)' : g.bridge ? 'introuvable' : ''}</td><td class="n">${vramOf(g) * n} Go</td><td class="n">${tps ? speed(tps) : 'ne tient pas'}</td>${levelCell({ level })}${cell(p.lbc)}${cell(p.ebay)}<td class="n">${price !== null ? euro(price) : 'non trouvé'}</td><td>${p.ebay ? `${p.source}, ${p.sold ? 'ventes conclues' : 'prix demandés'}` : ''}</td></tr>`;
    }).join('') + '</tbody>';
  }
  $('mktSmall').addEventListener('toggle', drawMarket);
  $('ramTable').innerHTML = '<thead><tr><th>Kit</th><th class="n">Leboncoin</th><th class="n">eBay (ventes conclues)</th><th class="n">Prix retenu</th><th class="n">Par Go</th></tr></thead><tbody>'
    + PRICES.ram.map(k => `<tr><td>${k.type} ${k.gib} Go (${k.sticks} Go)</td><td class="n">${k.lbc ? euro(k.lbc) : 'non trouvé'}</td><td class="n">${euro(k.ebay)}</td><td class="n">${euro(k.price)}</td><td class="n">${fmt(k.price / k.gib)} €</td></tr>`).join('') + ['DDR4', 'DDR5'].map(t => { const p = PRICES.rdimm[t]; return `<tr><td>${t} serveur (RDIMM)</td><td class="n">non trouvé</td><td class="n"></td><td class="n"></td><td class="n">${fmt(p.price)} €</td></tr>`; }).join('') + '</tbody>';
  const partRow = (n, p, what) => `<tr><td>${n}</td><td>${what}</td><td class="n">${p?.lbc ? euro(p.lbc) : ''}</td><td class="n">${p?.ebay ? euro(p.ebay) : ''}</td><td class="n">${p ? euro(p.price) : 'non trouvé'}</td></tr>`;
  $('boardTable').innerHTML = '<thead><tr><th>Pièce</th><th>Caractéristiques</th><th class="n">Leboncoin</th><th class="n">eBay (prix demandés)</th><th class="n">Prix retenu</th></tr></thead><tbody>'
    + TYPES.map(b => partRow('Carte mère (estimation)', typePrice(b, PRICES), `${b.name.slice(11)}, ${b.dimms * b.cpus} emplacements, ${size(b.max)} au plus, ${b.m2} M.2 ${gens(b.m2gen)}`)).join('')
    + BOARD.CPUS.map(c => partRow(c.name, PRICES.cpus[c.name], `Processeur, ${c.cores} cœurs`)).join('')
    + PRICES.bridges.map(b => partRow(b.name, b, `${b.rare ? 'Rare' : 'Presque introuvable, jamais proposé'}. Pour ${b.cards.join(', ')}${b.need > 1 ? `. ${b.need} ponts par paire` : ''}`)).join('')
    + '</tbody>';
  $('boardPrices').textContent = 'estimations';
  $('ramPrices').textContent = ['DDR4', 'DDR5'].map(t => `32 Go ${t} : ${euro(PRICES.ramPrice(t, 32).price)}`).join(', ');

  /* Meilleur achat : chaque carte (une à quatre, ajoutées ou à la place des anciennes) et chaque lot de RAM, à partir de la configuration affichée. */
  const BUY = { add: ['Ajouter des cartes', 'var(--s1)', 'circle'], swap: ['Remplacer les cartes, revente déduite', 'var(--s2)', 'square'], ram: ['Changer la RAM ou la carte mère', 'var(--s3)', 'diamond'] };
  $('buyKeys').innerHTML = Object.values(BUY).map(([n, c, s]) => `<span>${icon(c, s)}${n}</span>`).join('');
  function buy() {
    clearTimeout(buy.t);
    if (!$('sensBox').open || $('sensCard').hidden || view !== 'calc') return;
    const budget = +$('budget').value, own = cards(S), base = speedOf(config(own, S)).tps, items = [];
    const resale = own.every(({ gpu }) => priceOf(gpu)) ? own.reduce((s, { gpu, count }) => s + priceOf(gpu).price * count, 0) : null;
    const put = (kind, name, cost, cfg, sure = true, text = '', rare = false) => { if (cost <= budget) items.push({ kind, name, cost, cfg, sure, rare, more: text }); };
    const board = boardOf(S), moves = boardMoves(), room = roomFor(moves);
    const cardsBuy = (kind, name, n, cost, gpus, ok) => {
      const up = room(n); if (!up) return;
      for (const way of bridgeWays(gpus, own)) {
        const parts = [way.text, ...up.parts].filter(Boolean);
        put(kind, name + (way.text ? ' + pont' : '') + (!up.parts.length ? '' : up.same ? ' + processeurs' : ' + carte mère'), cost + up.price + way.price,
          config(gpus, { ...S, ...up.set, bridge: way.bridge }), ok && up.sure && way.sure, parts.length ? `${name}, avec ${parts.join(', ')}` : '', !!way.text);
      }
    };
    const sure = p => !!(p.sold || p.lbc); // au moins des ventes conclues ou des annonces françaises
    for (const g of GPUS) for (let n = 1; n <= +$('buyMax').value; n++) {
      const p = priceOf(g); if (!p) continue;
      const name = (n > 1 ? n + ' × ' : '') + g.name;
      {
        const merged = own.map(c => ({ ...c })), same = merged.find(c => c.gpu === g);
        if (same) same.count += n; else merged.push({ gpu: g, count: n });
        cardsBuy('add', name, total() + n, p.price * n, merged, sure(p));
      }
      if (own.length && resale !== null) cardsBuy('swap', name, n, p.price * n - resale, [{ gpu: g, count: n }], sure(p));
    }
    for (const { b, c, up } of moves) if (ports(b, c) >= total()) put('ram', up.same ? 'Second processeur' : b.short, up.price, config(own, { ...S, ...up.set }), up.sure, (up.same ? 'Ajouter un second processeur : ' : 'Changer de carte mère : ') + up.parts.join(', '));
    for (const gib of [16, 32, 64, 128]) { const m = moreRam(S, board, gib, PRICES); if (m) put('ram', `${num(m.ram)} Go de RAM`, m.price, config(own, { ...S, ram: m.ram }), true, m.text); }
    $('buyNote').textContent = [`Prix relevés le ${PRICES.date}.`, own.length && resale === null ? 'Remplacement non proposé : le prix de revente d’une de vos cartes est inconnu.' : '',
      'Une carte mère n’est ajoutée au prix que si les ports manquent : la moins chère qui suffit, avec le ou les processeurs et la RAM qu’elle impose. Les anciennes pièces ne sont pas déduites. Une barrette par canal est supposée déjà en place. Les prix des cartes mères sont des estimations ; choisissez-en une qui a le socket de votre processeur si vous le gardez.',
      'Vérifiez la place dans le boîtier et l’alimentation. Le prix du SSD, du refroidissement et des câbles n’est pas compté.', 'Deux cartes compatibles sont essayées sans pont, puis avec, pont compris dans le prix. « Pont rare » : peu d’annonces en France. Les ponts presque introuvables (Radeon Pro VII, cartes Quadro) ne sont pas proposés.', '« Prix peu sûr » : une estimation, ou seulement quelques annonces eBay sans vente vérifiée.'].filter(Boolean).join(' ');
    // Une carte et la RAM d'abord : ce sont les calculs les plus courts, et le graphique se remplit au fur et à mesure.
    items.sort((a, b) => a.cfg.gpus.reduce((s, c) => s + c.count, 0) - b.cfg.gpus.reduce((s, c) => s + c.count, 0));
    let next = performance.now() + 700;
    const draw = (list, busy) => {
      const verb = { add: 'Ajouter ', swap: own.reduce((s, c) => s + c.count, 0) > 1 ? 'Remplacer vos cartes par ' : 'Remplacer votre carte par ', ram: '' };
      const cost = p => (p.cost < 0 ? `${euro(-p.cost)} récupérés` : euro(p.cost));
      const doubt = p => (p.rare ? ', pont rare' : '') + (p.sure ? '' : ', prix peu sûr');
      const pts = list.filter(p => p.tps > base * 1.005).map(p => ({ ...p, x: Math.max(0, p.cost), y: p.tps, color: BUY[p.kind][1], shape: BUY[p.kind][2],
        text: verb[p.kind] + (p.more || p.name), tip: `${verb[p.kind]}${p.more || p.name} : ${speed(p.tps)} tokens/s (+${fmt((p.tps / base - 1) * 100, 0)} %), ${cost(p)}${doubt(p)}` }));
      if (!pts.length && busy) { $('buySay').textContent = busy; return; }
      if (!pts.length) { $('buySay').textContent = 'Aucun achat dans ce budget n’accélère cette configuration.'; $('buy').innerHTML = $('buyTable').innerHTML = ''; return; }
      // La ligne ne garde que les paliers d'au moins 2 %, pour ne pas payer plus cher un gain invisible.
      const best = frontier(pts, 1.02), on = new Set(best), start = { x: 0, y: base }, worth = p => (p.y - base) / Math.max(1, p.x);
      const value = best.reduce((a, p) => (worth(p) > worth(a) ? p : a)), fastest = best[best.length - 1];
      for (const p of pts) { p.dim = !on.has(p); p.rank = p.dim ? 1e6 - p.y : -p.y; }
      $('buySay').innerHTML = `Meilleur rapport gain/prix : <b>${value.text}</b>, +${fmt((value.y / base - 1) * 100, 0)} % (${cost(value)}${doubt(value)}).${fastest === value ? '' : ` Le plus rapide dans ce budget : <b>${fastest.text}</b>, +${fmt((fastest.y / base - 1) * 100, 0)} % (${cost(fastest)}${doubt(fastest)}).`}${busy ? ` <span class="sub">${busy}</span>` : ''}`;
      scatter($('buy'), [...pts.filter(p => p.dim).map(p => ({ ...p, name: '' })), ...pts.filter(p => !p.dim), { ...start, color: 'var(--ink)', shape: 'circle', name: 'Actuel', rank: -Infinity, tip: `Configuration actuelle : ${speed(base)} tokens/s` }],
        { label: 'Vitesse obtenue selon le prix de l’achat', H: 360, line: [start, ...best], xTitle: 'Prix de l’achat d’occasion (€)' });
      $('buyTable').innerHTML = `<thead><tr><th>Meilleurs achats</th><th class="n">Prix</th><th class="n">Tokens/s</th><th class="n">Gain</th></tr></thead><tbody>`
        + best.map(p => `<tr class="${p === value ? 'on' : ''}"><td style="white-space:normal">${p.text}</td><td class="n">${cost(p)}${doubt(p)}</td><td class="n">${speed(p.y)}</td><td class="n">+${fmt((p.y / base - 1) * 100, 0)} %</td></tr>`).join('') + '</tbody>';
    };
    chunks(buy, items, x => ({ ...x, ...speedOf(x.cfg) }), (n, out) => { if (performance.now() > next) { draw(out, `Calcul en cours : ${n} achats sur ${items.length}.`); next = performance.now() + 700; } }, list => draw(list));
  }
  $('sensBox').addEventListener('toggle', buy); $('budget').addEventListener('change', buy); $('buyMax').addEventListener('change', buy);
  addEventListener('resize', () => { clearTimeout(scatter.t); scatter.t = setTimeout(() => { drawMarket(); buy(); }, 200); });

  /* ---- Vitesse du graphique des cartes, et moteur de référence ---- */
  function fillSpeed() {
    $('mktSpeed').value = pref.kind;
    const names = MESURES.engines(analysed, model()), el = $('engine');
    el.replaceChildren(...[['', 'Automatique'], ...names.map(n => [n, n]), ['-', 'Valeurs du calculateur, sans les mesures']].map(([v, t]) => new Option(t, v)));
    if (![...el.options].some(o => o.value === pref.engine)) pref.engine = '';
    el.value = pref.engine;
    $('engineBox').hidden = pref.kind !== 'real' || !names.length;
  }
  $('mktSpeed').addEventListener('change', () => { pref.kind = $('mktSpeed').value; savePref(); fillSpeed(); render(); });
  $('engine').addEventListener('change', () => { pref.engine = $('engine').value; savePref(); solved.clear(); render(); });

  /* ---- Vitesse réelle : les mesures ---- */
  const errors = list => { $('mesErr').replaceChildren(...list.map(t => { const p = document.createElement('p'); p.className = 'err'; p.textContent = t; return p; })); };
  function drawMeasures() {
    const n = data.mesures.length, good = analysed.filter(a => a.ok).length;
    $('mesState').textContent = `${origin === 'site' ? 'Mesures du site' : origin === 'file' ? 'Fichier importé' : 'Mesures du site ou importées, plus les vôtres'} : ${n ? `${plural(n, 'mesure')}, dont ${good} comparable${good > 1 ? 's' : ''}` : 'aucune mesure'}.`;
    $('mesBack').disabled = origin === 'site'; $('mesSave').disabled = !n;
    MESURES.fillTable(document, $('mesTable'), analysed);
  }
  function use(next, from) {
    data = next; origin = from; analysed = MESURES.analyse(data.mesures); solved.clear();
    fillSpeed(); drawMeasures(); render();
  }
  $('mesImport').addEventListener('click', () => $('mesFile').click());
  $('mesFile').addEventListener('change', async () => {
    const file = $('mesFile').files[0]; $('mesFile').value = '';
    if (!file) return;
    const res = file.size > 2e6 ? { ok: false, errors: ['Le fichier est trop gros (2 Mo au plus).'] } : MESURES.read(await file.text().catch(() => ''));
    errors(res.ok ? [] : ['Fichier refusé. Les mesures précédentes restent en place.', ...res.errors]);
    if (res.ok) use(res.data, 'file');
  });
  const siteData = () => site || MESURES.empty(data.genere_le);
  $('mesBack').addEventListener('click', () => { errors(siteError); use(siteData(), 'site'); });
  $('mesSave').addEventListener('click', () => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
    a.download = 'mesures.json'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  async function loadSite() {
    let res;
    try { const got = await fetch('mesures.json', { cache: 'no-cache' }); if (!got.ok) return; res = MESURES.read(await got.text()); } catch { return; /* fichier absent, ou page ouverte depuis le disque */ }
    if (!res.ok) { siteError = ['Le fichier mesures.json du site est invalide : il est ignoré.', ...res.errors]; errors(siteError); return; }
    site = res.data;
    if (origin === 'site') use(site, 'site');
  }

  /* ---- Connecteur : mesure le moteur de l'utilisateur avec la configuration décrite à gauche. ---- */
  opts($('cxType'), Object.entries(KINDS).map(([id, k]) => [k.name, id]));
  $('cxType').addEventListener('change', () => { $('cxUrl').value = KINDS[$('cxType').value].url; });
  $('cxUrl').value = KINDS.llamacpp.url;
  let running = null;
  $('cxRun').addEventListener('click', async () => {
    if (running) return running.abort();
    const say = t => { $('cxState').textContent = t; };
    const setup = structuredClone(S), cfg = config(cards(setup), setup), type = $('cxType').value;
    if (!cfg.gpus.length) return say('Ajoutez d’abord vos cartes graphiques à gauche : la mesure est rangée avec votre matériel.');
    const usage = $('cxUsage').value, method = $('cxDraft').value;
    running = new AbortController(); $('cxRun').textContent = 'Arrêter';
    try {
      const got = await CONNECTEUR.measure({ type, url: $('cxUrl').value, model: $('cxModel').value.trim(), key: $('cxKey').value, usage, signal: running.signal, progress: say });
      if (got.draft && method === 'aucun') throw new Error('Le moteur utilise un brouillon : choisissez lequel dans « Brouillon du moteur », puis relancez.');
      const r = solve({ ...cfg, ctx: got.ctx, text: null, mtp: { on: false } });
      const placement = $('cxPlace').value || (r.ok ? MESURES.placementOf(r) : 'vram+ram+ssd');
      const name = $('cxName').value.trim() || (type === 'openai' ? 'moteur sur mesure' : KINDS[type].name);
      const on = plug(cfg.gpus, setup), slotList = on.slots || cfg.gpus.flatMap(c => Array(c.count).fill([setup.gen, setup.lanes]));
      const measure = CONNECTEUR.toMeasure(got, { type, name, date: new Date().toISOString().slice(0, 10), model: cfg.model, usage, method, placement: placement === 'ram' ? 'vram+ram' : placement,
        cards: cfg.gpus, slots: slotList, ram: { gio: setup.ram, mts: setup.mts, canaux: setup.ch }, cpu: `${setup.cores} cœurs, ${setup.ghz} GHz`, ssd: setup.ssd * setup.ssdN });
      const next = { ...data, mesures: [...data.mesures, measure] }, check = MESURES.read(JSON.stringify(next));
      if (!check.ok) throw new Error(check.errors[0]);
      errors([]); use(check.data, 'mine');
      const last = analysed[analysed.length - 1];
      say(`Mesuré : ${speed(got.ecriture.mediane)} tokens/s.${last.ok ? ` ${fmt(last.share[1] * 100, 0)} % du maximum calculé.` : ` Non comparable : ${last.reason}`}${method !== 'aucun' && !got.draft ? ' Ce moteur ne donne pas les compteurs du brouillon.' : ''} Téléchargez mesures.json pour la garder.`);
    } catch (e) {
      say(e.name === 'AbortError' ? 'Mesure arrêtée.' : e.message);
    } finally { running = null; $('cxRun').textContent = 'Mesurer'; }
  });

  /* ---- Détection du PC ----
   * Les données viennent d'un lien que n'importe qui peut fabriquer : textContent seulement, et rien n'est appliqué sans un clic. */
  const SITE = 'https://alaneo974.github.io/calcul-vitesse-llm/', CODE = 'https://github.com/alaneo974/calcul-vitesse-llm/blob/main/';
  const SYSTEMS = { windows: ['detecter.ps1', f => `irm ${SITE}${f} | iex`, 'Ouvrez PowerShell : menu Démarrer, tapez « PowerShell », puis Entrée.'],
    linux: ['detecter.sh', f => `curl -fsSL ${SITE}${f} | sh`, 'Ouvrez un terminal.'] };
  let detected = null; // { data, choices, result } ; result : après l'application
  const detSay = (t, bad = false) => { $('detSay').textContent = t; $('detSay').className = bad ? 'err' : 'hint'; };
  const agent = navigator.userAgent, here = /Windows NT/.test(agent) ? 'windows' : /Linux|X11/.test(agent) && !/Android/.test(agent) ? 'linux' : '';
  function pickSystem(os) {
    const [file, command, where] = SYSTEMS[os];
    for (const el of document.getElementsByName('detOs')) el.checked = el.value === os;
    $('detWhere').textContent = where; $('detCmd').textContent = command(file); $('detCode').href = CODE + file; $('detCopy').textContent = 'Copier la commande';
  }
  for (const el of document.getElementsByName('detOs')) el.addEventListener('change', () => pickSystem(el.value));
  pickSystem(here || 'windows'); $('detOther').hidden = !!here;
  const openSteps = on => { $('detSteps').hidden = !on; $('detOpen').setAttribute('aria-expanded', on); };
  $('detOpen').addEventListener('click', () => openSteps($('detSteps').hidden));
  $('detCopy').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText($('detCmd').textContent); $('detCopy').textContent = 'Commande copiée'; detSay('Commande copiée.'); }
    catch { getSelection().selectAllChildren($('detCmd')); detSay('Copie impossible ici. La commande est sélectionnée : copiez-la avec Ctrl + C.'); }
  });
  /* Récapitulatif : avant l'application, ce qui sera rempli dans la configuration en cours ; après, ce qui reste à vérifier. */
  function drawDetected() {
    $('detBox').hidden = !detected; $('detOpen').hidden = !!detected;
    if (!detected) return;
    const after = detected.result, r = after || DETECTION.apply(detected.data, S, detected.choices), any = r.done.length || r.ask.length, name = P.on ? `configuration ${NAMES[P.cur]}` : 'configuration';
    const fill = (el, list) => { el.replaceChildren(...list.map(t => { const li = document.createElement('li'); li.textContent = t; return li; })); el.parentNode.hidden = !list.length; };
    if (!after) { $('detTitle').textContent = any ? 'Composants trouvés' : 'Aucun composant trouvé';
      $('detTarget').textContent = any ? `La ${name} sera remplacée. Ce qui n’a pas été trouvé garde son réglage actuel. Le modèle ne change pas.` : 'La configuration ne change pas.'; }
    $('detDoneT').textContent = after ? 'Rempli' : 'Sera rempli';
    fill($('detDone'), r.done); fill($('detMissing'), r.missing);
    $('detAsk').hidden = $('detApply').hidden = !!after || !any;
    $('detClose').textContent = after || !any ? 'Fermer' : 'Annuler';
  }
  /* Une question par carte incertaine. */
  function askCards() {
    const ask = DETECTION.apply(detected.data, S).ask;
    $('detAsk').replaceChildren(...ask.map(({ key, name: card, mem, candidates }, i) => {
      const box = document.createElement('div'), label = document.createElement('label'), el = document.createElement('select'), same = ask.filter(a => a.name === card);
      el.id = label.htmlFor = `detAsk${i}`;
      label.textContent = `Quelle est cette carte ? ${card}${mem ? `, ${num(Math.round(mem * 10) / 10)} Go` : ''}${same.length > 1 ? ` (${same.findIndex(a => a.key === key) + 1} sur ${same.length})` : ''}`;
      el.replaceChildren(new Option('Ne pas ajouter', ''), ...candidates.map(g => new Option(`${g.name} : ${g.mem} Go, ${fmt(g.bw, 0)} Go/s`, g.id)));
      el.addEventListener('change', () => { detected.choices[key] = el.value; drawDetected(); detSay(el.value ? `${byId[el.value].name} : sera ajoutée.` : 'Cette carte ne sera pas ajoutée.'); });
      box.append(label, el); return box;
    }));
  }
  function receive(text) {
    const r = DETECTION.read(text);
    if (!r.ok) { detected = null; drawDetected(); detSay(r.errors.join(' '), true); $('detCard').scrollIntoView({ block: 'nearest' }); return false; }
    detected = { data: r.data, choices: {}, result: null };
    detSay(''); openSteps(false); askCards(); drawDetected(); $('detTitle').focus({ preventScroll: true }); $('detCard').scrollIntoView();
    return true;
  }
  const readPaste = () => { if (receive($('detPaste').value)) $('detPaste').value = ''; };
  $('detRead').addEventListener('click', readPaste);
  $('detPaste').addEventListener('keydown', e => { if (e.key === 'Enter') readPaste(); });
  $('detApply').addEventListener('click', () => {
    const r = detected.result = DETECTION.apply(detected.data, S, detected.choices);
    S = P.sets[P.cur] = clean(r.set); fillForm(); render();
    $('detTitle').textContent = P.on ? `Configuration ${NAMES[P.cur]} remplie` : 'Configuration remplie';
    $('detTarget').textContent = 'Vous pouvez tout corriger dans les cadres ci-dessous.';
    detSay(''); drawDetected(); $('detTitle').focus();
  });
  $('detClose').addEventListener('click', () => {
    const undone = !detected.result && !$('detApply').hidden;
    detected = null; drawDetected(); detSay(undone ? 'Annulé. La configuration n’a pas changé.' : ''); $('detOpen').focus();
  });
  /* Lien ouvert par le programme. Le fragment est effacé aussitôt : il ne reste ni dans l'adresse ni dans l'historique. */
  function readLink() {
    const text = location.hash;
    if (!text.startsWith('#pc=')) return;
    history.replaceState(null, '', location.pathname + location.search);
    receive(text);
  }
  addEventListener('hashchange', readLink);

  /* Onglets : le modèle et le reste de la machine se règlent à gauche dans les trois. */
  const TABS = { calc: ['tabCalc', 'calcPane'], price: ['tabPrice', 'pricePane'], mes: ['tabMes', 'mesPane'] };
  function show(v) {
    view = v;
    for (const [k, [id, pane]] of Object.entries(TABS)) { $(id).setAttribute('aria-selected', k === v); $(id).tabIndex = k === v ? 0 : -1; $(pane).hidden = k !== v; }
    $('gpuSec').hidden = v === 'price'; $('cmpOn').hidden = v !== 'calc';
    try { localStorage.setItem(KEY + '-tab', v); } catch { /* stockage indisponible */ }
    render();
  }
  for (const [k, [id]] of Object.entries(TABS)) $(id).addEventListener('click', () => show(k));
  document.querySelector('.tabs').addEventListener('keydown', e => {
    const step = e.key === 'ArrowLeft' ? -1 : e.key === 'ArrowRight' ? 1 : 0;
    if (!step) return;
    const keys = Object.keys(TABS), next = keys[(keys.indexOf(view) + step + keys.length) % keys.length];
    show(next); $(TABS[next][0]).focus();
  });

  /* Sections dépliées : gardées d'une visite à l'autre. */
  const OPEN = KEY + '-open', boxes = [...document.querySelectorAll('details[id]')];
  try { const open = JSON.parse(localStorage.getItem(OPEN)) || []; for (const d of boxes) d.open = open.includes(d.id); } catch { /* stockage indisponible */ }
  for (const d of boxes) d.addEventListener('toggle', () => { try { localStorage.setItem(OPEN, JSON.stringify(boxes.filter(x => x.open).map(x => x.id))); } catch { /* stockage indisponible */ } });

  const tip = $('tip');
  for (const type of ['pointermove', 'pointerdown']) document.addEventListener(type, e => {
    const t = e.target.closest?.('[data-tip]');
    tip.style.display = t ? 'block' : 'none';
    if (t) { tip.textContent = t.dataset.tip; tip.style.left = Math.min(e.clientX + 12, innerWidth - 230) + 'px'; tip.style.top = e.clientY + 16 + 'px'; }
  });
  let first = 'calc';
  try { const t = localStorage.getItem(KEY + '-tab'); if (t in TABS) first = t; } catch { /* stockage indisponible */ }
  fillSpeed(); drawMeasures();
  show(first);
  readLink();
  loadSite();
})();
