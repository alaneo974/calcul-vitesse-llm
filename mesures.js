/* Mesures réelles : contrôle du fichier « mesures-llm » (voir MESURES.md), part du maximum atteinte, et vitesse réaliste.
 * Utilisé par la page et par Node, après gpus.js, boards.js et engine.js.
 * Le contenu d'un fichier n'est jamais fiable : ses textes ne doivent être affichés que comme du texte, jamais comme du HTML.
 */
(function (root) {
  const FORMAT = 'mesures-llm', VERSION = 1, MAX_BYTES = 2e6, MAX_COUNT = 1000, MAX_TEXT = 500, MAX_ERRORS = 8;
  const PLACEMENTS = ['vram', 'vram+ram', 'vram+ram+ssd'], USAGES = { conversation: 'chat', code: 'code', json: 'json', autre: null };
  const METHODS = ['aucun', 'mtp', 'dflash2', 'ngramme', 'mixte'];
  const LEVELS = { mesure: 'mesuré', proche: 'proche d’une mesure', estimation: 'estimation' };
  /* Valeurs supposées quand le fichier ne les donne pas : elles ne comptent presque pas pour le maximum. */
  const ASSUMED = { pcie: [4, 8], cpu: { cores: 8, ghz: 5, isa: 32 }, ssd: 3.5, ram: { gib: 64, mts: 5600, canaux: 2 } };

  /* ---- Contrôle du fichier ---- */
  const isObj = v => v !== null && typeof v === 'object' && !Array.isArray(v);
  const show = v => { const s = JSON.stringify(v) ?? String(v); return s.length > 40 ? s.slice(0, 40) + '…' : s; };
  /* Chaque règle reçoit (valeur, chemin, signaler) et signale ses erreurs. */
  const text = (v, at, err) => { if (typeof v !== 'string' || !v.trim()) err(at, 'doit être un texte non vide'); else if (v.length > MAX_TEXT) err(at, `dépasse ${MAX_TEXT} caractères`); };
  const freeText = (v, at, err) => { if (typeof v !== 'string') err(at, 'doit être un texte'); else if (v.length > MAX_TEXT) err(at, `dépasse ${MAX_TEXT} caractères`); };
  const date = (v, at, err) => { const d = typeof v === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(v) ? new Date(v + 'T00:00:00Z') : null; if (!d || isNaN(d) || d.toISOString().slice(0, 10) !== v) err(at, `doit être une date AAAA-MM-JJ (reçu ${show(v)})`); };
  const num = (min, max = 1e12, integer = false) => (v, at, err) => { if (typeof v !== 'number' || !Number.isFinite(v) || v < min || v > max || (integer && !Number.isInteger(v))) err(at, `doit être un ${integer ? 'nombre entier' : 'nombre'} entre ${min} et ${max} (reçu ${show(v)})`); };
  const oneOf = list => (v, at, err) => { if (!list.includes(v)) err(at, `doit valoir ${list.join(', ')} (reçu ${show(v)})`); };
  const orNull = rule => (v, at, err) => { if (v !== null) rule(v, at, err); };
  const list = (rule, min, max) => (v, at, err) => { if (!Array.isArray(v) || v.length < min || v.length > max) err(at, `doit être une liste de ${min} à ${max} éléments`); else v.forEach((x, i) => rule(x, `${at}[${i}]`, err)); };
  const object = (fields, optional = {}) => (v, at, err) => {
    if (!isObj(v)) return err(at, 'doit être un objet { … }');
    const here = k => (at ? at + '.' : '') + k;
    for (const k of Object.keys(v)) if (!Object.hasOwn(fields, k) && !Object.hasOwn(optional, k)) err(here(k.slice(0, 40)), 'champ inconnu');
    for (const [k, rule] of Object.entries(optional)) if (Object.hasOwn(v, k)) orNull(rule)(v[k], here(k), err);
    for (const [k, rule] of Object.entries(fields)) if (!Object.hasOwn(v, k)) err(here(k), 'champ absent (mettez null si la valeur est inconnue)'); else rule(v[k], here(k), err);
  };
  const speeds = extra => object({ mediane: num(1e-3, 1e7), bas: orNull(num(1e-3, 1e7)), haut: orNull(num(1e-3, 1e7)), essais: orNull(num(1, 1e6, true)), ...extra });
  const MEASURE = object({
    id: text, date,
    moteur: object({ nom: text, version: orNull(freeText) }),
    modele: object({ famille: text, nom: orNull(freeText), quant: text, bits: orNull(num(1, 32)), octets: orNull(num(0)) }),
    materiel: object({
      cartes: list(object({ nom: text, nombre: num(1, 16, true), pcie: orNull(list(orNull(object({ gen: orNull(num(1, 7, true)), lignes: orNull(num(1, 32, true)) })), 0, 16)) }), 0, 16),
      ram: object({ gio: orNull(num(0, 65536)), mts: orNull(num(100, 50000)), canaux: orNull(num(1, 64, true)) }),
      cpu: orNull(freeText),
      ssd: object({ go_s: orNull(num(0, 1000)) }),
    }),
    placement: oneOf(PLACEMENTS),
    contexte: num(1, 1e8, true),
    usage: oneOf(Object.keys(USAGES)),
    brouillon: object({ methode: oneOf(METHODS), proposes_par_passe: orNull(num(0, 64)), gardes_par_passe: orNull(num(0, 64)) }),
    ecriture: speeds(),
    lecture: orNull(speeds({ jetons: orNull(num(1, 1e8)) })),
    parallele: num(1, 1024, true),
    source: orNull(freeText),
  }, { partage: oneOf(['couches', 'parallele']), reflexion: (v, at, err) => { if (typeof v !== 'boolean') err(at, 'doit valoir true ou false'); } });
  const FILE = object({ format: oneOf([FORMAT]), version: oneOf([VERSION]), genere_le: date, mesures: list((v, at, err) => {
    MEASURE(v, at, err);
    if (!isObj(v)) return;
    for (const k of ['ecriture', 'lecture']) {
      const s = v[k];
      if (isObj(s) && ((typeof s.bas === 'number' && s.bas > s.mediane) || (typeof s.haut === 'number' && s.haut < s.mediane))) err(`${at}.${k}`, 'il faut bas ≤ mediane ≤ haut');
    }
    const b = v.brouillon;
    // gardes_par_passe compte aussi le token du grand modèle : entre 1 et proposes_par_passe + 1.
    if (isObj(b) && typeof b.gardes_par_passe === 'number' && typeof b.proposes_par_passe === 'number' && (b.gardes_par_passe < 1 || b.gardes_par_passe > b.proposes_par_passe + 1)) err(`${at}.brouillon`, 'gardes_par_passe compte le token du modèle : il doit être entre 1 et proposes_par_passe + 1');
  }, 0, MAX_COUNT) });

  /* Lit le texte d'un fichier : { ok: true, data } ou { ok: false, errors: [phrases] }. */
  function read(content) {
    const fail = errors => ({ ok: false, errors });
    if (typeof content !== 'string' || !content.trim()) return fail(['Le fichier est vide.']);
    if (content.length > MAX_BYTES) return fail([`Le fichier est trop gros (${MAX_BYTES / 1e6} Mo au plus).`]);
    let data;
    try { data = JSON.parse(content.replace(/^\uFEFF/, '')); } catch { return fail(['Ce n’est pas un fichier JSON lisible (virgule, guillemet ou accolade en trop ou en moins).']); }
    const errors = []; let more = 0;
    FILE(data, '', (at, what) => { if (errors.length < MAX_ERRORS) errors.push(`${at || 'Le fichier'} : ${what}.`); else more++; });
    if (!errors.length) {
      const seen = new Set();
      for (const m of data.mesures) { if (seen.has(m.id)) { errors.push(`L’identifiant ${show(m.id)} est utilisé deux fois.`); break; } seen.add(m.id); }
    }
    if (more) errors.push(`Et ${more} autre${more > 1 ? 's' : ''} erreur${more > 1 ? 's' : ''}.`);
    return errors.length ? fail(errors) : { ok: true, data };
  }

  /* ---- Maximum théorique d'une mesure ---- */
  const plain = s => String(s).toLowerCase().replace(/\b(nvidia|amd|geforce|radeon)\b/g, ' ').replace(/\s+/g, ' ').trim();
  const findGpu = name => root.GPUS.find(g => plain(g.name) === plain(name));

  /* Où sont les poids d'un résultat de solve() : la table engram et les embeddings hors VRAM ne changent pas la classe. */
  function placementOf(r) {
    const out = kind => r.best.alloc.some(a => a.dev.kind === kind && a.parts.some(p => p.id !== 'table' && p.id !== 'embd' && p.size > 1e-3));
    return !r.best.k ? 'ram' : out('ssd') ? 'vram+ram+ssd' : out('ram') ? 'vram+ram' : 'vram';
  }

  /* Analyse une mesure : { m, ok: true, … } ou { m, ok: false, reason } (« non comparable »).
   * max : le maximum « à brouillon égal », avec le même brouillon et les mêmes tokens gardés que la mesure. share = mesure / max :
   * l'efficacité du moteur. best : le maximum avec le meilleur brouillon publié pour ce texte ; max / best dit ce que vaut le brouillon. */
  function analyseOne(m, cached) {
    const no = reason => ({ m, ok: false, reason });
    const { LLM, BOARD } = root, { chance } = LLM;
    const family = LLM.MODELS.filter(x => x.family === m.modele.famille);
    if (!family.length) return no('Famille de modèle inconnue du calculateur.');
    const model = family.find(x => x.quant.toLowerCase() === m.modele.quant.toLowerCase());
    if (!model) return no('Quantification inconnue pour ce modèle.');
    if (m.modele.bits !== null && m.modele.bits !== model.bits) return no(`Bits incohérents : cette quantification est en ${model.bits} bit${model.bits > 1 ? 's' : ''}.`);
    if (m.modele.octets && Math.abs(m.modele.octets / 1e9 / model.file - 1) > 0.1) return no('La taille du fichier ne correspond pas à cette quantification.');
    if (m.parallele > 1) return no('Plusieurs requêtes à la fois : le calcul n’en compte qu’une.');
    if (m.contexte > model.maxCtx) return no('Contexte plus grand que la limite du modèle.');
    const hw = m.materiel, gpus = [], slots = [];
    if (!hw.cartes.length) return no('Aucune carte graphique indiquée.');
    for (const c of hw.cartes) {
      const gpu = findGpu(c.nom);
      if (!gpu) return no('Carte absente de la liste du calculateur (voir gpus.js).');
      gpus.push({ gpu, count: c.nombre });
      for (let i = 0; i < c.nombre; i++) slots.push([c.pcie?.[i]?.gen ?? ASSUMED.pcie[0], c.pcie?.[i]?.lignes ?? ASSUMED.pcie[1]]);
    }
    slots.sort((a, b) => 2 ** b[0] * b[1] - 2 ** a[0] * a[1]);
    const ram = hw.ram, vramOnly = m.placement === 'vram';
    if (!vramOnly && (ram.gio === null || ram.mts === null || ram.canaux === null)) return no('RAM incomplète (capacité, débit ou canaux) : le maximum dépend d’elle.');
    if (m.placement === 'vram+ram+ssd' && !hw.ssd.go_s) return no('Débit du SSD inconnu : le maximum dépend de lui.');
    const draft = m.brouillon, method = draft.methode;
    let mtp = { on: false };
    if (method !== 'aucun') {
      const head = !!model.accept.chat.mtp;
      if (method === 'mtp' && !head) return no('Ce modèle n’a pas de tête MTP.');
      if (!draft.proposes_par_passe || draft.gardes_par_passe === null) return no('Brouillon sans proposes_par_passe et gardes_par_passe.');
      const n = Math.max(1, Math.round(draft.proposes_par_passe));
      // gardes_par_passe compte le token du modèle, comme accept dans engine.js.
      const accept = chance([1 + (draft.gardes_par_passe - 1) * n / draft.proposes_par_passe, n]);
      /* ngramme : tokens recopiés du texte, sans modèle de brouillon. mixte : copie et modèle de brouillon ; faute de savoir
       * combien vient de chacun, on compte la tête MTP du modèle (ou DFlash 2) pour tous : le maximum est un peu bas. */
      mtp = { on: true, n, accept, free: method === 'ngramme', block: method === 'dflash2' || (method === 'mixte' && !head) };
    }
    const cpu = BOARD.CPUS.find(c => c.name.toLowerCase() === String(hw.cpu).toLowerCase()) || ASSUMED.cpu;
    const cfg = {
      model, ctx: m.contexte, gpus,
      ram: { gib: ram.gio ?? ASSUMED.ram.gib, mts: ram.mts ?? ASSUMED.ram.mts, channels: ram.canaux ?? ASSUMED.ram.canaux },
      ssd: { bw: m.placement === 'vram+ram' ? 0 : hw.ssd.go_s || ASSUMED.ssd, count: 1 },
      cpu: { tflops: cpu.cores * cpu.ghz * cpu.isa / 1000 },
      mtp,
      sys: { pcieGen: ASSUMED.pcie[0], pcieLanes: ASSUMED.pcie[1], slots, bridge: false, latPcie: 3, latCards: 33, latBridge: 1.5, latSsd: 50, vramReserve: 0.5, ramReserve: 4 },
    };
    const r = cached(cfg);
    if (!r.ok) return no('D’après le calcul, le modèle ne tient pas dans ce matériel.');
    const where = placementOf(r);
    if (where !== m.placement) return no(`Placement différent : la mesure dit « ${m.placement} », le calcul mettrait les poids en « ${where} ».`);
    const w = m.ecriture, share = [w.bas ?? w.mediane, w.mediane, w.haut ?? w.mediane].map(v => v / r.tps);
    if (share[1] > 1) return no('Vitesse au-dessus du maximum théorique : mesure ou configuration à vérifier.');
    // La lecture du prompt a sa propre part : celle de l'écriture ne s'applique pas à elle.
    const read = m.lecture, readCtx = read && Math.min(model.maxCtx, Math.round(read.jetons ?? m.contexte));
    const readMax = read && cached({ ...cfg, ctx: readCtx, mtp: { on: false } }).prefill?.tps;
    const readShare = readMax ? [read.bas ?? read.mediane, read.mediane, read.haut ?? read.mediane].map(v => v / readMax) : null;
    const kind = USAGES[m.usage], best = kind ? cached({ ...cfg, mtp: undefined, text: kind }).tps : null;
    return { m, ok: true, model, cfg, max: r.tps, best, share, readShare: readShare && readShare[1] <= 1 ? readShare : null, readCtx, method, mtp, text: kind,
      engine: m.moteur.nom.trim(), cards: cardKey(gpus), families: familyKey(gpus) };
  }
  /* Les mêmes configurations reviennent souvent : un calcul par configuration. Une valeur extrême ne doit pas faire planter la page. */
  function analyse(measures) {
    const done = new Map(), cached = cfg => {
      const key = JSON.stringify(cfg, (k, v) => (k === 'model' || k === 'gpu' ? v.id : v));
      if (!done.has(key)) done.set(key, root.LLM.solve(cfg));
      return done.get(key);
    };
    return measures.map(m => { try { return analyseOne(m, cached); } catch { return { m, ok: false, reason: 'Le calcul a échoué sur cette configuration.' }; } });
  }

  /* ---- Vitesse réaliste ---- */
  const cardKey = gpus => { const o = new Map(); for (const { gpu, count } of gpus) o.set(gpu.id, (o.get(gpu.id) || 0) + count); return [...o].map(([id, n]) => `${n}×${id}`).sort().join(' '); };
  const familyKey = gpus => [...new Set(gpus.map(c => c.gpu.family))].sort().join(' ');
  const median = v => { const s = [...v].sort((a, b) => a - b), i = s.length >> 1; return s.length % 2 ? s[i] : (s[i - 1] + s[i]) / 2; };
  const within = (a, b, k) => a <= b * k && b <= a * k;
  const count = n => `${n} mesure${n > 1 ? 's' : ''}`;

  /* Moteurs qui ont des mesures comparables, le plus mesuré d'abord (pour ce modèle, puis en tout). */
  function engines(analysed, model) {
    const n = new Map();
    for (const a of analysed) if (a.ok) n.set(a.engine, (n.get(a.engine) || 0) + (a.model.family === model?.family ? 1e6 : 1));
    return [...n].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).map(x => x[0]);
  }

  /* Part selon le contexte : les mesures de contextes voisins forment un palier ; entre deux paliers, on suit le logarithme
   * du contexte ; au-delà du premier et du dernier, la part reste la leur. points : [contexte, [basse, médiane, haute]]. */
  function atContext(points, ctx) {
    const levels = [];
    for (const p of [...points].sort((a, b) => a[0] - b[0])) {
      const last = levels[levels.length - 1];
      if (last && p[0] <= last.first * 1.3) last.list.push(p); else levels.push({ first: p[0], list: [p] });
    }
    const at = levels.map(l => ({ x: l.list.reduce((s, p) => s + Math.log(p[0]), 0) / l.list.length,
      share: [Math.min(...l.list.map(p => p[1][0])), median(l.list.map(p => p[1][1])), Math.max(...l.list.map(p => p[1][2]))] }));
    const x = Math.log(ctx), after = at.findIndex(l => l.x >= x);
    if (after === 0) return at[0].share;
    if (after < 0) return at[at.length - 1].share;
    const a = at[after - 1], b = at[after], f = (x - a.x) / (b.x - a.x);
    return a.share.map((v, i) => v + f * (b.share[i] - v));
  }
  const widen = ([lo, mid, hi], margin) => [Math.min(lo, mid * (1 - margin)), Math.min(1, mid), Math.min(1, Math.max(hi, mid * (1 + margin)))];

  /* analysed : résultat d'analyse(). cfg : configuration affichée (avec cfg.text). r : solve(cfg).
   * opts.engine : moteur choisi (sinon celui qui a le plus de mesures de ce modèle). Les parts de deux moteurs ne sont jamais mélangées.
   * Renvoie { speed: [basse, haute], mid, share, level, basis, engine, read } ; null si le modèle ne tient pas.
   * Ordre : même configuration mesurée, même modèle sur un autre matériel, modèle proche, fourchette générale.
   * Sans mesure importée, speed est exactement celle de LLM.realistic(). */
  function estimate(analysed, cfg, r, textKind, opts = {}) {
    if (!r.ok) return null;
    const { LLM } = root, { solve, realistic } = LLM, model = cfg.model;
    const all = engines(analysed, model), engine = all.includes(opts.engine) ? opts.engine : all[0] ?? null;
    const where = placementOf(r), cards = cardKey(cfg.gpus), families = familyKey(cfg.gpus), ctx = cfg.ctx;
    const usable = analysed.filter(a => a.ok && a.engine === engine && a.m.placement === where);
    // Deux méthodes mesurées : on prend, parmi celles du même texte si possible, celle qui écrit le plus vite ici.
    const pick = set => {
      const same = set.filter(a => a.method === 'aucun' || a.text === textKind), from = same.length ? same : set;
      return Object.values(Object.groupBy(from, a => a.method)).map(used => {
        const drafted = used[0].method !== 'aucun';
        let mtp = { on: false };
        if (drafted) {
          // Maximum « à brouillon égal » : tokens proposés et gardés des mesures. Sans mesure de ce texte, le taux publié pour lui.
          const n = Math.round(median(used.map(a => a.mtp.n))), published = !same.length && model.accept[textKind]?.[used[0].mtp.block ? 'block' : 'mtp'];
          mtp = { ...used[0].mtp, n, accept: published ? LLM.chance(published) : median(used.map(a => a.mtp.accept)) };
        }
        const ref = solve({ ...cfg, text: null, mtp }).tps, share = atContext(used.map(a => [a.cfg.ctx, a.share]), ctx);
        return { used, ref, share, sameText: !!same.length, near: used.some(a => within(a.cfg.ctx, ctx, 2)) };
      }).sort((a, b) => b.share[1] * b.ref - a.share[1] * a.ref)[0];
    };
    const answer = (ref, share, level, basis, used = []) => {
      const withRead = used.filter(a => a.readShare), read = withRead.length ? widen(atContext(withRead.map(a => [a.readCtx, a.readShare]), ctx), 0.1) : null;
      return { speed: [share[0] * ref, share[2] * ref], mid: share[1] * ref, share: [share[0], share[2]], level, basis, engine: used.length ? engine : null,
        read: read && r.prefill ? { share: [read[0], read[2]], speed: [read[0] * r.prefill.tps, read[2] * r.prefill.tps] } : null };
    };

    // 1. Même configuration : modèle, quantification, cartes, placement, RAM et SSD s'ils servent. La part suit le contexte.
    const exact = usable.filter(a => a.model.id === model.id && a.cards === cards
      && (where === 'vram' || (within(a.cfg.ram.gib, cfg.ram.gib, 1.05) && a.cfg.ram.mts === cfg.ram.mts && a.cfg.ram.channels === cfg.ram.channels))
      && (where !== 'vram+ram+ssd' || within(a.cfg.ssd.bw, cfg.ssd.bw * cfg.ssd.count, 1.1)));
    if (exact.length) {
      const g = pick(exact), level = g.sameText && g.near ? 'mesure' : 'proche';
      return answer(g.ref, widen(g.share, level === 'mesure' ? 0.05 : 0.1), level,
        `${count(g.used.length)} de cette configuration avec ${engine}${g.sameText ? '' : ', sur un autre type de texte'}${g.near ? '' : ', à un autre contexte'}.`, g.used);
    }

    // 2. Même modèle (mêmes bits) sur un autre matériel.
    const family = usable.filter(a => a.model.family === model.family && a.model.bits === model.bits);
    if (family.length) {
      const g = pick(family), near = g.used.some(a => a.families === families);
      return answer(g.ref, widen(g.share, near ? 0.1 : 0.2), near ? 'proche' : 'estimation',
        `${count(g.used.length)} de ce modèle avec ${engine}, sur ${near ? 'des cartes de la même génération' : 'un autre matériel'}.`, g.used);
    }

    // 3. Modèle proche (avec ou sans experts), seulement si le calculateur ne connaît rien de celui-ci.
    const built = realistic(model, r, textKind);
    if (!built.measured) {
      const close = usable.filter(a => !a.model.expertsSize === !model.expertsSize);
      if (close.length) {
        const g = pick(close);
        return answer(g.ref, widen(g.share, 0.25), 'estimation', `${count(g.used.length)} de modèles proches avec ${engine}.`, g.used);
      }
    }

    // 4. Valeurs intégrées au calculateur, comme sans fichier de mesures.
    const drafted = !!r.draft, of = list => list.filter(p => (p[0] === null) !== drafted);
    const points = built.measured ? of(model.shares || []).filter(p => p[0] === (drafted ? textKind : null)) : [];
    const own = of(model.shares || []), everything = of(LLM.MODELS.flatMap(x => x.shares || []));
    const center = Math.min(built.share[1], Math.max(built.share[0], median((points.length ? points : own.length ? own : everything).map(p => p[1]))));
    const near = built.measured && points.some(p => root.GPUS.find(g => g.name === p[2]).family === families);
    return answer(r.tps, [built.share[0], center, built.share[1]], near ? 'proche' : 'estimation',
      built.measured ? `mesures de ce modèle déjà connues du calculateur${near ? '' : ', faites sur d’autres cartes'}.` : 'aucune mesure pour ce cas : la fourchette couvre toutes les mesures connues.');
  }

  /* ---- Tableau des mesures ---- */
  const fmt = (v, d = 1) => v.toLocaleString('fr-FR', { minimumFractionDigits: d, maximumFractionDigits: d });
  const pct = v => `${fmt(v * 100, 0)} %`;
  const HEAD = ['Moteur', 'Modèle', 'Matériel', 'Contexte, brouillon', 'Écriture (tokens/s)', 'Maximum à brouillon égal', 'Part du moteur', 'Valeur du brouillon', 'Lecture : part du maximum'];
  /* Une ligne de textes par mesure. */
  function rowOf(a) {
    const m = a.m, w = m.ecriture, cards = m.materiel.cartes.map(c => `${c.nombre > 1 ? c.nombre + ' × ' : ''}${c.nom}`).join(', ') || 'Aucune carte';
    const extra = [m.partage && `partage : ${m.partage}`, m.reflexion === true && 'avec réflexion', m.reflexion === false && 'sans réflexion'].filter(Boolean).join(', ');
    return [
      `${m.moteur.nom}${m.moteur.version ? ' ' + m.moteur.version : ''}\n${m.date}`,
      `${m.modele.nom || m.modele.famille}\n${m.modele.quant}`,
      `${cards}\n${m.placement}${extra ? '\n' + extra : ''}`,
      `${fmt(m.contexte, 0)} tokens, ${m.usage}\n${m.brouillon.methode}`,
      `${fmt(w.mediane)}${w.bas !== null && w.haut !== null ? `\n${fmt(w.bas)} à ${fmt(w.haut)}` : ''}`,
      a.ok ? fmt(a.max) : '',
      a.ok ? pct(a.share[1]) : `non comparable : ${a.reason}`,
      a.ok && a.method !== 'aucun' && a.best ? `${pct(a.max / a.best)} du meilleur calculé` : '',
      a.ok && a.readShare ? pct(a.readShare[1]) : '',
    ];
  }
  /* Construit le tableau sans jamais interpréter de HTML : tout passe par textContent. */
  function fillTable(doc, table, analysed) {
    const line = (cells, tag) => {
      const tr = doc.createElement('tr');
      for (const cell of cells) { const el = doc.createElement(tag); el.textContent = cell; tr.append(el); }
      return tr;
    };
    const head = doc.createElement('thead'), body = doc.createElement('tbody');
    head.append(line(HEAD, 'th'));
    for (const a of analysed) body.append(line(rowOf(a), 'td'));
    table.replaceChildren(...(analysed.length ? [head, body] : []));
  }

  const empty = today => ({ format: FORMAT, version: VERSION, genere_le: today, mesures: [] });

  root.MESURES = { FORMAT, VERSION, LEVELS, ASSUMED, read, analyse, estimate, engines, atContext, placementOf, fillTable, rowOf, empty, plain };
})(globalThis);
