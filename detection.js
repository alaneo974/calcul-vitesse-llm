/* Détection : lit le résultat de detecter.ps1 (Windows) ou detecter.sh (Linux) et en tire la configuration du formulaire.
 * Le résultat arrive par le lien de la page (#pc=…) ou collé à la main. N'importe qui peut fabriquer un tel lien :
 * tout est vérifié, et ces textes ne doivent jamais être mis dans du HTML (textContent seulement).
 *
 * Format, version 1 (JSON en UTF-8, puis base64url). Inconnu = null. Mémoires en Gio, fréquence en GHz, débit en MT/s.
 *   { v: 1, laptop,
 *     gpus: [{ n, name, mem, gen, lanes }],   gen, lanes : liaison PCIe maximale de la carte à sa place
 *     cpu: { name, cores, ghz, sockets, isa },   cores : total ; isa : opérations FP32 par cycle (16 AVX, 32 AVX2, 64 AVX-512, 1024 AMX)
 *     ram: { gib, mts, type, sticks, slots, max, server },
 *     ssds: [{ n, bus, gen, lanes }] }   bus : 'nvme' ou 'sata'
 */
(function (root) {
  const MAX_TEXT = 8192;
  const number = (min, max) => v => typeof v === 'number' && v >= min && v <= max, integer = (min, max) => v => Number.isInteger(v) && v >= min && v <= max;
  const bool = v => typeof v === 'boolean', among = (...l) => v => l.includes(v);
  // Ni balise, ni caractère de contrôle, ni caractère invisible ou qui retourne le texte.
  const text = v => typeof v === 'string' && v.trim() !== '' && v.length <= 120 && !/[<>\p{C}\u2028\u2029]/u.test(v);
  const LINK = { gen: integer(1, 7), lanes: integer(1, 32) };
  const SHAPE = {
    laptop: bool,
    gpus: [16, { n: integer(1, 16), name: text, mem: number(0, 1024), ...LINK }],
    cpu: { name: text, cores: integer(1, 1024), ghz: number(0.1, 10), sockets: integer(1, 8), isa: among(16, 32, 64, 1024) },
    ram: { gib: number(0.5, 16384), mts: integer(100, 20000), type: v => typeof v === 'string' && /^(LP)?DDR[2-6]?X?$/.test(v), sticks: integer(1, 128), slots: integer(1, 128), max: number(1, 65536), server: bool },
    ssds: [32, { n: integer(1, 32), bus: among('nvme', 'sata'), ...LINK }],
  };
  const plain = v => typeof v === 'object' && v !== null && !Array.isArray(v);
  /* Recopie seulement les champs connus et valides. Les autres champs sont laissés de côté. */
  function copy(v, rule, path, errors) {
    if (v === undefined || v === null) return null;
    const bad = () => { errors.push(`Valeur refusée : ${path}.`); return null; };
    if (typeof rule === 'function') return rule(v) ? v : bad();
    if (Array.isArray(rule)) return Array.isArray(v) && v.length <= rule[0] ? v.map((x, i) => (plain(x) ? copy(x, rule[1], `${path} ${i + 1}`, errors) : bad())) : bad();
    return plain(v) ? Object.fromEntries(Object.keys(rule).map(k => [k, copy(Object.hasOwn(v, k) ? v[k] : null, rule[k], path ? `${path}, ${k}` : k, errors)])) : bad();
  }

  /* Accepte le fragment (#pc=…), le lien entier ou le JSON. Renvoie { ok: true, data } ou { ok: false, errors }. */
  function read(input) {
    const fail = (...errors) => ({ ok: false, errors });
    if (typeof input !== 'string' || !input.trim()) return fail('Rien à lire.');
    if (input.length > MAX_TEXT) return fail('Texte trop long.');
    let json = input.replace(/[\r\n]+/g, '').trim(), d; // un terminal peut couper les lignes
    if (!json.startsWith('{')) {
      const code = json.replace(/\s+/g, '').match(/(?:^|[#&])pc=([A-Za-z0-9_-]+)=*$/)?.[1];
      if (!code) return fail('Ce texte ne vient pas du programme de détection.');
      try { json = new TextDecoder('utf-8', { fatal: true }).decode(Uint8Array.from(atob(code.replace(/-/g, '+').replace(/_/g, '/')), c => c.charCodeAt(0))); } catch { return fail('Lien abîmé ou incomplet. Copiez-le en entier.'); }
    }
    try { d = JSON.parse(json); } catch { return fail('Texte abîmé ou incomplet. Copiez-le en entier.'); }
    if (!plain(d)) return fail('Ce texte ne vient pas du programme de détection.');
    if (d.v !== 1) return fail('Version inconnue. Rechargez la page, puis relancez le programme.');
    const errors = [], data = { v: 1, ...copy(d, SHAPE, '', errors) };
    for (const [i, g] of (data.gpus || []).entries()) if (g && !g.name) errors.push(`Carte graphique ${i + 1} sans nom.`);
    if (errors.length) return fail(...errors.slice(0, 5));
    for (const x of [...data.gpus || [], ...data.ssds || []]) x.n ??= 1;
    return { ok: true, data };
  }

  /* Nom réduit à l'essentiel : « NVIDIA GeForce RTX 3080 12GB » et « RTX 3080 12 Go » donnent « rtx 3080 ». */
  const normal = name => name.toLowerCase().replace(/\((r|tm|c)\)|[®™©]/g, ' ').replace(/\b\d+ ?(gb|go)\b/g, ' ').replace(/\blite hash rate\b|\blhr\b|\brev\.? ?\w+/g, ' ')
    .replace(/\b(nvidia|corporation|amd|ati|geforce|radeon|generation|workstation|edition|series|gpu)\b/g, ' ').replace(/\b(\d{4})(xtx|xt|gre|ti|super)\b/g, '$1 $2').replace(/[^a-z0-9]+/g, ' ').trim();
  const sizeIn = name => +(name.match(/\b(\d+) ?(?:gb|go)\b/i)?.[1] || 0) || null;
  let index; // [carte, nom complet, nom sans la précision entre parenthèses]
  const entries = () => (index ??= root.GPUS.map(g => [g, normal(g.name), normal(g.name.replace(/\(.*?\)/g, ''))]));
  const close = (mem, gpu) => mem >= gpu.mem * 0.88 && mem <= gpu.mem * 1.05; // le pilote et l'ECC gardent un peu de mémoire
  // Puces intégrées au processeur : noms de Windows et de Linux, et noms de code AMD donnés par lspci.
  const INTEGRATED = /\buhd\b|\biris\b|\bhd graphics\b|\bintel\b(?!.*\barc\b.*\b[ab]\d)|radeon(?!.*\brx \d{4}).*\bgraphics\b|\bvega (\d|1[01])\b|\bvega (mobile )?series|radeon(\(tm\)| )*\d{3}m\b|\b(raven|picasso|renoir|lucienne|cezanne|barcelo|rembrandt|mendocino|raphael|phoenix\d?|hawk point\d?|strix|krackan|granite ridge)\b/i;
  const family = /^(rx|rtx|gtx|gt|quadro|titan|r[579]|pro|ai|vega|vii)$/;

  /* Les modèles cités par un nom. lspci en donne parfois plusieurs : « Navi 21 [Radeon RX 6800/6800 XT / 6900 XT] ». */
  function models(name) {
    const parts = name.split('/').map(t => ({ key: normal(t), size: sizeIn(t) })).filter(p => p.key), first = parts[0]?.key.split(' ') || [];
    const at = first.findIndex(w => /\d/.test(w) && !/^r[579]$/.test(w)), prefix = first.slice(0, at < 0 ? 1 : at).join(' ');
    return parts.map((p, i) => (i && prefix && !family.test(p.key.split(' ')[0]) ? { ...p, key: `${prefix} ${p.key}` } : p));
  }

  /* Retrouve une carte détectée dans la liste. mem : Gio, ou null. laptop : PC portable (true), de bureau (false) ou inconnu.
   * Renvoie { gpu, candidates, why }. gpu : la carte, seulement si elle est certaine.
   * why : 'integree', 'portable', 'inconnue' (pas dans la liste), 'plusieurs' (le nom ne suffit pas), 'memoire' (le nom existe, pas avec cette mémoire). */
  function match(name, mem = null, laptop = null) {
    const no = (why, candidates = []) => ({ gpu: null, candidates, why });
    const inner = String(name).match(/\[([^[\]]+)\][^[\]]*$/)?.[1] || String(name), whole = normal(inner), exact = entries().some(([, full]) => full === whole);
    if (INTEGRATED.test(name)) return no('integree');
    // « Max-Q » désigne un portable, sauf pour une carte de bureau de la liste qui porte ce nom.
    if (!exact && /laptop|notebook|mobile|max-?q/i.test(name)) return no('portable');
    const wide = /\bseries\b/i.test(inner) || whole === 'rx vega', isMobile = p => /\b\d{4}m\b/.test(p.key);
    const all = models(inner), list = laptop === false && !all.every(isMobile) ? all.filter(p => !isMobile(p)) : all;
    const found = list.map(p => entries().filter(([, full, base]) => full === p.key || base === p.key || (wide && full.startsWith(p.key + ' '))).map(([gpu]) => ({ gpu, size: p.size })));
    const hits = found.flat();
    if (!hits.length) return no(list.some(isMobile) ? 'portable' : 'inconnue');
    const unique = l => [...new Set(l.map(h => h.gpu))], good = unique(hits.filter(h => (!mem || close(mem, h.gpu)) && (!h.size || h.size === h.gpu.mem)));
    if (!good.length) return no('memoire', unique(hits));
    if (good.length > 1 || found.some(l => !l.length)) return no('plusieurs', good);
    // Les portables de l'époque PCIe 3.0 (RTX 20) portent le même nom que les cartes de bureau.
    if (laptop && good[0].gen < 4) return no('portable');
    return { gpu: good[0], candidates: good, why: null };
  }

  /* Ce que le nom du processeur dit de la carte mère : canaux, génération de RAM, barrettes serveur (null : les deux existent). */
  const PLATFORMS = [
    [/threadripper pro [35]\d{3}/, 8, 'DDR4', null], [/threadripper pro/, 8, 'DDR5', true], [/threadripper [123]\d{3}/, 4, 'DDR4', false], [/threadripper/, 4, 'DDR5', true],
    [/epyc 4/, 2, 'DDR5', false], [/epyc 7/, 8, 'DDR4', true], [/epyc 8/, 6, 'DDR5', true], [/epyc 9/, 12, 'DDR5', true],
    [/xeon.* e5-[124]6\d\d\w* v[34]/, 4, 'DDR4', null], [/xeon.* e5-[124]6/, 4, 'DDR3', null], [/xeon.* (e3-|e-2)/, 2, null, false],
    [/xeon.* w-2[12]/, 4, 'DDR4', null], [/xeon.* w-32/, 6, 'DDR4', null], [/xeon.* w-33/, 8, 'DDR4', null], [/xeon.* w[3579]-2/, 4, 'DDR5', true], [/xeon.* w[3579]-3/, 8, 'DDR5', true],
    [/xeon.* (bronze|silver|gold|platinum) \d[12]\d\d/, 6, 'DDR4', true], [/xeon.* (silver|gold|platinum) \d3\d\d(?!h)/, 8, 'DDR4', true], [/xeon.* (bronze|silver|gold|platinum) \d[45]\d\d/, 8, 'DDR5', true],
    [/core.* i[79]-(5[89]\d0[kx]|6[89]\d\d[kx]|7[89]\d\dx|9[89]\d\dx|109\d\dx)/, 4, 'DDR4', false], [/ryzen ai max/, 4, 'DDR5', false],
    [/ryzen [3579] (pro )?[1-5]\d{3}(x|xt|x3d|g|ge|e|f|gt)?\b/, 2, 'DDR4', false], [/ryzen [3579] (pro )?[7-9]\d{3}(x|xt|x3d|g|ge|e|f)?\b/, 2, 'DDR5', false],
    [/core ultra|ryzen|core.* i[3579]-|pentium|celeron/, 2, null, false]];
  function platform(cpu) {
    const name = (cpu || '').toLowerCase().replace(/\((r|tm)\)/g, '').replace(/\s+/g, ' '), p = PLATFORMS.find(([re]) => re.test(name));
    return p ? { ch: p[1], ram: p[2], reg: p[3] } : {};
  }
  const SIZES = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 112, 128, 144, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640, 768, 896, 1024, 1152, 1280, 1536, 1792, 2048, 2304, 2560, 3072, 4096, 6144, 8192];
  /* Le système voit un peu moins que la RAM installée : 31,2 Gio pour 32. */
  const installed = gib => (gib % 4 === 0 ? gib : SIZES.find(v => gib <= v * 1.02) || Math.round(gib));
  const CHANNELS = [1, 2, 4, 6, 8, 12, 16, 24], SSD_BW = { 3: 3.5, 4: 7.4, 5: 14.9 }, fmt = v => v.toLocaleString('fr-FR', { maximumFractionDigits: 1 });
  const WHY = { portable: 'carte de PC portable, absente de la liste. Elle n’est pas comptée.', inconnue: 'absente de la liste. Elle n’est pas comptée.' };

  /* Configuration S complétée par ce qui a été détecté. Renvoie { set, done, missing, ask } ; S n'est pas modifié.
   * ask : les cartes incertaines, une entrée par carte : { key, name, mem, candidates }. choices : { [key]: id de la carte choisie }. Sans choix, la carte n'est pas ajoutée. */
  function apply(data, S, choices = {}) {
    const B = root.BOARD, O = B.OPTIONS, { plural } = B, s = structuredClone(S), done = [], missing = [], ask = [];
    const up = (k, v) => O[k].find(x => x >= v) ?? O[k].at(-1), down = (l, v) => l.filter(x => x <= v).sort((a, b) => b - a)[0] ?? Math.min(...l);

    // Processeur
    const c = data.cpu, p = platform(c?.name), known = c?.name && B.CPUS.find(x => new RegExp(`\\b${x.name}\\b`, 'i').test(c.name.replace(/\((r|tm)\)/gi, '').replace(/Xeon CPU/i, 'Xeon')));
    if (c) {
      const isa = c.isa ?? known?.isa, got = [];
      if (c.sockets) { s.bSock = s.cpus = Math.min(2, c.sockets); if (c.sockets > 2) missing.push(`${c.sockets} processeurs trouvés : la page en compte 2 au plus.`); } else missing.push('Nombre de processeurs : non trouvé.');
      if (c.cores) { s.cores = Math.min(384, Math.round(c.cores * Math.min(1, 2 / (c.sockets || 1)))); got.push(plural(s.cores, 'cœur')); } else missing.push('Cœurs du processeur : non trouvés.');
      if (c.ghz) { s.ghz = Math.min(7, Math.max(0.5, Math.round(c.ghz * 10) / 10)); got.push(`${fmt(s.ghz)} GHz`); } else missing.push('Fréquence du processeur : non trouvée.');
      if (isa) { s.isa = isa; got.push({ 16: 'AVX', 32: 'AVX2', 64: 'AVX-512', 1024: 'AMX' }[isa]); } else missing.push('Instructions du processeur (AVX2, AVX-512…) : non trouvées.');
      if (c.name || got.length) done.push(`Processeur : ${[(s.cpus > 1 && c.sockets ? `${s.cpus} × ` : '') + (c.name || 'nom inconnu'), ...got].join(', ')}.`);
    } else missing.push('Processeur : non trouvé.');

    // RAM
    const r = { ...data.ram }, low = /^LP/.test(r.type || ''), type = r.type?.replace(/^LP|X$/g, '') ?? (r.mts ? B.genOf(r.mts) : p.ram), got = [];
    if (r.slots < r.sticks) r.slots = null; // fiche de la carte mère fausse
    const lack = t => { if (data.ram) missing.push(t); };
    if (!data.ram) missing.push('RAM et emplacements de RAM : non trouvés.');
    if (r.gib) { s.ram = Math.min(8192, installed(r.gib)); got.push(`${fmt(s.ram)} Go`); } else lack('Quantité de RAM : non trouvée.');
    if (type) {
      s.bRam = type === 'DDR5' ? 'DDR5' : 'DDR4';
      if (r.type || r.mts) got.push(r.type || type); else missing.push(`Génération de RAM : ${type}, d’après le processeur.`);
      if (!['DDR4', 'DDR5'].includes(type)) missing.push(`RAM ${type} : la page ne connaît que la DDR4 et la DDR5. Calcul fait avec la DDR4.`);
    } else lack('Génération de RAM : non trouvée.');
    if (r.mts) {
      // La page ne règle pas la DDR4 sous 2 133 MT/s, ni la DDR5 sous 4 800.
      const [min, max] = s.bRam === 'DDR5' ? [4800, 20000] : [2133, 4799];
      s.mts = Math.min(max, Math.max(min, r.mts));
      if (s.mts === r.mts) got.push(`${r.mts} MT/s`); else missing.push(`Débit de la RAM : ${r.mts} MT/s lus, ${s.mts} retenus (limite de la page en ${s.bRam}).`);
    } else lack('Débit de la RAM (MT/s) : non trouvé.');
    if (r.sticks && !low) got.push(plural(r.sticks, 'barrette'));
    if (got.length) done.push(`RAM : ${got.join(', ')}.`);
    const reg = r.server ?? p.reg ?? null;
    if (reg !== null) s.bReg = reg; else lack('Type de barrettes (PC ou serveur) : non trouvé.');
    if (p.ch) s.bCh = p.ch;
    // Une barrette par canal au plus. Les puces LPDDR soudées ne se comptent pas ainsi.
    const sticks = low ? 0 : r.sticks || 0, lines = s.bCh * s.bSock;
    if (data.ram || p.ch) { s.ch = down(CHANNELS, Math.min(lines, sticks || lines));
      missing.push(`Canaux de RAM : ${s.ch}, ${p.ch ? 'd’après le processeur' : 'd’après votre réglage'}${sticks ? ' et le nombre de barrettes' : ''}. À vérifier.`); }
    s.bDimms = up('bDimms', Math.max(r.slots || s.bDimms, sticks));
    if (r.slots) { done.push(`Emplacements de RAM : ${r.slots}.`); if (s.bDimms !== r.slots) missing.push(`Emplacements de RAM : ${r.slots} trouvés, ${s.bDimms} retenus (choix le plus proche).`); } else lack('Emplacements de RAM : non trouvés.');
    s.bMax = up('bMax', Math.max(r.max || s.bMax, s.ram)); // jamais moins que la RAM en place
    if (r.max && r.max >= s.ram) done.push(`RAM maximale : ${fmt(r.max)} Go, d’après la carte mère.`); else lack('RAM maximale de la carte mère : non trouvée.');

    // Cartes graphiques
    if (data.gpus) {
      // Une carte incertaine compte pour elle seule : deux cartes au même nom peuvent être deux modèles.
      const cards = data.gpus.flatMap((g, i) => { const m = { ...g, ...match(g.name, g.mem, data.laptop) };
        return m.gpu || !m.candidates.length ? [m] : Array.from({ length: g.n }, (_, k) => { const key = `${i}.${k}`; ask.push({ key, name: g.name, mem: g.mem, candidates: m.candidates });
          return { ...m, n: 1, gpu: m.candidates.find(c => c.id === choices[key]) || null }; }); }).filter(g => g.why !== 'integree'), speed = g => 2 ** (g.gen || 0) * (g.lanes || 0), count = new Map();
      for (const g of cards.sort((a, b) => speed(b) - speed(a))) {
        if (g.gpu) { count.set(g.gpu, (count.get(g.gpu) || 0) + g.n); continue; }
        const names = g.candidates.map(x => x.name).join(', ');
        missing.push(`${g.n > 1 ? `${g.n} × ` : ''}${g.name} : ${WHY[g.why] || (g.why === 'memoire' ? `mémoire inattendue${g.mem ? ` (${fmt(g.mem)} Go)` : ''}. Carte la plus proche : ${names}.` : `le nom ne suffit pas. Cartes possibles : ${names}.`) + ' Elle n’est pas comptée.'}`);
      }
      const most = O.bPorts.at(-1); let left = most;
      s.gpus = [...count].map(([g, n]) => { const k = Math.min(left, Math.ceil(n / g.chips)); left -= k; return [g.id, k]; }).filter(([, n]) => n); // chips : le système voit chaque puce
      const total = [...count].reduce((t, [g, n]) => t + Math.ceil(n / g.chips), cards.reduce((t, g) => t + (g.gpu ? 0 : g.n), 0));
      if (s.gpus.length) done.push(`Cartes graphiques : ${s.gpus.map(([id, n]) => `${n} × ${root.GPUS.find(g => g.id === id).name}`).join(', ')}.`); else if (!cards.length) done.push('Aucune carte graphique dédiée.'); else missing.push('Aucune carte graphique retenue : la configuration n’en aura pas.');
      if (total > most) missing.push(`${total} cartes graphiques trouvées : la page en compte ${most} au plus.`);
      s.bPorts = Math.min(most, Math.max(s.bPorts, total));
      // Liaison de chaque carte. La page n'a qu'une génération pour tous les ports : un port plus lent devient un port avec moins de lignes.
      const links = cards.filter(g => g.gen && g.lanes), ports = links.flatMap(g => Array(g.n).fill(g));
      if (links.length) {
        const best = ports[0]; s.gen = Math.min(5, Math.max(3, best.gen));
        s.lanes = down(O.lanes, Math.min(16, speed(best) / 2 ** s.gen));
        if (ports.length > 1) {
          const held = g => (g.gpu && g.gen >= g.gpu.gen && g.gen <= s.gen ? g.lanes : speed(g) / 2 ** s.gen); // carte plus ancienne que le port : ses lignes suffisent
          s.lanes2 = down(O.lanes2, Math.min(16, ...ports.slice(1).map(held))); s.split = false; // lignes déjà lues avec toutes les cartes en place
        }
        if (speed(best) < 2 ** s.gen * 4) missing.push(`Premier port : PCIe ${s.gen}.0 x${s.lanes} retenu, le minimum de la page. Il est plus lent en réalité.`);
        done.push(`Liaison PCIe : ${ports.slice(0, most).map(g => `${g.gen}.0 x${g.lanes}`).join(', ')}.`);
      }
      const bridged = s.gpus.some(([id, n]) => n > 1 && root.GPUS.find(g => g.id === id).bridge);
      if (bridged) missing.push('Pont entre les cartes (NVLink ou Infinity Fabric) : à cocher si vous en avez un.');
      missing.push(links.length ? 'Ports PCIe libres de la carte mère : non trouvés. Seuls les ports occupés sont lus.' : 'Ports PCIe de la carte mère : non trouvés.');
    } else missing.push('Cartes graphiques : non trouvées.', 'Ports PCIe de la carte mère : non trouvés.');

    // SSD : un seul compte, sauf en RAID 0, que le programme ne lit pas.
    if (data.ssds) {
      const rate = d => (d.bus === 'sata' ? 0.55 : d.gen && d.lanes ? [5, 4, 3].filter(g => 2 ** d.gen * d.lanes >= 2 ** g * 4).map(g => SSD_BW[g])[0] ?? 0.55 : d.bus === 'nvme' ? 0.6 : 0.1);
      const all = [...data.ssds].sort((a, b) => rate(b) - rate(a)), best = all[0], n = all.reduce((t, d) => t + d.n, 0), nvme = all.filter(d => d.bus === 'nvme').reduce((t, d) => t + d.n, 0);
      s.ssdN = 1; s.bM2 = Math.min(4, Math.max(s.bM2, nvme));
      if (!best) { s.ssd = 0; done.push('Aucun SSD.'); }
      else if (best.bus && rate(best) !== 0.6) {
        s.ssd = rate(best); const gen = [3, 4, 5].find(g => SSD_BW[g] === s.ssd); if (gen) s.m2gen = Math.max(s.m2gen, gen);
        done.push(`SSD : ${best.bus === 'sata' ? 'SATA' : `NVMe, PCIe ${best.gen}.0 x${best.lanes}`}.`);
      } else { if (best.bus) s.ssd = Math.max(3.5, s.ssd); missing.push(`${best.bus ? 'Vitesse du SSD NVMe' : 'Type de SSD'} : non trouvé${best.bus ? 'e' : ''}.`); }
      if (n > 1) missing.push(`${n} SSD trouvés : un seul est compté. Changez le nombre s’ils sont en RAID 0.`);
    } else missing.push('SSD : non trouvé.');
    missing.push('Emplacements M.2 : non trouvés.');

    B.tidy(s); B.fit(s, B.fromSpec(s));
    if (r.gib && s.ram < installed(r.gib)) missing.push(`RAM limitée à ${fmt(s.ram)} Go, le maximum de la page.`);
    const same = missing.reduce((o, m) => o.set(m, (o.get(m) || 0) + 1), new Map());
    return { set: s, done, missing: [...same].map(([m, n]) => (n > 1 ? `${n} × ${m}` : m)), ask };
  }

  root.DETECTION = { read, match, apply };
})(globalThis);
