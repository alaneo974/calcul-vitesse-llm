/* Cartes mères décrites par leurs caractéristiques, jamais par un modèle.
 * TYPES : les cartes mères courantes d'occasion, pour estimer un prix et proposer un achat. Une ligne =
 *   RAM | R si barrettes serveur (RDIMM) | canaux par processeur | emplacements de RAM par processeur | RAM maximale (Go) | débit maximal (MT/s, vide : libre)
 *   | ports PCIe | emplacements M.2 x génération | processeur compté à l'achat | prix : annonces de prices.js (bases, séparées par des virgules), ou un nombre = estimation libre
 *   Ports : génération x lignes. « 5x16/8 » : 16 lignes si le port sert seul, 8 si un deuxième port sert aussi.
 *   Après « ; » : les ports reliés au second processeur. Sans lui, ils ne marchent pas, et sa moitié de la RAM non plus.
 */
(function (root) {
  const ROWS = `
DDR4||2|4|128||4x16 3x4|2x4|Ryzen 7 5800X|MSI MAG B550 Tomahawk
DDR4||2|4|128||5x16 3x4|3x4|Ryzen 7 5800X|130
DDR4||2|4|128||4x16/8 4x8 4x4|3x4|Ryzen 7 5800X|ASUS ProArt X570-Creator WiFi
DDR5||2|4|192||4x16 4x2|3x4|Ryzen 7 7700|MSI MAG B650 Tomahawk WiFi,ASUS TUF B650-Plus WiFi,ASUS TUF B650M-Plus
DDR5||2|4|192||5x16 4x4|3x5|Ryzen 7 7700|ASUS ROG Strix B650E-I Gaming WiFi
DDR5||2|4|192||5x16/8 5x8 4x2|4x5|Ryzen 7 7700|ASUS ProArt X670E-Creator WiFi
DDR4||4|8|256||4x16 4x16 4x16|3x4|Threadripper 3960X|ASUS Prime TRX40-Pro
DDR5|R|4|4|1024||5x16 5x16 5x16|3x5|Threadripper 7960X|ASUS Pro WS TRX50-SAGE WiFi
DDR5|R|8|8|2048||5x16 5x16 5x16 5x16 5x16 5x16 5x8|4x5|Threadripper PRO 7955WX|ASUS Pro WS WRX90E-SAGE SE
DDR4|R|8|8|2048|3200|4x16 4x16 4x16 4x16 4x16 4x8 4x8|2x4|EPYC 7532|Supermicro H12SSL-i,ASRock Rack ROMED8-2T
DDR4|R|4|8|256|2400|3x16 3x16 3x8|1x3|Xeon E5-2680 v4|150
DDR4|R|4|4|512|2400|3x16 3x8 3x8;3x16 3x16 3x8|3x3|Xeon E5-2680 v4|Huananzhi X99-F8D Plus
DDR4|R|4|8|1024|2400|3x16 3x16;3x16 3x16|1x3|Xeon E5-2680 v4|Supermicro X10DRG-Q`;
  // nom | cœurs | fréquence de base (GHz) | opérations FP32 par cycle (32 : AVX2, 64 : AVX-512)
  const CPU_ROWS = `
Ryzen 7 5800X|8|3.8|32
Ryzen 7 7700|8|3.8|64
Threadripper 3960X|24|3.8|32
Threadripper 7960X|24|4.2|64
Threadripper PRO 7955WX|16|4.5|64
EPYC 7532|32|2.4|32
Xeon E5-2680 v4|14|2.4|32`;
  const rows = t => t.trim().split('\n').map(r => r.split('|'));
  const slot = (gen, lanes, shared = lanes) => ({ gen, lanes, shared });
  // Famille : même RAM, mêmes canaux, même nombre de sockets. On suppose alors que le processeur et la RAM sont gardés.
  const kindOf = b => [b.ram, b.reg ? 'serveur' : 'PC', Math.max(2, b.ch), b.cpus].join(' ');
  const slotName = ([g, l]) => `PCIe ${g}.0 x${l}`, plural = (n, w) => `${n} ${w}${n > 1 ? 's' : ''}`;
  const slotList = l => Object.entries(l.reduce((o, s) => ({ ...o, [slotName(s)]: (o[slotName(s)] || 0) + 1 }), {})).map(([k, c]) => (c > 1 ? c + ' × ' : '') + k).join(' + ');
  const named = b => ({ ...b, kind: kindOf(b), short: `carte mère ${b.ram}, ${plural(ports(b, b.cpus), 'port')}`,
    name: `carte mère ${b.ram}${b.reg ? ' serveur' : ''}${b.cpus > 1 ? ` à ${b.cpus} processeurs` : ''}, ${plural(ports(b, b.cpus), 'port')} (${slotList(slots(b, b.cpus, ports(b, b.cpus)))})` });
  const genOf = mts => (mts < 2133 ? 'DDR3' : mts < 4800 ? 'DDR4' : 'DDR5');
  const ports = (board, cpus) => board.banks.slice(0, cpus).flat().length;
  const maxRam = (board, cpus) => board.max * cpus / board.cpus;
  /* Canaux proposés : toujours au moins 4, même si la carte mère en a moins. Le réglage de départ reste son vrai nombre de canaux. */
  const maxCh = (board, cpus) => Math.max(4, board.ch * cpus);
  /* Les ports utilisés par n cartes, du plus rapide au plus lent : [[génération, lignes], …]. */
  const slots = (board, cpus, n) => board.banks.slice(0, cpus).flat().map(s => [s.gen, n > 1 ? s.shared : s.lanes])
    .sort((a, b) => 2 ** b[0] * b[1] - 2 ** a[0] * a[1]).slice(0, n);

  const TYPES = rows(ROWS).map(([ram, reg, ch, dimms, max, mts, text, m2, cpu, from]) => {
    const banks = text.split(';').map(b => b.split(' ').map(s => { const [gen, x] = s.split('x'); return slot(+gen, ...x.split('/').map(Number)); })), [n, gen] = m2.split('x').map(Number);
    return named({ ram, reg: !!reg, ch: +ch, dimms: +dimms, max: +max, mts: +mts || 0, banks, cpus: banks.length, m2: n, m2gen: gen, cpu, from });
  });
  const CPUS = rows(CPU_ROWS).map(([name, cores, ghz, isa]) => ({ name, cores: +cores, ghz: +ghz, isa: +isa }));
  const cpuFor = board => { const t = board.cpu ? board : TYPES.find(x => x.kind === board.kind); return t && CPUS.find(c => c.name === t.cpu); };

  /* La carte mère cochée dans le formulaire. */
  function fromSpec(s) {
    const first = slot(s.gen, s.lanes, s.split && s.bPorts > 1 ? Math.min(8, s.lanes) : s.lanes), all = [first, ...Array(s.bPorts - 1).fill(slot(s.gen, s.lanes2))];
    const half = Math.ceil(s.bPorts / s.bSock);
    return named({ ram: s.bRam, reg: s.bReg, ch: s.bCh, dimms: s.bDimms / s.bSock, max: s.bMax, mts: 0, banks: s.bSock > 1 ? [all.slice(0, half), all.slice(half)] : [all], cpus: s.bSock, m2: s.bM2, m2gen: s.m2gen });
  }
  /* Garde des caractéristiques cohérentes après un changement (key : la case cochée) : au moins un emplacement de RAM par canal, un port par processeur. */
  function tidy(s, key) {
    const per = () => s.bDimms / s.bSock;
    if (key === 'bDimms') while (s.bCh > per()) s.bCh = [...OPTIONS.bCh].reverse().find(c => c < s.bCh) || per();
    else if (s.bCh > per()) s.bDimms = OPTIONS.bDimms.find(d => d >= s.bCh * s.bSock);
    s.bPorts = Math.max(s.bPorts, s.bSock);
    return s;
  }
  const OPTIONS = { bRam: ['DDR4', 'DDR5'], bReg: [false, true], bDimms: [2, 4, 8, 16, 24], bCh: [1, 2, 4, 6, 8, 12], bMax: [64, 128, 192, 256, 512, 1024, 2048, 4096], bSock: [1, 2],
    bPorts: [1, 2, 3, 4, 5, 6, 7, 8], gen: [3, 4, 5], lanes: [16, 8, 4], lanes2: [16, 8, 4, 2, 1], bM2: [0, 1, 2, 3, 4], m2gen: [3, 4, 5] };

  const speedOf = ([g, l]) => 2 ** g * l;
  /* a fait au moins aussi bien que b sur chaque caractéristique. */
  const covers = (a, b) => { const n = ports(b, b.cpus), fast = k => { const x = slots(a, a.cpus, k), y = slots(b, b.cpus, k); return y.every((s, i) => x[i] && speedOf(x[i]) >= speedOf(s)); };
    return a.ram === b.ram && a.reg === b.reg && a.cpus === b.cpus && a.ch >= b.ch && a.dimms >= b.dimms && a.max >= b.max && a.m2 >= b.m2 && (!b.m2 || a.m2gen >= b.m2gen) && fast(1) && fast(n); };
  /* Prix d'un type, arrondi à 10 € : moyenne des annonces qui servent de base, ou estimation libre. */
  function typePrice(t, P) {
    if (+t.from) return { price: +t.from, sure: false };
    const l = t.from.split(',').map(n => P.boards[n]);
    return { price: Math.round(l.reduce((s, p) => s + p.price, 0) / l.length / 10) * 10, sure: l.some(p => p.lbc) };
  }
  /* Supplément estimé (€) pour ce qui manque à un type courant t. Barème libre : aucun prix relevé ne correspond. */
  function extra(t, b) {
    const more = (x, y, euros) => Math.max(0, y - x) * euros, n = ports(b, b.cpus), log = v => Math.log2(v);
    const lanes = k => { const have = slots(t, t.cpus, k); return slots(b, b.cpus, k).reduce((s, x, i) => s + (have[i] ? more(log(speedOf(have[i])), log(speedOf(x)), 15) : 60), 0); };
    return Math.max(lanes(1), lanes(n)) + more(t.cpus, b.cpus, 150) + more(t.ch * t.cpus, b.ch * b.cpus, 40) + more(t.dimms * t.cpus, b.dimms * b.cpus, 10) + more(log(t.max), log(b.max), 30)
      + more(t.m2, b.m2, 20) + (b.m2 ? more(t.m2gen, b.m2gen, 30) : 0) + (t.reg === b.reg ? 0 : 50);
  }
  /* Estimation d'une carte mère quelconque : le type courant le moins cher, supplément compris. rare : aucun type courant n'a tout ce qui est coché. */
  function estimate(board, P) {
    return TYPES.filter(t => t.ram === board.ram).map(t => { const e = extra(t, board); return { price: Math.round((typePrice(t, P).price + e) / 10) * 10, rare: e > 0 }; }).sort((a, b) => a.price - b.price || a.rare - b.rare)[0];
  }

  /* Débit et nombre de SSD permis par les emplacements M.2. Le SATA (0,55 Go/s) marche toujours. */
  const SSD_MAX = { 3: 3.5, 4: 7.4, 5: 14.9 };
  const fitSsd = (s, board) => (s.ssd <= 0.55 ? { ssd: s.ssd, ssdN: s.ssdN } : !board.m2 ? { ssd: 0.55, ssdN: s.ssdN } : { ssd: Math.min(s.ssd, SSD_MAX[board.m2gen]), ssdN: Math.min(s.ssdN, board.m2) });

  /* Ramène processeurs, RAM et canaux dans ce que la carte mère accepte. fresh : la carte mère ou le nombre de processeurs vient de changer. */
  function fit(s, board, fresh) {
    s.cpus = Math.min(board.cpus, Math.max(1, s.cpus));
    if (genOf(s.mts) !== board.ram) s.mts = board.ram === 'DDR4' ? 3200 : 5600;
    if (board.mts) s.mts = Math.min(s.mts, board.mts);
    s.ch = fresh ? board.ch * s.cpus : Math.min(s.ch, maxCh(board, s.cpus));
    s.ram = Math.min(s.ram, maxRam(board, s.cpus));
    return Object.assign(s, fitSsd(s, board));
  }

  /* RAM à racheter pour une carte mère : la plus petite quantité, au moins égale à gib. */
  function memory(board, cpus, gib, P) {
    const max = maxRam(board, cpus), size = v => v >= gib && v <= max;
    if (board.reg) { // une barrette par canal
      const n = board.ch * cpus, one = [16, 32, 64, 128].find(v => size(v * n));
      return one ? { gib: one * n, ch: n, price: P.rdimm[board.ram].price * one * n, text: `${n} × ${one} Go de ${board.ram} serveur` } : null;
    }
    for (const v of [16, 32, 48, 64, 80, 96, 128]) {
      const lot = size(v) && P.ramPrice(board.ram, v, board.dimms);
      if (lot) return { gib: v, ch: Math.min(board.ch, lot.count), price: lot.price, text: `${v} Go de ${board.ram}` };
    }
    return null;
  }

  /* Passer de la machine s (carte mère cur) à la carte mère board avec cpus processeurs.
   * Rend { price, sure, same (carte mère gardée), parts (noms), set (réglages changés) }, ou null si un prix manque ou si la RAM ne tient pas.
   * Le processeur est gardé si la famille ne change pas, la RAM si elle a la même génération et le même type de barrettes. */
  function upgrade(s, cur, board, cpus, P) {
    const same = cur === board, cpu = cpuFor(board), keepCpu = cur.kind === board.kind && s.cpus >= cpus;
    const pb = same ? null : typePrice(board, P), pc = cpu && P.cpus[cpu.name], max = maxRam(board, cpus);
    if (!keepCpu && !pc) return null;
    const parts = [], set = { board, cpus, ...fitSsd(s, board) }, sure = p => !!(p.sold || p.lbc);
    let price = 0, ok = true;
    if (!same) { parts.push(board.name); price += pb.price; ok = pb.sure; }
    if (!keepCpu) {
      // Deux processeurs doivent être identiques : on compte la paire.
      parts.push(cpus > 1 ? `${cpus} × ${cpu.name}` : cpu.name); price += pc.price * cpus; ok = ok && sure(pc);
      Object.assign(set, { cores: cpu.cores * cpus, ghz: cpu.ghz, isa: cpu.isa });
    } else if (cpus < s.cpus) set.cores = Math.round(s.cores * cpus / s.cpus);
    const keepRam = s.ram > 0 && cur.ram === board.ram && cur.reg === board.reg && s.ram <= max;
    if (keepRam && !(board.reg && cpus > s.cpus)) {
      set.ch = Math.min(s.ch, maxCh(board, cpus)); if (board.mts) set.mts = Math.min(s.mts, board.mts);
    } else {
      // Le second processeur a besoin de ses propres barrettes : autant que le premier.
      const more = keepRam ? s.ram : 0;
      const m = more ? (s.ram * 2 <= max ? { gib: s.ram * 2, ch: Math.min(s.ch * 2, maxCh(board, cpus)), price: P.rdimm[board.ram].price * more, text: `${more} Go de ${board.ram} serveur` } : null) : memory(board, cpus, s.ram, P);
      if (!m) return null;
      parts.push(m.text); price += m.price;
      Object.assign(set, { ram: m.gib, ch: m.ch, mts: board.mts || (board.ram === 'DDR4' ? 3200 : 5600) });
    }
    return { price, sure: ok, same, parts, set };
  }

  /* Ajouter environ gib Go de RAM sur la carte mère, en supposant une barrette par canal utilisé : { price, ram, text } ou null.
   * Sans emplacement libre, tout est remplacé. */
  function moreRam(s, board, gib, P) {
    const max = maxRam(board, s.cpus), used = Math.min(s.ch, board.dimms * s.cpus), free = board.dimms * s.cpus - (s.ram ? used : 0);
    if (board.reg) {
      const n = s.ch, one = gib, add = n * one; // gib : taille d'une barrette
      if (free >= n && s.ram + add <= max) return { price: P.rdimm[board.ram].price * add, ram: s.ram + add, text: `Ajouter ${n} × ${one} Go de ${board.ram} serveur` };
      return add > s.ram && add <= max ? { price: P.rdimm[board.ram].price * add, ram: add, text: `Remplacer la RAM par ${n} × ${one} Go de ${board.ram} serveur` } : null;
    }
    const lot = P.ramPrice(board.ram, gib, free), all = P.ramPrice(board.ram, s.ram + gib, board.dimms, used);
    if (s.ram + gib > max) return null;
    if (lot) return { price: lot.price, ram: s.ram + gib, text: `Ajouter ${gib} Go de ${board.ram}` };
    return all ? { price: all.price, ram: s.ram + gib, text: `Remplacer la RAM par ${s.ram + gib} Go de ${board.ram}` } : null;
  }

  root.BOARD = { SSD_MAX, TYPES, OPTIONS, CPUS, fromSpec, tidy, covers, typePrice, estimate, slotName, slotList, plural, cpuFor, genOf, ports, maxRam, maxCh, slots, fit, upgrade, moreRam };
})(globalThis);
