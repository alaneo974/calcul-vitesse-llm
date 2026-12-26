/* Cartes mères et processeurs qui vont avec. Une ligne = une carte mère :
 *   nom | socket | RAM | R si barrettes serveur (RDIMM) | canaux par processeur | emplacements de RAM par processeur | RAM maximale (Go) | débit maximal (MT/s, vide : libre) | ports PCIe
 *   Ports : génération x lignes. « 5x16/8 » : 16 lignes si le port sert seul, 8 si un deuxième port sert aussi.
 *   Après « ; » : les ports reliés au second processeur. Sans lui, ils ne marchent pas, et sa moitié de la RAM non plus.
 * Prix : prices.js.
 */
(function (root) {
  const ROWS = `
ASUS ROG Strix B550-I Gaming|AM4|DDR4||2|2|64||4x16
MSI MAG B550 Tomahawk|AM4|DDR4||2|4|128||4x16 3x4
ASUS ProArt X570-Creator WiFi|AM4|DDR4||2|4|128||4x16/8 4x8 4x4
ASUS ROG Strix B650E-I Gaming WiFi|AM5|DDR5||2|2|96||5x16
MSI MAG B650 Tomahawk WiFi|AM5|DDR5||2|4|192||4x16 4x2
ASUS ProArt X670E-Creator WiFi|AM5|DDR5||2|4|192||5x16/8 5x8 4x2
ASUS Prime TRX40-Pro|sTRX4|DDR4||4|8|256||4x16 4x16 4x16
ASUS Pro WS TRX50-SAGE WiFi|sTR5|DDR5|R|4|4|1024||5x16 5x16 5x16
ASUS Pro WS WRX90E-SAGE SE|sTR5 Pro|DDR5|R|8|8|2048||5x16 5x16 5x16 5x16 5x16 5x16 5x8
Supermicro H12SSL-i|SP3|DDR4|R|8|8|2048|3200|4x16 4x16 4x16 4x16 4x16 4x8 4x8
ASRock Rack ROMED8-2T|SP3|DDR4|R|8|8|2048|3200|4x16 4x16 4x16 4x16 4x16 4x16 4x16
Huananzhi X99-F8D Plus|LGA 2011-3|DDR4|R|4|4|512|2400|3x16 3x8 3x8;3x16 3x16 3x8
Supermicro X10DRG-Q|LGA 2011-3|DDR4|R|4|8|1024|2400|3x16 3x16;3x16 3x16`;
  // nom | socket | cœurs | fréquence de base (GHz) | opérations FP32 par cycle (32 : AVX2, 64 : AVX-512)
  const CPU_ROWS = `
Ryzen 7 5800X|AM4|8|3.8|32
Ryzen 7 7700|AM5|8|3.8|64
Threadripper 3960X|sTRX4|24|3.8|32
Threadripper 7960X|sTR5|24|4.2|64
Threadripper PRO 7955WX|sTR5 Pro|16|4.5|64
EPYC 7532|SP3|32|2.4|32
Xeon E5-2680 v4|LGA 2011-3|14|2.4|32`;
  const rows = t => t.trim().split('\n').map(r => r.split('|'));
  const BOARDS = rows(ROWS).map(([name, socket, ram, reg, ch, dimms, max, mts, slots]) => {
    const banks = slots.split(';').map(b => b.split(' ').map(s => { const [gen, x] = s.split('x'), [lanes, shared] = x.split('/').map(Number); return { gen: +gen, lanes, shared: shared || lanes }; }));
    return { id: name, name, socket, ram, reg: !!reg, ch: +ch, dimms: +dimms, max: +max, mts: +mts || 0, banks, cpus: banks.length };
  });
  const CPUS = rows(CPU_ROWS).map(([name, socket, cores, ghz, isa]) => ({ name, socket, cores: +cores, ghz: +ghz, isa: +isa }));
  const cpuFor = board => CPUS.find(c => c.socket === board.socket);

  const genOf = mts => (mts < 2133 ? 'DDR3' : mts < 4800 ? 'DDR4' : 'DDR5');
  const ports = (board, cpus) => board.banks.slice(0, cpus).flat().length;
  const maxRam = (board, cpus) => board.max * cpus / board.cpus;
  /* Canaux proposés : toujours au moins 4, même si la carte mère en a moins. Le réglage de départ reste son vrai nombre de canaux. */
  const maxCh = (board, cpus) => Math.max(4, board.ch * cpus);
  /* Les ports utilisés par n cartes, du plus rapide au plus lent : [[génération, lignes], …]. */
  const slots = (board, cpus, n) => board.banks.slice(0, cpus).flat().map(s => [s.gen, n > 1 ? s.shared : s.lanes])
    .sort((a, b) => 2 ** b[0] * b[1] - 2 ** a[0] * a[1]).slice(0, n);

  /* Ramène processeurs, RAM et canaux dans ce que la carte mère accepte. fresh : la carte mère ou le nombre de processeurs vient de changer. */
  function fit(s, board, fresh) {
    s.cpus = Math.min(board.cpus, Math.max(1, s.cpus));
    if (genOf(s.mts) !== board.ram) s.mts = board.ram === 'DDR4' ? 3200 : 5600;
    if (board.mts) s.mts = Math.min(s.mts, board.mts);
    s.ch = fresh ? board.ch * s.cpus : Math.min(s.ch, maxCh(board, s.cpus));
    s.ram = Math.min(s.ram, maxRam(board, s.cpus));
    return s;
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
   * Rend { price, sure, parts (noms), set (réglages changés) }, ou null si un prix manque ou si la RAM ne tient pas.
   * Le processeur est gardé si le socket ne change pas, la RAM si elle a la même génération et le même type de barrettes. */
  function upgrade(s, cur, board, cpus, P) {
    const same = cur === board, cpu = cpuFor(board), keepCpu = cur.socket === board.socket && s.cpus >= cpus;
    const pb = P.boards[board.name], pc = P.cpus[cpu.name], max = maxRam(board, cpus);
    if ((!same && !pb) || (!keepCpu && !pc)) return null;
    const parts = [], set = { board: board.id, cpus }, sure = p => !!(p.sold || p.lbc);
    let price = 0, ok = true;
    if (!same) { parts.push(`carte mère ${board.name}`); price += pb.price; ok = sure(pb); }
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
    return { price, sure: ok, parts, set };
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

  root.BOARD = { BOARDS, CPUS, cpuFor, genOf, ports, maxRam, maxCh, slots, fit, upgrade, moreRam };
})(globalThis);
