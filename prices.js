/* Prix d'occasion relevés le 26 décembre 2026, en euros.
 * Une ligne = une carte :  nom exact dans gpus.js | annonces Leboncoin (€) | eBay : prix, devise, type, source
 *   Leboncoin : prix demandés de cartes seules en état de marche (PC complets, pannes et annonces suspectes écartés) ; on retient la médiane.
 *   eBay : v = médiane de ventes conclues, a = prix demandés. Les dollars sont convertis au taux de la Banque de France du 24/12/2026.
 * Prix retenu = moyenne de Leboncoin et d'eBay, ou le seul des deux qui existe.
 * Une carte sans prix trouvé n'a pas de ligne : ne jamais inventer ni estimer un prix.
 */
(function (root) {
  const USD = 1.0695; // dollars pour un euro
  const SOURCES = { pw: 'pcprice.watch', gs: 'GPU Sold', gd: 'GPUDojo', ef: 'EasyFlip', bv: 'BestValueGPU', eb: 'annonces eBay', gp: 'GetPCParts', dd: 'DimmDeals' };
  const CARDS = `
RTX 5090|5900 5990|6000 € v pw
RTX 5080|1850|1936 $ v pw
RTX 5070 Ti|1250|1293 € v pw
RTX 5070|800 850|922 $ v pw
RTX 5060 Ti 16 Go|600 850|795 $ v pw
RTX 5060 Ti 8 Go||598 $ v pw
RTX 5060||479 $ v pw
RTX 4090|2450 3000 4000|3218 $ v pw
RTX 4080 Super|950 1000 1550|1238 $ v gs
RTX 4080||1195 $ v pw
RTX 4070 Ti Super|850 1000|1068 $ v pw
RTX 4070 Ti|650 850|814 $ v pw
RTX 4070 Super|700 750 780|748 $ v pw
RTX 4070 (GDDR6X)|535|
RTX 4070 (GDDR6)|535|
RTX 3090 Ti||1848 $ v gs
RTX 3090|650 700 825 900 1000 1000 1190 1299 1500|1608 $ v pw
RTX 3080 Ti|350 600 600|642 $ v pw
RTX 3080 12 Go||592 $ v gs
RTX 3080 10 Go|370 430 495|472 $ v gs
RTX 3070 Ti||406 $ v pw
RTX 3070||326 $ v gs
RTX 3060 Ti (GDDR6X)||299 $ v pw
RTX 3060 Ti (GDDR6)||299 $ v pw
Titan RTX||930 $ a gd
RTX 2080 Ti||363 $ v pw
RTX 2080 Super||250 $ v gs
RTX 2080||275 $ v pw
RTX 2070 Super||238 $ v pw
RTX 2070||206 $ v pw
RTX 2060 Super||202 $ v pw
Titan V||450 $ a gd
Titan Xp||270 $ a gd
GTX 1080 Ti||193 $ v gs
RTX PRO 6000 Blackwell||17199 $ a eb
RTX PRO 5000 Blackwell 48 Go||7100 $ a gd
RTX PRO 4500 Blackwell||3904 $ v gs
RTX PRO 4000 Blackwell||2561 $ v gs
RTX PRO 4000 Blackwell SFF||2899 $ a eb
RTX 6000 Ada||6700 $ v ef
RTX 5000 Ada||3599 $ a eb
RTX 4500 Ada||1500 € a eb
RTX A6000|3400 5000 5000|4000 $ v ef
RTX A5500||3499 $ a eb
RTX A5000|1500|2198 $ v pw
RTX A4500|1100|1200 $ v gs
RTX A4000|800|959 $ v gs
Quadro RTX 8000|1350 2300|2240 $ v gs
Quadro RTX 6000|1050 1200 1300|995 $ a gd
Quadro RTX 5000|499 700|478 $ v gs
Quadro RTX 4000||202 $ v gs
Quadro GV100||1499 $ a eb
Quadro GP100||380 $ a eb
Quadro P6000||500 $ a eb
RX 9070 XT|1000 1250|936 $ v pw
RX 9070||804 $ v gs
RX 7900 XTX|600 650 900 1500|1176 $ v pw
RX 7900 XT||842 $ v pw
RX 7900 GRE|475 650|700 $ v gs
RX 7800 XT|500 600|630 $ v gs
RX 7700 XT||550 $ v gs
RX 6950 XT|470|630 $ v gs
RX 6900 XT|400 470 599|600 $ v gs
RX 6800 XT|350 499 600|539 $ v pw
RX 6800|425 449|427 $ v pw
RX 6750 XT||399 $ v gs
RX 5700 XT|150 160 250|168 $ a bv
Radeon VII||345 $ a eb
RX Vega 64||111 $ a bv
RX Vega 56||75 $ a bv
R9 Fury X||180 $ a eb
R9 Nano||110 $ a eb
Radeon AI PRO R9700||1930 $ a eb
Radeon PRO W7900||3550 $ a gd
Radeon PRO W7800 32 Go||1699 $ a gd
Radeon PRO W7700||650 $ a eb
Radeon Pro W6800||1300 $ a gd
Radeon Pro W5700||150 $ a eb
Radeon Pro VII||394 $ a eb
Radeon Pro WX 9100||275 $ a eb
Radeon Pro WX 8200||135 $ a eb`;
  // Kits de RAM de bureau : type et capacité en Go (barrettes) | Leboncoin | eBay
  const KITS = `
DDR4 16 2 × 8||82 $ v pw
DDR4 32 2 × 16|150 200|182 $ v pw
DDR4 64 2 × 32||404 $ v pw
DDR5 16 2 × 8||202 € v pw
DDR5 32 2 × 16||447 $ v pw
DDR5 64 2 × 32|599 650 650|781 $ v pw`;
  // Annonces qui servent de base aux estimations de cartes mères (boards.js), et processeurs, seuls et en état de marche. Plusieurs prix eBay séparés par des virgules : on retient la médiane.
  const BOARDS = `
MSI MAG B550 Tomahawk|115|
ASUS ProArt X570-Creator WiFi|250|
ASUS ROG Strix B650E-I Gaming WiFi|150 200 209 229|
MSI MAG B650 Tomahawk WiFi||94.71,96.30 $ a eb
ASUS TUF B650-Plus WiFi|135|
ASUS TUF B650M-Plus|100|
ASUS ProArt X670E-Creator WiFi||335,350 $ a eb
ASUS Prime TRX40-Pro||340,567 $ a eb
ASUS Pro WS TRX50-SAGE WiFi||425,449.96,599.99 $ a eb
ASUS Pro WS WRX90E-SAGE SE||814.95,1067.99,1124.99 $ a eb
Supermicro H12SSL-i||975.68,1277 $ a eb
ASRock Rack ROMED8-2T||985,1099,1236 $ a eb
Huananzhi X99-F8D Plus||140,199.99 $ a eb
Supermicro X10DRG-Q||201,210.73,227,325,385 $ a eb`;
  const CPUS = `
Ryzen 7 5800X|110 160|150 $ a gp
Ryzen 7 7700||139 $ a gp
Threadripper 3960X||475,685 $ a eb
Threadripper 7960X||675,700 $ a eb
Threadripper PRO 7955WX||1499 $ a eb
EPYC 7532||225,284.95,425.99 $ a eb
Xeon E5-2680 v4||15.99,19.50 $ a eb`;
  // Ponts, pour relier deux cartes. Nom | Leboncoin | eBay | ponts nécessaires par paire | disponibilité | cartes. Recherche refaite le 2 janvier 2027.
  //   rare : quelques annonces sur Leboncoin ou eBay.fr, proposé avec un avertissement. introuvable : rien en France, ou seulement aux États-Unis : jamais proposé.
  // Aucune annonce du tout : Quadro GP100, Radeon Pro VII, A800. Le pont RTX 30 est celui à 3 ou 4 emplacements : ces cartes sont trop épaisses pour celui à 2.
  const BRIDGES = `
Pont NVLink RTX 30|250 399 500 800|849.99,955,1000,1100 $ a eb|1|rare|RTX 3090
Pont NVLink RTX A|500|200,219.98,229,250 $ a eb|1|rare|RTX A6000,RTX A5500,RTX A5000,RTX A4500
Pont NVLink RTX 20|200|149.99,155,169.99,189.90,189.97 $ a eb|1|rare|Titan RTX,RTX 2080 Ti,RTX 2080 Super,RTX 2080,RTX 2070 Super
Pont NVLink Quadro RTX 6000 / 8000||99,120,125,145 $ a eb|1|introuvable|Quadro RTX 8000,Quadro RTX 6000
Pont NVLink Quadro RTX 5000||89,115,197.98 $ a eb|1|introuvable|Quadro RTX 5000
Pont NVLink Quadro GV100||108,249.99,250,289.95 $ a eb|2|introuvable|Quadro GV100`;
  // Barrettes serveur (RDIMM ECC) : prix d'un Go.
  const RDIMM = `
DDR4||6.25 $ v dd
DDR5||32.81 $ v dd`;

  const median = l => { const s = [...l].sort((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
  function parse(text) {
    return text.trim().split('\n').map(row => {
      const [name, lbc, ebay] = row.split('|'), ads = lbc.split(' ').filter(Boolean).map(Number), [v, cur, kind, src] = ebay.split(' ');
      const l = ads.length ? median(ads) : null, e = v ? median(v.split(',').map(Number)) / (cur === '$' ? USD : 1) : null;
      return { name, lbc: l, ads: ads.length, ebay: e, sold: kind === 'v', source: SOURCES[src] || '', price: l && e ? (l + e) / 2 : l || e };
    });
  }
  const table = text => Object.fromEntries(parse(text).map(p => [p.name, p])), cards = table(CARDS);
  const ram = parse(KITS).map(k => { const [type, gib, ...sticks] = k.name.split(' '); return { ...k, type, gib: +gib, sticks: sticks.join(' ') }; });

  /* Prix du lot de kits le moins cher qui atteint exactement cette capacité (multiple de 16 Go), 2 kits au plus, entre least et most barrettes. */
  function ramPrice(type, gib, most = 4, least = 0) {
    const kits = ram.filter(k => k.type === type), lots = [...kits.map(k => [k]), ...kits.map(k => [k, k])].filter(l => l.reduce((s, k) => s + k.gib, 0) === gib && 2 * l.length <= most && 2 * l.length >= least);
    const best = lots.map(l => ({ price: l.reduce((s, k) => s + k.price, 0), count: 2 * l.length, sticks: l.length > 1 ? `2 kits ${l[0].sticks}` : l[0].sticks })).sort((a, b) => a.price - b.price)[0];
    return best || null;
  }
  const bridges = parse(BRIDGES).map((p, i) => { const [, , , need, stock, cards] = BRIDGES.trim().split('\n')[i].split('|'); return { ...p, need: +need, rare: stock === 'rare', cards: cards.split(',') }; });
  /* Le pont d'une carte, avec le prix pour relier une paire (pair), ou rien s'il est introuvable d'occasion. */
  const bridgeOf = name => { const b = bridges.find(x => x.rare && x.cards.includes(name)); return b && { ...b, pair: b.price * b.need }; };
  root.PRICES = { date: '26 décembre 2026', cards, ram, ramPrice, bridges, bridgeOf, boards: table(BOARDS), cpus: table(CPUS), rdimm: table(RDIMM) };
})(globalThis);
