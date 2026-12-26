/* Cartes graphiques de bureau / station de travail à refroidissement ACTIF.
 * Une ligne = une carte :  nom | mémoire (Gio) | bande passante (Go/s) | PCIe génération x lignes | calcul FP16 (TFLOPS) | options
 *   options : nv=<Go/s par sens> pont NVLink / Infinity Fabric, chips=2 carte bi-GPU
 *             (mémoire, bande passante et calcul donnés PAR puce)
 *   calcul : pic matriciel FP16 sans parcimonie = FP32 x un facteur d'architecture :
 *             x4 (RTX 30/40/50, RDNA 4), x8 (Volta, Turing RTX), x16 (A800), x2 (GTX 16, Vega à RDNA 3), x1 (plus ancien)
 * Cartes passives (Tesla, Instinct, Server Edition, R9700S, R9600D, modules MPX) et portables : exclues.
 * RÈGLE : jamais de carte sous 400 Go/s de bande passante (par puce). Vérifié par test.mjs.
 * Pour ajouter une carte : ajouter une ligne dans la bonne famille.
 */
(function (root) {
  const FAMILIES = [
    ['NVIDIA', 'gamer', 'GeForce RTX 50', `
RTX 5090|32|1792|5x16|419
RTX 5090 D|32|1792|5x16|419
RTX 5090 D V2|24|1344|5x16|419
RTX 5080|16|960|5x16|225.1
RTX 5070 Ti|16|896|5x16|175.8
RTX 5070|12|672|5x16|122.9
RTX 5060 Ti 16 Go|16|448|5x8|94.8
RTX 5060 Ti 8 Go|8|448|5x8|94.8
RTX 5060|8|448|5x8|76.7`],
    ['NVIDIA', 'gamer', 'GeForce RTX 40', `
RTX 4090|24|1008|4x16|330.3
RTX 4090 D|24|1008|4x16|294.2
RTX 4080 Super|16|736.3|4x16|208.9
RTX 4080|16|716.8|4x16|194.9
RTX 4070 Ti Super|16|672.3|4x16|176.4
RTX 4070 Ti|12|504.2|4x16|160.4
RTX 4070 Super|12|504.2|4x16|141.9
RTX 4070 (GDDR6X)|12|504.2|4x16|116.6
RTX 4070 (GDDR6)|12|480|4x16|116.6`],
    ['NVIDIA', 'gamer', 'GeForce RTX 30', `
RTX 3090 Ti|24|1008.3|4x16|160
RTX 3090|24|936.2|4x16|142.3|nv=56.25
RTX 3080 Ti 20 Go|20|760.3|4x16|136.4
RTX 3080 Ti|12|912.4|4x16|136.4
RTX 3080 12 Go|12|912.4|4x16|122.6
RTX 3080 10 Go|10|760.3|4x16|119.1
RTX 3070 Ti|8|608.3|4x16|87
RTX 3070|8|448|4x16|81.3
RTX 3060 Ti (GDDR6X)|8|608.3|4x16|64.8
RTX 3060 Ti (GDDR6)|8|448|4x16|64.8`],
    ['NVIDIA', 'gamer', 'GeForce RTX 20 / Titan RTX', `
Titan RTX|24|672|3x16|130.5|nv=50
RTX 2080 Ti|11|616|3x16|107.6|nv=50
RTX 2080 Super|8|495.9|3x16|89.2|nv=25
RTX 2080|8|448|3x16|80.5|nv=25
RTX 2070 Super|8|448|3x16|72.5|nv=25
RTX 2070|8|448|3x16|59.7
RTX 2060 Super|8|448|3x16|57.4`],
    ['NVIDIA', 'gamer', 'GeForce GTX 10 / Titan', `
Titan V|12|651.3|3x16|119.2
Titan Xp|12|547.6|3x16|12.1
Titan X (Pascal)|12|480.4|3x16|11
GTX 1080 Ti|11|484.4|3x16|11.3`],
    ['NVIDIA', 'pro', 'RTX PRO Blackwell', `
RTX PRO 6000 Blackwell|96|1792|5x16|504
RTX PRO 6000 Blackwell Max-Q|96|1792|5x16|440.4
RTX PRO 5500 Blackwell|84|1398|5x16|420
RTX PRO 5000 Blackwell 72 Go|72|1344|5x16|294.8
RTX PRO 5000 Blackwell 48 Go|48|1344|5x16|294.8
RTX PRO 4500 Blackwell|32|896|5x16|219.8
RTX PRO 4000 Blackwell|24|672|5x16|187.6
RTX PRO 4000 Blackwell SFF|24|432|5x8|96.2`],
    ['NVIDIA', 'pro', 'RTX Ada', `
RTX 6000 Ada|48|960|4x16|364.2
RTX 5880 Ada|48|960|4x16|277.1
RTX 5000 Ada|32|576|4x16|261.1
RTX 4500 Ada|24|432|4x16|158.5`],
    ['NVIDIA', 'pro', 'RTX A (Ampere) / T', `
A800 40 Go Active|40|1555|4x16|312|nv=200
RTX A6000|48|768|4x16|154.8|nv=56.25
RTX A5500|24|768|4x16|136.4|nv=56.25
RTX A5000|24|768|4x16|111.1|nv=56.25
RTX A4500|20|640|4x16|94.6|nv=56.25
RTX A4000|16|448|4x16|76.7`],
    ['NVIDIA', 'pro', 'Quadro RTX / Volta', `
Quadro RTX 8000|48|672|3x16|130.5|nv=50
Quadro RTX 6000|24|672|3x16|130.5|nv=50
Quadro RTX 5000|16|448|3x16|89.2|nv=25
Quadro RTX 4000|8|416|3x16|57
Quadro GV100|32|868.4|3x16|118.4|nv=100`],
    ['NVIDIA', 'pro', 'Quadro Pascal', `
Quadro GP100|16|732.2|3x16|20.7|nv=80
Quadro P6000|24|432.8|3x16|11.8`],
    ['AMD', 'gamer', 'Radeon RX 9000', `
RX 9070 XT|16|640|5x16|194.6
RX 9070|16|640|5x16|144.5
RX 9070 GRE|12|432|5x16|137.1`],
    ['AMD', 'gamer', 'Radeon RX 7000', `
RX 7900 XTX|24|960|4x16|122.9
RX 7900 XT|20|800|4x16|103.2
RX 7900 GRE|16|576|4x16|92
RX 7800 XT|16|624|4x16|74.6
RX 7700 XT|12|432|4x16|70.3
RX 7700|16|624|4x16|50.4`],
    ['AMD', 'gamer', 'Radeon RX 6000', `
RX 6950 XT|16|576|4x16|47.3
RX 6900 XT|16|512|4x16|46.1
RX 6800 XT|16|512|4x16|41.5
RX 6800|16|512|4x16|32.3
RX 6750 XT|12|432|4x16|26.6`],
    ['AMD', 'gamer', 'Radeon RX 5000', `
RX 5700 XT|8|448|4x16|19.5
RX 5700|8|448|4x16|15.9`],
    ['AMD', 'gamer', 'Radeon VII / Vega', `
Radeon VII|16|1024|3x16|27.6
RX Vega 64|8|483.8|3x16|25.3
RX Vega 56|8|409.6|3x16|21.1
Vega Frontier Edition|16|484|3x16|26.2`],
    ['AMD', 'gamer', 'Radeon R7 / R9', `
R9 Fury X|4|512|3x16|8.6
R9 Fury|4|512|3x16|7.17
R9 Nano|4|512|3x16|8.19`],
    ['AMD', 'pro', 'Radeon AI PRO', `
Radeon AI PRO R9700|32|640|5x16|191.4
Radeon AI PRO R9600|32|640|5x16|99.2`],
    ['AMD', 'pro', 'Radeon PRO W7000', `
Radeon PRO W7900|48|864|4x16|122.6
Radeon PRO W7900 Dual Slot|48|864|4x16|122.6
Radeon PRO W7800 48 Go|48|864|4x16|90.5
Radeon PRO W7800 32 Go|32|576|4x16|90.5
Radeon PRO W7700|16|576|4x16|56.6`],
    ['AMD', 'pro', 'Radeon Pro W5000 / W6000', `
Radeon Pro W6800|32|512|4x16|35.6
Radeon Pro W5700|8|448|4x16|17.3`],
    ['AMD', 'pro', 'Radeon Pro VII / WX', `
Radeon Pro VII|16|1024|4x16|26.1|nv=84
Radeon Pro WX 9100|16|484|3x16|24.6
Radeon Pro WX 8200|8|512|3x16|21.5
Radeon Pro SSG (Vega)|16|484|3x16|24.6
Radeon Pro Duo (Fiji)|4|512|3x16|8.19|chips=2`],
  ];

  const GPUS = [];
  for (const [vendor, segment, family, rows] of FAMILIES) {
    for (const row of rows.trim().split('\n')) {
      const [name, mem, bw, pcie, calc, opts = ''] = row.split('|');
      const [gen, lanes] = pcie.split('x').map(Number);
      const o = Object.fromEntries(opts.split(',').filter(Boolean).map(s => s.split('=')));
      GPUS.push({
        id: `${vendor}:${name}`, vendor, segment, family, name,
        mem: +mem, bw: +bw, calc: +calc, gen, lanes,
        bridge: o.nv ? +o.nv : 0,
        bridgeName: o.nv ? (vendor === 'AMD' ? 'Infinity Fabric Link' : 'NVLink') : '',
        chips: o.chips ? +o.chips : 1,
      });
    }
  }
  root.GPUS = GPUS;
})(globalThis);
