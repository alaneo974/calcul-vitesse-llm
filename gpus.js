/* Cartes graphiques de bureau / station de travail à refroidissement ACTIF.
 * Une ligne = une carte :  nom | mémoire (Gio) | bande passante (Go/s) | PCIe génération x lignes | calcul FP16 (TFLOPS) | options
 *   options : nv=<Go/s par sens> pont NVLink / Infinity Fabric, chips=2 carte bi-GPU
 *             (mémoire, bande passante et calcul donnés PAR puce)
 *   calcul : pic matriciel FP16 sans parcimonie = FP32 x un facteur d'architecture :
 *             x4 (RTX 30/40/50, RDNA 4), x8 (Volta, Turing RTX), x16 (A800), x2 (GTX 16, Vega à RDNA 3), x1 (plus ancien)
 * Cartes passives (Tesla, Instinct, Server Edition, R9700S, R9600D, modules MPX) et portables : exclues.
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
RTX 5060|8|448|5x8|76.7
RTX 5050|8|320|5x8|52.7`],
    ['NVIDIA', 'gamer', 'GeForce RTX 40', `
RTX 4090|24|1008|4x16|330.3
RTX 4090 D|24|1008|4x16|294.2
RTX 4080 Super|16|736.3|4x16|208.9
RTX 4080|16|716.8|4x16|194.9
RTX 4070 Ti Super|16|672.3|4x16|176.4
RTX 4070 Ti|12|504.2|4x16|160.4
RTX 4070 Super|12|504.2|4x16|141.9
RTX 4070 (GDDR6X)|12|504.2|4x16|116.6
RTX 4070 (GDDR6)|12|480|4x16|116.6
RTX 4060 Ti 16 Go|16|288|4x8|88.3
RTX 4060 Ti 8 Go|8|288|4x8|88.3
RTX 4060|8|272|4x8|60.5`],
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
RTX 3060 Ti (GDDR6)|8|448|4x16|64.8
RTX 3060 12 Go|12|336|4x16|51
RTX 3060 8 Go|8|224|4x16|51
RTX 3050 8 Go|8|224|4x8|36.4
RTX 3050 6 Go|6|168|4x8|27.1`],
    ['NVIDIA', 'gamer', 'GeForce RTX 20 / Titan RTX', `
Titan RTX|24|672|3x16|130.5|nv=50
RTX 2080 Ti|11|616|3x16|107.6|nv=50
RTX 2080 Super|8|495.9|3x16|89.2|nv=25
RTX 2080|8|448|3x16|80.5|nv=25
RTX 2070 Super|8|448|3x16|72.5|nv=25
RTX 2070|8|448|3x16|59.7
RTX 2060 Super|8|448|3x16|57.4
RTX 2060 12 Go|12|336|3x16|57.4
RTX 2060 6 Go|6|336|3x16|51.6`],
    ['NVIDIA', 'gamer', 'GeForce GTX 16', `
GTX 1660 Ti|6|288|3x16|10.9
GTX 1660 Super|6|336|3x16|10.1
GTX 1660|6|192.1|3x16|10.1
GTX 1650 Super|4|192|3x16|8.83
GTX 1650 (GDDR6)|4|192|3x16|5.7
GTX 1650 (GDDR5)|4|128.1|3x16|5.97
GTX 1630|4|96|3x16|3.66`],
    ['NVIDIA', 'gamer', 'GeForce GTX 10 / Titan', `
Titan V|12|651.3|3x16|119.2
Titan Xp|12|547.6|3x16|12.1
Titan X (Pascal)|12|480.4|3x16|11
GTX 1080 Ti|11|484.4|3x16|11.3
GTX 1080 (11 Gbit/s)|8|352.3|3x16|8.87
GTX 1080|8|320.3|3x16|8.87
GTX 1070 Ti|8|256.3|3x16|8.19
GTX 1070|8|256.3|3x16|6.46
GTX 1060 6 Go (9 Gbit/s)|6|216.7|3x16|4.37
GTX 1060 6 Go|6|192.2|3x16|4.37
GTX 1060 3 Go|3|192.2|3x16|3.94
GTX 1050 Ti|4|112.1|3x16|2.14
GTX 1050 3 Go|3|84.1|3x16|2.33
GTX 1050 2 Go|2|112.1|3x16|1.86
GT 1030 (GDDR5)|2|48.1|3x4|1.13
GT 1030 (DDR4)|2|16.8|3x4|1.06`],
    ['NVIDIA', 'gamer', 'GeForce GTX 900', `
GTX Titan X (Maxwell)|12|336.6|3x16|6.69
GTX 980 Ti|6|336.6|3x16|6.06
GTX 980|4|224.4|3x16|4.98
GTX 970|4|224.4|3x16|3.92
GTX 960 4 Go|4|112.2|3x16|2.41
GTX 960 2 Go|2|112.2|3x16|2.41
GTX 950|2|105.8|3x16|1.82`],
    ['NVIDIA', 'gamer', 'GeForce GTX 700', `
GTX Titan Z|6|336|3x16|5.05|chips=2
GTX Titan Black|6|336|3x16|5.64
GTX Titan|6|288.4|3x16|4.71
GTX 780 Ti|3|336.6|3x16|5.35
GTX 780 6 Go|6|288.4|3x16|4.16
GTX 780|3|288.4|3x16|4.16
GTX 770|2|224.4|3x16|3.33
GTX 760|2|192.3|3x16|2.38
GTX 750 Ti|2|86.4|3x16|1.39
GTX 750|1|80.2|3x16|1.11`],
    ['NVIDIA', 'pro', 'RTX PRO Blackwell', `
RTX PRO 6000 Blackwell|96|1792|5x16|504
RTX PRO 6000 Blackwell Max-Q|96|1792|5x16|440.4
RTX PRO 5500 Blackwell|84|1398|5x16|420
RTX PRO 5000 Blackwell 72 Go|72|1344|5x16|294.8
RTX PRO 5000 Blackwell 48 Go|48|1344|5x16|294.8
RTX PRO 4500 Blackwell|32|896|5x16|219.8
RTX PRO 4000 Blackwell|24|672|5x16|187.6
RTX PRO 4000 Blackwell SFF|24|432|5x8|96.2
RTX PRO 2000 Blackwell|16|288|5x8|68.1`],
    ['NVIDIA', 'pro', 'RTX Ada', `
RTX 6000 Ada|48|960|4x16|364.2
RTX 5880 Ada|48|960|4x16|277.1
RTX 5000 Ada|32|576|4x16|261.1
RTX 4500 Ada|24|432|4x16|158.5
RTX 4000 Ada|20|360|4x16|106.9
RTX 4000 SFF Ada|20|280|4x16|76.9
RTX 2000 Ada|16|224|4x8|48`],
    ['NVIDIA', 'pro', 'RTX A (Ampere) / T', `
A800 40 Go Active|40|1555|4x16|312|nv=200
RTX A6000|48|768|4x16|154.8|nv=56.25
RTX A5500|24|768|4x16|136.4|nv=56.25
RTX A5000|24|768|4x16|111.1|nv=56.25
RTX A4500|20|640|4x16|94.6|nv=56.25
RTX A4000|16|448|4x16|76.7
RTX A2000 12 Go|12|288|4x16|31.9
RTX A2000 6 Go|6|288|4x16|31.9
RTX A1000|8|192|4x8|26.9
RTX A400|4|96|4x8|10.8
T1000 8 Go|8|160|3x16|5
T1000 4 Go|4|160|3x16|5
T600|4|160|3x16|3.4
T400 4 Go|4|80|3x16|2.18
T400 2 Go|2|80|3x16|2.18`],
    ['NVIDIA', 'pro', 'Quadro RTX / Volta', `
Quadro RTX 8000|48|672|3x16|130.5|nv=50
Quadro RTX 6000|24|672|3x16|130.5|nv=50
Quadro RTX 5000|16|448|3x16|89.2|nv=25
Quadro RTX 4000|8|416|3x16|57
Quadro GV100|32|868.4|3x16|118.4|nv=100`],
    ['NVIDIA', 'pro', 'Quadro Pascal', `
Quadro GP100|16|732.2|3x16|20.7|nv=80
Quadro P6000|24|432.8|3x16|11.8
Quadro P5000|16|288.5|3x16|8.87
Quadro P4000|8|243.3|3x16|5.3
Quadro P2200|5|200.5|3x16|3.82
Quadro P2000|5|140.2|3x16|3.01
Quadro P1000|4|80.2|3x16|1.89
Quadro P620|2|80.1|3x16|1.49
Quadro P600|2|64.2|3x16|1.2
Quadro P400|2|32.1|3x16|0.64`],
    ['NVIDIA', 'pro', 'Quadro Maxwell / Kepler', `
Quadro M6000 24 Go|24|317.4|3x16|6.07
Quadro M6000 12 Go|12|317.4|3x16|6.07
Quadro M5000|8|211.6|3x16|4.3
Quadro M4000|8|192.3|3x16|2.66
Quadro M2000|4|105.8|3x16|1.81
Quadro K6000|12|288|3x16|5.2
Quadro K5200|8|192|3x16|3
Quadro K5000|4|173|3x16|2.17
Quadro K4200|4|173|2x16|2.1
Quadro K4000|3|134|2x16|1.25
Quadro K2200|4|80|2x16|1.34
Quadro K1200|4|80|2x16|1.08
Quadro K2000|2|64|2x16|0.73
Tesla K40c (active)|12|288|3x16|5.04
Tesla K20c (active)|5|208|2x16|3.52`],

    ['AMD', 'gamer', 'Radeon RX 9000', `
RX 9070 XT|16|640|5x16|194.6
RX 9070|16|640|5x16|144.5
RX 9070 GRE|12|432|5x16|137.1
RX 9060 XT 16 Go|16|320|5x16|102.6
RX 9060 XT 8 Go|8|320|5x16|102.6
RX 9060|8|288|5x16|85.7
RX 9050 8 Go|8|288|5x16|42.2
RX 9050 4 Go|4|144|5x16|42.2`],
    ['AMD', 'gamer', 'Radeon RX 7000', `
RX 7900 XTX|24|960|4x16|122.9
RX 7900 XT|20|800|4x16|103.2
RX 7900 GRE|16|576|4x16|92
RX 7800 XT|16|624|4x16|74.6
RX 7700 XT|12|432|4x16|70.3
RX 7700|16|624|4x16|50.4
RX 7600 XT|16|288|4x8|45.1
RX 7650 GRE|8|288|4x8|44.2
RX 7600|8|288|4x8|43.5
RX 7400|8|173|4x8|31.5`],
    ['AMD', 'gamer', 'Radeon RX 6000', `
RX 6950 XT|16|576|4x16|47.3
RX 6900 XT|16|512|4x16|46.1
RX 6800 XT|16|512|4x16|41.5
RX 6800|16|512|4x16|32.3
RX 6750 XT|12|432|4x16|26.6
RX 6750 GRE 12 Go|12|384|4x16|26.4
RX 6750 GRE 10 Go|10|320|4x16|22.6
RX 6700 XT|12|384|4x16|26.4
RX 6700|10|320|4x16|22.6
RX 6650 XT|8|280|4x8|21.6
RX 6600 XT|8|256|4x8|21.2
RX 6600|8|224|4x8|17.9
RX 6500 XT 8 Go|8|144|4x4|11.5
RX 6500 XT 4 Go|4|144|4x4|11.5
RX 6400|4|128|4x4|7.13
RX 6300|2|64|4x4|6.27`],
    ['AMD', 'gamer', 'Radeon RX 5000', `
RX 5700 XT|8|448|4x16|19.5
RX 5700|8|448|4x16|15.9
RX 5600 XT (14 Gbit/s)|6|336|4x16|14.4
RX 5600 XT (12 Gbit/s)|6|288|4x16|14.4
RX 5500 XT 8 Go|8|224|4x8|10.4
RX 5500 XT 4 Go|4|224|4x8|10.4
RX 5300|3|168|4x8|9.26`],
    ['AMD', 'gamer', 'Radeon VII / Vega', `
Radeon VII|16|1024|3x16|27.6
RX Vega 64|8|483.8|3x16|25.3
RX Vega 56|8|409.6|3x16|21.1
Vega Frontier Edition|16|484|3x16|26.2`],
    ['AMD', 'gamer', 'Radeon RX 400 / 500', `
RX 590|8|256|3x16|7.12
RX 580 8 Go|8|256|3x16|6.17
RX 580 4 Go|4|256|3x16|6.17
RX 570 8 Go|8|224|3x16|5.09
RX 570 4 Go|4|224|3x16|5.09
RX 560 4 Go|4|112|3x8|2.61
RX 560 2 Go|2|112|3x8|2.61
RX 550 4 Go|4|112|3x8|1.21
RX 550 2 Go|2|112|3x8|1.21
RX 480 8 Go|8|256|3x16|5.83
RX 480 4 Go|4|224|3x16|5.83
RX 470 8 Go|8|211|3x16|4.94
RX 470 4 Go|4|211|3x16|4.94
RX 460 4 Go|4|112|3x8|2.15
RX 460 2 Go|2|112|3x8|2.15`],
    ['AMD', 'gamer', 'Radeon R7 / R9', `
R9 Fury X|4|512|3x16|8.6
R9 Fury|4|512|3x16|7.17
R9 Nano|4|512|3x16|8.19
R9 390X|8|384|3x16|5.91
R9 390|8|384|3x16|5.12
R9 380X|4|182.4|3x16|3.97
R9 380 4 Go|4|182.4|3x16|3.29
R9 380 2 Go|2|176|3x16|3.29
R7 370|2|179.2|3x16|2
R7 360|2|104|3x16|1.61
R9 295X2|4|320|3x16|5.73|chips=2
R9 290X 8 Go|8|352|3x16|5.63
R9 290X|4|320|3x16|5.63
R9 290|4|320|3x16|4.85
R9 285|2|176|3x16|3.29
R9 280X|3|288|3x16|4.1
R9 280|3|240|3x16|3.34
R9 270X|2|179.2|3x16|2.69
R9 270|2|179.2|3x16|2.37`],
    ['AMD', 'pro', 'Radeon AI PRO', `
Radeon AI PRO R9700|32|640|5x16|191.4
Radeon AI PRO R9600|32|640|5x16|99.2`],
    ['AMD', 'pro', 'Radeon PRO W7000', `
Radeon PRO W7900|48|864|4x16|122.6
Radeon PRO W7900 Dual Slot|48|864|4x16|122.6
Radeon PRO W7800 48 Go|48|864|4x16|90.5
Radeon PRO W7800 32 Go|32|576|4x16|90.5
Radeon PRO W7700|16|576|4x16|56.6
Radeon PRO W7600|8|288|4x8|40
Radeon PRO W7500|8|256|4x8|24.4`],
    ['AMD', 'pro', 'Radeon Pro W5000 / W6000', `
Radeon Pro W6800|32|512|4x16|35.6
Radeon Pro W6600|8|224|4x8|20.8
Radeon Pro W6400|4|128|4x4|7.16
Radeon Pro W6300|2|64|4x4|6.27
Radeon Pro W5700|8|448|4x16|17.3
Radeon Pro W5500|8|224|4x8|10.4`],
    ['AMD', 'pro', 'Radeon Pro VII / WX', `
Radeon Pro VII|16|1024|4x16|26.1|nv=84
Radeon Pro WX 9100|16|484|3x16|24.6
Radeon Pro WX 8200|8|512|3x16|21.5
Radeon Pro WX 7100|8|224|3x16|5.73
Radeon Pro WX 5100|8|160|3x16|3.89
Radeon Pro WX 4100|4|96|3x8|2.46
Radeon Pro WX 3200|4|96|3x8|1.66
Radeon Pro WX 3100|4|96|3x8|1.25
Radeon Pro WX 2100|2|48|3x8|1.25
Radeon Pro SSG (Vega)|16|484|3x16|24.6
Radeon Pro Duo (Polaris)|16|224|3x16|5.73|chips=2
Radeon Pro Duo (Fiji)|4|512|3x16|8.19|chips=2`],
    ['AMD', 'pro', 'FirePro W', `
FirePro W9100 32 Go|32|320|3x16|5.24
FirePro W9100 16 Go|16|320|3x16|5.24
FirePro W8100|8|320|3x16|4.22
FirePro W9000|6|264|3x16|3.99
FirePro W7100|8|160|3x16|3.3
FirePro W5100|4|96|3x16|1.43
FirePro W4300|4|96|3x16|1.43`],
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
