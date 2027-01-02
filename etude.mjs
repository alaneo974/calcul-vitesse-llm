// node etude.mjs [mesures.json]
// Un modèle à plusieurs termes prédit-il mieux la vitesse qu'un simple pourcentage du maximum ?
// Chaque configuration est laissée de côté à son tour, puis prédite avec les autres.
import { readFileSync } from 'node:fs';
import './gpus.js'; import './boards.js'; import './engine.js'; import './mesures.js';
const { MODELS, solve } = globalThis.LLM, { analyse, read } = globalThis.MESURES;

// Relevés publics sans brouillon, ceux de test.mjs : modèle, quantification, carte, nombre, tokens/s.
const F = 'qwen3.8-flash-next', Q = 'qwen4-35b-a3b', D = 'qwen3.8-27b', M = 'mistral-5-nano';
const ddr4 = { mts: 3000, gen: 4, gib: 64 };
const PUBLIC = [
  [D, 'UD-Q4_K_M', 'RTX 3090', 1, 41.55], [D, 'UD-Q4_K_M', 'RTX 4090', 1, 43.83], [D, 'UD-Q4_K_M', 'RTX 5090', 1, 74.18], [D, 'UD-Q4_K_XL', 'RTX 5090', 1, 79.54],
  [Q, 'UD-Q4_K_M', 'RTX 4090', 1, 157.9], [Q, 'UD-Q4_K_XL', 'RTX 5090', 1, 174.9], [Q, 'UD-Q4_K_M', 'RTX 3090', 1, 123], [Q, 'UD-Q4_K_XL', 'RTX 5070 Ti', 2, 175],
  [F, 'UD-IQ3_XXS', 'RTX 3090', 1, 77.6, ddr4], [M, 'UD-Q4_K_XL', 'RTX 5090', 1, 69.9],
];
const points = PUBLIC.map(([f, quant, name, n, tps, o = {}]) => {
  const model = MODELS.find(m => m.family === f && m.quant === quant), gpu = globalThis.GPUS.find(g => g.name === name);
  const cfg = { model, ctx: 4096, gpus: [{ gpu, count: n }], ram: { gib: o.gib || 128, mts: o.mts || 6000, channels: 2 }, ssd: { bw: 14.9, count: 1 }, cpu: { tflops: 2.56 }, mtp: { on: false },
    sys: { pcieGen: o.gen || 5, pcieLanes: 16, bridge: true, latPcie: 3, latCards: 33, latBridge: 1.5, latSsd: 50, vramReserve: 0, ramReserve: o.gib ? 4 : 0 } };
  return { cfg, tps, group: [f, name, n].join(' '), family: f };
});
const file = process.argv[2];
if (file) {
  const res = read(readFileSync(file, 'utf8'));
  if (!res.ok) { console.error(res.errors.join('\n')); process.exit(1); }
  for (const a of analyse(res.data.mesures)) if (a.ok) points.push({ cfg: a.cfg, tps: a.m.ecriture.mediane, family: a.model.family, group: [a.model.family, a.cards, a.m.placement, a.method].join(' ') });
}

/* Temps d'une passe, en secondes : mémoire, calcul des cartes, partie fixe, échanges. */
for (const p of points) {
  const r = solve(p.cfg), b = r.best, calc = p.cfg.gpus.reduce((s, c) => s + c.gpu.calc * c.count, 0) * 1e12;
  const memory = b.alloc.reduce((s, a) => s + a.read / a.dev.bw / a.dev.n, 0);
  const flops = r.items.reduce((s, i) => s + i.flops, 0);
  Object.assign(p, { max: r.tps, tokens: r.tokens, x: [memory, flops / calc, 1e-3, b.linkTime + b.ssdLat] });
}
/* Moindres carrés sur l'erreur relative, coefficients positifs (descente coordonnée). */
function fit(list) {
  const w = [1, 0, 0, 1], X = list.map(p => p.x.map(v => v / (p.tokens / p.tps)));
  for (let it = 0; it < 3000; it++) for (let j = 0; j < 4; j++) {
    let up = 0, down = 0;
    for (const x of X) { const rest = x.reduce((s, v, k) => s + (k === j ? 0 : v * w[k]), 0); up += x[j] * (1 - rest); down += x[j] * x[j]; }
    w[j] = down ? Math.max(0, up / down) : 0;
  }
  return w;
}
const median = v => { const s = [...v].sort((a, b) => a - b), i = s.length >> 1; return s.length % 2 ? s[i] : (s[i - 1] + s[i]) / 2; };
const groups = [...new Set(points.map(p => p.group))], errors = { pourcentage: [], 'pourcentage par modèle': [], 'modèle à 4 termes': [] };
for (const g of groups) {
  const train = points.filter(p => p.group !== g), w = fit(train), all = median(train.map(p => p.tps / p.max));
  for (const p of points.filter(q => q.group === g)) {
    const same = train.filter(q => q.family === p.family);
    errors.pourcentage.push(Math.abs(Math.log(all * p.max / p.tps)));
    errors['pourcentage par modèle'].push(Math.abs(Math.log((same.length ? median(same.map(q => q.tps / q.max)) : all) * p.max / p.tps)));
    errors['modèle à 4 termes'].push(Math.abs(Math.log(p.tokens / p.x.reduce((s, v, k) => s + v * w[k], 0) / p.tps)));
  }
}
console.log(`${points.length} mesures, ${groups.length} configurations laissées de côté une par une`);
for (const [name, e] of Object.entries(errors)) console.log(`${name.padEnd(24)} erreur médiane ${(100 * (Math.exp(median(e)) - 1)).toFixed(0).padStart(3)} %, moyenne ${(100 * (Math.exp(e.reduce((a, b) => a + b) / e.length) - 1)).toFixed(0).padStart(3)} %`);
const w = fit(points);
console.log(`coefficients sur toutes les mesures : mémoire ×${w[0].toFixed(2)}, calcul ×${w[1].toFixed(2)}, fixe ${w[2].toFixed(2)} ms, échanges ×${w[3].toFixed(2)}`);

/* Contre-épreuve : les mesures de engine.js (autres machines et moteurs), jamais vues par l'ajustement. */
console.log('\nContre-épreuve sur les mesures de engine.js (tokens/s) :');
const held = { pourcentage: [], 'modèle à 4 termes': [] }, seen = new Set();
for (const model of MODELS) {
  if (model.quant !== 'UD-Q4_K_XL') continue;
  for (const [text, share, name, n] of model.shares || []) {
    if (text !== null || seen.has(model.family + name)) continue;
    seen.add(model.family + name);
    const gpu = globalThis.GPUS.find(g => g.name === name), old = name === 'RX 6800';
    const r = solve({ ...points[0].cfg, model, gpus: [{ gpu, count: n }], ram: { gib: 96, mts: 6000, channels: 2 },
      sys: { ...points[0].cfg.sys, bridge: false, vramReserve: 0.5, ramReserve: 4, ...(old && { pcieGen: 4, pcieLanes: 8 }) } }), b = r.best;
    const x = [b.alloc.reduce((s, a) => s + a.read / a.dev.bw / a.dev.n, 0), r.items.reduce((s, i) => s + i.flops, 0) / (gpu.calc * n * 1e12), 1e-3, b.linkTime + b.ssdLat];
    const real = share * r.tps, four = r.tokens / x.reduce((s, v, k) => s + v * w[k], 0);
    const same = points.filter(q => q.family === model.family), pct = median((same.length ? same : points).map(q => q.tps / q.max)) * r.tps;
    held.pourcentage.push(Math.abs(Math.log(pct / real))); held['modèle à 4 termes'].push(Math.abs(Math.log(four / real)));
    console.log(`  ${model.family.padEnd(18)}${(n + '× ' + name).padEnd(13)} mesuré ${real.toFixed(0).padStart(3)} | pourcentage ${pct.toFixed(0).padStart(3)} | 4 termes ${four.toFixed(0).padStart(3)}`);
  }
}
for (const [name, e] of Object.entries(held)) console.log(`  ${name.padEnd(24)} erreur moyenne ${(100 * (Math.exp(e.reduce((a, b) => a + b) / e.length) - 1)).toFixed(0)} %`);
console.log('\nConclusion : le calculateur garde le pourcentage. Refaire cette étude quand mesures.json contient plusieurs machines.');
