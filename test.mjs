// node test.mjs
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import './gpus.js'; import './boards.js'; import './prices.js'; import './engine.js'; import './mesures.js'; import './connecteur.js'; import './detection.js';
const { MODELS, DEFAULT_MODEL, solve, workload, simplex, GIB } = globalThis.LLM, GPUS = globalThis.GPUS, model = DEFAULT_MODEL;
// Cartes de moins de 400 Go/s : retirées du site, gardées ici car des mesures de la communauté et des cas limites s'appuient dessus.
const OLD_ROWS = [
  ['RTX 4060', 8, 272, 4, 8, 60.5],
  ['RTX 3060 12 Go', 12, 336, 4, 16, 51],
  ['GTX 980', 4, 224.4, 3, 16, 4.98],
  ['Radeon Pro Duo (Polaris)', 16, 224, 3, 16, 5.73, 2],
];
const OLD = Object.fromEntries(OLD_ROWS.map(([name, mem, bw, gen, lanes, calc, chips = 1]) => [name, { id: name, vendor: '', name, mem, bw, gen, lanes, calc, chips, bridge: 0, bridgeName: '' }]));
const gpu = n => { const g = GPUS.find(g => g.name === n) || OLD[n]; assert(g, n); return g; };
const sys = { pcieGen: 5, pcieLanes: 16, bridge: true, latPcie: 3, latCards: 33, latBridge: 1.5, latSsd: 50, vramReserve: 0, ramReserve: 0 };
const cfg = (gpus, o = {}) => ({ model, ctx: 8192, gpus: gpus.map(([n, c]) => ({ gpu: gpu(n), count: c })),
  ram: { gib: 128, mts: 6000, channels: 2 }, ssd: { bw: 14.9, count: 1 }, cpu: { tflops: 2.56 }, mtp: { on: false }, ...o, sys: { ...sys, ...o.sys } });
const near = (a, b, tol = 1e-6) => assert(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)), `${a} != ${b}`);
const noRam = { ram: { gib: 0, mts: 6000, channels: 2 } }, noSsd = { ssd: { bw: 0, count: 1 } };
const test = (n, f) => { f(); console.log('ok  ' + n); };
const atest = async (n, f) => { await f(); console.log('ok  ' + n); };

test('la somme des blocs = taille réelle du GGUF (93,661 Go)', () =>
  near(model.file, 93.661335, 1e-5));
test('5 modèles, toutes les quantifications, tailles = fichiers publiés', () => {
  const pub = { 'qwen3.8-flash-next': [66.368, 67.996, 70.539, 75.821, 79.57, 83.615, 89.454, 93.661, 111.324, 158.275, 169.154, 188.214, 354.019],
    'qwen4-35b-a3b': [21.883, 22.973, 23.906, 24.509, 25.529, 26.602, 27.671, 28.811, 29.874, 30.87, 32.026, 33.091, 34.165, 35.174, 36.606, 41.248, 42.367, 43.188, 50.936, 52.2, 59.982, 63.401, 112.8],
    'qwen3.8-27b': [6.181, 6.718, 7.195, 7.615, 8.412, 9.938, 10.924, 12.03, 13.135, 14.342, 15.347, 16.045, 16.553, 17.53, 17.648, 18.754, 19.86, 20.966, 21.969, 23.076, 24.171, 25.288, 28.035, 29.036, 31.447, 54.647],
    'mistral-5-nano': [26.741, 37.009, 38.307, 41.381, 49.887, 53.364, 58.005],
    'muse-glimmer-1.5-30b': [10.727, 11.495, 12.238, 12.426, 12.615, 13.111, 13.341, 13.429, 14.102, 15.666, 15.673, 15.673, 16.346, 19.181, 19.755, 21.764, 26.232, 29.6, 55.712] };
  assert.equal(new Set(MODELS.map(m => m.id)).size, 88);
  assert.equal(DEFAULT_MODEL.quant, 'UD-IQ4_XS');
  for (const [f, sizes] of Object.entries(pub)) { const ms = MODELS.filter(m => m.family === f); assert.equal(ms.length, sizes.length);
    ms.forEach((m, i) => { assert([1, 2, 3, 4, 5, 6, 8, 16].includes(m.bits)); near(m.file, sizes[i], 1.2e-3); }); } });
const pick = (f, q) => MODELS.find(m => m.family === f && m.quant === q);
test('Qwen3.8-27B dense : tout est lu à chaque token (à la main)', () => {
  const model = pick('qwen3.8-27b', 'UD-IQ4_XS'), r = solve(cfg([['RTX 5090', 1]], { ...noRam, ...noSsd, model }));
  near(r.tps, 1792 / (12.570515 + 0.874086 + 2 * 0.0755 + 8192 * 32768 / 1e9), 1e-6); console.log('    ' + r.tps.toFixed(1) + ' tok/s');
  const big = solve(cfg([['RTX 5090', 1]], { ...noRam, ...noSsd, model, ctx: 262144 }));
  near(big.tps, 1792 / (12.570515 + 0.874086 + 2 * 0.0755 + 262144 * 32768 / 1e9), 1e-6); }); // cache KV int8 : 16 couches x 4 têtes x 256 x 2 (K+V) x 1 octet
test('Muse Glimmer 1.5 : fenêtre glissante dans 39 couches, pas de tête MTP (à la main)', () => {
  const model = pick('muse-glimmer-1.5-30b', 'UD-Q4_K_XL');
  for (const ctx of [1024, 8192]) {
    const r = solve(cfg([['RTX 5090', 1]], { ...noRam, ...noSsd, model, ctx })), kv = (ctx * 13 * 512 + Math.min(ctx, 2048) * 39 * 512) / 1e9;
    near(r.tps, 1792 / (14.160214 + 0.756468 + kv + 0.756468 / 202048), 1e-6); }
  for (const text of ['chat', 'code', 'json']) { const r = solve(cfg([['RTX 5090', 1]], { model, text })); assert(r.ok && (!r.draft || r.draft.block)); } });
test('Qwen4-35B-A3B : 8 experts sur 256 (à la main)', () => {
  const model = pick('qwen4-35b-a3b', 'UD-IQ4_XS'), r = solve(cfg([['RTX 5090', 1]], { model })), s = r.items.reduce((a, i) => a + i.read, 0);
  near(s, 1.696273 + 0.417178 + 17.448305 * 8 / 256 + 2048 * 10240 / 1e9 + 2 * 0.0315 + 8192 * 320 / 1e9 + 16 * 72 / 1e9, 1e-6);
  near(r.tps, 1792 / s, 0.02); console.log('    ' + r.tps.toFixed(1) + ' tok/s'); assert(solve(cfg([['RTX 5090', 1]], { model, ctx: 1048576 })).ok); });
test('Mistral 5 Nano : 10 experts sur 512, 72 échanges entre cartes par token (à la main)', () => {
  const model = pick('mistral-5-nano', 'UD-Q4_K_XL'), r = solve(cfg([['RTX PRO 6000 Blackwell', 1]], { ...noRam, ...noSsd, model }));
  const s = 3.736568 + 0.855638 + 47.915729 * 10 / 512 + 2048 * 4096 / 1e9 + 2 * 0.0158 + 8192 * 1024 / 1e9 + 0.855638 / 262144;
  near(r.items.reduce((a, i) => a + i.read, 0), s, 1e-6); near(r.tps, 1792 / s, 0.02); console.log('    ' + r.tps.toFixed(1) + ' tok/s');
  const f = latCards => solve(cfg([['RTX 4090', 3]], { ...noRam, ...noSsd, model, sys: { latCards } })).multi.parallel.time;
  near(f(133) - f(33), (40 + 32) * 100e-6); });
test('tous les modèles : résultats finis avec 0, 1 ou 2 cartes, MTP compris', () => {
  for (const model of MODELS) for (const g of [[], [['RTX 4060', 1]], [['Radeon Pro VII', 2]]]) for (const mtp of [{ on: false }, { on: true, n: 3, accept: 0.8 }]) {
    const r = solve(cfg(g, { model, mtp })); assert(r.ok && isFinite(r.tps) && r.tps > 0 && isFinite(r.prefill.tps) && r.prefill.tps > 0, model.id);
    for (const m of Object.values(r.byMode)) near(m.alloc.reduce((s, a) => s + a.stored, 0), r.total); } });
test('fenêtre maximale : la bonne frontière, comparée à un balayage complet', () => {
  const { contextWindow, DROP } = LLM; const seen = {};
  for (const f of ['qwen3.8-flash-next', 'qwen4-35b-a3b', 'qwen3.8-27b', 'mistral-5-nano']) for (const [g, o] of [[[['RTX 3090', 1]], { ram: { gib: 32, mts: 5600, channels: 2 }, ...noSsd }], [[['RTX 3090', 1]], noRam], [[['RTX 4060', 1]], {}], [[['RTX 5090', 2]], {}], [[], {}], [[['RTX 4090', 1]], { ...noRam, ...noSsd }], [[['RTX 4080', 1]], { ...noRam, ...noSsd }]]) {
    const model = pick(f, 'UD-IQ4_XS') ?? pick(f, 'UD-Q4_K_XL'), c = cfg(g, { ...o, model }), w = contextWindow(c);
    if (!w.ok) { assert(!solve({ ...c, ctx: 4096 }).ok); seen.none = 1; continue; }
    seen[w.reason] = 1; let last = 0, prev = Infinity; const step = model.maxCtx / 256;
    for (let x = 4096; x <= model.maxCtx; x += step) { const r = solve({ ...c, ctx: x }); const v = r.ok ? r.tps : 0; assert(v <= prev * (1 + 1e-9), `${f} ${x} ${v} > ${prev}`); prev = v; if (v >= w.base.tps * DROP) last = x; }
    assert(w.ctx >= last && w.ctx < last + step || w.ctx === model.maxCtx, `${w.ctx} ${last}`);
    if (w.ctx < model.maxCtx) { const n = solve({ ...c, ctx: w.ctx + 1024 }); assert(!n.ok || n.tps < w.base.tps * DROP); }
  }
  console.log('    cas vus : ' + Object.keys(seen)); assert(seen.max && seen.drop && seen.memory); });
test('placement : contexte en VRAM avant les experts, table engram dans la place libre (VRAM, RAM, puis SSD)', () => {
  const o = { ram: { gib: 16, mts: 5600, channels: 4 }, cpu: { tflops: 0.96 }, sys: { vramReserve: 0.5, ramReserve: 12 } }; let full = 0; const seen = { gpu: 0, ram: 0, ssd: 0 };
  for (const model of MODELS) for (const gib of [16, 128]) for (const g of [[['RX 6800', 2]], [['RTX 5090', 1]], [['RTX 4060', 1]], [['RTX PRO 6000 Blackwell', 1]]]) for (const ctx of [4096, 65536, model.maxCtx]) {
    const r = solve(cfg(g, { ...o, ram: { ...o.ram, gib }, model, ctx })), on = (kind, id) => r.best.alloc.filter(a => a.dev.kind === kind).reduce((s, a) => s + (a.parts.find(p => p.id === id)?.size ?? 0), 0);
    const it = id => r.items.find(i => i.id === id)?.size ?? 0;
    near(on('gpu', 'table') + on('ram', 'table') + on('ssd', 'table'), it('table'));
    const free = kinds => r.best.alloc.filter(a => kinds.includes(a.dev.kind)).reduce((s, a) => s + a.dev.cap - a.stored, 0);
    if (on('ram', 'table') > 1e-3) assert(free(['gpu']) < 1e-3, 'VRAM libre ' + model.id);
    if (on('ssd', 'table') > 1e-3) { assert(r.best.alloc.some(a => a.dev.kind === 'ram')); assert(free(['gpu', 'ram']) < 1e-3, 'place libre ' + model.id); }
    for (const a of r.best.alloc) assert(a.stored <= a.dev.cap + 1e-6);
    if (on('ram', 'table') + on('ssd', 'table') > 1e-3 && g[0][1] === 2) near(r.best.alloc.filter(a => a.dev.kind === 'gpu').reduce((s, a) => s + a.dev.n, 0), 2);
    for (const k in seen) if (on(k, 'table') > 1e-3) seen[k]++;
    if (!r.best.k) continue;
    const vram = r.best.alloc.filter(a => a.dev.kind === 'gpu' && !a.dev.extra).reduce((s, a) => s + a.dev.cap, 0), room = vram - it('dense') - it('output') - it('state');
    assert(on('gpu', 'ctx') >= Math.min(it('ctx'), Math.max(0, room)) - 1e-6, model.id + ' ' + ctx); if (room > it('ctx')) full++;
  }
  console.log('    table engram : ' + JSON.stringify(seen)); assert(full > 50 && seen.gpu && seen.ram && seen.ssd); });
test('placement dynamique : SSD seulement si la RAM est pleine, avec les experts les moins demandés', () => {
  let used = 0;
  for (const model of MODELS.filter(m => m.expertsSize)) for (const g of ['RTX 3060 12 Go', 'RTX 4090', 'RX 6800']) for (const n of [1, 2]) for (const gib of [8, 16, 32, 128]) {
    const r = solve(cfg([[g, n]], { model, ram: { gib, mts: 5600, channels: 2 }, sys: { ramReserve: 4 } })), at = {};
    for (const a of r.best.alloc) { const e = a.parts.find(p => p.id === 'experts'), q = at[a.dev.kind] ??= { load: 0, size: 0, free: 0, other: 0 };
      q.load += e.load; q.size += e.size; q.free += a.dev.cap - a.stored; q.other += a.parts.filter(p => p.id !== 'table').reduce((s, p) => s + p.size, 0); }
    near(Object.values(at).reduce((s, q) => s + q.load, 0), 1);
    if (!(at.ssd?.other > 1e-3)) continue;
    used++; assert(at.ram.free < 1e-3, 'RAM libre ' + model.id + g + gib);
    assert(at.ssd.load / at.ssd.size <= at.ram.load / at.ram.size + 1e-9 && at.ssd.load / at.ssd.size <= at.gpu.load / at.gpu.size + 1e-9, model.id + g + gib);
  }
  console.log('    ' + used + ' cas avec des poids sur le SSD'); assert(used > 10); });
test('prix d’occasion : chaque ligne vise une carte de la liste, avec un prix plausible', () => {
  const { cards, ram, ramPrice } = globalThis.PRICES, all = Object.values(cards);
  for (const p of all) { gpu(p.name); assert(GPUS.some(g => g.name === p.name), p.name); assert(p.price > 50 && p.price < 20000 && (p.lbc || p.ebay), p.name); assert(!p.ebay || p.source, p.name); }
  near(cards['RTX 3090'].price, (1000 + 1608 / 1.0695) / 2); near(cards['RTX 4070 (GDDR6)'].price, 535);
  for (const k of ram) assert(k.price > 0 && k.gib >= 16);
  for (const type of ['DDR4', 'DDR5']) { const p = [16, 32, 64, 128].map(g => ramPrice(type, g).price); p.forEach((x, i) => assert(!i || x > p[i - 1])); }
  assert.equal(ramPrice('DDR3', 16), null); console.log('    ' + all.length + ' cartes avec un prix'); });
test('cartes mères : caractéristiques, estimation, second processeur et RAM', () => {
  const { TYPES, CPUS, OPTIONS, fromSpec, tidy, covers, typePrice, estimate, cpuFor, ports, maxRam, maxCh, slots, fit, upgrade, moreRam } = globalThis.BOARD, P = globalThis.PRICES;
  const pc = { bRam: 'DDR4', bReg: false, bCh: 2, bDimms: 4, bMax: 128, bSock: 1, bPorts: 1, gen: 4, lanes: 16, lanes2: 8, split: true, bM2: 2, m2gen: 4 };
  const s = { ...pc, cpus: 1, cores: 8, ghz: 3.8, isa: 32, mts: 3200, ch: 2, ram: 32, ssd: 7.4, ssdN: 1 }, cur = fromSpec(s), at = o => TYPES.find(t => Object.entries(o).every(([k, v]) => t[k] === v));
  for (const t of TYPES) { assert(typePrice(t, P).price >= 50 && P.cpus[cpuFor(t).name], t.name); assert(covers(t, t)); assert(!/ASUS|MSI|Supermicro|ASRock|Huananzhi/.test(t.name + t.short)); }
  for (const n of Object.keys(P.boards)) assert(TYPES.some(t => t.from.split(',').includes(n)), n); for (const n of Object.keys(P.cpus)) assert(CPUS.some(c => c.name === n), n);
  // Ports : premier port partagé, puis moitié des ports avec un seul processeur sur deux.
  const two = fromSpec({ ...pc, bPorts: 3 }); assert.deepEqual(slots(two, 1, 1), [[4, 16]]); assert.deepEqual(slots(two, 1, 3), [[4, 8], [4, 8], [4, 8]]);
  const duo = { ...s, bReg: true, bCh: 4, bDimms: 16, bMax: 1024, bSock: 2, bPorts: 4, gen: 3, lanes2: 16, split: false, bM2: 1, m2gen: 3, mts: 2400, ch: 4, ram: 64 }, D = fromSpec(duo);
  assert.equal(ports(D, 1), 2); assert.equal(ports(D, 2), 4); assert.equal(maxRam(D, 1), 512);
  // Cocher mieux ne fait jamais baisser l'estimation.
  for (const k of ['bPorts', 'bMax', 'bDimms', 'bM2', 'gen', 'm2gen']) { let p = 0; for (const v of OPTIONS[k]) { const e = estimate(fromSpec({ ...pc, [k]: v }), P); assert(e.price >= p, k); p = e.price; } }
  assert(estimate(D, P).price > 0); assert(estimate(fromSpec({ ...pc, bPorts: 8 }), P).rare); assert.deepEqual(estimate(fromSpec({ ...pc, bM2: 1 }), P), { price: 120, rare: false });
  assert.equal(tidy({ ...pc, bCh: 8 }, 'bCh').bDimms, 8); assert.equal(tidy({ ...pc, bCh: 4, bDimms: 2 }, 'bDimms').bCh, 2); assert.equal(tidy({ ...pc, bSock: 2 }, 'bSock').bPorts, 2);
  for (const bSock of OPTIONS.bSock) for (const bDimms of OPTIONS.bDimms) for (const bCh of OPTIONS.bCh) for (const k of ['bCh', 'bDimms', 'bSock']) { const t = tidy({ ...pc, bSock, bDimms, bCh }, k); assert(t.bDimms >= t.bCh * t.bSock && t.bCh >= 1, JSON.stringify(t)); }
  // Limites : RAM, génération, canaux, SSD.
  const f = fit({ ...s, ram: 999, mts: 6000, ch: 8, ssd: 14.9, ssdN: 9 }, cur); assert.deepEqual([f.ram, f.mts, f.ch, f.ssd, f.ssdN], [128, 3200, 4, 7.4, 2]); assert.equal(fit({ ...s }, fromSpec({ ...pc, bM2: 0 })).ssd, 0.55);
  for (const b of TYPES) for (let c = 1; c <= b.cpus; c++) { for (const ch of [1, 2, 4]) assert.equal(fit({ ...s, cpus: c, ch }, b).ch, ch, b.name); assert(maxCh(b, c) >= b.ch * c); assert.equal(fit({ ...s, cpus: c }, b, true).ch, b.ch * c); }
  // Même famille : seulement la carte mère. DDR5 : processeur et RAM en plus. Deux sockets : deux processeurs et RAM serveur.
  const up = (t, c = 1, x = s, from = cur) => upgrade(x, from, t, c, P), xeon = P.cpus['Xeon E5-2680 v4'].price, three = TYPES.find(t => t.kind === cur.kind && ports(t, 1) === 3), ddr5 = at({ ram: 'DDR5', ch: 2, m2: 4 }), dual = at({ cpus: 2, dimms: 8 });
  near(up(three).price, typePrice(three, P).price); assert.equal(up(three).set.ram, undefined);
  near(up(ddr5).price, typePrice(ddr5, P).price + P.cpus['Ryzen 7 7700'].price + P.ramPrice('DDR5', 32).price); assert.equal(up(ddr5).set.mts, 5600);
  const big = up(dual, 2); near(big.price, typePrice(dual, P).price + 2 * xeon + 128 * P.rdimm.DDR4.price); assert.equal(big.set.ch, 8); assert.equal(big.set.cores, 28); assert.equal(big.set.ssd, 3.5);
  const second = upgrade(duo, D, D, 2, P); assert(second.same); near(second.price, 2 * xeon + 64 * P.rdimm.DDR4.price); assert.equal(second.set.ram, 128);
  const small = fromSpec({ ...pc, bDimms: 2, bMax: 64 }); assert(moreRam(s, small, 32, P).text.startsWith('Remplacer')); assert(moreRam(s, cur, 32, P).text.startsWith('Ajouter')); assert.equal(moreRam(s, small, 64, P), null); });
test('ponts : prix par paire, et nombre de ponts réellement installés', () => {
  const P = globalThis.PRICES; for (const b of P.bridges) for (const n of b.cards) assert(gpu(n).bridge > 0, n);
  assert(P.bridgeOf('RTX 3090').rare && P.bridgeOf('RTX 2080 Ti').pair > 0); for (const n of ['Radeon Pro VII', 'Quadro GP100', 'Quadro GV100', 'Quadro RTX 8000', 'Quadro RTX 5000']) assert.equal(P.bridgeOf(n), undefined); // introuvables : jamais proposés
  const f = (n, bridge) => { const c = cfg([['RTX 3090', n]]); return solve({ ...c, sys: { ...c.sys, bridge } }).tps; }, id = gpu('RTX 3090').id;
  for (const n of [2, 4]) { near(f(n, { [id]: n / 2 }), f(n, true)); near(f(n, {}), f(n, false)); assert(f(n, true) >= f(n, false)); }
  assert(f(4, { [id]: 1 }) <= f(4, true) * (1 + 1e-9) && f(4, { [id]: 1 }) >= f(4, {}) * (1 - 1e-9)); });
test('ports : des ports identiques donnent le calcul habituel, un port lent ne freine que sa carte', () => {
  for (const g of [[['RTX 5090', 2]], [['RTX 3090', 2], ['RTX 5090', 1]]]) { const n = g.reduce((s, x) => s + x[1], 0), a = cfg(g), f = slots => solve({ ...a, sys: { ...a.sys, slots } });
    const all = [a.sys.pcieGen, a.sys.pcieLanes]; near(f(Array(n).fill(all)).tps, solve(a).tps);
    const slow = f([...Array(n - 1).fill(all), [3, 1]]); assert(slow.tps <= solve(a).tps * (1 + 1e-9)); assert(slow.prefill.tps <= solve(a).prefill.tps * (1 + 1e-9));
    const less = cfg([['RTX 5090', 1]]); assert(slow.tps >= solve(less).tps * (1 - 1e-9)); } });
test('mesures de la communauté : aucune ne dépasse le plafond (génération sans MTP, puis prompt)', () => {
  const F = 'qwen3.8-flash-next', Q = 'qwen4-35b-a3b', D = 'qwen3.8-27b', M = 'mistral-5-nano', ddr4 = { ram: { gib: 64, mts: 3000, channels: 2 }, sys: { pcieGen: 4, ramReserve: 4 } };
  const gen = [
    [D, 'UD-Q4_K_M', 'RTX 3090', 1, 41.55], [D, 'UD-Q4_K_M', 'RTX 4090', 1, 43.83], [D, 'UD-Q4_K_M', 'RTX 5090', 1, 74.18], [D, 'UD-Q4_K_XL', 'RTX 5090', 1, 79.54], // hackmd thc1006, llm-speed.com
    [Q, 'UD-Q4_K_M', 'RTX 4090', 1, 157.9], [Q, 'UD-Q4_K_XL', 'RTX 5090', 1, 174.9], [Q, 'UD-Q4_K_M', 'RTX 3090', 1, 123], // computingforgeeks, Unsloth, gpubattle
    [Q, 'UD-Q4_K_XL', 'RTX 5070 Ti', 2, 175], // dev.to keithval, parallèle sur mesure
    [F, 'UD-IQ3_XXS', 'RTX 3090', 1, 77.6, ddr4], // insiderllm : experts en partie en RAM
    [M, 'UD-Q4_K_XL', 'RTX 5090', 1, 69.9], // njannasch.dev : llama.cpp, experts en partie en RAM
  ];
  for (const [f, q, g, n, tps, o] of gen) { const r = solve(cfg([[g, n]], { ctx: 4096, model: pick(f, q), ...o })), x = tps / r.tps;
    console.log('    ' + (n + 'x ' + g).padEnd(15) + pick(f, q).id.padEnd(30) + String(tps).padStart(6) + ' /' + r.tps.toFixed(0).padStart(4) + ' = ' + (x * 100).toFixed(0) + ' %'); assert(x < 1 && x > 0.2, g + f); }
  const pre = [[D, 'UD-Q4_K_XL', 'RTX 5090', 1, 11827, 3841], [F, 'UD-IQ3_XXS', 'RTX 3090', 1, 32512, 2738, ddr4], [Q, 'UD-IQ3_S', 'RTX 3090', 1, 8192, 5200], [Q, 'UD-Q4_K_XL', 'Radeon Pro VII', 2, 21000, 1348]];
  for (const [f, q, g, n, ctx, tps, o] of pre) { const r = solve(cfg([[g, n]], { model: pick(f, q), ...o, ctx })), x = tps / r.prefill.tps;
    console.log('    prompt ' + (n + 'x ' + g).padEnd(18) + String(tps).padStart(5) + ' /' + r.prefill.tps.toFixed(0).padStart(6) + ' = ' + (x * 100).toFixed(0) + ' % ' + r.prefill.limit); assert(x < 1); } });
test('solveur : pas de vitesse aberrante due aux arrondis (W6800, MTP, peu de RAM)', () => {
  const model = pick('qwen3.8-flash-next', 'UD-IQ3_XXS');
  for (const ctx of [16384, 32768]) for (const bw of [3, 7, 14]) for (const pcieGen of [3, 4, 5]) {
    const r = solve(cfg([['Radeon Pro W6800', 1]], { model, ctx, ram: { gib: 16, mts: 3200, channels: 2 }, cpu: { tflops: 1 }, ssd: { bw, count: 1 }, mtp: { on: true, n: 2, accept: 0.7 }, sys: { pcieGen, vramReserve: 0.5, ramReserve: 4 } }));
    assert(r.tps > 10 && r.tps < 512 / 3, String(r.tps));
    for (const m of Object.values(r.byMode)) assert(m.memTime >= Math.max(...m.alloc.map(a => a.time)) * (1 - 1e-6), m.mode); } });
test('données GPU valides et sans doublon', () => {
  assert.equal(new Set(GPUS.map(g => g.id)).size, GPUS.length);
  for (const g of GPUS) assert(g.mem > 0 && g.bw > 0 && g.gen >= 2 && g.lanes >= 4 && g.calc > 0.5 && g.bw >= 400 && g.calc < 600 && g.chips >= 1, g.name);
  console.log('    ' + GPUS.length + ' cartes');
});
test('1 carte où tout tient : octets lus / bande passante (calcul à la main)', () => {
  const read = 3.617140 + 0.521472 + 60.384870 * 10 / 512 + 2048 * 12288 / 1e9 + 2 * 0.0585 + 8192 * 384 / 1e9 + 1440 / 1e9;
  const r = solve(cfg([['RTX PRO 6000 Blackwell', 1]], { ...noRam, ...noSsd }));
  near(r.tps, 1792 / read); console.log('    ' + r.tps.toFixed(1) + ' tok/s');
});
test('CPU seul : borné par la RAM', () => {
  const r = solve(cfg([], noSsd)); near(r.ramBw, 96); assert(r.tps > 15 && r.tps < 96 / 5.3); console.log('    ' + r.tps.toFixed(1) + ' tok/s'); });
test('sans mémoire suffisante ni SSD : refus', () => assert.equal(solve(cfg([['RTX 4090', 1]], { ...noRam, ...noSsd })).ok, false));
test('SSD seul derrière une petite carte : possible mais lent', () => {
  const r = solve(cfg([['RTX 4060', 1]], noRam)), s = solve(cfg([['RTX 4060', 1]])); assert(r.ok && r.tps < s.tps); });
test('le pont NVLink aide 2x RTX 3090, est ignoré sur RTX 4090', () => {
  const f = (n, c, b) => solve(cfg([[n, c]], { sys: { bridge: b } }));
  assert(f('RTX 3090', 2, true).tps > f('RTX 3090', 2, false).tps * 1.1);
  near(f('RTX 4090', 2, true).tps, f('RTX 4090', 2, false).tps); });
const shared = r => r.best.k > 1 && ['parallel', 'gpuparallel'].includes(r.best.mode);
test('2 x RX 6800 sans pont : le parallèle rapporte beaucoup avec Qwen3.8-27B, presque rien avec Qwen4-35B', () => {
  const o = { ctx: 4096, ram: { gib: 16, mts: 5600, channels: 4 }, cpu: { tflops: 0.96 }, sys: { vramReserve: 0.5, ramReserve: 12 } };
  for (const model of MODELS.filter(m => ['qwen3.8-27b', 'qwen4-35b-a3b'].includes(m.family) && (m.bits === 3 || m.bits === 4))) {
    const r = solve(cfg([['RX 6800', 2]], { ...o, model })); const { parallel, chain } = r.multi;
    console.log('    ' + model.id.padEnd(28) + ' parallèle ' + (1 / parallel.time).toFixed(1).padStart(6) + '  chaîne ' + (1 / chain.time).toFixed(1).padStart(6));
    const gain = chain.time / parallel.time; assert(model.family === 'qwen3.8-27b' ? gain > 1.4 && shared(r) : gain > 0.9 && gain < 1.1, model.id + gain); } });
test('échange entre cartes : coût exact, et bascule selon la latence', () => {
  const model = pick('qwen3.8-27b', 'UD-IQ4_XS'), f = latCards => solve(cfg([['RTX 4090', 2]], { ...noRam, ...noSsd, model, sys: { latCards } }));
  near(f(133).multi.parallel.time - f(33).multi.parallel.time, 128 * 100e-6); // 64 couches x 2 échanges
  assert(shared(f(0)) && !shared(f(1000))); });
test('dense sur 2 cartes : la chaîne garde la vitesse d’une carte, le pont la double (à la main)', () => {
  const o = { ...noRam, ...noSsd, model: pick('qwen3.8-27b', 'UD-IQ4_XS') }, read = 12.570515 + 0.874086 + 2 * 0.0755 + 8192 * 32768 / 1e9;
  const none = { ...o, sys: { latPcie: 0, latBridge: 0, latCards: 1e6, bridge: false } }, on = { ...o, sys: { latPcie: 0, latBridge: 0, latCards: 1e6 } };
  near(solve(cfg([['RTX 3090', 2]], none)).tps, 936.2 / read, 2e-3); near(solve(cfg([['RTX 3090', 2]], on)).tps, 2 * 936.2 / read, 5e-3);
  const model = pick('qwen3.8-flash-next', 'UD-IQ4_XS'), big = { ...on, model }, four = solve(cfg([['RTX 3090', 4]], big)), s = four.items.reduce((a, i) => a + i.read, 0);
  assert.equal(four.best.mode, 'pairs'); near(four.tps, 2 * 936.2 / s, 5e-3);
  const h = solve(cfg([['RTX 4090', 2]], { ...noSsd, sys: { latCards: 1e6 } })).multi.chain; assert.equal(h.mode, 'pipeline');
  const all = h.alloc.reduce((x, a) => x + a.time, 0); assert(h.overlap ? h.memTime < all : Math.abs(h.memTime - all) < 1e-6); });
test('le pont ne ralentit jamais, et accélère les paires compatibles', () => {
  const quad = { ram: { gib: 128, mts: 6000, channels: 4 }, ctx: 262144, mtp: { on: true, n: 3, accept: 0.84 }, sys: { vramReserve: 0.5, ramReserve: 4 }, ssd: { bw: 7.4, count: 1 }, cpu: { tflops: 1.28 } };
  for (const [n, o, strict] of [['Radeon Pro VII', quad, true], ['Radeon Pro VII', { ctx: 262144 }, true], ['RTX 3090', {}, true], ['RTX A6000', noRam, true]]) {
    const [on, off] = [true, false].map(bridge => solve(cfg([[n, 2]], { ...o, sys: { ...o.sys, bridge } })).tps);
    assert(strict ? on > off : on >= off - 1e-9, n); console.log('    2x ' + n + ' : ' + off.toFixed(2) + ' -> ' + on.toFixed(2) + ' (+' + ((on / off - 1) * 100).toFixed(1) + ' %)'); } });
test('monotonie : plus de cartes, de RAM, de débit ou de VRAM ne ralentit jamais', () => {
  let p = 0; for (let n = 0; n <= 8; n++) { const t = solve(cfg(n ? [['RTX 3090', n]] : [])).tps; assert(t >= p - 1e-9); p = t; }
  p = 0; for (const mts of [3200, 4800, 6000, 8000]) { const t = solve(cfg([['RTX 4070 (GDDR6X)', 1]], { ram: { gib: 128, mts, channels: 2 } })).tps; assert(t >= p - 1e-9); p = t; }
  p = 0; for (const gib of [0, 16, 32, 64, 128]) { const t = solve(cfg([['RTX 4070 (GDDR6X)', 1]], { ram: { gib, mts: 6000, channels: 2 } })).tps; assert(t >= p - 1e-9); p = t; } });
test('monotonie sans pont, et avec paires', () => {
  for (const n of ['RTX 4090', 'RTX 3090', 'RX 6800']) for (const o of [{}, noRam]) { let p = 0; for (let k = 1; k <= 6; k++) { const t = solve(cfg([[n, k]], o)).tps; assert(t >= p - 1e-9); p = t; } } });
test('placement : tout est stocké une fois, aucune capacité dépassée', () => {
  for (const c of [[['RTX 5090', 1]], [['RTX 5090', 1], ['RTX 3060 12 Go', 2]], [['Radeon Pro Duo (Polaris)', 1]], [['RTX 3090', 3]], [['RTX 4090', 2]]]) {
    const r = solve(cfg(c, { ram: { gib: 48, mts: 6000, channels: 2 } }));
    for (const m of Object.values(r.byMode)) {
      near(m.alloc.reduce((s, a) => s + a.stored, 0), r.total);
      for (const a of m.alloc) assert(a.stored <= a.dev.cap + 1e-6);
    } } });
// Part des couches où au moins un expert n'est pas en VRAM : les seules où la carte et le reste travaillent en même temps.
const busy = (m, x) => { const s = x.alloc.filter(a => a.dev.kind !== 'gpu').reduce((q, a) => q + a.parts.find(p => p.id === 'experts').load, 0); return s > 1e-6 ? 1 - (1 - Math.min(1, s)) ** m.expertsUsed : 0; };
test('1000 configurations au hasard : les placements respectent toutes les contraintes', () => {
  let seed = 5, n = 0; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647, any = a => a[Math.floor(rnd() * a.length)];
  while (n < 1000) {
    const m = any(MODELS), r = solve({ ...cfg([]), model: m, ctx: Math.min(m.maxCtx, 1024 * Math.ceil(2 ** (rnd() * 10))), gpus: Array.from({ length: Math.floor(rnd() * 3) }, () => ({ gpu: any([...GPUS, ...Object.values(OLD)]), count: 1 + Math.floor(rnd() * 3) })),
      ram: { gib: any([0, 16, 64, 256]), mts: 5600, channels: any([2, 8]) }, ssd: { bw: any([0, 7.4]), count: 1 }, sys: { ...sys, latCards: any([0, 33, 200]) } });
    n++; if (!r.ok) continue;
    for (const x of Object.values(r.byMode)) {
      near(x.alloc.reduce((s, a) => s + a.stored, 0), r.total);
      for (const a of x.alloc) { assert(a.stored <= a.dev.cap + 1e-6); for (const p of a.parts) assert(p.size > -1e-6); }
      // Les temps s'additionnent, sauf entre cartes en parallèle et, si overlap, entre les experts des cartes et ceux de la RAM.
      const gp = x.mode === 'gpuparallel', sum = v => v.reduce((p, q) => p + q, 0);
      const times = (gpu, ex) => x.alloc.filter(a => (a.dev.kind === 'gpu') === gpu).map(a => sum(a.parts.filter(p => (p.id === 'experts') === ex).map(p => p.time)) / (gpu ? (gp ? a.dev.n : a.dev.unit) : 1));
      const cards = ex => (gp ? Math.max(0, ...times(true, ex)) : sum(times(true, ex))), host = ex => sum(times(false, ex));
      near(x.memTime, cards(false) + host(false) + (x.overlap ? Math.max(cards(true), (1 - busy(m, x)) * cards(true) + host(true)) : cards(true) + host(true)), 1e-6); } } });
test('optimalité : aucun placement aléatoire valide ne bat le simplexe', () => {
  let seed = 7; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647; let checked = 0;
  for (let k = 0; k < 300; k++) {
    const I = 4, D = 3, size = Array.from({ length: I }, () => 1 + 9 * rnd()), cost = size.map(() => Array.from({ length: D }, () => rnd() * 5));
    const cap = [rnd() * 15, rnd() * 15, 100], par = k % 2, N = I * D + 1, rows = [];
    for (let i = 0; i < I; i++) { const a = Array(N).fill(0); for (let j = 0; j < D; j++) a[i * D + j] = 1; rows.push({ a, b: 1, eq: true }); }
    for (let j = 0; j < D; j++) { const a = Array(N).fill(0), t = Array(N).fill(0);
      for (let i = 0; i < I; i++) { a[i * D + j] = size[i]; t[i * D + j] = cost[i][j]; } rows.push({ a, b: cap[j] }); t[N - 1] = -1; if (par) rows.push({ a: t, b: 0 }); }
    const c = Array(N).fill(0); if (par) c[N - 1] = 1; else for (let i = 0; i < I; i++) for (let j = 0; j < D; j++) c[i * D + j] = cost[i][j];
    const opt = simplex(c, rows).value;
    for (let q = 0; q < 300; q++) {
      const x = size.map(() => { const w = Array.from({ length: D }, () => rnd() ** 3), s = w.reduce((a, b) => a + b); return w.map(v => v / s); });
      const use = j => x.reduce((s, r, i) => s + r[j] * size[i], 0), tm = j => x.reduce((s, r, i) => s + r[j] * cost[i][j], 0);
      if ([0, 1, 2].some(j => use(j) > cap[j])) continue;
      const v = par ? Math.max(tm(0), tm(1), tm(2)) : tm(0) + tm(1) + tm(2); checked++; assert(v >= opt - 1e-7);
    } }
  assert(checked > 5000); console.log('    ' + checked + ' placements comparés'); });
test('les temps de la VRAM, de la RAM et du SSD s’additionnent (à la main)', () => {
  for (const model of MODELS) for (const gib of [16, 128]) {
    const b = solve(cfg([['RTX 3090', 1]], { model, ram: { gib, mts: 6000, channels: 2 }, sys: { latSsd: 0 } })).byMode.pipeline, of = k => b.alloc.find(a => a.dev.kind === k);
    const lent = (a, bw) => a ? a.parts.reduce((s, p) => s + p.time, 0) - a.read / bw : 0; // écart dû au calcul, jamais négatif
    assert(lent(of('gpu'), 936.2) > -1e-5 && lent(of('ram'), 96) > -1e-5, model.id);
    near(b.time, b.alloc.reduce((s, a) => s + a.time, 0) + b.linkTime + b.ssdLat, 1e-6); } });
test('carte et RAM en même temps pour les experts : seulement si c’est plus rapide', () => {
  const seen = { oui: 0, non: 0 };
  for (const model of MODELS) for (const g of [[], [['RTX 4060', 1]], [['RTX 5090', 1]], [['RX 6800', 2]]]) for (const tflops of [0.01, 2.56]) {
    const r = solve(cfg(g, { model, cpu: { tflops } })), t = on => Math.min(...Object.values(r.byMode).filter(x => x.overlap === on).map(x => x.time));
    near(r.best.time, Math.min(t(true), t(false))); assert(!r.best.overlap || t(true) < t(false), model.id); if (!model.expertsSize) assert(t(true) === Infinity);
    seen[r.best.overlap ? 'oui' : 'non']++; }
  console.log('    ' + JSON.stringify(seen)); assert(seen.oui > 5 && seen.non > 5);
  // À la main : l'attention, puis le plus long entre les experts de la carte et ceux de la RAM.
  const nano = pick('mistral-5-nano', 'UD-Q4_K_XL'), x = solve(cfg([['RTX 5090', 1]], { ...noSsd, model: nano })).byMode['pipeline+ram'];
  const [card, ram] = ['gpu', 'ram'].map(k => x.alloc.find(a => a.dev.kind === k)), e = a => a.parts.find(p => p.id === 'experts').time;
  near(x.memTime, card.time - e(card) + ram.time - e(ram) + Math.max(e(card), (1 - busy(nano, x)) * e(card) + e(ram)), 1e-6); });
test('SSD : débit réel, lecture puis calcul, une attente par couche où un expert manque (à la main)', () => {
  const m = { ...pick('mistral-5-nano', 'UD-Q4_K_XL'), hot: [[1, 1]] }, o = { ...noRam, model: m }, b = solve(cfg([['RTX 3090', 1]], o)).byMode.pipeline, ssd = b.alloc.find(a => a.dev.kind === 'ssd'), e = ssd.parts.find(p => p.id === 'experts');
  const read = e.load * m.expertsSize * 10 / 512, calc = Math.max(read / 96, Math.min(e.load * m.flops.experts / 2.56e12, Math.max(read / 31.504, e.load * m.flops.experts / (gpu('RTX 3090').calc * 1e12))));
  assert(e.load > 0.3 && read > 0.3); near(e.time + b.ssdLat, read / (14.9 * 0.8) + calc + 28 * (1 - (1 - e.load) ** 10) * 50e-6, 1e-3);
  // Relevé d'un utilisateur avec 2 RX 6800 sans RAM (modèle non précisé) : environ 2 tokens/s. Un logiciel sans cache d'experts ne peut pas dépasser le second chiffre.
  for (const [f, q] of [['qwen3.8-flash-next', 'UD-IQ4_XS'], ['mistral-5-nano', 'UD-Q4_K_XL']]) { const model = pick(f, q), r = x => solve(cfg([['RX 6800', 2]], { ...noRam, model: x })).tps, a = r(model), c = r({ ...model, hot: [[1, 1]] });
    console.log('    2x RX 6800 sans RAM, ' + f + ' : ' + a.toFixed(1) + ', sans cache d’experts ' + c.toFixed(1)); assert(c < a && c > 2); } });
test('SSD : le plafond reste au-dessus de SGLang (Flash-Next en FP8, RTX 5070 Ti, 36 Gio de RAM et SSD PCIe 5.0 : 14,9 tokens/s)', () => {
  // FP8 : un octet par poids, soit la moitié des opérations comptées. 10 experts sur 512 en VRAM : le reste de la carte est réservé.
  const base = pick('qwen3.8-flash-next', 'UD-IQ4_XS'), f = base.flops, model = { ...base, dense: f.dense / 2e9, output: f.output / 2e9, expertsSize: f.experts / 2e9 * 51.2 };
  const used = model.dense + model.output + model.expertsSize * 10 / 512 + 2 * model.state + 4096 * (12288 + 384) / 1e9, r = solve(cfg([['RTX 5070 Ti', 1]], { model, ctx: 4096, ram: { gib: 36, mts: 6000, channels: 2 }, sys: { vramReserve: 16 - used / GIB } }));
  console.log('    14.9 / ' + r.tps.toFixed(1)); assert(r.tps > 14.9); });
test('plus de VRAM ne ralentit jamais, et accélère toujours quand la carte et la RAM travaillent l’un après l’autre', () => {
  for (const model of MODELS) for (const gib of [16, 128]) { let p = 0; const line = [];
    for (const mem of [8, 12, 16, 24, 32, 48, 64, 96]) {
      const r = solve(cfg([], { model, ram: { gib, mts: 6000, channels: 2 }, gpus: [{ gpu: { ...gpu('RTX 5090'), mem }, count: 1 }] }));
      const useful = r.total - model.ngram - model.tokenEmbd; // ces deux tables ne sont presque pas lues
      line.push(r.tps.toFixed(0));
      const alone = r.tokens / r.byMode.pipeline.time; assert(!p || r.tps >= p.tps * (1 - 1e-9));
      if (p && p.useful > p.mem * GIB) assert(alone > p.alone * 1.001, `${model.id} ${gib} ${mem} ${line}`);
      p = { tps: r.tps, alone, mem, useful }; }
    if (['UD-Q4_K_XL', 'UD-IQ4_XS'].includes(model.quant)) console.log('    ' + model.id.padEnd(30) + ('RAM ' + gib).padEnd(8) + line.join(' ')); } });
test('calcul : carte lente bornée par ses TFLOPS (à la main)', () => {
  const slow = { ...gpu('RTX PRO 6000 Blackwell'), calc: 0.1 };
  const r = solve({ ...cfg([], { ...noRam, ...noSsd }), gpus: [{ gpu: slow, count: 1 }] });
  const F = 7.329e9 + 1.271e9 + 4.719e9 + 0.226e9 + 12 * 24 * 256 * 4 * 2048 + 8192 * 3072 / 1; // indexeur : 8192/4 clés x 512 x 12 x 2
  near(r.tps, 0.1e12 / F, 1e-3); });
test('calcul : processeur lent ralentit, carte récente non limitée en génération', () => {
  const f = t => solve(cfg([], { ...noSsd, cpu: { tflops: t } })).tps; assert(f(0.1) < f(1)); near(f(3), f(30));
  const fast = { ...gpu('RTX PRO 6000 Blackwell'), calc: 1e4 }, base = cfg([['RTX PRO 6000 Blackwell', 1]]);
  near(solve(base).tps, solve({ ...base, gpus: [{ gpu: fast, count: 1 }] }).tps); });
test('processeur très lent : les poids passent par le PCIe vers la carte', () => {
  const f = t => solve(cfg([['RTX 4090', 1]], { ...noSsd, cpu: { tflops: t } })); assert(f(0.001).ok && f(0.001).tps > 20); });
test('prompt : tout en VRAM = opérations / TFLOPS (à la main), et plus rapide que la génération', () => {
  const r = solve(cfg([['RTX PRO 6000 Blackwell', 1]], { ...noRam, ...noSsd, ctx: 65536 })), p = r.prefill;
  near(p.time, p.flops / 504e12); assert.equal(p.limit, 'Calcul des cartes'); assert(p.tps > r.tps);
  const slim = solve(cfg([['RTX 4090', 1]], { ctx: 65536 })).prefill; assert(slim.tps < p.tps); console.log('    ' + p.tps.toFixed(0) + ' et ' + slim.tps.toFixed(0) + ' tok/s'); });
test('prompt : ajouter des cartes ne ralentit pas un processeur AMX puissant', () => {
  const o = { ctx: 262144, cpu: { tflops: 300 } };
  assert(solve(cfg([['Radeon Pro VII', 2]], o)).prefill.tps >= solve(cfg([], o)).prefill.tps * 0.999); });
test('MTP : acceptation 0 % ralentit, 100 % accélère', () => {
  const f = mtp => solve(cfg([['RTX PRO 6000 Blackwell', 1]], { mtp })).tps;
  assert(f({ on: true, n: 3, accept: 0 }) < f({ on: false })); assert(f({ on: true, n: 3, accept: 1 }) > f({ on: false })); });
test('brouillon en bloc : une passe du brouillon, une du modèle (à la main)', () => {
  const model = pick('qwen3.8-27b', 'UD-Q4_K_XL'), q = LLM.chance([4.10, 7]), n = 7;
  let len = 1; for (let i = 1; i <= n; i++) len += q ** i; near(len, 4.10, 1e-6);
  const r = solve(cfg([['RTX 5090', 1]], { ...noRam, ...noSsd, model, mtp: { on: true, block: true, n, accept: q } }));
  const read = 15.539296 + 1.042944 + 8 * 2 * 0.0755 + 8192 * 32768 / 1e9 + 1.143 + 2.543 / 2 * 2.25 / 8;
  near(r.tps, 4.10 * 1792 / read, 2e-3); console.log('    ' + r.tps.toFixed(1) + ' tok/s'); });
test('le brouillon retenu est le plus rapide de tous les choix possibles', () => {
  for (const model of MODELS.filter(m => ['UD-IQ4_XS', 'UD-Q4_K_XL'].includes(m.quant))) for (const g of [[], [['RTX 4060', 1]], [['RTX 5090', 1]], [['RX 6800', 2]]]) for (const text of Object.keys(LLM.TEXTS)) {
    const c = cfg(g, { model }), r = solve({ ...c, text }); assert(r.ok && r.tps >= r.plain);
    if (text === 'code') for (const block of [false, true].filter(b => model.accept[text][b ? 'block' : 'mtp'])) for (let n = 1; n <= (block ? 15 : 7); n++)
      assert(solve({ ...c, mtp: { on: true, block, n, accept: LLM.chance(model.accept[text][block ? 'block' : 'mtp']) } }).tps <= r.tps * 1.005, `${model.id} ${block} ${n}`); } });
test('décodage spéculatif : seules les méthodes cochées servent, et les deux ensemble donnent la plus rapide', () => {
  for (const model of MODELS.filter(m => ['UD-IQ4_XS', 'UD-Q4_K_XL'].includes(m.quant))) for (const text of Object.keys(LLM.TEXTS)) {
    const f = (mtp, block) => solve(cfg([['RTX 5090', 1]], { model, text, drafts: { mtp, block } })), none = f(false, false), a = f(true, false), b = f(false, true), both = f(true, true);
    assert(!none.draft && !a.draft?.block && b.draft?.block !== false); near(none.tps, solve(cfg([['RTX 5090', 1]], { model })).tps); near(none.plain, none.tps);
    near(both.tps, Math.max(a.tps, b.tps)); assert(Math.min(a.tps, b.tps) >= none.tps); } });
test('Basalt sur RTX 5090 : le plafond est au-dessus de ses mesures, avec et sans brouillon', () => {
  const o = { ctx: 4096, ram: { gib: 96, mts: 6000, channels: 2 }, sys: { vramReserve: 0.5, ramReserve: 4 } };
  // Fiches de jesdga sur Hugging Face, et notes de la version 0.11.0 pour Mistral 5 Nano. Son JSON (1 700) dépasse le calcul : voir « Limite connue ».
  for (const [f, q, off, chat, json] of [['qwen3.8-27b', 'UD-Q4_K_XL', 90, 262, 776], ['qwen4-35b-a3b', 'UD-Q4_K_XL', 313, 529, 1060], ['mistral-5-nano', 'UD-Q4_K_XL', 204, 377, 0]]) {
    const r = t => solve(cfg([['RTX 5090', 1]], { ...o, model: pick(f, q), text: t })), c = r('chat'), j = r('json');
    console.log('    ' + f.padEnd(16) + `sans ${off} / ${c.plain.toFixed(0)}, conversation ${chat} / ${c.tps.toFixed(0)}, JSON ${json || '-'} / ${j.tps.toFixed(0)}`);
    assert(off < c.plain && chat < c.tps && json < j.tps, f); } });
test('vitesse réaliste : toujours donnée, mesurée ou estimée', () => {
  const { realistic } = globalThis.LLM, model = pick('qwen4-35b-a3b', 'UD-Q4_K_M'), run = (o, gpus = [['RTX 5090', 2]]) => solve(cfg(gpus, { model, ...o }));
  const check = (m, r, text, measured, lo, hi) => { const v = realistic(m, r, text); assert.equal(v.measured, measured); near(v.speed[0], lo * r.tps); near(v.speed[1], hi * r.tps); };
  check(model, run({ text: 'chat' }), 'chat', true, 0.51, 0.64);
  check(model, run(), 'chat', true, 0.50, 0.56);
  check(model, run({ text: 'code' }), 'code', true, 0.32, 0.32);
  check(model, run({}, []), 'chat', false, 0.50, 0.85);
  check(model, run({}, [['RTX 5070', 1]]), 'chat', false, 0.50, 0.85);
  for (const m of [pick('qwen4-35b-a3b', 'UD-IQ3_S'), pick('qwen3.8-flash-next', 'UD-Q4_K_XL')]) check(m, run({ model: m, text: 'chat' }), 'chat', false, 0.32, 0.77);
  for (const m of MODELS) for (const g of [[], [['RTX 3090', 1]]]) { const r = run({ model: m, text: 'json' }, g); assert.equal(!!realistic(m, r, 'json'), r.ok); } });
/* ---- Mesures réelles. Tout ce qui suit est FICTIF : des chiffres inventés pour les tests, jamais à publier dans mesures.json. ---- */
const M = globalThis.MESURES, C = globalThis.CONNECTEUR, Q4 = pick('qwen4-35b-a3b', 'UD-Q4_K_M');
const fake = (o = {}) => ({
  id: o.id ?? 'fictif-' + Math.random(), date: '2027-01-01', moteur: { nom: 'moteur fictif', version: null },
  modele: { famille: 'qwen4-35b-a3b', nom: 'FICTIF', quant: 'UD-Q4_K_M', bits: 4, octets: null },
  materiel: { cartes: [{ nom: 'RX 6800', nombre: 2, pcie: [{ gen: 4, lignes: 8 }, { gen: 4, lignes: null }] }], ram: { gio: 16, mts: 5600, canaux: 2 }, cpu: 'Ryzen 5 7600', ssd: { go_s: null } },
  placement: 'vram', contexte: 4096, usage: 'conversation', brouillon: { methode: 'aucun', proposes_par_passe: null, gardes_par_passe: null },
  ecriture: { mediane: 50, bas: 48, haut: 52, essais: 3 }, lecture: null, parallele: 1, source: 'FICTIF', ...o,
});
const file = (...mesures) => JSON.stringify({ format: 'mesures-llm', version: 1, genere_le: '2027-01-02', mesures });
const page = (o = {}) => ({ model: Q4, ctx: 4096, gpus: [{ gpu: gpu('RX 6800'), count: 2 }], ram: { gib: 16, mts: 5600, channels: 2 }, ssd: { bw: 7.4, count: 1 }, cpu: { tflops: 1.28 }, text: 'chat',
  sys: { ...sys, pcieGen: 4, pcieLanes: 8, bridge: false, vramReserve: 0.5, ramReserve: 4 }, ...o });
const est = (list, c = page(), opts) => { const r = solve(c); return { r, e: M.estimate(M.analyse(list), c, r, c.text, opts) }; };
const mtp = (proposes, gardes) => ({ methode: 'mtp', proposes_par_passe: proposes, gardes_par_passe: gardes });

test('mesures : fichier valide (champs facultatifs, valeurs null), et mesures.json du site vide', () => {
  const ok = M.read(file(fake({ partage: 'parallele', reflexion: true, lecture: { mediane: 900, bas: null, haut: null, essais: null, jetons: null } }),
    fake({ partage: null, materiel: { cartes: [{ nom: 'RX 6800', nombre: 2, pcie: null }], ram: { gio: null, mts: null, canaux: null }, cpu: null, ssd: { go_s: null } }, ecriture: { mediane: 50, bas: null, haut: null, essais: null } })));
  assert(ok.ok, String(ok.errors)); assert(M.analyse(ok.data.mesures).every(a => a.ok));
  const site = M.read(readFileSync(new URL('./mesures.json', import.meta.url), 'utf8')); assert(site.ok); assert.equal(site.data.mesures.length, 0); });
test('mesures : l’exemple de MESURES.md est valide et comparable', () => {
  const example = readFileSync(new URL('./MESURES.md', import.meta.url), 'utf8').match(/```json\n([\s\S]*?)```/)[1], res = M.read(example);
  assert(res.ok, String(res.errors)); const [a] = M.analyse(res.data.mesures); assert(a.ok, a.reason); });
test('mesures : fichier invalide ou absent, refusé avec des erreurs en français', () => {
  for (const bad of [undefined, null, '', '{', '[]', '{"format":"autre"}', file().replace('"version":1', '"version":2'), 'x'.repeat(3e6),
    file(fake({ id: 'a' }), fake({ id: 'a' })), file(fake({ placement: 'disque' })), file(fake({ date: '2027-02-30' })), file(fake({ ecriture: { mediane: -1, bas: null, haut: null, essais: null } })),
    file(fake({ ecriture: { mediane: 50, bas: 60, haut: null, essais: null } })), file(fake({ brouillon: mtp(3, 4.5) })), file(fake({ brouillon: mtp(3, 0.5) })), file(fake({ reflexion: 'oui' })),
    file({ ...fake(), inconnu: 1 }), file(fake()).replace('"parallele":1', '"parallele":"1"'), file(fake()).replace('"source":"FICTIF"', '"__proto__":{"x":1},"source":null')]) {
    const r = M.read(bad); assert(!r.ok && r.errors.length && r.errors.every(e => typeof e === 'string' && e.length < 300), String(bad).slice(0, 80)); }
  const { id, ...sans } = fake(); assert.match(M.read(file(sans)).errors[0], /mesures\[0\]\.id : champ absent/);
  assert(M.read(file(...Array.from({ length: 30 }, () => ({})))).errors.length <= 9); });
test('mesures : modèle, quantification, carte ou matériel inconnus : « non comparable » avec la raison, sans planter', () => {
  const m = o => ({ modele: { famille: 'qwen4-35b-a3b', nom: null, quant: 'UD-Q4_K_M', bits: 4, octets: null, ...o } });
  const cases = [[m({ famille: 'constructor' }), /Famille/], [m({ quant: 'toString' }), /Quantification/], [m({ bits: 3 }), /Bits/], [m({ octets: 5e9 }), /taille/],
    [{ materiel: { cartes: [{ nom: 'GTX 980', nombre: 1, pcie: null }], ram: { gio: null, mts: null, canaux: null }, cpu: null, ssd: { go_s: null } } }, /Carte absente/],
    [{ parallele: 4 }, /requêtes/], [{ placement: 'vram+ram' }, /Placement différent/], [{ brouillon: mtp(null, null) }, /proposes_par_passe/],
    [{ ecriture: { mediane: 5000, bas: null, haut: null, essais: null } }, /au-dessus du maximum/]];
  for (const [o, why] of cases) { const data = M.read(file(fake(o))); assert(data.ok, JSON.stringify(o) + data.errors); const [a] = M.analyse(data.data.mesures); assert(!a.ok); assert.match(a.reason, why); }
  const bad = M.analyse([fake(m({ famille: 'inconnue' }))]); assert.equal(M.estimate(bad, page(), solve(page()), 'chat').level, 'proche'); });
test('mesures : sans mesure comparable, exactement les vitesses réalistes d’avant', () => {
  for (const list of [[], [fake({ parallele: 2 })]]) for (const model of MODELS) for (const g of [[['RX 6800', 2]], [['RTX 5090', 1]], [['RTX 3090', 1]], []]) for (const text of ['chat', 'code', 'json']) {
    const c = page({ model, text, gpus: g.map(([n, count]) => ({ gpu: gpu(n), count })) }), { r, e } = est(list, c), before = LLM.realistic(model, r, text);
    if (!r.ok) { assert.equal(e, null); continue; }
    assert.deepEqual(e.speed, before.speed); assert.deepEqual(e.share, before.share); assert(e.level !== 'mesure' && e.mid >= e.speed[0] * (1 - 1e-9) && e.mid <= e.speed[1] * (1 + 1e-9)); } });
test('mesures : même configuration = « mesuré » ; NVIDIA ou autre génération jamais mesurées', () => {
  const list = [fake()], { r, e } = est(list), [a] = M.analyse(list);
  assert.equal(e.level, 'mesure'); near(a.share[1], 50 / a.max); assert(e.speed[0] < e.mid && e.mid < e.speed[1]); near(e.mid, a.share[1] * solve(page({ text: null })).tps);
  for (const g of [['RTX 5090', 1], ['RTX 3090', 2], ['RX 7900 XTX', 1], ['RX 6800', 1]]) { const x = est(list, page({ gpus: [{ gpu: gpu(g[0]), count: g[1] }] })).e; assert(x && x.level !== 'mesure', g[0]); if (!g[0].startsWith('RX 6800')) assert.equal(x.level, 'estimation', g[0]); }
  assert.equal(est(list, page({ gpus: [{ gpu: gpu('RX 6800 XT'), count: 2 }] })).e.level, 'proche'); });
test('mesures : la part suit le contexte, et la lecture a la sienne', () => {
  const at = (ctx, v, read) => fake({ contexte: ctx, ecriture: { mediane: v, bas: v, haut: v, essais: 1 }, lecture: { mediane: read, bas: null, haut: null, essais: null, jetons: ctx } });
  const list = [at(4096, 60, 500), at(8000, 52, 500), at(30000, 49, 500)], A = M.analyse(list), share = ctx => { const c = page({ ctx }); return { e: M.estimate(A, c, solve(c), 'chat'), r: solve(c) }; };
  for (const [i, ctx] of [4096, 8000, 30000].entries()) { const { e, r } = share(ctx); near(e.mid, A[i].share[1] * solve(page({ ctx, text: null })).tps); assert.equal(e.level, 'mesure'); near(e.read.speed[0], e.read.share[0] * r.prefill.tps); assert(e.read.share[1] < 0.9); }
  const mid = share(5700).e.mid / solve(page({ ctx: 5700, text: null })).tps; assert(mid < A[0].share[1] && mid > A[1].share[1]);
  assert.equal(share(262144).e.level, 'proche'); assert.equal(est([fake()]).e.read, null); });
test('mesures : les moteurs ne sont pas mélangés', () => {
  const other = fake({ moteur: { nom: 'autre fictif', version: null }, ecriture: { mediane: 20, bas: 20, haut: 20, essais: 1 } }), list = [fake(), fake(), other];
  assert.deepEqual(M.engines(M.analyse(list), Q4), ['moteur fictif', 'autre fictif']);
  const a = est(list).e, b = est(list, page(), { engine: 'autre fictif' }).e; assert.equal(a.engine, 'moteur fictif'); near(b.mid / a.mid, 0.4); assert(b.speed[1] < a.speed[0]); });
test('mesures : à brouillon égal, le moteur et le brouillon sont séparés ; gardes compte le token du modèle', () => {
  const a = M.analyse([fake({ brouillon: mtp(3, 2), ecriture: { mediane: 100, bas: 100, haut: 100, essais: 1 } })])[0];
  assert(a.ok, a.reason); near(LLM.chance([2, 3]), a.mtp.accept); assert(a.max < a.best); near(a.share[1], 100 / a.max);
  // Sans mesure en code : même efficacité du moteur, appliquée au brouillon avec le taux publié pour le code.
  const { e } = est([a.m], page({ text: 'code' })); near(e.mid, a.share[1] * solve(page({ text: null, mtp: { on: true, block: false, n: 3, accept: LLM.chance(Q4.accept.code.mtp) } })).tps); assert.equal(e.level, 'proche');
  const free = M.analyse([fake({ brouillon: { methode: 'ngramme', proposes_par_passe: 3, gardes_par_passe: 2 } })])[0]; assert(free.ok && free.max > a.max);
  for (const methode of ['mixte', 'dflash2']) assert(M.analyse([fake({ brouillon: { methode, proposes_par_passe: 3, gardes_par_passe: 2 } })])[0].ok, methode); });
test('mesures : texte piégé (HTML) affiché comme du texte', () => {
  const trap = '<img src=x onerror=alert(1)><script>alert(2)</script>';
  const res = M.read(file(fake({ id: trap, moteur: { nom: trap, version: trap }, modele: { famille: trap, nom: trap, quant: trap, bits: 4, octets: null }, source: trap }), fake({ moteur: { nom: trap, version: null } })));
  assert(res.ok);
  const node = () => ({ children: [], textContent: '', append(...c) { this.children.push(...c); }, replaceChildren(...c) { this.children = c; }, set innerHTML(v) { throw new Error('innerHTML'); } });
  const table = node(), seen = []; M.fillTable({ createElement: node }, table, M.analyse(res.data.mesures));
  (function walk(n) { if (n.textContent) seen.push(n.textContent); n.children.forEach(walk); })(table);
  assert(seen.some(t => t.includes(trap)));
  const e = est(res.data.mesures).e; assert.equal(e.engine, trap);
  // La page ne met jamais le nom d'un moteur ni l'explication dans du HTML.
  const app = readFileSync(new URL('./app.js', import.meta.url), 'utf8'); assert(!/\$\{[^}?]*\.(basis|engine)\s*\}/.test(app)); });
await atest('connecteur : adresses locales seulement, et mesures au format (moteurs simulés)', async () => {
  for (const ok of ['http://127.0.0.1:8080/', 'http://localhost:11434', 'http://192.168.1.20:5000/v1', 'http://[::1]:8080']) assert(C.localUrl(ok));
  for (const no of ['https://example.com', 'http://8.8.8.8', 'http://127.0.0.1.example.com', 'ftp://127.0.0.1', 'http://u:p@127.0.0.1', 'rien']) assert.throws(() => C.localUrl(no), no);
  const reply = body => ({ ok: true, json: async () => body }), timings = { predicted_per_second: 50, prompt_per_second: 900, prompt_n: 3000, predicted_n: 256, draft_n: 300, draft_n_accepted: 156 };
  const stream = () => { let t = 0; const parts = [...Array(5)].map(() => 'data: {"choices":[{"delta":{"content":"a"}}]}\n\n').concat('data: {"choices":[],"usage":{"prompt_tokens":3000,"completion_tokens":101}}\n\ndata: [DONE]\n\n');
    return { ok: true, body: { getReader: () => ({ read: async () => (t < parts.length ? { value: new TextEncoder().encode(parts[t++]), done: false } : { done: true }) }) } }; };
  const answers = { llamacpp: url => reply(url.endsWith('/props') ? { build_info: 'b1' } : { timings }), openai: stream,
    ollama: url => reply(url.endsWith('/api/version') ? { version: '1.0' } : { eval_count: 100, eval_duration: 2e9, prompt_eval_count: 3000, prompt_eval_duration: 3e9 }) };
  for (const type of Object.keys(C.KINDS)) { let clock = 0; const urls = [];
    const got = await C.measure({ type, url: 'http://127.0.0.1:8080', model: 'fictif', runs: 3, now: () => (clock += 500), fetch: async (url, o) => { urls.push(url); assert.equal(o.redirect, 'error'); return answers[type](url); } });
    assert(urls.every(u => u.startsWith('http://127.0.0.1:8080/'))); assert(got.ecriture.mediane > 0 && got.ecriture.essais === 3);
    if (type === 'llamacpp') assert.deepEqual(got.draft, { proposes: 3, gardes: 2.56 }); // 100 passes : 156 acceptés + 100 du modèle
    const m = C.toMeasure(got, { type, name: 'moteur fictif', date: '2027-01-02', model: Q4, usage: 'conversation', method: got.draft ? 'mtp' : 'aucun', placement: 'vram', cards: [{ gpu: gpu('RX 6800'), count: 2 }], slots: [[4, 8], [4, 4]], ram: { gio: 16, mts: 5600, canaux: 2 }, cpu: null, ssd: 0 });
    const res = M.read(file(m)); assert(res.ok, String(res.errors)); }
  await assert.rejects(C.measure({ type: 'llamacpp', url: 'http://127.0.0.1:1', fetch: async () => { throw new Error('x'); } }), /injoignable/); });
// Détection des composants
const D = globalThis.DETECTION, B = globalThis.BOARD;
const PCCFG = { model: DEFAULT_MODEL.id, text: 'code', gpus: [['NVIDIA:RTX 5090', 1]], bridge: false, bRam: 'DDR5', bReg: false, bCh: 2, bDimms: 4, bMax: 192, bSock: 1, bPorts: 2, lanes2: 8, split: true, bM2: 2, m2gen: 4,
  cpus: 1, cores: 8, ghz: 5, isa: 32, mts: 6000, ch: 2, ram: 96, ssd: 7.4, ssdN: 1, gen: 5, lanes: 16, vres: 0.5, rres: 4, lp: 3, lc: 33, lb: 1.5, ls: 50 };
const link = d => 'https://alaneo974.github.io/calcul-vitesse-llm/#pc=' + Buffer.from(JSON.stringify(d)).toString('base64url');
const found = d => { const r = D.read(link({ v: 1, ...d })); assert(r.ok, String(r.errors)); return r.data; };
/* Applique, et vérifie ce qui doit toujours être vrai : S intact, réglages gardés, configuration que la page ne corrige plus. */
const applied = (d, S = PCCFG) => { const before = structuredClone(S), r = D.apply(found(d), S); assert.deepEqual(S, before);
  for (const k of ['model', 'text', 'vres', 'rres', 'lp', 'lc', 'lb', 'ls']) assert.equal(r.set[k], S[k]);
  assert.deepEqual(Object.keys(r.set).sort(), Object.keys(S).sort());
  const again = structuredClone(r.set); B.tidy(again); B.fit(again, B.fromSpec(again)); assert.deepEqual(again, r.set);
  for (const k of Object.keys(B.OPTIONS)) assert(B.OPTIONS[k].includes(r.set[k]), `${k} ${r.set[k]}`);
  assert(r.set.gpus.reduce((n, g) => n + g[1], 0) <= B.ports(B.fromSpec(r.set), r.set.cpus)); return r; };
const cites = (r, re) => assert(r.missing.some(m => re.test(m)), `${re} absent de ${r.missing.join(' / ')}`);

test('détection : noms des cartes', () => {
  const is = (name, mem, want, laptop) => assert.equal(D.match(name, mem, laptop).gpu?.name, want, name);
  for (const g of GPUS) { // chaque carte de la liste se retrouve, seule ou parmi ses versions
    const m = D.match(`${g.vendor} ${g.name}`, g.mem); assert(m.gpu === g || (!m.gpu && m.candidates.includes(g)), g.name); }
  is('NVIDIA GeForce RTX 3090', 24, 'RTX 3090'); is('NVIDIA GeForce RTX 3090 Ti', 23.99, 'RTX 3090 Ti'); is('NVIDIA GeForce RTX 4070 Ti SUPER', 15.99, 'RTX 4070 Ti Super');
  is('AMD Radeon RX 7900 XTX', 23.98, 'RX 7900 XTX'); is('AMD Radeon(TM) RX 6800 XT', null, 'RX 6800 XT'); is('NVIDIA GeForce RTX 5090', 31.84, 'RTX 5090');
  is('NVIDIA GeForce RTX 3080', 10, 'RTX 3080 10 Go'); is('NVIDIA GeForce RTX 3080', 12, 'RTX 3080 12 Go'); is('NVIDIA GeForce RTX 5060 Ti', 15.93, 'RTX 5060 Ti 16 Go'); is('NVIDIA GeForce RTX 5060 Ti', 7.96, 'RTX 5060 Ti 8 Go');
  is('NVIDIA RTX 6000 Ada Generation', 47.99, 'RTX 6000 Ada'); is('Quadro RTX 6000', 24, 'Quadro RTX 6000'); is('NVIDIA RTX A6000', 47.99, 'RTX A6000'); is('NVIDIA TITAN X (Pascal)', 12, 'Titan X (Pascal)');
  is('NVIDIA RTX PRO 6000 Blackwell Workstation Edition', 95.6, 'RTX PRO 6000 Blackwell'); is('NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition', 95.6, 'RTX PRO 6000 Blackwell Max-Q');
  is('NVIDIA GA102 [GeForce RTX 3080 Lite Hash Rate]', 10, 'RTX 3080 10 Go'); is('AMD Navi 32 [Radeon RX 7700 XT / 7800 XT]', 15.98, 'RX 7800 XT'); is('NVIDIA TU102GL [Quadro RTX 6000/8000]', 47.5, 'Quadro RTX 8000'); });
test('détection : noms ambigus, portables, puces intégrées, cartes absentes de la liste', () => {
  const no = (name, mem, why, candidates = [], laptop) => { const m = D.match(name, mem, laptop); assert.equal(m.gpu, null, name); assert.equal(m.why, why, name); assert.deepEqual(m.candidates.map(g => g.name).sort(), [...candidates].sort(), name); };
  no('NVIDIA GeForce RTX 3080', null, 'plusieurs', ['RTX 3080 10 Go', 'RTX 3080 12 Go']); no('NVIDIA GeForce RTX 4070', 11.99, 'plusieurs', ['RTX 4070 (GDDR6X)', 'RTX 4070 (GDDR6)']);
  no('AMD Navi 21 [Radeon RX 6800/6800 XT / 6900 XT]', 15.98, 'plusieurs', ['RX 6800', 'RX 6800 XT', 'RX 6900 XT']);
  const navi31 = 'AMD Navi 31 [Radeon RX 7900 XT/7900 XTX/7900 GRE/7900M]'; // le nom cite aussi une puce de portable
  no(navi31, 23.98, 'plusieurs', ['RX 7900 XTX']); assert.equal(D.match(navi31, 23.98, false).gpu.name, 'RX 7900 XTX');
  no('Radeon RX Vega', 7.98, 'plusieurs', ['RX Vega 56', 'RX Vega 64']); no('AMD Radeon (TM) R9 Fury Series', 4, 'plusieurs', ['R9 Fury X', 'R9 Fury']);
  no('NVIDIA GeForce RTX 4090', 48, 'memoire', ['RTX 4090']); no('NVIDIA GeForce RTX 3080', 16, 'memoire', ['RTX 3080 10 Go', 'RTX 3080 12 Go']);
  for (const n of ['NVIDIA GeForce RTX 4090 Laptop GPU', 'NVIDIA GeForce RTX 3080 Laptop GPU', 'NVIDIA GeForce RTX 2080 with Max-Q Design', 'NVIDIA GA104M [GeForce RTX 3070 Mobile / Max-Q]', 'AMD Radeon RX 7900M', 'NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU']) for (const mem of [null, 8, 16, 24]) no(n, mem, 'portable');
  no('NVIDIA GeForce RTX 2070', 8, 'portable', [], true); // ancien portable : même nom que la carte de bureau
  for (const n of ['AMD Radeon(TM) Graphics', 'AMD Radeon 780M Graphics', 'AMD Radeon RX Vega 11 Graphics', 'Intel(R) UHD Graphics 770', 'Intel(R) Iris(R) Xe Graphics', 'AMD Raphael', 'AMD Cezanne [Radeon Vega Series / Radeon Vega Mobile Series]']) no(n, 0.5, 'integree');
  for (const n of ['NVIDIA GeForce RTX 3060', 'NVIDIA GeForce RTX 4060 Ti', 'NVIDIA GeForce GTX 1080', 'NVIDIA GeForce GTX TITAN X', 'AMD Radeon RX 7600', 'AMD Radeon RX 6700 XT', 'NVIDIA RTX 4000 Ada Generation', 'NVIDIA RTX PRO 6000 Blackwell Server Edition', 'Intel(R) Arc(TM) A770 Graphics', 'AMD Radeon Pro 5700 XT', '[', '//', 'x']) no(n, null, 'inconnue'); });
test('détection : lecture du lien, aller-retour de l’encodage, données hostiles', () => {
  const name = 'Carte « été » "spéciale" ÿþ ~?', d = { v: 1, laptop: null, gpus: [{ n: 1, name, mem: 8, gen: null, lanes: null }], cpu: null, ram: null, ssds: null }, url = link(d);
  for (const t of [url, url.slice(url.indexOf('#')), url.slice(url.indexOf('#') + 1), JSON.stringify(d), `  ${url.slice(0, 90)}\n${url.slice(90)}\r\n`]) assert.deepEqual(D.read(t), { ok: true, data: d });
  const bad = t => { const r = D.read(t); assert.equal(r.ok, false, String(t).slice(0, 80)); assert(r.errors.length && r.errors.length <= 5 && r.errors.every(e => e.length < 120)); };
  for (const t of [undefined, null, 5, {}, '', '   ', 'bonjour', '#pc=', '#pc=!!!', '#pc=_w', '[]', '{', '{}', 'null', '{"v":2}', '{"v":"1"}', url.slice(0, -7), 'x'.repeat(9000), JSON.stringify({ v: 1, a: 'x'.repeat(9000) })]) bad(t);
  const json = o => JSON.stringify({ v: 1, ...o }), g = o => json({ gpus: [{ name: 'RTX 3090', ...o }] });
  for (const t of [json({ gpus: {} }), json({ gpus: 'x' }), json({ gpus: [null] }), json({ gpus: [{}] }), json({ gpus: [[]] }), json({ gpus: Array(17).fill({ name: 'RTX 3090' }) }), g({ name: '<img src=x onerror=alert(1)>' }), g({ name: 'a\u202eb' }), g({ name: 'a\u0000' }), g({ name: 'x'.repeat(121) }), g({ name: 5 }), g({ n: 0 }), g({ n: 1e9 }), g({ n: 1.5 }), g({ mem: -1 }), g({ mem: '24' }), g({ gen: 99 }), g({ lanes: 1e6 }),
    json({ cpu: [] }), json({ cpu: { cores: 1e9 } }), json({ cpu: { isa: 33 } }), json({ cpu: { sockets: 0 } }), json({ ram: { gib: 1e308 } }), '{"v":1,"ram":{"gib":1e999}}', json({ ram: { type: 'constructor' } }), json({ ram: { server: 'oui' } }), json({ ssds: [{ bus: '__proto__' }] }), json({ ssds: Array(33).fill({}) }), json({ laptop: 1 })]) bad(t);
  const r = D.read('{"v":1,"__proto__":{"x":1},"user":"moi","gpus":[{"name":"RTX 3090","serial":"123","__proto__":{"mem":5}}]}'); // champs en trop : laissés de côté
  assert(r.ok); assert.equal({}.x, undefined); assert.deepEqual(r.data, { v: 1, laptop: null, gpus: [{ n: 1, name: 'RTX 3090', mem: null, gen: null, lanes: null }], cpu: null, ram: null, ssds: null }); });
test('détection : PC courant', () => {
  const r = applied({ laptop: false, gpus: [{ name: 'AMD Radeon(TM) Graphics', mem: 0.5, gen: 4, lanes: 16 }, { name: 'NVIDIA GeForce RTX 3090', mem: 24, gen: 4, lanes: 16 }], cpu: { name: 'AMD Ryzen 7 5800X 8-Core Processor', cores: 8, ghz: 3.801, sockets: 1 },
    ram: { gib: 31.2, mts: 3600, type: 'DDR4', sticks: 2, slots: 4, max: 128, server: false }, ssds: [{ bus: 'sata' }, { bus: 'nvme', gen: 3, lanes: 4 }] }), s = r.set;
  assert.deepEqual(s.gpus, [['NVIDIA:RTX 3090', 1]]);
  assert.deepEqual([s.bRam, s.ram, s.mts, s.ch, s.bCh, s.bDimms, s.bMax, s.bReg, s.cores, s.ghz, s.isa, s.gen, s.lanes, s.ssd, s.ssdN], ['DDR4', 32, 3600, 2, 2, 4, 128, false, 8, 3.8, 32, 4, 16, 3.5, 1]);
  cites(r, /Canaux/); cites(r, /Ports PCIe/); cites(r, /2 SSD/); assert(!r.missing.some(m => /Graphics/.test(m)));
  // Une seule barrette : un seul canal. DDR5 à 3600 MT/s : la page ne descend pas si bas, et le dit.
  const one = applied({ cpu: { name: 'AMD Ryzen 7 7700' }, ram: { gib: 16, mts: 3600, type: 'DDR5', sticks: 1 } }); assert.deepEqual([one.set.ch, one.set.mts, one.set.ram], [1, 4800, 16]); cites(one, /3600 MT\/s lus, 4800 retenus/); });
test('détection : station à 4 cartes, ports inégaux, et bi-processeur', () => {
  const card = { name: 'NVIDIA GeForce RTX 3090', mem: 24 };
  const r = applied({ laptop: false, gpus: [{ n: 3, ...card, gen: 4, lanes: 16 }, { n: 1, ...card, gen: 3, lanes: 8 }], cpu: { name: 'AMD EPYC 7532 32-Core Processor', cores: 32, ghz: 2.4, sockets: 1, isa: 32 }, ram: { gib: 503.5, mts: 3200, type: 'DDR4', sticks: 8, slots: 8, max: 4096, server: true }, ssds: [] }), s = r.set;
  assert.deepEqual(s.gpus, [['NVIDIA:RTX 3090', 4]]); assert.deepEqual([s.ram, s.ch, s.bCh, s.bDimms, s.bReg, s.bPorts, s.gen, s.lanes, s.lanes2, s.split, s.ssd], [512, 8, 8, 8, true, 4, 4, 16, 4, false, 0]); // 3.0 x8 = 4.0 x4
  cites(r, /NVLink/);
  const two = applied({ cpu: { name: 'Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz', cores: 28, ghz: 2.4, sockets: 2 }, gpus: [{ n: 2, name: 'Tesla P40', mem: 24, gen: 3, lanes: 16 }], ram: { gib: 251.6, mts: 2400, type: 'DDR4', sticks: 16, slots: 32, server: true } });
  assert.deepEqual([two.set.bSock, two.set.cpus, two.set.cores, two.set.ch, two.set.bCh, two.set.ram, two.set.isa, two.set.bDimms, two.set.gpus.length], [2, 2, 28, 8, 4, 256, 32, 24, 0]); cites(two, /Tesla P40.*pas comptée/); cites(two, /32 trouvés, 24 retenus/);
  // La carte mère déduite accepte toujours la RAM en place, même si la fiche de la carte mère est fausse.
  const wrong = applied({ ram: { gib: 384, type: 'DDR5', mts: 4800, sticks: 12, slots: 1, max: 64 } }); assert.equal(wrong.set.ram, 384); cites(wrong, /RAM maximale/); cites(wrong, /Emplacements de RAM/);
  const huge = applied({ gpus: [{ n: 12, ...card }], cpu: { cores: 224, sockets: 4 }, ram: { gib: 12000, type: 'DDR5' } }); assert.equal(huge.set.gpus[0][1], 8); assert.equal(huge.set.cores, 112); cites(huge, /12 cartes/); cites(huge, /4 processeurs/); cites(huge, /RAM limitée/);
  assert.deepEqual(applied({ gpus: [{ n: 2, name: 'AMD Radeon (TM) Pro Duo', mem: 4 }] }).set.gpus, [['AMD:Radeon Pro Duo (Fiji)', 1]]); }); // une carte, deux puces
test('détection : Linux sans débit de RAM, carte ambiguë, rien trouvé', () => {
  const r = applied({ gpus: [{ name: 'AMD Navi 21 [Radeon RX 6800/6800 XT / 6900 XT]', mem: 15.98, gen: 4, lanes: 16 }], cpu: { name: 'Intel(R) Core(TM) i7-12700K', cores: 12, ghz: 3.6, sockets: 1, isa: 32 }, ram: { gib: 62.6 }, ssds: [{ bus: 'nvme' }] });
  assert.deepEqual([r.set.gpus, r.set.ram, r.set.mts, r.set.bRam, r.set.ssd], [[], 64, 6000, 'DDR5', 7.4]);
  cites(r, /RX 6800, RX 6800 XT, RX 6900 XT|RX 6900 XT, RX 6800 XT, RX 6800/); cites(r, /Débit de la RAM/); cites(r, /Génération de RAM/); cites(r, /Emplacements de RAM/); cites(r, /Vitesse du SSD/);
  const none = applied({}); assert.deepEqual(none.set, PCCFG); assert.deepEqual(none.done, []); for (const re of [/Processeur/, /RAM/, /Cartes graphiques/, /SSD/, /Ports PCIe/]) cites(none, re);
  assert.deepEqual(applied({ gpus: [] }).set.gpus, []); });
test('détection : choix entre plusieurs cartes', () => {
  const d = { laptop: false, gpus: [{ n: 2, name: 'NVIDIA GeForce RTX 4070', mem: 12, gen: 4, lanes: 16 }, { name: 'NVIDIA GeForce RTX 3090', mem: 24, gen: 4, lanes: 4 }, { name: 'NVIDIA GeForce RTX 3060', mem: 12 }] }, data = found(d), X = 'NVIDIA:RTX 4070 (GDDR6X)', Y = 'NVIDIA:RTX 4070 (GDDR6)';
  const go = c => D.apply(data, PCCFG, c), none = go(), count = r => Object.fromEntries(r.set.gpus);
  assert.deepEqual(none.ask.map(a => [a.key, a.candidates.map(g => g.id).sort()]), [['0.0', [Y, X].sort()], ['0.1', [Y, X].sort()]]);
  assert.deepEqual(none.set.gpus, [['NVIDIA:RTX 3090', 1]]); cites(none, /^2 × NVIDIA GeForce RTX 4070 : le nom ne suffit pas/); cites(none, /RTX 3060.*pas comptée/);
  assert.deepEqual(count(go({ '0.0': X, '0.1': X })), { 'NVIDIA:RTX 3090': 1, [X]: 2 }); const one = go({ '0.0': X, '0.1': Y }); assert.deepEqual(count(one), { 'NVIDIA:RTX 3090': 1, [X]: 1, [Y]: 1 }); assert(!one.missing.some(m => /4070/.test(m)));
  const half = go({ '0.1': Y }); assert.deepEqual(count(half), { 'NVIDIA:RTX 3090': 1, [Y]: 1 }); cites(half, /^NVIDIA GeForce RTX 4070/); cites(applied({ gpus: [{ name: 'NVIDIA GeForce RTX 3060' }] }), /Aucune carte graphique retenue/);
  for (const r of [none, one, half]) assert.deepEqual([r.set.bPorts, r.set.gen, r.set.lanes, r.set.lanes2], [4, 4, 16, 4]); // une carte non comptée occupe quand même son port
  // Un choix hors des candidats est ignoré, et le compte reste dans la limite des ports.
  for (const bad of ['NVIDIA:RTX 5090', '__proto__', '', null, 5]) assert.deepEqual(go({ '0.0': bad }).set, none.set);
  const many = found({ gpus: [{ n: 12, name: 'NVIDIA GeForce RTX 4070', mem: 12 }] }), all = D.apply(many, PCCFG, Object.fromEntries(Array.from({ length: 12 }, (_, k) => [`0.${k}`, X]))); assert.deepEqual(all.set.gpus, [[X, 8]]); assert.equal(all.set.bPorts, 8); });
test('détection : la page ne met jamais une donnée détectée dans du HTML', () => {
  const app = readFileSync(new URL('./app.js', import.meta.url), 'utf8'), part = app.slice(app.indexOf('/* ---- Détection du PC ----'), app.indexOf('/* Onglets :')), html = readFileSync(new URL('./index.html', import.meta.url), 'utf8');
  assert(part.length > 1000 && !/innerHTML|insertAdjacentHTML|outerHTML|document\.write/.test(part)); const at = f => html.indexOf(`src="${f}.js?v=`);
  assert(at('detection') > at('gpus') && at('detection') > at('boards') && at('app') > at('detection'));
  for (const f of ['detecter.ps1', 'detecter.sh']) { const t = readFileSync(new URL(`./${f}`, import.meta.url), 'utf8'); assert(t.includes(app.match(/SITE = '([^']+)'/)[1] + f) && part.includes(`'${f}'`)); } });
test('programmes de détection : rien de risqué, rien de personnel', () => {
  const ps = readFileSync(new URL('./detecter.ps1', import.meta.url), 'utf8'), sh = readFileSync(new URL('./detecter.sh', import.meta.url), 'utf8');
  assert(/^[\x00-\x7f]*$/.test(ps), 'detecter.ps1 doit rester en ASCII'); assert(!/^\s*exit\b/m.test(ps));
  const code = t => t.replace(/^\s*#.*$/gm, '');
  for (const t of [code(ps), code(sh)]) assert(!/serialnumber|serial_number|uuid|computername|username|hostname|whoami|macaddress|baseboard|board_name|product_name|\bsudo\b|runas|invoke-webrequest|invoke-restmethod|\bcurl\b|\bwget\b|out-file|set-content|add-type/i.test(t));
  for (const l of ps.match(/^.*Get-CimInstance.*$/gm)) assert(/-Property /.test(l), l); });
if (process.platform === 'linux') test('detecter.sh : de bout en bout sur un faux PC', () => {
  const dir = mkdtempSync(join(tmpdir(), 'detecter-')), put = (p, t) => { mkdirSync(dirname(join(dir, p)), { recursive: true }); writeFileSync(join(dir, p), t, { mode: 0o755 }); };
  try {
    const port = (p, speed, width) => { put(`${p}/max_link_speed`, `${speed} GT/s PCIe\n`); put(`${p}/max_link_width`, `${width}\n`); put(`${p}/current_link_speed`, '2.5 GT/s PCIe\n'); };
    const pci = (path, cls, vendor, device) => { put(`${path}/class`, `${cls}\n`); put(`${path}/vendor`, `${vendor}\n`); put(`${path}/device`, `${device}\n`); mkdirSync(join(dir, 'sys/bus/pci/devices'), { recursive: true }); symlinkSync(join(dir, path), join(dir, 'sys/bus/pci/devices', path.split('/').at(-1))); };
    const top = 'sys/devices/pci0000:00';
    port(`${top}/0000:00:01.0`, '16.0', 16); port(`${top}/0000:00:01.0/0000:01:00.0`, '16.0', 16); pci(`${top}/0000:00:01.0/0000:01:00.0`, '0x030000', '0x10de', '0x2204');
    port(`${top}/0000:00:02.0`, '8.0', 4); port(`${top}/0000:00:02.0/0000:0a:00.0`, '16.0', 16); pci(`${top}/0000:00:02.0/0000:0a:00.0`, '0x030000', '0x1002', '0x73bf'); put(`${top}/0000:00:02.0/0000:0a:00.0/mem_info_vram_total`, '17163091968\n');
    pci(`${top}/0000:00:03.0`, '0x030000', '0x1a03', '0x2000'); // puce d'affichage de serveur
    port(`${top}/0000:00:04.0`, '16.0', 4); mkdirSync(join(dir, 'sys/class/nvme/nvme0'), { recursive: true }); symlinkSync(join(dir, `${top}/0000:00:04.0`), join(dir, 'sys/class/nvme/nvme0/device'));
    put('sys/class/dmi/id/chassis_type', '3\n'); put('sys/devices/system/cpu/cpu0/cpufreq/base_frequency', '3600000\n');
    put('proc/cpuinfo', [0, 0, 1, 1].map((core, i) => `processor\t: ${i}\nmodel name\t: Intel(R) Core(TM) i7-12700K\nphysical id\t: 0\ncore id\t\t: ${core}\nflags\t\t: fpu avx avx2\n`).join('\n'));
    put('proc/meminfo', 'MemTotal:       32700000 kB\n'); put('proc/version', 'Linux version 6.1\n'); put('oui', 'o\n');
    put('bin/nvidia-smi', '#!/bin/sh\necho "00000000:01:00.0, 24576, 4, 16, NVIDIA GeForce RTX 3090"\n');
    put('bin/lspci', '#!/bin/sh\necho \'0a:00.0 "VGA compatible controller" "Advanced Micro Devices, Inc. [AMD/ATI]" "Navi 21 [Radeon RX 6800/6800 XT / 6900 XT]" -rc1 "x" "y"\'\n');
    put('bin/udevadm', `#!/bin/sh\nprintf '%s\\n' MEMORY_ARRAY_MAX_CAPACITY=137438953472 MEMORY_DEVICE_0_SIZE=17179869184 MEMORY_DEVICE_0_TYPE=DDR5 'MEMORY_DEVICE_0_TYPE_DETAIL=Synchronous Unbuffered (Unregistered)' MEMORY_DEVICE_0_SPEED_MTS=6400 MEMORY_DEVICE_0_CONFIGURED_SPEED_MTS=5600 MEMORY_DEVICE_0_SERIAL_NUMBER=SECRET MEMORY_DEVICE_1_PRESENT=0 MEMORY_DEVICE_1_TYPE=Unknown MEMORY_DEVICE_2_SIZE=17179869184 MEMORY_DEVICE_2_TYPE=DDR5 MEMORY_DEVICE_2_CONFIGURED_SPEED_MTS=5600 MEMORY_ARRAY_NUM_DEVICES=4\n`);
    const script = (answer = 'oui') => readFileSync(new URL('./detecter.sh', import.meta.url), 'utf8').replace('SYS=/sys', `SYS='${dir}/sys'`).replace('PROC=/proc', `PROC='${dir}/proc'`).replaceAll('/dev/tty', `'${join(dir, answer)}'`).replaceAll('/usr/share/libdrm', join(dir, 'libdrm'));
    const run = input => execFileSync('sh', { input, encoding: 'utf8', env: { PATH: `${dir}/bin:${process.env.PATH}` } });
    const go = () => { const out = run(script()), r = D.read(out.match(/https:\S+#pc=\S+/)[0]); assert(r.ok, String(r.errors)); assert(!out.includes('SECRET')); return { out, data: r.data }; };
    const { data, out } = go();
    assert.deepEqual(data, { v: 1, laptop: false, gpus: [{ n: 1, name: 'AMD Navi 21 [Radeon RX 6800/6800 XT / 6900 XT]', mem: 15.98, gen: 3, lanes: 4 }, { n: 1, name: 'NVIDIA GeForce RTX 3090', mem: 24, gen: 4, lanes: 16 }],
      cpu: { name: 'Intel(R) Core(TM) i7-12700K', cores: 2, ghz: 3.6, sockets: 1, isa: 32 }, ram: { gib: 32, mts: 5600, type: 'DDR5', sticks: 2, slots: 4, max: 128, server: false }, ssds: [{ n: 1, bus: 'nvme', gen: 4, lanes: 4 }] });
    assert(!/sans droits administrateur \(/.test(out));
    put('libdrm/amdgpu.ids', '# List\n1.0.0\n73BF,\tC1,\tAMD Radeon RX 6800 XT\n'); put(`${top}/0000:00:02.0/0000:0a:00.0/revision`, '0xc1\n'); assert.equal(D.match(go().data.gpus[0].name, 15.98).gpu.name, 'RX 6800 XT');
    // nvidia-smi en panne, et aucune fiche des barrettes : le nom vient de lspci, le débit reste inconnu, et le programme le dit.
    put('bin/nvidia-smi', '#!/bin/sh\necho "NVIDIA-SMI has failed"\nexit 9\n'); put('bin/udevadm', '#!/bin/sh\nexit 1\n'); put('bin/lspci', '#!/bin/sh\nexit 1\n');
    const poor = go(); assert.deepEqual(poor.data.gpus.map(g => g.name).sort(), ['AMD Radeon RX 6800 XT', 'NVIDIA inconnue (2204)']); assert.deepEqual([poor.data.ram.gib, poor.data.ram.mts, poor.data.ram.slots], [31.19, null, null]); assert(/sans droits administrateur \(/.test(poor.out));
    put('proc/version', 'Linux version 5.15-microsoft-standard-WSL2\n'); const wsl = go(); assert.equal(wsl.data.ram, null); assert.equal(wsl.data.ssds, null); assert(/WSL/.test(wsl.out));
    put('non', '\n'); const no = run(script('non')); assert(/Rien n’a été lu/.test(no) && !no.includes('#pc=')); // non par défaut
  } finally { rmSync(dir, { recursive: true, force: true }); } });
console.log('\nExemples (tok/s) et temps du classement complet :');
for (const c of [[['RTX 5090', 1]], [['RTX 3090', 1]], [['RTX 3090', 2]], [['RTX 3090', 4]], [['RX 7900 XTX', 1]], [['RTX 4060', 1]], [['GTX 1080 Ti', 1]], [['GTX 980', 2]], [], [['RTX 5090', 4]]]) {
  const r = solve(cfg(c)); console.log('  ' + c.map(([n, q]) => q + 'x ' + n).join('+'), r.tps.toFixed(1), 'prompt ' + r.prefill.tps.toFixed(0) + ' (' + r.prefill.limit + ')', r.best.mode, 'k=' + r.best.k, 'lien ' + (r.best.linkTime * 1e3).toFixed(2) + 'ms'); }
const t0 = performance.now(); for (const g of GPUS) solve(cfg([[g.name, 1]])); console.log('  ' + (performance.now() - t0).toFixed(0) + ' ms');
