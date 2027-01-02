/* Connecteur : mesure la vitesse d'un moteur qui tourne sur la machine ou le réseau local de l'utilisateur.
 * llama.cpp (llama-server), Ollama, ou toute API compatible OpenAI (Strata, Basalt, moteur sur mesure).
 * Seul un texte d'essai fixe est envoyé, à la seule adresse saisie, et seulement si elle est locale.
 */
(function (root) {
  const KINDS = {
    llamacpp: { name: 'llama.cpp', url: 'http://127.0.0.1:8080' },
    ollama: { name: 'Ollama', url: 'http://127.0.0.1:11434' },
    openai: { name: 'API compatible OpenAI (Strata, Basalt, moteur sur mesure…)', url: 'http://127.0.0.1:8080' },
  };
  const ASK = {
    conversation: 'Explique en détail, avec des exemples, comment préparer un long voyage à vélo.',
    code: 'Écris en Python un programme complet et commenté qui gère une bibliothèque : ajout, recherche, prêt et retour de livres.',
    json: 'Produis un tableau JSON de 40 produits fictifs avec les champs id, nom, categorie, prix, stock et description. Réponds seulement en JSON.',
    autre: 'Raconte l’histoire d’un phare et de son gardien.',
  };
  const WORDS = 'le vieux port dort sous une pluie fine pendant que les bateaux rentrent un à un et que la ville allume ses fenêtres'.split(' ');

  /* Adresse de la machine ou du réseau local seulement. Renvoie l'adresse sans barre finale, ou lève une erreur. */
  function localUrl(value) {
    let u;
    try { u = new URL(String(value).trim()); } catch { throw new Error('Adresse illisible. Exemple : http://127.0.0.1:8080'); }
    const h = u.hostname.replace(/^\[|\]$/g, '').toLowerCase(), ip = h.match(/^(\d+)\.(\d+)\.(\d+)\.(\d+)$/)?.slice(1).map(Number);
    const local = h === 'localhost' || h === '::1' || h.endsWith('.local') || (ip && (ip[0] === 127 || ip[0] === 10 || (ip[0] === 192 && ip[1] === 168) || (ip[0] === 172 && ip[1] >= 16 && ip[1] <= 31)));
    if (!['http:', 'https:'].includes(u.protocol) || !local || u.username || u.password) throw new Error('Seule une adresse de votre machine ou de votre réseau local est acceptée (127.0.0.1, localhost, 192.168.x.x…).');
    return (u.origin + u.pathname).replace(/\/+$/, '').replace(/\/v1$/, '');
  }

  /* Prompt d'environ `tokens` tokens. Le début change à chaque essai, pour que le moteur ne le reprenne pas de son cache. */
  function prompt(usage, tokens, run) {
    let seed = 1 + run * 7919, out = [];
    const count = Math.max(0, Math.round((tokens - 60) / 1.5));
    for (let i = 0; i < count; i++) { seed = seed * 16807 % 2147483647; out.push(WORDS[seed % WORDS.length]); }
    return `Essai ${run}-${seed}. Voici des notes sans importance, à ignorer :\n${out.join(' ')}\n\n${ASK[usage] || ASK.autre}`;
  }

  const median = v => { const s = [...v].sort((a, b) => a - b), i = s.length >> 1; return s.length % 2 ? s[i] : (s[i - 1] + s[i]) / 2; };
  const round = v => Math.round(v * 100) / 100;
  const spread = v => ({ mediane: round(median(v)), bas: round(Math.min(...v)), haut: round(Math.max(...v)), essais: v.length });

  /* opts : { type, url, model, usage, runs, promptTokens, maxTokens, key, fetch, now, progress }.
   * Renvoie { ecriture, lecture, draft: { proposes, gardes } | null, ctx, version }. */
  async function measure(opts) {
    const { type, model, usage = 'conversation', runs = 3, promptTokens = 3000, maxTokens = 256, progress = () => {} } = opts;
    if (!KINDS[type]) throw new Error('Type de moteur inconnu.');
    const base = localUrl(opts.url), call = opts.fetch || ((...a) => root.fetch(...a)), now = opts.now || (() => root.performance.now());
    const headers = { 'Content-Type': 'application/json', ...(opts.key && { Authorization: `Bearer ${opts.key}` }) };
    const send = async (path, body) => {
      let res;
      try { res = await call(base + path, { method: body ? 'POST' : 'GET', headers, body: body && JSON.stringify(body), redirect: 'error', credentials: 'omit', signal: opts.signal }); }
      catch (e) {
        if (e.name === 'AbortError') throw e;
        throw new Error('Moteur injoignable. Vérifiez qu’il tourne, l’adresse, et qu’il accepte les demandes venant de cette page (CORS).');
      }
      if (!res.ok) throw new Error(`Le moteur a répondu par une erreur ${res.status} sur ${path}.`);
      return res;
    };
    const json = async (path, body) => { const res = await send(path, body); try { return await res.json(); } catch { throw new Error(`Réponse illisible du moteur sur ${path}.`); } };
    if (type !== 'llamacpp' && !model) throw new Error('Indiquez le nom du modèle tel que le moteur le connaît.');

    const messages = text => [{ role: 'user', content: text }];
    const one = {
      async llamacpp(text, max) {
        const d = await json('/v1/chat/completions', { ...(model && { model }), messages: messages(text), max_tokens: max, temperature: 1, cache_prompt: false, ignore_eos: true });
        const t = d?.timings;
        if (!t?.predicted_per_second) throw new Error('Ce serveur ne donne pas ses temps (timings) : choisissez « API compatible OpenAI ».');
        return { write: t.predicted_per_second, read: t.prompt_per_second, prompt: t.prompt_n, out: t.predicted_n, drafted: t.draft_n || 0, accepted: t.draft_n_accepted || 0 };
      },
      async ollama(text, max) {
        const d = await json('/api/generate', { model, prompt: text, stream: false, options: { num_predict: max, temperature: 1, num_ctx: Math.ceil((promptTokens + maxTokens) * 1.5) } });
        if (!d?.eval_count || !d.eval_duration) throw new Error('Ollama n’a pas renvoyé ses temps.');
        return { write: d.eval_count / d.eval_duration * 1e9, read: d.prompt_eval_duration ? d.prompt_eval_count / d.prompt_eval_duration * 1e9 : null, prompt: d.prompt_eval_count || 0, out: d.eval_count, drafted: 0, accepted: 0 };
      },
      /* Temps mesurés ici, sur la réponse en flux : la lecture comprend donc le délai de la demande. */
      async openai(text, max) {
        const start = now(), res = await send('/v1/chat/completions', { model, messages: messages(text), max_tokens: max, temperature: 1, stream: true, stream_options: { include_usage: true } });
        const reader = res.body.getReader(), decoder = new TextDecoder();
        let buffer = '', first = null, last = null, usageInfo = null, timings = null;
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n'); buffer = lines.pop();
          for (const line of lines) {
            if (!line.startsWith('data:') || line.includes('[DONE]')) continue;
            let d; try { d = JSON.parse(line.slice(5)); } catch { continue; }
            const delta = d.choices?.[0]?.delta;
            if (delta && (delta.content || delta.reasoning_content || delta.reasoning)) { last = now(); first ??= last; }
            if (d.usage) usageInfo = d.usage;
            if (d.timings) timings = d.timings;
          }
        }
        if (timings?.predicted_per_second) return { write: timings.predicted_per_second, read: timings.prompt_per_second, prompt: timings.prompt_n, out: timings.predicted_n, drafted: timings.draft_n || 0, accepted: timings.draft_n_accepted || 0 };
        if (!usageInfo?.completion_tokens) throw new Error('Le moteur ne compte pas les tokens (champ « usage ») : la vitesse ne peut pas être mesurée.');
        if (first === null || last <= first || usageInfo.completion_tokens < 2) throw new Error('Réponse trop courte ou envoyée en un seul bloc : mesure impossible.');
        return { write: (usageInfo.completion_tokens - 1) / (last - first) * 1000, read: usageInfo.prompt_tokens / (first - start) * 1000, prompt: usageInfo.prompt_tokens, out: usageInfo.completion_tokens, drafted: 0, accepted: 0 };
      },
    }[type];

    progress('Mise en route du moteur…');
    await one(prompt(usage, 100, 0), 8); // premier passage écarté : chargement du modèle
    const seen = [];
    for (let i = 1; i <= runs; i++) {
      progress(`Essai ${i} sur ${runs}…`);
      seen.push(await one(prompt(usage, promptTokens, i + Math.floor(Math.random() * 1e6)), maxTokens));
    }
    const ok = v => typeof v === 'number' && Number.isFinite(v) && v > 0;
    if (!seen.every(s => ok(s.write))) throw new Error('Le moteur a renvoyé une vitesse impossible.');
    const reads = seen.map(s => s.read).filter(ok), drafted = seen.reduce((s, x) => s + x.drafted, 0), accepted = seen.reduce((s, x) => s + x.accepted, 0);
    // Chaque passe écrit les tokens acceptés du brouillon, plus un du grand modèle.
    const passes = seen.reduce((s, x) => s + x.out, 0) - accepted;

    let version = null;
    try {
      if (type === 'llamacpp') version = (await json('/props')).build_info ?? null;
      if (type === 'ollama') version = (await json('/api/version')).version ?? null;
    } catch { /* version inconnue */ }

    return {
      ecriture: spread(seen.map(s => s.write)),
      lecture: reads.length ? { ...spread(reads), jetons: Math.round(median(seen.map(s => s.prompt))) || null } : null,
      draft: drafted > 0 && passes > 0 ? { proposes: round(drafted / passes), gardes: round((accepted + passes) / passes) } : null, // gardes : token du modèle compris
      ctx: Math.max(1, Math.round(median(seen.map(s => s.prompt + s.out / 2)))), // tokens présents au milieu de l'écriture
      version: typeof version === 'string' ? version.slice(0, 200) : null,
    };
  }

  /* Une mesure au format d'échange, à partir du résultat et de la configuration décrite par l'utilisateur.
   * setup : { type, name, date, model (MODELS), usage, method, placement, cards: [{gpu, count}], slots, ram, cpu, ssd }. */
  function toMeasure(result, setup) {
    const { model, cards, slots, method } = setup;
    let at = 0;
    return {
      id: `connecteur-${setup.date}-${Math.random().toString(36).slice(2, 10)}`, date: setup.date,
      moteur: { nom: setup.name, version: result.version },
      modele: { famille: model.family, nom: model.name, quant: model.quant, bits: model.bits, octets: Math.round(model.file * 1e9) },
      materiel: {
        cartes: cards.map(({ gpu, count }) => ({ nom: gpu.name, nombre: count, pcie: slots ? slots.slice(at, at += count).map(([gen, lignes]) => ({ gen: Math.min(gen, gpu.gen), lignes: Math.min(lignes, gpu.lanes) })) : null })),
        ram: setup.ram, cpu: setup.cpu, ssd: { go_s: setup.ssd || null },
      },
      placement: setup.placement, contexte: result.ctx, usage: setup.usage,
      brouillon: { methode: method, proposes_par_passe: method === 'aucun' ? null : result.draft?.proposes ?? null, gardes_par_passe: method === 'aucun' ? null : result.draft?.gardes ?? null },
      ecriture: result.ecriture, lecture: result.lecture, parallele: 1,
      source: `connecteur du calculateur (${KINDS[setup.type].name})`,
    };
  }

  root.CONNECTEUR = { KINDS, localUrl, measure, toMeasure };
})(globalThis);
