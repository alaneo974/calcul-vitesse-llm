/* Moteur de calcul : débit de génération maximal théorique (tokens/s, 1 requête).
 * Unités internes : Go (1e9 octets), Go/s, secondes.
 */
(function (root) {
  const GIB = 1.073741824; // Gio -> Go
  const PCIE_LANE = { 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938 }; // Go/s par ligne et par sens

  /* Un modèle = son architecture (config.json officiel) + toutes les quantifications GGUF publiées (1 à 16 bits).
   * Tailles en Go lues dans les en-têtes GGUF d'Unsloth, une ligne par quantification :
   * Une ligne sans MTP dans son fichier finit par « false » : la tête vient alors du fichier à part.
   *   nom, bits, dense (lu en entier), tête de sortie (idem), experts, table de tokens, table n-gram,
   *   octets par ligne n-gram, tête MTP dense, tête MTP experts
   * flops : opérations par token (2 par poids utilisé), comptées sur les dimensions des tenseurs.
   * kvPerToken : couches à cache x têtes KV x 256 x (K+V) x 1 octet (cache KV en int8, clés d'indexeur comprises).
   * hot : [part des experts gardée en VRAM, part des lectures trouvées en VRAM], mesurée par la communauté sur des caches dynamiques.
   * Les experts utilisés récemment resservent souvent : le moteur les garde en VRAM et remplace les autres au fil du texte.
   * Ces remplacements sont négligés : environ 2 experts copiés par token (Strata, PR 10636).
   * shares : part du maximum atteinte par de vrais moteurs, en 4 bits et poids en VRAM : [type de texte (null : sans brouillon),
   *   part, carte, nombre, moteur]. Basalt : sa vitesse sur RTX 5090 / le calcul. Absent : aucune mesure.
   * swa : couches à fenêtre glissante (cache et calcul limités aux derniers tokens), en plus de kvPerToken et attnPerKv.
   * accept : une méthode absente (pas de tête MTP) n'est pas calculée.
   * state : état récurrent des couches linéaires (Go, FP16), lu puis réécrit à chaque token.
   * ffnLayers, moeLayers : couches suivies d'un bloc dense ou d'experts, et d'experts seulement (par défaut : toutes).
   * block : modèle de brouillon DFlash 2 (Go en Q4_K_M, poids), qui propose tout un bloc de tokens en une passe.
   * accept : par type de texte et par méthode, [tokens gardés par passe, tokens proposés] : mesures publiées avec les brouillons. */
  const JSON_ACCEPT = [13.56, 14];  // sortie structurée : 87 % de 14,4 tokens gardés (Basalt, PR 4207), repris pour tous les modèles
  const span = list => [Math.min(...list), Math.max(...list)];
  const OWN = ['RX 6800', 2, 'moteur sur mesure'], BASALT = ['RTX 5090', 1, 'Basalt'];
  const FAMILIES = [
    {
      id: 'qwen3.8-flash-next', name: 'Qwen3.8-Flash-Next', layers: 48, attnLayers: 12, maxCtx: 262144,
      experts: 512, expertsUsed: 10, ngramRows: 16,
      hot: [[0.09, 0.79], [0.257, 0.94], [0.43, 0.987], [1, 1]],
      kvPerToken: 12288, kvReadTokens: 2048,  // l'attention QSA ne lit que 2048 tokens au plus
      indexPerToken: 384,                     // clés d'indexeur, 1 pour 4 tokens
      state: 0.0585, syncBytes: 5120, hopBytes: 20480, mtpInFile: false,
      block: [0.362, 0.603e9],                // incoai/Qwen3.8-Flash-Next-DFlash2
      accept: { chat: { mtp: [2.50, 3], block: [2.83, 3] }, code: { mtp: [2.585, 3], block: [3.00, 3] } },
      flops: { dense: 7.329e9, output: 1.271e9, experts: 4.719e9, state: 0.226e9, mtp: 0.219e9,
        attnPerKv: 12 * 24 * 256 * 4, indexPerToken: 12 * 4 * 128 * 2 / 4 },
      quants: [
        ['UD-IQ1_S', 1, 3.311685, 0.521472, 33.397146, 0.337715, 28.800138, 90, 0.0642, 33.397146 / 48],
        ['UD-IQ1_M', 1, 3.524022, 0.521472, 34.812723, 0.337715, 28.800138, 90, 0.0642, 34.812723 / 48],
        ['UD-Q2_0', 2, 3.524022, 0.521472, 37.355520, 0.337715, 28.800138, 90, 0.0642, 37.355520 / 48],
        ['UD-IQ2_XS', 2, 3.877916, 0.521472, 42.283827, 0.337715, 28.800138, 90, 0.0642, 42.283827 / 48],
        ['UD-Q2_K_XL', 2, 3.877916, 0.521472, 46.032486, 0.337715, 28.800138, 90, 0.0642, 46.032486 / 48],
        ['UD-IQ3_XXS', 3, 3.480005, 0.521472, 50.292326, 0.521472, 28.800138, 90, 0.0642, 50.292326 / 48],
        ['UD-Q3_K_XL', 3, 3.617139, 0.521472, 56.177459, 0.337715, 28.800138, 90, 0.0642, 56.177459 / 48],
        ['UD-IQ4_XS', 4, 3.617139, 0.521472, 60.384870, 0.337715, 28.800138, 90, 0.0642, 60.384870 / 48],
        ['UD-Q4_K_XL', 4, 4.154724, 0.675430, 77.017907, 0.675430, 28.800138, 90, 0.0642, 77.017907 / 48],
        ['UD-Q5_K_XL', 5, 4.154724, 0.675430, 98.369536, 0.675430, 54.400261, 170, 0.0642, 98.369536 / 48],
        ['UD-Q6_K_XL', 6, 4.154724, 0.675430, 109.248512, 0.675430, 54.400261, 170, 0.0642, 109.248512 / 48],
        ['Q8_0', 8, 4.117184, 0.675430, 128.345702, 0.675430, 54.400261, 170, 0.0642, 128.345702 / 48],
        ['BF16', 16, 7.483707, 1.271398, 241.591910, 1.271398, 102.400492, 320, 0.0642, 241.591910 / 48],
      ],
    },
    {
      id: 'qwen4-35b-a3b', name: 'Qwen4-35B-A3B', layers: 40, attnLayers: 10, maxCtx: 1048576,
      experts: 256, expertsUsed: 8, ngramRows: 16,
      hot: [[0.12, 0.66], [0.233, 0.84], [0.719, 0.993], [1, 1]],
      kvPerToken: 10240, kvReadTokens: 2048, indexPerToken: 320,
      state: 0.0315, syncBytes: 4096, hopBytes: 16384, mtpInFile: true,
      // Moteur sur mesure en conversation : MTP seul avec copie des répétitions du texte, 157 tok/s sur 310 ; en code : 163 sur 509.
      shares: [[null, 0.50, ...OWN], [null, 0.56, ...BASALT], ['chat', 0.51, ...OWN], ['chat', 0.64, ...BASALT], ['code', 0.32, ...OWN], ['json', 0.38, ...BASALT]],
      block: [0.240, 0.395e9],                // RadixArk/Qwen4-35B-A3B-Dflash2 ; MTP : dymoo/Qwen4-35B-A3B-DFlash2
      accept: { chat: { mtp: [2.36, 3], block: [3.008, 7] }, code: { mtp: [2.85, 3], block: [4.86, 7] } },
      flops: { dense: 3.616e9, output: 1.017e9, experts: 2.013e9, state: 0.126e9, mtp: 0.157e9,
        attnPerKv: 10 * 16 * 256 * 4, indexPerToken: 10 * 4 * 128 * 2 / 4 },
      quants: [
        ['UD-IQ1_S', 1, 1.427051, 0.286065, 7.876903, 0.286065, 11.520258, 72, 0.033807, 0.452985],
        ['UD-IQ1_M', 1, 1.434915, 0.286065, 8.959033, 0.286065, 11.520258, 72, 0.033807, 0.452985],
        ['UD-IQ2_XXS', 2, 1.515557, 0.349635, 9.747562, 0.286065, 11.520258, 72, 0.033807, 0.452985],
        ['UD-IQ2_XS', 2, 1.615008, 0.417178, 10.183770, 0.286065, 11.520258, 72, 0.033807, 0.452985],
        ['UD-IQ2_S', 2, 1.427739, 0.349635, 11.458839, 0.286065, 11.520258, 72, 0.033807, 0.452985],
        ['UD-IQ2_M', 2, 1.493767, 0.349635, 12.465471, 0.286065, 11.520258, 72, 0.033807, 0.452985],
        ['UD-Q2_K_XL', 2, 1.689719, 0.417178, 13.270778, 0.286065, 11.520258, 72, 0.033807, 0.452985],
        ['UD-IQ3_XXS', 3, 1.675957, 0.417178, 14.361297, 0.349635, 11.520258, 72, 0.033807, 0.452985],
        ['UD-IQ3_S', 3, 1.581585, 0.417178, 15.518925, 0.349635, 11.520258, 72, 0.033807, 0.452985],
        ['UD-Q3_K_XL', 3, 2.020021, 0.417178, 16.139682, 0.286065, 11.520258, 72, 0.033807, 0.452985],
        ['UD-IQ4_XS', 4, 1.696273, 0.417178, 17.448305, 0.349635, 11.520258, 72, 0.040238, 0.553648],
        ['UD-IQ4_NL', 4, 2.020021, 0.417178, 18.253611, 0.286065, 11.520258, 72, 0.040238, 0.553648],
        ['UD-Q4_K_S', 4, 2.020021, 0.417178, 19.327353, 0.286065, 11.520258, 72, 0.040238, 0.553648],
        ['UD-Q4_K_M', 4, 2.020021, 0.540344, 20.149436, 0.349635, 11.520258, 72, 0.040238, 0.553648],
        ['UD-Q4_K_XL', 4, 2.020021, 0.540344, 21.390950, 0.540344, 11.520258, 72, 0.040238, 0.553648],
        ['UD-Q5_K_S', 5, 2.020021, 0.540344, 22.078816, 0.540344, 15.360344, 96, 0.047071, 0.660603],
        ['UD-Q5_K_M', 5, 1.837175, 0.540344, 23.571988, 0.349635, 15.360344, 96, 0.047071, 0.660603],
        ['UD-Q5_K_XL', 5, 2.020021, 0.540344, 24.142414, 0.417178, 15.360344, 96, 0.047071, 0.660603],
        ['UD-Q6_K', 6, 2.020021, 0.540344, 25.283265, 0.417178, 21.760487, 136, 0.059530, 0.855638],
        ['UD-Q6_K_XL', 6, 2.020021, 0.540344, 26.424115, 0.540344, 21.760487, 136, 0.059530, 0.855638],
        ['Q8_0', 8, 2.000360, 0.540344, 34.225521, 0.540344, 21.760487, 136, 0.059530, 0.855638],
        ['UD-Q8_K_XL', 8, 3.661943, 1.017119, 34.225521, 1.017119, 21.760487, 136, 0.107761, 1.610613],
        ['BF16', 16, 3.661943, 1.017119, 64.424509, 1.017119, 40.960918, 256, 0.107761, 1.610613],
      ],
    },
    {
      // Modèle dense : tous les poids sont lus à chaque token, et l'attention lit tout le contexte.
      id: 'qwen3.8-27b', name: 'Qwen3.8-27B', layers: 64, attnLayers: 16, maxCtx: 262144,
      experts: 1, expertsUsed: 0, ngramRows: 0,
      kvPerToken: 32768, kvReadTokens: Infinity, indexPerToken: 0,
      state: 0.0755, syncBytes: 10240, hopBytes: 10240, mtpInFile: true,
      shares: [[null, 0.85, ...BASALT], ['chat', 0.63, ...BASALT], ['json', 0.62, ...BASALT]], // sans brouillon : 90 tok/s sur 106
      block: [1.143, 1.924e9],                // z-lab/Qwen3.8-27B-DFlash2
      accept: { chat: { mtp: [3.74, 7], block: [4.10, 7] }, code: { mtp: [3.95, 7], block: [4.59, 7] } },
      flops: { dense: 48.706e9, output: 2.543e9, experts: 0, state: 0.302e9, mtp: 0.849e9,
        attnPerKv: 16 * 24 * 256 * 4, indexPerToken: 0 },
      quants: [
        ['UD-IQ1_S', 1, 5.217745, 0.546304, 0, 0.417178, 0, 0, 0.265198, 0, false],
        ['UD-IQ1_M', 1, 5.754690, 0.546304, 0, 0.417178, 0, 0, 0.265198, 0, false],
        ['UD-IQ2_XXS', 2, 6.320962, 0.546304, 0, 0.327782, 0, 0, 0.265198, 0, false],
        ['UD-IQ2_XS', 2, 6.740802, 0.546304, 0, 0.327782, 0, 0, 0.265198, 0, false],
        ['UD-IQ2_S', 2, 7.279385, 0.715162, 0, 0.417178, 0, 0, 0.265198, 0, false],
        ['UD-Q2_K_XL', 2, 8.454322, 0.715162, 0, 0.417178, 0, 0, 0.351009, 0],
        ['UD-IQ3_XXS', 3, 9.440516, 0.715162, 0, 0.417178, 0, 0, 0.351009, 0],
        ['UD-IQ3_S', 3, 10.258487, 0.874086, 0, 0.546304, 0, 0, 0.351009, 0],
        ['UD-Q3_K_XL', 3, 11.363998, 0.874086, 0, 0.546304, 0, 0, 0.351009, 0],
        ['UD-IQ4_XS', 4, 12.570515, 0.874086, 0, 0.546304, 0, 0, 0.351009, 0],
        ['UD-Q4_K_S', 4, 13.406960, 1.042944, 0, 0.546304, 0, 0, 0.351009, 0],
        ['Q4_0', 4, 14.022179, 1.042944, 0, 0.715162, 0, 0, 0.265198, 0],
        ['UD-Q4_K_M', 4, 14.444149, 1.042944, 0, 0.715162, 0, 0, 0.351009, 0],
        ['Q4_1', 4, 15.403678, 1.042944, 0, 0.794624, 0, 0, 0.288463, 0],
        ['UD-Q4_K_XL', 4, 15.539296, 1.042944, 0, 0.715162, 0, 0, 0.351009, 0],
        ['UD-Q5_K_S', 5, 16.644684, 1.042944, 0, 0.715162, 0, 0, 0.351009, 0],
        ['UD-Q5_K_M', 5, 17.750768, 1.042944, 0, 0.715162, 0, 0, 0.351009, 0],
        ['UD-Q5_K_XL', 5, 18.221152, 1.350861, 0, 1.042944, 0, 0, 0.351009, 0],
        ['UD-Q6_K', 6, 19.224631, 1.350861, 0, 1.042944, 0, 0, 0.351009, 0],
        ['UD-Q6_K_M', 6, 20.331370, 1.350861, 0, 1.042944, 0, 0, 0.351009, 0],
        ['UD-Q6_K_L', 6, 21.425740, 1.350861, 0, 1.042944, 0, 0, 0.351009, 0],
        ['UD-Q6_K_XL', 6, 22.543251, 1.350861, 0, 1.042944, 0, 0, 0.351009, 0],
        ['UD-Q8_K_L', 8, 24.981969, 1.350861, 0, 1.350861, 0, 0, 0.351009, 0],
        ['Q8_0', 8, 25.883048, 1.350861, 0, 1.350861, 0, 0, 0.451320, 0],
        ['UD-Q8_K_XL', 8, 26.984053, 2.542797, 0, 1.350861, 0, 0, 0.569285, 0],
        ['BF16', 16, 48.711694, 2.542797, 0, 2.542797, 0, 0, 0.849451, 0],
      ],
    },
    {
      // NemoChonk Nano 95B-A7B : 32 couches linéaires (GDP) et 8 d'attention ; 28 sont suivies d'experts, 4 d'un bloc dense.
      id: 'mistral-5-nano', name: 'Mistral 5 Nano', layers: 40, ffnLayers: 32, moeLayers: 28, attnLayers: 8, maxCtx: 1048576, vocab: 262144,
      experts: 512, expertsUsed: 10, ngramRows: 0,
      hot: [[0.146, 0.767], [0.318, 0.929], [1, 1]], // carteakey, puis Basalt (PR 4112, 163 experts sur 512 en VRAM)
      kvPerToken: 4096, kvReadTokens: 2048,   // l'attention DSA ne lit que 2048 tokens au plus
      indexPerToken: 1024,                    // clés d'indexeur : 8 couches x 128 octets, pour chaque token
      state: 0.0158, syncBytes: 6144, hopBytes: 18432, mtpInFile: false, // 3 flux résiduels passent d'une carte à l'autre
      shares: [[null, 0.69, ...BASALT], ['chat', 0.77, ...BASALT]], // sans brouillon : 204 tok/s sur 296
      block: [0.553, 0.922e9],                // TensorFold/NemoChonk-Nano-95B-A7B-DFlash2, taille en 4 bits estimée ; MTP : Basalt-RTX40, ticket 74
      accept: { chat: { mtp: [2.65, 3], block: [2.57, 15] }, code: { mtp: [3.34, 3], block: [2.98, 15] } },
      flops: { dense: 6.775e9, output: 1.611e9, experts: 3.523e9, state: 0.094e9, mtp: 0.284e9,
        attnPerKv: 8 * 16 * 256 * 4, indexPerToken: 8 * 4 * 128 * 2 },
      quants: [
        ['UD-IQ2_XXS', 2, 2.430562, 0.553648, 23.303553, 0.452985, 0, 0, 0.088750, 1.711276],
        // NemoChonk Nano d'ISTA-DASLab. Tête MTP reprise de Mistral 5 Nano, pas mesurée.
        ['GSQ-RCO-IQ3_XXS', 3, 2.210810, 0.427819, 32.740737, 1.610613, 0, 0, 0.088750, 1.711276],
        ['UD-Q2_K_XL', 2, 2.898225, 0.553648, 34.301018, 0.553648, 0, 0, 0.088750, 1.711276],
        ['UD-IQ3_XXS', 3, 3.028161, 0.553648, 37.245420, 0.553648, 0, 0, 0.088750, 1.711276],
        ['UD-Q3_K_XL', 3, 3.185402, 0.553648, 45.487227, 0.660603, 0, 0, 0.088750, 1.711276],
        ['UD-Q4_K_XL', 4, 3.736568, 0.855638, 47.915729, 0.855638, 0, 0, 0.088750, 1.711276],
        ['UD-Q8_K_XL', 8, 6.868533, 1.610613, 47.915729, 1.610613, 0, 0, 0.088750, 1.711276],
      ],
    },
    {
      // Muse Glimmer 1.5 : dense. 13 couches lisent tout le contexte, 39 seulement les 2048 derniers tokens (fenêtre glissante).
      // Pas de tête MTP, seulement le brouillon DFlash 2 de Meta. Aucune mesure sans brouillon reprise ici : pas de « real ».
      id: 'muse-glimmer-1.5-30b', name: 'Muse Glimmer 1.5 30B', layers: 52, attnLayers: 52, maxCtx: 1048576, vocab: 202048,
      experts: 1, expertsUsed: 0, ngramRows: 0,
      kvPerToken: 13 * 512, kvReadTokens: Infinity, indexPerToken: 0,  // 2 têtes KV x 128 x (K+V) par couche
      swa: { tokens: 2048, kvPerToken: 39 * 512, attnPerKv: 39 * 32 * 128 * 4 },
      state: 0, syncBytes: 13312, hopBytes: 13312, mtpInFile: false,
      block: [1.871, 2.772e9],                // meta-models/Muse-Glimmer-1.5-30B-assistant, Q4_K_M d'Unsloth
      // 2 RTX 3090, llama.cpp (tonyd2wild) : part des 15 tokens proposés acceptée, 13 % en texte libre et 48 % en code.
      accept: { chat: { block: [2.95, 15] }, code: { block: [8.2, 15] } },
      flops: { dense: 50.333e9, output: 2.690e9, experts: 0, state: 0, mtp: 0,
        attnPerKv: 13 * 32 * 128 * 4, indexPerToken: 0 },
      quants: [
        ['UD-IQ2_XXS', 2, 9.571727, 0.577857, 0, 0.577857, 0, 0, 0, 0],
        ['UD-IQ2_XS', 2, 10.339457, 0.577857, 0, 0.577857, 0, 0, 0, 0],
        ['UD-IQ2_M', 2, 10.725505, 0.756468, 0, 0.756468, 0, 0, 0, 0],
        ['UD-Q2_K_XL', 2, 10.913257, 0.756468, 0, 0.756468, 0, 0, 0, 0],
        ['GSQ-RCO-IQ3_XXS', 3, 9.210520, 0.714468, 0, 2.689663, 0, 0, 0, 0],
        ['UD-IQ3_XXS', 3, 11.598346, 0.756468, 0, 0.756468, 0, 0, 0, 0],
        ['UD-IQ3_M', 3, 11.827952, 0.756468, 0, 0.756468, 0, 0, 0, 0],
        ['GSQ-RCO-IQ3_S', 3, 10.025107, 0.714468, 0, 2.689663, 0, 0, 0, 0],
        ['UD-Q3_K_XL', 3, 12.589079, 0.756468, 0, 0.756468, 0, 0, 0, 0],
        ['UD-IQ4_XS', 4, 14.194719, 0.756468, 0, 0.714442, 0, 0, 0, 0],
        ['INT4-Q4_K', 4, 14.160214, 0.756468, 0, 0.756468, 0, 0, 0, 0],
        ['UD-Q4_K_XL', 4, 14.160214, 0.756468, 0, 0.756468, 0, 0, 0, 0],
        ['NVFP4', 4, 14.160232, 0.756468, 0, 1.428883, 0, 0, 0, 0],
        ['UD-Q5_K_M', 5, 16.974797, 1.103182, 0, 1.103182, 0, 0, 0, 0],
        ['UD-Q5_K_L', 5, 17.549050, 1.103182, 0, 1.103182, 0, 0, 0, 0],
        ['UD-Q5_K_XL', 5, 19.410467, 0.924572, 0, 1.428883, 0, 0, 0, 0],
        ['UD-Q6_K_XL', 6, 23.700232, 1.103182, 0, 1.428883, 0, 0, 0, 0],
        ['Q8_0', 8, 26.742077, 1.428883, 0, 1.428883, 0, 0, 0, 0],
        ['BF16', 16, 50.333071, 2.689663, 0, 2.689663, 0, 0, 0, 0],
      ],
    },
  ];
  for (const f of FAMILIES) {
    if (!f.shares) continue;
    const of = text => f.shares.filter(x => x[0] === text).map(x => x[1]);
    f.real = span(of(null));
    f.realDraft = Object.fromEntries(['chat', 'code', 'json'].filter(t => of(t).length).map(t => [t, span(of(t))]));
  }
  const MODELS = FAMILIES.flatMap(({ quants, ...family }) => quants.map(
    ([quant, bits, dense, output, expertsSize, tokenEmbd, ngram, ngramRowBytes, mtpDense, mtpExperts, mtpInFile = family.mtpInFile]) => ({
      ffnLayers: family.layers, moeLayers: family.layers, vocab: 248320, ...family, family: family.id, id: family.id + '-' + quant.toLowerCase().replace('ud-iq4_xs', 'iq4xs'),
      quant, bits, dense, output, expertsSize, tokenEmbd, ngram, ngramRowBytes, mtpDense, mtpExperts, mtpInFile,
      file: dense + output + expertsSize + tokenEmbd + ngram + (mtpInFile ? mtpDense + mtpExperts : 0),
    })));
  const DEFAULT_MODEL = MODELS.find(m => m.id === 'qwen3.8-flash-next-iq4xs');

  /* Vitesse réaliste [basse, haute] : le maximum x la part atteinte, avec ou sans brouillon selon ce que le calcul a retenu.
   * measured : la part vient de mesures de ce modèle et de ce type de texte, en 4 bits, poids en VRAM (la table n-gram,
   * à peine lue, peut être ailleurs). Sinon c'est une estimation : de la plus basse à la plus haute part mesurée. */
  const ALL_PLAIN = span(FAMILIES.flatMap(f => f.real || []));
  const ALL_DRAFT = span(FAMILIES.flatMap(f => Object.values(f.realDraft || {}).flat()));
  function realistic(model, r, text) {
    if (!r.ok) return null;
    const own = r.draft ? model.realDraft?.[text] : model.real;
    const measured = !!own && model.bits === 4 && !!r.best.k
      && !r.best.alloc.some(a => a.dev.kind !== 'gpu' && a.parts.some(p => p.id !== 'table' && p.size > 1e-3));
    const share = measured ? own : r.draft ? ALL_DRAFT : ALL_PLAIN;
    return { share, measured, speed: share.map(x => x * r.tps) };
  }

  /* ---- Simplexe dense à deux phases : min c.x, A x (<=|=) b, x >= 0, b >= 0 ----
   * Chaque solution est vérifiée dans les contraintes de départ. Si les arrondis l'ont faussée, on recommence avec la règle
   * de Bland, plus lente ; si elle reste fausse, elle est écartée. */
  function simplex(c, rows) {
    for (const bland of [false, true]) {
      const s = pivot(c, rows, bland);
      if (!s) return null;
      const ok = rows.every(r => {
        let sum = 0, big = Math.abs(r.b) || 0;
        for (let j = 0; j < c.length; j++) { const v = (r.a[j] || 0) * s.x[j]; sum += v; big = Math.max(big, Math.abs(r.a[j] || 0), Math.abs(v)); }
        return (r.eq ? Math.abs(sum - r.b) : sum - r.b) <= 1e-7 * (big || 1);
      });
      if (ok && s.x.every(v => v >= -1e-7)) return { x: s.x, value: c.reduce((q, v, j) => q + v * s.x[j], 0) };
    }
    return null;
  }
  function pivot(c, rows, bland) {
    const n = c.length, m = rows.length, EPS = 1e-9;
    const nSlack = rows.filter(r => !r.eq).length, nArt = rows.filter(r => r.eq).length;
    const W = n + nSlack + nArt;
    const T = [], basis = [];
    let s = n, a = n + nSlack;
    for (const r of rows) {
      const line = new Float64Array(W + 1);
      for (let j = 0; j < n; j++) line[j] = r.a[j] || 0;
      line[W] = r.b;
      // Mise à l'échelle : sans elle, des Go et des microsecondes dans le même tableau faussent les pivots.
      const big = Math.max(...line.map(Math.abs)) || 1;
      for (let j = 0; j <= W; j++) line[j] /= big;
      if (r.eq) { line[a] = 1; basis.push(a++); } else { line[s] = 1; basis.push(s++); }
      T.push(line);
    }
    const run = (cost, limit) => {
      const z = new Float64Array(W + 1);
      for (let j = 0; j <= W; j++) {
        z[j] = j < W ? cost[j] : 0;
        for (let i = 0; i < m; i++) z[j] -= cost[basis[i]] * T[i][j];
      }
      for (let it = 0; it < 5000; it++) {
        let e = -1;
        // Colonne la plus rentable ; règle de Bland au bout de 500 pivots, pour ne jamais tourner en rond.
        for (let j = 0, low = -EPS; j < limit; j++) if (z[j] < low) { e = j; if (bland || it > 500) break; low = z[j]; }
        if (e < 0) return -z[W];
        let l = -1, best = Infinity;
        for (let i = 0; i < m; i++) if (T[i][e] > EPS) {
          const q = T[i][W] / T[i][e];
          if (q < best - 1e-13 || (q <= best + 1e-13 && (bland || it > 500 ? basis[i] < basis[l] : T[i][e] > T[l][e]))) { best = q; l = i; }
        }
        if (l < 0) return -Infinity;
        const p = T[l][e];
        for (let j = 0; j <= W; j++) T[l][j] /= p;
        for (let i = 0; i < m; i++) if (i !== l && T[i][e] !== 0) {
          const f = T[i][e];
          for (let j = 0; j <= W; j++) T[i][j] -= f * T[l][j];
        }
        const f = z[e];
        for (let j = 0; j <= W; j++) z[j] -= f * T[l][j];
        basis[l] = e;
      }
      throw new Error('simplexe : non convergé');
    };
    const c1 = new Float64Array(W); for (let j = n + nSlack; j < W; j++) c1[j] = 1;
    if (run(c1, W) > 1e-7) return null;
    const c2 = new Float64Array(W); for (let j = 0; j < n; j++) c2[j] = c[j];
    // Une variable artificielle restée en base vaut 0 : on la chasse si possible.
    for (let i = 0; i < m; i++) if (basis[i] >= n + nSlack) {
      const e = T[i].findIndex((v, j) => j < n + nSlack && Math.abs(v) > EPS);
      if (e < 0) continue;
      const p = T[i][e];
      for (let j = 0; j <= W; j++) T[i][j] /= p;
      for (let k = 0; k < m; k++) if (k !== i && T[k][e] !== 0) {
        const f = T[k][e];
        for (let j = 0; j <= W; j++) T[k][j] -= f * T[i][j];
      }
      basis[i] = e;
    }
    const value = run(c2, n + nSlack);
    const x = new Float64Array(n);
    basis.forEach((b, i) => { if (b < n) x[b] = T[i][W]; });
    return { x, value };
  }

  /* Tokens gardés par passe si chaque token proposé a la probabilité q d'être bon : le premier faux arrête la série. */
  const kept = (q, n) => { let t = 1; for (let i = 1, x = 1; i <= n; i++) { x *= q; t += x; } return t; };
  /* Probabilité q déduite d'une mesure [tokens gardés, tokens proposés]. */
  function chance([length, n]) {
    let lo = 0, hi = 1;
    for (let i = 0; i < 50; i++) { const q = (lo + hi) / 2; if (kept(q, n) < length) lo = q; else hi = q; }
    return (lo + hi) / 2;
  }

  /* Ce que le modèle stocke et lit à chaque passe. Le brouillon (mtp) propose n tokens, que le modèle vérifie en une passe :
   * un par un avec la tête MTP, ou tout le bloc d'un coup avec DFlash 2 (mtp.block). Il choisit les mots avec une copie
   * en 2 bits de la tête de sortie, comme Basalt : le modèle vérifie tout, donc le texte ne change pas.
   * mtp.free : les tokens sont recopiés du texte, sans modèle de brouillon à lire ni à calculer. */
  function workload(model, ctx, mtp) {
    const n = mtp && mtp.on ? mtp.n : 0;           // tokens proposés par passe
    const batch = n + 1;                            // tokens vérifiés par passe
    const p = model.expertsUsed / model.experts;
    // Experts rangés par popularité : chaque tranche a sa taille, sa part des lectures, et sa probabilité d'être réveillée.
    const tranches = model.expertsSize ? model.hot.map(([f, h], i) => {
      const [f0, h0] = i ? model.hot[i - 1] : [0, 0], part = f - f0, load = h - h0, size = model.expertsSize * part;
      return { size, load, read: size * (1 - Math.pow(1 - Math.min(1, p * load / part), batch)), flops: model.flops.experts * batch * load };
    }) : [];
    const swa = model.swa, windowed = swa ? Math.min(ctx, swa.tokens) * swa.kvPerToken : 0;
    const kvSize = (ctx * model.kvPerToken + windowed) / 1e9;
    const items = [
      { id: 'dense', label: 'Couches denses (attention, routeurs…)', size: model.dense, read: model.dense },
      { id: 'output', label: 'Tête de sortie', size: model.output, read: model.output },
      { id: 'experts', label: 'Experts (MoE)', size: model.expertsSize, read: tranches.reduce((s, t) => s + t.read, 0), tranches },
      { id: 'ctx', label: 'Contexte (cache KV)', size: kvSize, read: Math.min(kvSize, batch * (Math.min(ctx, model.kvReadTokens) * model.kvPerToken + windowed) / 1e9) },
      { id: 'state', label: 'États récurrents + index', size: model.state + ctx * model.indexPerToken / 1e9, read: 2 * model.state * batch + ctx * model.indexPerToken / 1e9 },
      { id: 'embd', label: 'Embeddings des tokens', size: model.tokenEmbd, read: batch * model.tokenEmbd / model.vocab, readSsd: batch * 4096 / 1e9 },
      { id: 'table', label: 'Table n-gram (engram)', size: model.ngram,
        read: batch * model.ngramRows * model.ngramRowBytes / 1e9, readSsd: batch * model.ngramRows * 4096 / 1e9 },
    ];
    if (n && !mtp.free) {
const head = model.flops.output / 2 * 2.25 / 8 / 1e9, [size, params] = model.block;
      items.push(mtp.block
        ? { id: 'mtp', label: 'Brouillon en bloc (DFlash 2)', size: size + head, read: size + head, flops: 2 * params * (n + batch) + n * model.flops.output }
        : { id: 'mtp', label: 'Brouillon (tête MTP)', size: model.mtpDense + model.mtpExperts + head, read: n * (model.mtpDense + model.mtpExperts * p + head), flops: n * (model.flops.mtp + model.flops.output) });
    }
    const f = model.flops, perToken = {
      dense: f.dense, experts: f.experts, table: 0, embd: 0,
      ctx: f.attnPerKv * Math.min(ctx, model.kvReadTokens) + (swa ? swa.attnPerKv * Math.min(ctx, swa.tokens) : 0), state: f.state + f.indexPerToken * ctx,
    };
    for (const it of items) {
      if (it.id === 'output') it.flops = f.output * batch;
      else if (it.id !== 'mtp') it.flops = perToken[it.id] * batch;
    }
    return { items: items.filter(i => i.size > 0), tokens: n ? kept(mtp.accept, n) : 1 };
  }

  /* Part du débit annoncé d'un SSD qu'on obtient en lisant des poids. Mesures : 2,8 Go/s pendant la génération sur un SSD PCIe 3.0
   * (llama.cpp, discussion 23324), soit 80 % de 3,5 ; environ 11 Go/s sur un SSD PCIe 5.0 (SGLang, Paged Experts), soit 74 % de 14,9.
   * On garde la meilleure des deux, car le calcul reste un plafond. */
  const SSD_REAL = 0.8;
  const CORE = ['dense', 'output', 'state'];  // sert à toutes les couches
  // slot : le port de la carte mère [génération, lignes] ; sans lui, tous les ports sont pareils (pcieGen, pcieLanes).
  const linkBw = (gpu, sys, slot) => {
    const [g, l] = slot || [sys.pcieGen, sys.pcieLanes], gen = Math.min(gpu.gen, g), lanes = Math.min(gpu.lanes, l);
    return PCIE_LANE[gen] * lanes;
  };

  /* config = { model, ctx, gpus:[{gpu,count}], ram:{gib,mts,channels}, ssd:{bw,count},
   *            sys:{pcieGen,pcieLanes,slots (facultatif : un port [génération, lignes] par carte, du plus rapide au plus lent),bridge,latPcie,latCards (échange entre cartes sans pont),latBridge,latSsd (µs),vramReserve,ramReserve (Gio)}, mtp } */
  // sys.bridge : vrai (toutes les paires ont un pont), faux, ou { id de carte: nombre de ponts }.
  const bridges = (gpu, sys) => (!(gpu.bridge > 0) || !sys.bridge ? 0 : sys.bridge === true ? Infinity : sys.bridge[gpu.id] || 0);
  function solve(config) {
    if (config.text) return fastest(config);
    const { model, ctx, sys } = config;
    const { items, tokens } = workload(model, ctx, config.mtp);
    const ramBw = config.ram.mts * 8 * config.ram.channels / 1000;
    const ramCap = Math.max(0, config.ram.gib - sys.ramReserve) * GIB;
    const ssdBw = config.ssd.bw * config.ssd.count * SSD_REAL;
    const cpu = config.cpu.tflops * 1e12;

    // La carte la plus rapide prend le port le plus rapide. links : débit PCIe de chaque puce.
    const cards = config.gpus.flatMap(({ gpu, count }) => Array(count).fill(gpu)).sort((a, b) => b.bw - a.bw || b.mem - a.mem);
    const chips = cards.flatMap(g => Array(g.chips).fill(g)), links = cards.flatMap((g, i) => Array(g.chips).fill(linkBw(g, sys, sys.slots?.[i])));
    const slowest = (at, n) => Math.min(...links.slice(at, at + n)), allLinks = n => links.slice(0, n).reduce((s, v) => s + v, 0);

    const results = [];
    const tiers = [];
    // La table n-gram part du SSD s'il y en a un, puis rejoint la place restée libre en VRAM ou en RAM (voir settle).
    // 'table' : le SSD ne garde qu'elle ; 'all' : il peut aussi recevoir des poids qui débordent.
    const ssdUses = ssdBw <= 0 ? [false] : model.ngram ? ['table', 'all'] : [false, 'all'];
    for (const useRam of [false, true]) for (const useSsd of ssdUses) {
      if (useRam && (ramCap <= 0 || ramBw <= 0)) continue;
      if (!useRam && useSsd === 'all' && ramCap > 0 && ramBw > 0) continue; // la RAM passe avant le SSD
      tiers.push({ useRam, useSsd });
    }
    const total = items.reduce((s, i) => s + i.size, 0);

    for (let k = 0; k <= chips.length; k++) {
      const used = chips.slice(0, k);
      const groups = [];
      used.forEach((g, at) => {
        const last = groups[groups.length - 1];
        if (last && last.gpu === g) last.n++; else groups.push({ kind: 'gpu', gpu: g, n: 1, at });
      });
      // Un pont relie deux cartes identiques : elles forment une unité qui se partage chaque couche (unit = 2).
      const paired = groups.flatMap(g => {
        const n = Math.min(g.n - g.n % 2, 2 * bridges(g.gpu, sys));
        return [...(n ? [{ ...g, n, unit: 2 }] : []), ...(g.n > n ? [{ ...g, n: g.n - n, at: g.at + n }] : [])];
      });
      const hasPairs = paired.some(g => g.unit === 2);
      const pair = k === 2 && hasPairs;
      for (const { useRam, useSsd } of tiers) for (const mode of modesFor(k, hasPairs && !pair)) for (const overlap of k && model.expertsSize && (useRam || useSsd) ? [false, true] : [false]) {
        const devs = (mode === 'pairs' ? paired : groups).map(g => ({ unit: 1, ...g, label: g.gpu.name, cap: Math.max(0, g.gpu.mem - sys.vramReserve) * GIB * g.n, bw: g.gpu.bw }));
        if (useRam) devs.push({ kind: 'ram', n: 1, label: 'RAM', cap: ramCap, bw: ramBw, unit: 1 });
        if (useSsd) devs.push({ kind: 'ssd', n: 1, label: 'SSD', cap: Infinity, bw: ssdBw, unit: 1 });
        if (!devs.length) continue;
        if (devs.reduce((s, d) => s + d.cap, 0) < total) continue;
        const attempt = (price, busy = 1) => {
          const r = place(items, devs, mode, used, useSsd, k < 2 || pair || mode === 'gpuparallel', overlap, price, busy);
          if (r) results.push({ ...finish(r, devs, mode, k, used), overlap });
          return r && missedShare(r.alloc);
        };
        const missed = attempt(0);
        // Équilibrer carte et RAM envoie plus d'experts en RAM, donc plus d'allers-retours PCIe : on recommence en les faisant payer,
        // au prix du premier expert manquant puis au prix constaté, et la meilleure des trois répartitions reste.
        // busy : part des couches où un expert manque, donc où les deux peuvent travailler en même temps.
        // On repart à chaque fois de la répartition trouvée, jusqu'à ce qu'elle ne bouge plus.
        if (overlap && missed > 1e-6) {
          attempt(tripPrice(0, used));
          for (const paid of [false, true]) for (let i = 0, m = missed; i < 6 && m > 1e-6; i++) {
            const next = attempt(paid ? tripPrice(m, used) : 0, layersWith(m) / model.moeLayers);
            if (next === null || Math.abs(next - m) < 1e-9) break;
            m = next;
          }
        }
      }
    }
    if (!results.length) return { ok: false, total, tokens, items, ramBw, ssdBw };
    results.sort((a, b) => a.time - b.time);
    const best = results[0];
    const byMode = {};
    for (const r of results) byMode[r.mode + (r.overlap ? '+ram' : '')] ??= r;
    // Avec plusieurs cartes : meilleure répartition en parallèle et meilleure à la chaîne, pour montrer laquelle est rentable.
    const shares = r => r.mode === 'gpuparallel';
    const multi = { parallel: results.find(r => r.k > 1 && shares(r)), chain: results.find(r => r.k > 1 && !shares(r)) };
    return { ok: true, best, byMode, multi, prefill: prefill(best, chips.slice(0, best.k)), total, items, tokens, ramBw, ssdBw, tps: tokens / best.time };

    /* La carte, la RAM et le SSD travaillent l'un après l'autre : chaque couche attend la précédente, et les temps de lecture
     * s'additionnent. Seule exception (overlap) : dans une couche, le processeur peut lire ses experts en RAM ou sur SSD pendant que
     * la carte lit les siens. On ne connaît les experts d'une couche qu'une fois la précédente finie : rien ne se rattrape d'une couche
     * à l'autre, et une couche sans expert manquant ne fait rien gagner (voir finish). Les deux façons sont essayées. Celle-ci n'est pas toujours la meilleure : la carte, occupée, ne peut plus
     * calculer à la place d'un processeur lent.
     * Seules les cartes peuvent se partager une couche (gpuparallel), au prix de deux échanges par couche (latCards sans pont) :
     * rentable seulement si les couches sont assez longues à lire. Toutes les façons sont essayées, la plus rapide gagne. */
    function modesFor(k, pairs) {
      return ['pipeline', ...(pairs ? ['pairs'] : []), ...(k > 1 ? ['gpuparallel'] : [])];
    }

    /* Lecture d'un prompt de ctx tokens : les poids sont lus une fois, le calcul est fait pour chaque token.
     * Borne : tous les composants travaillent en même temps, étages décalés comme dans une chaîne de montage. */
    function prefill(best, used) {
      const N = ctx, f = model.flops, near = Math.min(N, model.kvReadTokens);
      const avgKv = (near * near / 2 + (N - near) * near) / N;
      const w = model.swa?.tokens, avgWindow = !w ? 0 : N <= w ? N / 2 : (w * w / 2 + (N - w) * w) / N;
      const work = { dense: N * f.dense, output: f.output, experts: N * f.experts, ctx: N * (f.attnPerKv * avgKv + (w ? model.swa.attnPerKv * avgWindow : 0)), state: N * (f.state + f.indexPerToken * N / 2) };
      const touched = 1 - Math.pow(1 - model.expertsUsed / model.experts, N);
      const total = Object.values(work).reduce((s, v) => s + v, 0);
      // Table n-gram sur le SSD : 16 lectures de 4 Kio par token du prompt.
      const onSsd = best.alloc.find(a => a.dev.kind === 'ssd')?.parts.find(p => p.id === 'table')?.size || 0;
      const tableSsd = onSsd > 1e-6 ? onSsd / model.ngram * N * model.ngramRows * 4096 / 1e9 : 0;
      let hostBytes = 0, ssdBytes = 0, hostWork = 0, vram = 0, gpuBytes = 0;
      for (const a of best.alloc) {
        let bytes = 0;
        for (const p of a.parts) {
          if (!['dense', 'output', 'experts'].includes(p.id)) continue;
          const b = p.size * (p.id === 'experts' ? touched : 1);
          bytes += b;
          if (a.dev.kind !== 'gpu') hostWork += work[p.id] * p.load;
        }
        if (a.dev.kind === 'gpu') { vram = Math.max(vram, bytes / a.dev.bw / a.dev.n); gpuBytes += bytes; }
        else { hostBytes += bytes; if (a.dev.kind === 'ssd') ssdBytes += bytes; }
      }
      if (!used.length) hostWork = total;
      const gpuCalc = used.reduce((s, g) => s + g.calc * 1e12, 0), pcie = allLinks(used.length);
      // y de 0 à 1 : part des poids hors VRAM calculée par le processeur, le reste étant envoyé aux cartes.
      // y de 1 à 2 : le processeur, plus puissant, prend en plus une part du travail des cartes.
      const cpuWork = y => Math.min(y, 1) * hostWork + Math.max(0, y - 1) * (total - hostWork);
      const at = y => [
        ['Calcul du processeur', cpuWork(y) / cpu], ['Bande passante RAM', ramBw > 0 ? hostBytes / ramBw : 0], ['Bande passante SSD', ssdBw > 0 ? (ssdBytes + tableSsd) / ssdBw : 0],
        ...(used.length ? [['PCIe', (y < 1 ? (1 - y) * hostBytes : (y - 1) * gpuBytes) / pcie], ['Calcul des cartes', (total - cpuWork(y)) / gpuCalc], ['Bande passante VRAM', vram]] : []),
      ].reduce((a, b) => (b[1] > a[1] ? b : a));
      let lo = used.length ? 0 : 1, hi = used.length ? 2 : 1;
      for (let i = 0; i < 80; i++) {
        const a = lo + (hi - lo) / 3, b = hi - (hi - lo) / 3;
        if (at(a)[1] <= at(b)[1]) hi = b; else lo = a;
      }
      const [limit, time] = at((lo + hi) / 2);
      return { time, tps: N / time, limit, flops: total };
    }

    /* Part des lectures d'experts faites hors VRAM. */
    function missedShare(alloc) {
      return alloc.filter(a => a.dev.kind !== 'gpu').reduce((s, a) => s + (a.parts.find(p => p.id === 'experts')?.load || 0), 0);
    }

    /* Nombre moyen de couches où sert au moins un expert d'un groupe qui reçoit cette part des lectures. */
    function layersWith(share) {
      const batch = config.mtp && config.mtp.on ? config.mtp.n + 1 : 1;
      return share > 1e-6 ? model.moeLayers * (1 - Math.pow(1 - Math.min(1, share), model.expertsUsed * batch)) : 0;
    }

    /* Temps d'échange PCIe (ms) ajouté par unité de lectures d'experts hors VRAM, quand cette part vaut `missed` (dérivée de finish). */
    function tripPrice(missed, used) {
      const batch = config.mtp && config.mtp.on ? config.mtp.n + 1 : 1, reads = model.expertsUsed * batch;
      const trip = sys.latPcie * 1e-6 + model.syncBytes * batch / 1e9 / slowest(0, used.length);
      return 2 * trip * model.moeLayers * reads * Math.pow(1 - Math.min(1, missed), reads - 1) * 1000;
    }

    /* Place chaque bloc (fractionnable) pour minimiser le temps de lecture. */
    function place(blocks, devs, mode, used, useSsd, free, overlap, price, busyLayers) {
      const items = blocks.flatMap(b => b.id === 'experts' ? b.tranches.map(x => ({ ...b, ...x })) : [b]);
      const I = items.length, D = devs.length;
      const parallel = devs.map(d => d.kind === 'gpu' && mode === 'gpuparallel');
      const anyPar = parallel.some(Boolean);
      const shared = anyPar || overlap, N = I * D + (shared ? 2 : 0), tv = I * D;
      // Dépendance de données : dans chaque couche, les experts attendent l'attention.
      // Les deux phases s'additionnent ; seul le travail d'une même phase se partage entre cartes.
      const phase = it => (it.id === 'experts' ? 1 : 0);
      const c = new Array(N).fill(0), rows = [];
      // Chaque opération dure le plus long des deux : lire les poids, ou calculer avec.
      // Cartes capables de se partager des poids envoyés par le PCIe : toutes si le parallèle est permis, sinon une unité.
      const teams = free ? [{ calc: used.reduce((s, g) => s + g.calc * 1e12, 0), pcie: allLinks(used.length) }]
        : devs.filter(d => d.kind === 'gpu').map(d => ({ calc: d.gpu.calc * 1e12 * d.unit, pcie: slowest(d.at, d.n) * d.unit }));
      // Attente du SSD : une par couche dont il garde les poids, le cache KV ou les experts. La table n-gram est comptée dans finish().
      const busy = x => Math.min(1, model.expertsUsed * x.load), allBusy = items.reduce((s, x) => s + (x.id === 'experts' ? busy(x) : 0), 0);
      const waits = i => ({ dense: model.layers, experts: model.moeLayers * busy(i) / allBusy, ctx: model.attnLayers, table: 0 })[i.id] ?? 1;
      const t = (i, d) => { const ms = rawT(i, d) + (d.kind === 'ssd' ? waits(i) * sys.latSsd / 1000 : 0); return ms < 1e-4 ? 0 : ms; }; // moins de 0,1 µs : négligé, pour la stabilité numérique
      // Un poids du SSD passe par la RAM (une écriture, une lecture) et occupe le processeur : le SSD ne remplace jamais une RAM libre.
      const viaRam = i => (i.id === 'table' || !(ramBw > 0) ? 0 : 2 * i.read / ramBw);
      const rawT = (i, d) => { // ms
        const read = d.kind === 'ssd' && i.readSsd ? i.readSsd : i.read;
        if (d.kind === 'gpu') return Math.max(read / d.bw, i.flops / (d.gpu.calc * 1e12)) * 1000;
        // Un expert du SSD doit être arrivé en RAM avant de servir : sa lecture, puis son calcul. Les autres poids, connus d'avance, se lisent au fil du calcul.
        if (d.kind === 'ssd' && i.id === 'experts') {
          const ram = ramBw > 0 ? read / ramBw : 0;
          let use = Math.max(ram, i.flops / cpu);
          if (used.length && !overlap) for (const g of teams) use = Math.min(use, Math.max(ram, read / g.pcie, i.flops / g.calc));
          return (Math.max(read / d.bw, ram) + use) * 1000;
        }
        let s = Math.max(read / d.bw, d.kind === 'ssd' ? viaRam(i) : 0, i.flops / cpu);
        // Processeur trop lent : le moteur peut envoyer les poids aux cartes par le PCIe, si elles sont libres.
        if (used.length && !(overlap && i.id === 'experts')) for (const g of teams) s = Math.min(s, Math.max(read / Math.min(d.bw, g.pcie), i.flops / g.calc));
        return s * 1000;
      };
      items.forEach((it, i) => {
        const a = new Array(N).fill(0);
        devs.forEach((d, j) => { a[i * D + j] = 1; });
        rows.push({ a, b: 1, eq: true });
      });
      devs.forEach((d, j) => {
        if (d.cap !== Infinity) {
          const a = new Array(N).fill(0);
          items.forEach((it, i) => { a[i * D + j] = it.size; });
          rows.push({ a, b: d.cap });
        }
        if (parallel[j]) {
          // n puces identiques se partagent la charge du groupe.
          for (const ph of [0, 1]) {
            const a = new Array(N).fill(0);
            items.forEach((it, i) => { if (phase(it) === ph) a[i * D + j] = t(it, d) / d.n; });
            a[tv + ph] = -1;
            rows.push({ a, b: 0 });
          }
        } else items.forEach((it, i) => { if (!overlap || phase(it) === 0) c[i * D + j] = t(it, d) / d.unit; });
      });
      // Experts en même temps : la phase dure le plus long entre les cartes et le reste (RAM, puis SSD).
      // Dans les couches où rien ne manque (1 - busyLayers), les cartes travaillent seules : leur temps s'ajoute à celui du reste.
      if (overlap) {
        const row = (cards, host, some = () => true) => {
          const a = new Array(N).fill(0);
          devs.forEach((d, j) => { const w = d.kind !== 'gpu' ? host : some(j) ? cards : 0; if (w) items.forEach((it, i) => { if (phase(it) === 1) a[i * D + j] = w * t(it, d) / (parallel[j] ? d.n : d.unit); }); });
          a[tv + 1] = -1;
          rows.push({ a, b: 0 });
        };
        if (!anyPar) row(1, 0);
        for (const j of anyPar ? devs.flatMap((d, j) => (parallel[j] ? [j] : [])) : [-1]) row(1 - busyLayers, 1, x => j < 0 || x === j);
      }
      const limit = (id, off, b) => { // part du bloc `id` autorisée sur les composants `off`
        items.forEach((it, i) => {
          if (it.id !== id) return;
          const a = new Array(N).fill(0);
          devs.forEach((d, j) => { if (off(d)) a[i * D + j] = 1; });
          rows.push({ a, b });
        });
      };
      if (useSsd) {
        limit('table', d => d.kind !== 'ssd', 0);
        if (useSsd === 'table') for (const it of blocks) if (it.id !== 'table') limit(it.id, d => d.kind === 'ssd', 0);
      }
      if (used.length) {
        // Le contexte passe avant les experts en VRAM : il n'en sort que s'il n'y tient plus, une fois les couches denses logées.
        const vram = devs.reduce((s, d) => s + (d.kind === 'gpu' ? d.cap : 0), 0), core = items.reduce((s, i) => s + (CORE.includes(i.id) ? i.size : 0), 0);
        limit('ctx', d => d.kind !== 'gpu', 1 - Math.min(1, Math.max(0, vram - core) / items.find(i => i.id === 'ctx').size));
      }
      if (shared) c[tv] = c[tv + 1] = 1;
      // À temps égal, les experts les plus demandés vont en VRAM, puis en RAM. Coût fictif (ms), retiré du résultat,
      // comme le prix des allers-retours, que finish() compte exactement.
      const tie = (it, d) => (it.id !== 'experts' || d.kind === 'gpu' ? 0 : ((d.kind === 'ssd' ? 2e-5 : 1e-5) + price) * it.load);
      items.forEach((it, i) => devs.forEach((d, j) => { c[i * D + j] += tie(it, d); }));
      const s = simplex(c, rows);
      if (!s) return null;
      const fake = items.reduce((q, it, i) => q + devs.reduce((p, d, j) => p + tie(it, d) * s.x[i * D + j], 0), 0);
      const alloc = devs.map((d, j) => {
        // load : part du travail du bloc confiée à ce composant (les tranches d'experts sont regroupées).
        const parts = blocks.map(b => items.reduce((q, it, i) => {
          if (it.id !== b.id) return q;
          const x = s.x[i * D + j];
          return { ...q, size: q.size + it.size * x, time: q.time + t(it, d) * x / 1000, load: q.load + (it.load ?? 1) * x };
        }, { id: b.id, label: b.label, size: 0, time: 0, load: 0 }));
        const read = items.reduce((q, it, i) => q + (d.kind === 'ssd' && it.readSsd ? it.readSsd : it.read) * s.x[i * D + j], 0);
        const time = parts.reduce((q, p) => q + p.time, 0) / (parallel[j] ? d.n : d.unit || 1);
        return { dev: d, parts, stored: parts.reduce((q, p) => q + p.size, 0), read, time };
      });
      const saved = settle(alloc, blocks.find(b => b.id === 'table'), chips.slice(used.length));
      const j = devs.findIndex(d => d.kind === 'ssd'), ssdWaits = j < 0 ? 0 : items.reduce((q, it, i) => q + (it.id === 'experts' ? waits(it) * s.x[i * D + j] : 0), 0);
      return { alloc, ssdWaits, overlap, busyLayers, memTime: (s.value - fake) / 1000 - saved, phases: shared ? [s.x[tv] / 1000, s.x[tv + 1] / 1000] : null };
    }

    /* Table n-gram : elle prend la place restée libre, en VRAM puis en RAM, une fois le reste logé. Ses lectures
     * (quelques Ko par token) ne justifient pas de prendre la place du contexte ou des experts.
     * Renvoie le temps de lecture du SSD ainsi évité. */
    function settle(alloc, table, idle) {
      const ssd = alloc.find(a => a.dev.kind === 'ssd');
      if (!table || !ssd) return 0;
      const extra = [], add = dev => extra.push({ dev: { unit: 1, extra: true, ...dev }, stored: 0, read: 0, time: 0, parts: ssd.parts.map(p => ({ ...p, size: 0, time: 0, load: 0 })) });
      // Une carte laissée de côté pour le calcul garde sa VRAM disponible.
      for (const gpu of new Set(idle)) { const n = idle.filter(g => g === gpu).length; add({ kind: 'gpu', gpu, n, label: gpu.name, cap: Math.max(0, gpu.mem - sys.vramReserve) * GIB * n, bw: gpu.bw }); }
      alloc.splice(alloc.findLastIndex(a => a.dev.kind === 'gpu') + 1, 0, ...extra.splice(0));
      if (ramCap > 0 && ramBw > 0 && !alloc.some(a => a.dev.kind === 'ram')) { add({ kind: 'ram', n: 1, label: 'RAM', cap: ramCap, bw: ramBw }); alloc.splice(alloc.indexOf(ssd), 0, ...extra); }
      const from = ssd.parts.find(p => p.id === 'table'), before = from.time;
      for (const a of alloc) {
        const move = Math.min(from.size, a.dev.cap - a.stored);
        if (a === ssd || move <= 1e-6) continue;
        const to = a.parts.find(p => p.id === 'table'), x = move / table.size;
        to.size += move; to.load += x; a.stored += move; a.read += x * table.read;
        from.time -= before * x; ssd.time -= before * x; from.size -= move; from.load -= x; ssd.stored -= move; ssd.read -= x * table.readSsd;
      }
      for (let i = alloc.length - 1; i >= 0; i--) if (alloc[i].stored < 1e-6 && (alloc[i] === ssd || alloc[i].dev.extra)) alloc.splice(i, 1);
      return before - from.time;
    }

    /* Ajoute ce que la physique impose en plus : échanges entre cartes, allers-retours CPU, latence SSD. */
    function finish(r, devs, mode, k, used) {
      const us = 1e-6;
      const part = (kind, id) => r.alloc.filter(a => a.dev.kind === kind).reduce((s, a) => s + (id ? a.parts.find(p => p.id === id)?.size || 0 : a.stored), 0);
      const pcie = k ? slowest(0, used.length) : Infinity;
      const samePair = k === 2 && used[0] === used[1] && used[0].bridge > 0;
      const bridged = samePair && bridges(used[0], sys) > 0;
      const link = bridged ? { bw: used[0].bridge, lat: sys.latBridge * us, name: used[0].bridgeName }
        : { bw: pcie, lat: sys.latCards * us, name: 'PCIe' };
      const hostWeights = part('ram') + part('ssd') - ['table', 'embd'].reduce((s, id) => s + part('ram', id) + part('ssd', id), 0);
      const batch = config.mtp && config.mtp.on ? config.mtp.n + 1 : 1;
      // La tête MTP est une couche de plus, exécutée une fois par token proposé ; le bloc passe une fois dans ses 5 couches.
      const drafts = config.mtp?.free ? 0 : batch > 1 && config.mtp.block ? 5 : batch - 1;
      const syncs = model.layers + model.ffnLayers + 2 * drafts;
      // Couches où au moins un des experts choisis n'est pas en VRAM (en moyenne).
      const missed = missedShare(r.alloc);
      const missLayers = layersWith(missed);
      let memTime = r.memTime;
      if (r.overlap) {
        // Les cartes ne gagnent du temps que dans les couches où un expert manque ; dans les autres, elles travaillent seules.
        const lent = gpu => r.alloc.filter(a => (a.dev.kind === 'gpu') === gpu).map(a => (a.parts.find(p => p.id === 'experts')?.time || 0) / (gpu ? (mode === 'gpuparallel' ? a.dev.n : a.dev.unit) : 1));
        const sum = v => v.reduce((s, x) => s + x, 0), cards = mode === 'gpuparallel' ? Math.max(0, ...lent(true)) : sum(lent(true)), host = sum(lent(false));
        const lasts = q => Math.max(cards, (1 - q) * cards + host);
        memTime += lasts(missLayers / model.moeLayers) - lasts(r.busyLayers);
      }
      // Allers-retours carte-processeur : les couches où il manque un expert, et celles dont le cache KV est hors VRAM.
      const ctxOut = r.alloc.filter(a => a.dev.kind !== 'gpu').reduce((s, a) => s + (a.parts.find(p => p.id === 'ctx')?.load || 0), 0);
      const trips = Math.max(1, missLayers + model.attnLayers * ctxOut);
      const cost = (l, bytes) => l.lat + bytes * batch / 1e9 / l.bw;
      const host = { bw: pcie, lat: sys.latPcie * us };
      const chain = mode !== 'gpuparallel';
      // Échange moyen par étape dans les paires pontées, selon la part du modèle qu'elles portent.
      const layerPart = a => a.parts.filter(p => p.id === 'dense' || p.id === 'experts').reduce((s, p) => s + p.size, 0);
      const pairSync = r.alloc.filter(a => a.dev.unit === 2).reduce((s, a) => s + layerPart(a) / (model.dense + model.expertsSize)
        * cost({ bw: a.dev.gpu.bridge, lat: sys.latBridge * us }, model.syncBytes), 0);
      const hops = chain ? devs.filter(d => d.kind === 'gpu').reduce((s, d) => s + d.n / d.unit, 0) - 1 : 0;
      let linkTime = Math.max(0, hops) * cost(bridged ? link : { bw: pcie, lat: sys.latPcie * us }, model.hopBytes);
      linkTime += syncs * (chain ? pairSync : cost(link, 2 * model.syncBytes * (k - 1) / k));
      if (k && hostWeights > 1e-6) linkTime += 2 * trips * cost(host, model.syncBytes);
      let ssdLat = 0;
      if (part('ssd') > 1e-6) {
        // Une attente par couche où un expert manque sur le SSD : l'optimiseur n'en compte qu'une approximation linéaire.
        const onSsd = r.alloc.filter(a => a.dev.kind === 'ssd').reduce((s, a) => s + (a.parts.find(p => p.id === 'experts')?.load || 0), 0);
        ssdLat += Math.max(0, layersWith(onSsd) - r.ssdWaits) * sys.latSsd * us;
        // Table n-gram : lue pendant les 2 premières couches, car elle ne sert qu'à la suivante.
        if (part('ssd', 'table') > 1e-6) ssdLat += Math.max(0, sys.latSsd * us - memTime * 2 / model.layers);
      }
      return { ...r, memTime, mode, k, link: k > 1 ? link : null, linkTime, ssdLat, time: memTime + linkTime + ssdLat };
    }
  }

  /* Le plus rapide pour un type de texte (config.text) : sans brouillon, tête MTP ou bloc, avec le meilleur nombre de tokens.
   * Trop peu de tokens proposés : peu de gain. Trop : on lit des experts pour des tokens rejetés. On sonde, puis on affine. */
  const TEXTS = { chat: 'Conversation', code: 'Code', json: 'Texte structuré (JSON)' };
  /* drafts : méthodes de brouillon permises, { mtp, block } ; les deux si absent. */
  function fastest({ text, drafts = { mtp: true, block: true }, ...config }) {
    let best = solve({ ...config, mtp: { on: false } });
    if (!best.ok) return best;
    const plain = best.tps;
    for (const [block, max, probes] of [[false, 7, [1, 3, 6]], [true, 15, [2, 5, 9, 15]]]) {
      const method = block ? 'block' : 'mtp';
      if (!drafts[method] || !config.model.accept[text === 'json' ? 'chat' : text][method]) continue;
      const accept = chance(text === 'json' ? JSON_ACCEPT : config.model.accept[text][method]), seen = {};
      const at = n => seen[n] ??= { ...solve({ ...config, mtp: { on: true, block, n, accept } }), draft: { block, n, accept } };
      const speed = n => (at(n).ok ? at(n).tps : 0);
      let n = probes.reduce((a, b) => (speed(b) > speed(a) ? b : a));
      for (const step of [2, 1]) for (const d of [-step, step]) while (n + d >= 1 && n + d <= max && speed(n + d) > speed(n)) n += d;
      if (speed(n) > best.tps) best = at(n);
    }
    return { ...best, plain };
  }

  /* Fenêtre utile : plus grand contexte (au pas de 1024) qui garde au moins DROP de la vitesse d'un contexte court.
   * La vitesse ne remonte jamais quand le contexte grandit : une dichotomie suffit. */
  const SHORT_CTX = 4096, CTX_STEP = 1024, DROP = 0.5;
  function contextWindow(cfg) {
    const base = solve({ ...cfg, ctx: SHORT_CTX });
    if (!base.ok) return { ok: false, base };
    // Le brouillon choisi en contexte court est gardé pour toute la conversation.
    const fixed = cfg.text ? { ...cfg, text: null, mtp: { on: !!base.draft, ...base.draft } } : cfg;
    const at = ctx => ({ ...solve({ ...fixed, ctx }), draft: base.draft });
    const good = r => r.ok && r.tps >= base.tps * DROP;
    const max = cfg.model.maxCtx, full = at(max);
    if (good(full)) return { ok: true, base, ctx: max, at: full, fixed, reason: 'max' };
    let lo = SHORT_CTX / CTX_STEP, hi = max / CTX_STEP, best = base, next = full;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1, r = at(mid * CTX_STEP);
      if (good(r)) { lo = mid; best = r; } else { hi = mid; next = r; }
    }
    return { ok: true, base, ctx: lo * CTX_STEP, at: best, fixed, reason: next.ok ? 'drop' : 'memory' };
  }

  root.LLM = { SSD_REAL, TEXTS, chance, MODELS, DEFAULT_MODEL, SHORT_CTX, DROP, contextWindow, solve, workload, simplex, linkBw, GIB, PCIE_LANE, realistic };
})(globalThis);
