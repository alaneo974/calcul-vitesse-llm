# Vitesse maximale théorique d’un LLM

Calculateur web : il donne la vitesse de génération maximale d’un modèle selon la configuration du PC. Le moteur est supposé parfait, seuls les composants limitent.

**Page : https://alaneo974.github.io/calcul-vitesse-llm/**

- 5 modèles, avec toutes leurs quantifications GGUF (de 1 à 16 bits) : Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.8-27B, Mistral 5 Nano, Muse Glimmer 1.5 30B
- 101 cartes PCIe NVIDIA et AMD à refroidissement actif, d’au moins 400 Go/s, multi-GPU et ponts compris
- Prix d’occasion (Leboncoin, eBay) des cartes et de la RAM : un graphique vitesse / prix par quantité de VRAM, de 1 à 4 cartes identiques
- Cartes mères : ports PCIe, second processeur nécessaire ou non, RAM maximale, DDR4 ou DDR5
- Meilleur achat pour gagner en vitesse selon le budget, carte mère, processeurs et RAM compris si les ports manquent
- Répartition des poids entre VRAM, RAM et SSD
- Décodage spéculatif toujours calculé : tête MTP ou DFlash 2 (le plus rapide est utilisé), selon le type de texte
- Comparaison de deux configurations

## Principe

Pour chaque composant : `temps = max(octets lus ÷ bande passante, opérations ÷ puissance)`.
Les temps de la VRAM, de la RAM et du SSD s’additionnent, selon les poids rangés dans chacun. Les cartes entre elles, et la carte avec la RAM pour les experts, peuvent travailler en même temps si c’est plus rapide, couche par couche. Le SSD compte pour 80 % de son débit annoncé, d’après des mesures. On ajoute les échanges entre composants.
Un optimiseur linéaire cherche la répartition la plus rapide. C’est un plafond, pas une prévision.

Pour les modèles mesurés, la page donne aussi une vitesse réaliste : la part du maximum atteinte par de vrais moteurs, en 4 bits, poids en VRAM.

| Avec brouillon | Conversation | Code | JSON |
|---|---|---|---|
| Qwen4-35B-A3B | 51 à 64 % | 32 % | 38 % |
| Qwen3.8-27B | 63 % | | 62 % |
| Mistral 5 Nano | 77 % | | |

Sans brouillon : 50 à 85 %. Tous les autres cas (case vide, Qwen3.8-Flash-Next, Muse Glimmer, autres quantifications que 4 bits, RAM ou SSD, processeur seul) sont une estimation, de la plus basse à la plus haute part mesurée : 32 à 77 % avec brouillon, 50 à 85 % sans.

## Fichiers

- `index.html`, `app.js` : la page
- `engine.js` : le calcul
- `gpus.js` : les cartes
- `boards.js` : les caractéristiques des cartes mères, leur prix estimé et leurs processeurs
- `prices.js` : les prix d’occasion
- `test.mjs` : les tests (`node test.mjs`)
