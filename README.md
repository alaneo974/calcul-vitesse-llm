# Config LLM : quel PC pour quel modèle ?

Calculez la vitesse maximale d’un modèle de langage (LLM) sur votre PC, comparez les cartes graphiques d’occasion selon leur prix, et mesurez la vitesse réelle de votre moteur.

**Page : https://alaneo974.github.io/calcul-vitesse-llm/**

La page a trois onglets :

- **Vitesse théorique** : le maximum permis par les composants, avec un moteur parfait. Aucune estimation de vitesse réaliste ici.
- **Cartes graphiques et prix** : vitesse selon le prix d’occasion, de 1 à 4 cartes.
- **Vitesse réelle** : la mesure de votre moteur, comparée au maximum théorique.

- 5 modèles, avec toutes leurs quantifications GGUF (de 1 à 16 bits) : Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.8-27B, Mistral 5 Nano, Muse Glimmer 1.5 30B
- 101 cartes PCIe NVIDIA et AMD à refroidissement actif, d’au moins 400 Go/s, multi-GPU et ponts compris
- Prix d’occasion (Leboncoin, eBay) des cartes et de la RAM : un graphique vitesse / prix par quantité de VRAM, de 1 à 4 cartes identiques
- Cartes mères : ports PCIe, second processeur nécessaire ou non, RAM maximale, DDR4 ou DDR5
- Meilleur achat pour gagner en vitesse selon le budget, carte mère, processeurs et RAM compris si les ports manquent
- Répartition des poids entre VRAM, RAM et SSD
- Décodage spéculatif toujours calculé : tête MTP ou DFlash 2 (le plus rapide est utilisé), selon le type de texte
- Comparaison de deux configurations
- Mesures réelles : fichier `mesures.json` ([format](MESURES.md)), import d’un fichier local, et connecteur vers llama.cpp, Ollama ou une API compatible OpenAI
- Détection du PC : un petit programme lit les composants, avec votre accord, et remplit la configuration. Rien n’est envoyé sur internet.
- Vitesse réaliste avec un niveau de confiance, au choix dans le graphique de l’onglet « Cartes graphiques et prix » (elle n’est plus dans l’onglet Vitesse théorique, ni dans les meilleurs achats).

## Principe

Pour chaque composant : `temps = max(octets lus ÷ bande passante, opérations ÷ puissance)`.
Les temps de la VRAM, de la RAM et du SSD s’additionnent, selon les poids rangés dans chacun. Les cartes entre elles, et la carte avec la RAM pour les experts, peuvent travailler en même temps si c’est plus rapide, couche par couche. Le SSD compte pour 80 % de son débit annoncé, d’après des mesures. On ajoute les échanges entre composants.
Un optimiseur linéaire cherche la répartition la plus rapide. C’est un plafond, pas une prévision.

Pour les modèles mesurés, la page donne aussi une vitesse réaliste, dans l’onglet « Cartes graphiques et prix » : la part du maximum atteinte par de vrais moteurs, en 4 bits, poids en VRAM.

| Avec brouillon | Conversation | Code | JSON |
|---|---|---|---|
| Qwen4-35B-A3B | 51 à 64 % | 32 % | 38 % |
| Qwen3.8-27B | 63 % | | 62 % |
| Mistral 5 Nano | 77 % | | |

Sans brouillon : 50 à 85 %. Tous les autres cas (case vide, Qwen3.8-Flash-Next, Muse Glimmer, autres quantifications que 4 bits, RAM ou SSD, processeur seul) sont une estimation, de la plus basse à la plus haute part mesurée : 32 à 77 % avec brouillon, 50 à 85 % sans.

## Vitesse réaliste à partir de mesures

Sans mesure, les valeurs ci-dessus s’appliquent. Avec des mesures (`mesures.json` ou fichier importé), la page prend dans l’ordre : la même configuration, le même modèle sur un autre matériel, un modèle proche, puis la fourchette ci-dessus.

- « mesuré » : même modèle, quantification, cartes, placement, type de texte, contexte à moins d’un facteur 2. « proche d’une mesure » : un de ces points diffère, sur des cartes de la même génération. « estimation » : le reste.
- La part du maximum suit le contexte, est séparée par moteur, et se calcule à brouillon égal. La lecture du prompt a sa propre part.
- `node etude.mjs [fichier]` compare le simple pourcentage à un modèle à quatre termes (mémoire, calcul, fixe, échanges). Ce dernier fait mieux sur dix relevés publics, mais se trompe lourdement sur des mesures d’une autre machine : le pourcentage est gardé.

`mesures.json` est vide en attendant les premières mesures.

## Fichiers

- `index.html`, `app.js` : la page
- `detection.js` : lecture de la configuration détectée ; `detecter.ps1` (Windows), `detecter.sh` (Linux) : les programmes qui lisent les composants
- `engine.js` : le calcul
- `mesures.js` : contrôle des mesures et vitesse réaliste ; `mesures.json`, `MESURES.md`
- `connecteur.js` : mesure d’un moteur local
- `etude.mjs` : l’étude du modèle à quatre termes
- `gpus.js` : les cartes
- `boards.js` : les caractéristiques des cartes mères, leur prix estimé et leurs processeurs
- `prices.js` : les prix d’occasion
- `test.mjs` : les tests (`node test.mjs`)
