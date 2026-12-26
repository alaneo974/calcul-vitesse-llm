# Vitesse maximale théorique d’un LLM

Calculateur web : il donne la vitesse de génération maximale d’un modèle selon la configuration du PC. Le moteur est supposé parfait, seuls les composants limitent.

**Page : https://alaneo974.github.io/calcul-vitesse-llm/**

- 4 modèles en 3 et 4 bits : Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.8-27B, Mistral 5 Nano
- 259 cartes NVIDIA et AMD à refroidissement actif, multi-GPU et ponts compris
- Répartition des poids entre VRAM, RAM et SSD
- Décodage spéculatif en option : tête MTP, DFlash 2 ou les deux (le plus rapide est utilisé), selon le type de texte
- Comparaison de deux configurations

## Principe

Pour chaque composant : `temps = max(octets lus ÷ bande passante, opérations ÷ puissance)`.
Les temps de la VRAM, de la RAM et du SSD s’additionnent, selon les poids rangés dans chacun. Les cartes entre elles, et la carte avec la RAM pour les experts, peuvent travailler en même temps si c’est plus rapide. On ajoute les échanges entre composants.
Un optimiseur linéaire cherche la répartition la plus rapide. C’est un plafond, pas une prévision.

## Fichiers

- `index.html`, `app.js` : la page
- `engine.js` : le calcul
- `gpus.js` : les cartes
- `test.mjs` : les tests (`node test.mjs`)
