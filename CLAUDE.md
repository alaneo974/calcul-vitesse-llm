# Règles du projet

- **Jamais de carte graphique sous 400 Go/s de bande passante** (par puce) dans `gpus.js`. `test.mjs` le vérifie.
- Seulement des cartes PCIe NVIDIA ou AMD à refroidissement actif.
- `prices.js` : uniquement des prix d'occasion relevés (Leboncoin, eBay). Une carte sans prix trouvé reste sans prix, on n'estime pas.
- Après une modification : `node test.mjs`, et augmenter le `?v=` du fichier modifié dans `index.html`.
