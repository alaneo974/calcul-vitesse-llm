# Règles du projet

- **Jamais de carte graphique sous 400 Go/s de bande passante** (par puce) dans `gpus.js`. `test.mjs` le vérifie.
- Seulement des cartes PCIe NVIDIA ou AMD à refroidissement actif.
- `prices.js` : uniquement des prix d'occasion relevés (Leboncoin, eBay). Une carte sans prix trouvé reste sans prix, on n'estime pas. Seule exception, demandée par l'utilisateur : le prix des cartes mères est une estimation (`boards.js`).
- Cartes mères : des caractéristiques à cocher, jamais de noms de modèles dans la page.
- Ponts : ne proposer que ceux qu'on trouve d'occasion en France, et signaler qu'ils sont rares.
- Après une modification : `node test.mjs`, et augmenter le `?v=` du fichier modifié dans `index.html`.
