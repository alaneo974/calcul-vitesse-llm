# Envoyer ses mesures : le format « mesures-llm », version 1

Un fichier `mesures.json` contient des vitesses réellement mesurées. Le calculateur les compare à son maximum théorique, et s’en sert pour donner la vitesse réaliste du graphique de l’onglet « Cartes graphiques et prix ».

- Le fichier du site est `mesures.json`, à la racine.
- Dans l’onglet **Mes mesures**, « Importer un fichier » lit le vôtre dans le navigateur. Il n’est envoyé nulle part.
- Le même onglet peut mesurer votre moteur (llama.cpp, Ollama ou API compatible OpenAI) et télécharger le fichier.

Pour proposer vos mesures au site, ouvrez une demande (issue) sur le dépôt avec le fichier joint.

## Exemple complet

**Les chiffres de cet exemple sont fictifs.** Ils montrent la forme, rien d’autre.

```json
{
  "format": "mesures-llm",
  "version": 1,
  "genere_le": "2027-01-02",
  "mesures": [
    {
      "id": "exemple-fictif-1",
      "date": "2027-01-02",
      "moteur": { "nom": "moteur sur mesure", "version": "0.0-exemple" },
      "modele": { "famille": "qwen4-35b-a3b", "nom": "Qwen4-35B-A3B", "quant": "UD-Q4_K_M", "bits": 4, "octets": null },
      "materiel": {
        "cartes": [{ "nom": "RX 6800", "nombre": 2, "pcie": [{ "gen": 4, "lignes": 8 }, { "gen": 4, "lignes": null }] }],
        "ram": { "gio": 16, "mts": null, "canaux": null },
        "cpu": "Ryzen 5 7600",
        "ssd": { "go_s": null }
      },
      "placement": "vram",
      "contexte": 8000,
      "usage": "conversation",
      "brouillon": { "methode": "mtp", "proposes_par_passe": 3, "gardes_par_passe": 2.4 },
      "ecriture": { "mediane": 100, "bas": 95, "haut": 104, "essais": 3 },
      "lecture": { "mediane": 900, "bas": 870, "haut": 920, "essais": 3, "jetons": 7800 },
      "parallele": 1,
      "source": "exemple fictif",
      "partage": "parallele",
      "reflexion": false
    }
  ]
}
```

## Les champs

Vitesses en jetons par seconde. Tous les champs sont obligatoires, sauf `partage` et `reflexion`. **Une valeur inconnue vaut `null`** ; un champ inconnu du format fait refuser le fichier.

| Champ | Contenu |
|---|---|
| `id` | texte stable, unique dans le fichier |
| `date`, `genere_le` | `AAAA-MM-JJ` |
| `moteur.nom` | texte. Les mesures de deux noms différents ne sont jamais mélangées |
| `modele.famille` | `qwen3.8-flash-next`, `qwen4-35b-a3b`, `qwen3.8-27b`, `mistral-5-nano`, `muse-glimmer-1.5-30b` |
| `modele.quant` | le nom de la quantification, comme dans la liste de la page (`UD-Q4_K_M`, `GSQ-RCO-IQ3_XXS`…) |
| `modele.bits`, `modele.octets` | `null` permis. `octets` : taille du fichier, à 10 % près |
| `materiel.cartes` | `nom` comme dans la page (`RX 6800`, `RTX 4090`), `nombre`, et `pcie` : un port par carte. `pcie`, un port, `gen` ou `lignes` peuvent valoir `null` |
| `materiel.ram` | `gio`, `mts` (MT/s), `canaux`. Nécessaires tous les trois si des poids sont en RAM |
| `materiel.ssd.go_s` | débit annoncé en Go/s. Nécessaire si des poids sont sur le SSD |
| `placement` | `vram`, `vram+ram` ou `vram+ram+ssd`. La table n-gram ne compte pas : « vram » reste « vram » si elle est ailleurs |
| `contexte` | jetons présents **au milieu de l’écriture**, pas la taille réservée |
| `usage` | `conversation`, `code`, `json` ou `autre` |
| `brouillon.methode` | `aucun`, `mtp`, `dflash2`, `ngramme` (copie du texte) ou `mixte` |
| `brouillon.proposes_par_passe` | jetons proposés par passe du grand modèle, en moyenne |
| `brouillon.gardes_par_passe` | jetons écrits par passe, **jeton du grand modèle compris** : entre 1 et `proposes_par_passe` + 1 |
| `ecriture`, `lecture` | `mediane` obligatoire ; `bas` et `haut` : minimum et maximum observés ; `essais`. `lecture` peut valoir `null` |
| `lecture.jetons` | jetons du prompt lu |
| `parallele` | requêtes en même temps |
| `source` | texte libre |
| `partage` | facultatif : `couches` ou `parallele` |
| `reflexion` | facultatif : `true` ou `false` |

## Ce que le calculateur en fait

Pour chaque mesure, il calcule le maximum de la même configuration **à brouillon égal** : mêmes jetons proposés et gardés. La part atteinte (`mediane` ÷ maximum) mesure le moteur. Le rapport entre ce maximum et celui du meilleur brouillon publié mesure le brouillon. La lecture du prompt a sa propre part.

Une mesure est listée « non comparable », avec la raison, si : modèle, quantification ou carte inconnus ; taille ou bits incohérents ; `parallele` au-dessus de 1 ; RAM ou SSD nécessaires mais non décrits ; brouillon sans compteurs ; le calcul ne place pas les poids comme annoncé ; vitesse au-dessus du maximum.

Valeurs supposées quand elles manquent (elles comptent très peu pour le maximum) : PCIe 4.0 x8, processeur 8 cœurs AVX2 à 5 GHz. La VRAM réservée est de 0,5 Go par carte, la RAM réservée au système de 4 Go.

## Limites connues du format

- **Pont entre cartes** (NVLink, Infinity Fabric) : non décrit. Les mesures sont calculées sans pont. Champ proposé : `materiel.pont` (`true`, `false` ou `null`).
- **Brouillon mixte** : la part copiée et la part du modèle de brouillon ne sont pas séparées. Le calcul compte la tête MTP (ou DFlash 2) pour tous les jetons proposés, donc son maximum est un peu bas et la part du moteur un peu haute. Champ proposé : `brouillon.copies_par_passe`.
- `partage` et `reflexion` sont affichés, mais ne changent pas le calcul.
