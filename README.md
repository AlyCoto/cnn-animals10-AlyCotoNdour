# CNN Animals-10 — CNN entraîné de zéro vs transfert d’apprentissage

**Auteur : Aly Coto Ndour**  
**Niveau : Master 1 — Intelligence Artificielle & Big Data**  
**Environnement prévu : Google Colab avec Google Drive**

## 1. Objectif du projet

Ce projet compare deux approches de classification d’images sur le jeu de données Animals-10 :

- un réseau de neurones convolutif (CNN) construit et entraîné entièrement de zéro ;
- un modèle ResNet-18 utilisant des poids préentraînés sur ImageNet-1K, avec sa base convolutive gelée et une nouvelle tête de classification à dix classes.

Pour chaque famille, deux optimiseurs sont comparés : SGD et Adam. Le F1-score macro sur la validation sert à sélectionner une configuration par famille. Les deux configurations retenues sont ensuite évaluées sur le jeu de test, qui n’intervient pas dans le choix des hyperparamètres.

> **Important :** les résultats chiffrés ne sont volontairement pas renseignés dans ce README. Ils doivent être ajoutés après l’exécution complète du notebook. Aucune performance n’est supposée ou inventée.

## 2. Source et organisation du dataset

- **Corpus :** Animals-10.
- **Source :** [Kaggle — Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10).
- **Identifiant KaggleHub utilisé dans le notebook :** `alessiocorrado99/animals10`.
- **Téléchargement :** effectué dans le notebook avec `kagglehub`.
- **Dossier d’images attendu :** `raw-img/`, contenant les dix sous-dossiers de classes.

Le notebook recherche `raw-img` dans les emplacements configurés dans la cellule de préparation du dataset. Pour une organisation simple dans Google Drive, placez le dossier de données ici :

```text
Mon Drive/
└── cnn-animals10-AlyCotoNdour/
    └── dataset/
        └── raw-img/
            ├── cane/
            ├── cavallo/
            ├── elefante/
            └── ... (les dix classes)
```

Le dataset lui-même n’est pas inclus dans ce dépôt GitHub afin de ne pas versionner un grand volume d’images. La date effective du téléchargement et les informations observées sont à vérifier dans `artifacts/metadata.json` après exécution.

## 3. Environnement logiciel et matériel

Le notebook est conçu pour Google Colab. Il affiche au démarrage les versions réellement utilisées de Python, PyTorch et Torchvision ainsi que le périphérique détecté (CPU ou GPU).

Dépendances principales :
- Python 3.10 ou version compatible avec la version de PyTorch installée ;
- PyTorch et Torchvision ;
- NumPy, Pandas, Matplotlib et Pillow ;
- scikit-learn ;
- kagglehub ;
- Jupyter / Google Colab.

Les versions exactes doivent être relevées dans la sortie de la cellule d’environnement et dans `results/tables/run_information.json`. Les versions des bibliothèques évoluent ; `requirements.txt` liste donc les dépendances directes sans imposer des versions qui pourraient ne pas correspondre à l’environnement Colab utilisé lors de l’exécution.

## 4. Installation et lancement

### Dans Google Colab

1. Ouvrir `notebook.ipynb` dans Google Colab.
2. Activer un accélérateur GPU si disponible : **Exécution → Modifier le type d’exécution → GPU**.
3. Exécuter les cellules dans l’ordre, depuis le début.
4. Autoriser le montage de Google Drive lorsque Colab le demande.
5. Vérifier que `raw-img` est présent dans l’un des chemins recherchés par la cellule de préparation des données.
6. Si KaggleHub demande une authentification, configurer les identifiants Kaggle dans l’environnement Colab de manière privée. Ne jamais ajouter `kaggle.json` au dépôt.
7. Laisser les quatre expériences s’exécuter jusqu’à leur terme.

Le notebook crée automatiquement les répertoires de sortie et les fichiers de résultats dans `cnn-animals10-AlyCotoNdour/` sur Google Drive. Les checkpoints `.pth` sont conservés dans un dossier local `checkpoints/` et ne doivent pas être envoyés sur GitHub.

## 5. Protocole expérimental

- **Nombre de classes :** 10.
- **Taille des images :** 224 × 224 pixels.
- **Batch size :** 32.
- **Graine aléatoire :** 42.
- **Découpage :** 70 % entraînement, 15 % validation et 15 % test, avec stratification.
- **Époques maximales :** 12.
- **Early stopping :** patience de 4 époques sans amélioration du F1 macro de validation.
- **Régularisation :** weight decay de `1e-4`.
- **Normalisation :** moyenne `(0.485, 0.456, 0.406)` et écart-type `(0.229, 0.224, 0.225)`.
- **Sélection :** meilleur F1 macro de validation.
- **Test final :** une évaluation des deux modèles retenus sur les mêmes images de test.

Les transformations d’augmentation sont appliquées aux images d’entraînement uniquement. La validation et le test utilisent des transformations déterministes. Les indices des partitions et la correspondance des classes sont exportés dans `artifacts/`.

## 6. Modèles comparés

### CNN entraîné de zéro

Le CNN personnalisé comprend quatre blocs convolutifs avec convolution, Batch Normalization, activation ReLU et MaxPooling. Une couche Dropout précède la classification finale. Tous les poids sont initialisés sans poids préentraînés.

### Transfert d’apprentissage — ResNet-18

Le modèle utilise `ResNet18_Weights.DEFAULT` de Torchvision, correspondant aux poids préentraînés ImageNet-1K. La base convolutive est gelée ; seule la nouvelle tête de classification à dix sorties est entraînée. Les couches BatchNorm de la base gelée sont maintenues en mode évaluation.

## 7. Les quatre expériences

| Identifiant | Architecture | Optimiseur | Learning rate |
|---|---|---|---:|
| A1_CNN_SGD | CNN de zéro | SGD (momentum = 0,9) | 0,01 |
| A2_CNN_Adam | CNN de zéro | Adam | 0,001 |
| B1_ResNet18_SGD | ResNet-18 préentraîné, base gelée | SGD (momentum = 0,9) | 0,01 |
| B2_ResNet18_Adam | ResNet-18 préentraîné, base gelée | Adam | 0,001 |

Les quatre expériences sont lancées avec la même graine et les mêmes partitions. Le notebook enregistre pour chacune l’historique des métriques, le meilleur checkpoint et le meilleur F1 macro de validation.

## 8. Sélection, test final et analyse

La sélection est effectuée séparément dans chaque famille :
1. comparer les deux optimiseurs CNN sur le F1 macro de validation ;
2. retenir le meilleur CNN ;
3. comparer les deux optimiseurs ResNet-18 sur le F1 macro de validation ;
4. retenir le meilleur ResNet-18 ;
5. recharger les meilleurs checkpoints et évaluer les deux modèles retenus sur le test.

Le notebook produit ensuite les métriques globales, les rapports par classe et les matrices de confusion. Il affiche également des exemples d’images mal classées. Au moins cinq erreurs doivent être observées et commentées à partir des images réellement affichées.

Après exécution, compléter ici l’analyse personnelle : convergence, comparaison SGD/Adam, écart entre validation et test, classes les plus difficiles et limites observées. Utiliser exclusivement les valeurs réellement enregistrées dans les fichiers CSV.

## 9. Fichiers générés

```text
cnn-animals10-AlyCotoNdour/
├── notebook.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── artifacts/
│   ├── split.csv
│   ├── class_to_idx.json
│   ├── metadata.json
│   └── exclusions.csv
└── results/
    ├── histories/
    │   ├── A1_CNN_SGD_history.csv
    │   ├── A2_CNN_Adam_history.csv
    │   ├── B1_ResNet18_SGD_history.csv
    │   └── B2_ResNet18_Adam_history.csv
    ├── tables/
    │   ├── comparison_four_experiments.csv
    │   ├── final_test_metrics.csv
    │   └── run_information.json
    └── figures/
        ├── courbes d’apprentissage PNG
        └── matrices de confusion PNG
```

Les fichiers de résultats listés ci-dessus sont produits par l’exécution du notebook. Dans l’archive initiale, les répertoires sont préparés mais les résultats ne sont pas préremplis, car ils doivent provenir d’un entraînement réellement exécuté.

## 10. Limites et améliorations possibles

- Le temps d’entraînement dépend fortement de la disponibilité et du modèle de GPU dans Colab.
- Les résultats peuvent varier légèrement selon le matériel et les versions des bibliothèques, malgré la fixation des graines.
- Le transfert utilise une base ResNet-18 gelée ; un fine-tuning partiel ou complet pourrait être étudié en complément.
- Les hyperparamètres comparés sont limités aux valeurs indiquées dans le tableau.
- Une analyse plus poussée des erreurs et des classes visuellement proches pourrait améliorer l’interprétation.

## 11. Vérification avant dépôt

- [ ] Le notebook a été exécuté du début à la fin sans erreur.
- [ ] Les quatre expériences ont terminé et leurs quatre historiques CSV sont présents.
- [ ] `split.csv`, `class_to_idx.json` et `metadata.json` ont été générés.
- [ ] Les tableaux de comparaison et de test final sont présents.
- [ ] Les courbes d’apprentissage et les matrices de confusion sont exportées en PNG.
- [ ] Les deux modèles retenus ont été évalués sur le même jeu de test.
- [ ] Au moins cinq erreurs de classification ont été observées et commentées.
- [ ] L’analyse et la conclusion utilisent les résultats réels.
- [ ] Aucun dataset, fichier `kaggle.json`, checkpoint `.pt` / `.pth`, dossier `checkpoints/` ou cache n’est envoyé sur GitHub.

