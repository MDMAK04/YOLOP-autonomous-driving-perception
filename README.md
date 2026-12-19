# YOLOP — Perception multitâche pour la conduite autonome

**Étude, reproduction expérimentale et intégration d'un module d'attention CBAM**

Projet Smart Car · Master Machine Learning Avancé et Intelligence Multimédia (MLAIM-IM)  
Université Sidi Mohamed Ben Abdellah — Faculté des Sciences Dhar El Mahraz, Fès

**Réalisé par :** EL-MAKHLOUFY Salah Eddine et EL-MAKHLOUFI Mohammed  
**Encadré par :** Prof. Afaf Bouhoute

## 1. Présentation du projet

YOLOP (You Only Look Once for Panoptic Driving Perception) réalise simultanément trois tâches à partir d'une image :

- détection des véhicules ;
- segmentation de la zone roulable ;
- segmentation des lignes de voie.

L'architecture utilise un encodeur partagé (CSPDarknet, SPP et FPN), suivi d'un décodeur de détection avec PAN et de deux décodeurs de segmentation. Notre travail consiste à étudier cette architecture, à reproduire ses performances à partir du checkpoint officiel et à évaluer l'ajout d'un mécanisme d'attention CBAM.

![Comparaison qualitative des prédictions et attention spatiale](results/qualitative_comparison.png)

## 2. Notre contribution : YOLOP-CBAM

Nous intégrons CBAM (Convolutional Block Attention Module) au niveau de la concaténation finale du FPN (couche 16), dont la sortie de taille 256 × 48 × 80 alimente les trois branches. Les connexions latérales originales du PAN restent inchangées.

CBAM réalise deux opérations successives :

1. **Channel Attention** : moyenne et maximum sur les dimensions spatiales, MLP partagé (256 → 16 → 256), puis sigmoïde ; les canaux sont repondérés.
2. **Spatial Attention** : moyenne et maximum sur les canaux, concaténation, convolution 7 × 7 et sigmoïde ; les positions spatiales sont repondérées.

Pour préserver les caractéristiques préentraînées, nous utilisons une combinaison résiduelle :

`F_out = F + α × (CBAM(F) − F)`

Le coefficient α est fixé pendant le fine-tuning : 0,1 pour A2 et 0,2 pour B2. Le module ajoute **8 290 paramètres**, soit environ **0,104 %** du modèle original.

## 3. Données et protocole expérimental

Le dataset [BDD100K](https://bdd-data.berkeley.edu/) comprend 100 000 images (70 000 Train, 10 000 Val, 20 000 Test). Nos expériences de fine-tuning utilisent un sous-ensemble identique de **10 000 images Train** et 512 images de Val pour la sélection du checkpoint (Dev). L'évaluation finale utilise les 10 000 images du split Val officiel.

| Configuration | A1 | A2 | B1 | B2 |
|---|---|---|---|---|
| Architecture | YOLOP | YOLOP + CBAM | YOLOP | YOLOP + CBAM |
| Initialisation | Checkpoint officiel | Checkpoint officiel + CBAM | Checkpoint officiel | Checkpoint officiel + CBAM |
| Images Train | 10 000 | 10 000 | 10 000 | 10 000 |
| Epochs | 20 | 20 | 10 | 10 |
| Backbone et SPP | Gelés | Gelés | Gelés | Gelés |
| FPN | Gelé | Gelé | Dégelé (couches 10–15) | Dégelé (couches 10–15) |
| Décodeurs | Entraînés | Entraînés | Entraînés | Entraînés |
| α | — | 0,1 | — | 0,2 |

Environnement : Kaggle, 2 GPU Tesla T4, PyTorch DDP, AMP, Adam, seed 42, batch global 4 (2 par GPU), batch d'évaluation 16. LR des décodeurs et de CBAM : 10⁻⁴ ; LR du FPN dégelé : 10⁻⁵ ; statistiques BatchNorm gelées. Les quatre entraînements sont initialisés indépendamment à partir des poids officiels ; il ne s'agit pas d'un entraînement depuis des poids aléatoires.

Le meilleur checkpoint de chaque expérience est choisi sur Dev à partir de la moyenne non pondérée de mAP@0.5, mIoU de la zone roulable et IoU des lignes. Ce score agrégé est propre à notre protocole et n'est pas une métrique officielle de l'article.

## 4. Résultats expérimentaux

La reproduction du checkpoint officiel (A0, présentée dans les diapositives) est distincte des expériences de fine-tuning ci-dessous. Les tableaux suivants sont calculés directement à partir des sorties d'évaluation enregistrées dans le notebook, sur le même split Val de 10 000 images.

### Comparaison principale — 20 epochs, encodeur gelé

| Métrique | A1 | A2 | Écart (A2 − A1) |
|---|---:|---:|---:|
| Recall détection (%) | 89.2859 | 89.2831 | -0.0028 pt |
| mAP@0.5 (%) | 76.9191 | 76.9194 | +0.0002 pt |
| mAP@0.5:0.95 (%) | 44.4518 | 44.4378 | -0.0140 pt |
| mIoU zone roulable (%) | 91.4641 | 91.4659 | +0.0017 pt |
| Recall lignes (%) | 69.5376 | 69.5317 | -0.0060 pt |
| IoU lignes (%) | 26.3938 | 26.4007 | +0.0069 pt |
| mIoU lignes (%) | 62.3852 | 62.3890 | +0.0038 pt |
| Score agrégé (%) | 64.9257 | 64.9286 | +0.0029 pt |
| FPS | 68.39 | 66.05 | -2.34 |
| Latence inférence + NMS (ms/image) | 14.62 | 15.14 | +0.52 |
| Paramètres | 7 940 846 | 7 949 136 | +8 290 |

Les meilleurs checkpoints A1 et A2 correspondent tous deux à l'epoch 19.

![Courbes d'apprentissage A1 et A2](results/fpn_training_curves.png)

### Expérience complémentaire — 10 epochs, FPN dégelé

| Métrique | B1 | B2 | Écart (B2 − B1) |
|---|---:|---:|---:|
| Recall détection (%) | 89.2822 | 89.2554 | -0.0268 pt |
| mAP@0.5 (%) | 76.8193 | 76.8107 | -0.0087 pt |
| mAP@0.5:0.95 (%) | 44.3437 | 44.3561 | +0.0125 pt |
| mIoU zone roulable (%) | 91.4390 | 91.4358 | -0.0032 pt |
| Recall lignes (%) | 69.4607 | 69.4480 | -0.0127 pt |
| IoU lignes (%) | 26.3196 | 26.3502 | +0.0306 pt |
| mIoU lignes (%) | 62.3459 | 62.3627 | +0.0167 pt |
| Score agrégé (%) | 64.8593 | 64.8656 | +0.0063 pt |
| FPS | 67.66 | 66.14 | -1.51 |
| Latence inférence + NMS (ms/image) | 14.78 | 15.12 | +0.34 |
| Paramètres | 7 940 846 | 7 949 136 | +8 290 |

B2 améliore très légèrement l'IoU des lignes par rapport à B1 (+0,0306 point) et le mAP@0.5:0.95 (+0,0125 point), tandis que d'autres métriques diminuent. La comparaison B2 − B1 isole l'ajout de CBAM dans ce protocole. Une comparaison directe A2/B2 mélange les effets du dégel du FPN, d'α et de la durée du fine-tuning.

Les FPS correspondent à l'inverse de la latence par image (inférence + NMS, évaluation sur un GPU). Ils dépendent du matériel, du batch et de l'implémentation ; ils ne sont pas directement comparables à ceux rapportés dans l'article.

### Analyse et limites

Les performances de YOLOP et YOLOP-CBAM sont globalement similaires. Les faibles variations observées ne démontrent pas une amélioration robuste. La contribution consiste en l'intégration architecturale, le fine-tuning contrôlé et l'analyse comparative de l'attention, avec un faible surcoût en paramètres.

Limites : sous-ensemble de 10 000 images Train, un seul seed, budget d'entraînement limité et évaluation finale incluant les 512 images Dev. L'évaluation complémentaire hors Dev n'a pas été exécutée dans ce notebook. Une évaluation indépendante, plusieurs seeds et un fine-tuning plus étendu constituent des perspectives ; des gains ne sont pas garantis.

## 5. Structure des livrables

| Fichier ou dossier | Contenu |
|---|---|
| [YOLOP_Presentation.pptx](YOLOP_Presentation.pptx) | Présentation PowerPoint finale |
| [YOLOP.ipynb](YOLOP.ipynb) | Notebook Kaggle avec code, sorties et résultats |
| [lib/models/cbam_fpn.py](lib/models/cbam_fpn.py) | Implémentation de CBAM et intégration résiduelle à la sortie du FPN |
| [tools/train_cbam_fpn.py](tools/train_cbam_fpn.py), [tools/train_fpn_unfreeze.py](tools/train_fpn_unfreeze.py) | Scripts de fine-tuning pour les expériences A et B |
| [tools/eval_cbam_fpn.py](tools/eval_cbam_fpn.py), [tools/visualize_cbam_fpn.py](tools/visualize_cbam_fpn.py), [tools/test_cbam_fpn.py](tools/test_cbam_fpn.py), [tools/cbam_common.py](tools/cbam_common.py) | Évaluation, visualisation, test technique et fonctions communes |
| [results/](results/) | Métriques d'évaluation et figures exportées des sorties du notebook |
| `lib/`, `tools/`, `weights/` | Code YOLOP de base déjà présent dans le dépôt |
| [LICENSE](LICENSE) | Licence du dépôt original |

Les nouveaux scripts sont ajoutés dans les dossiers `lib/models/` et `tools/` sans remplacer les fichiers YOLOP existants. Le notebook est la procédure de reproduction de référence : il prépare une copie du code officiel et applique les adaptations nécessaires aux versions de PyTorch et NumPy de Kaggle.

## 6. Reproduire les expériences sur Kaggle

1. Télécharger [YOLOP.ipynb](YOLOP.ipynb) et l'importer dans un nouveau notebook Kaggle.
2. Activer **Internet** et l'accélérateur **GPU T4 × 2**. Prévoir suffisamment d'espace pour les archives BDD100K et les checkpoints.
3. Exécuter les sections 1 à 12 dans l'ordre (récupération du code et des données, compatibilité, splits, poids officiels, test technique).
4. Reproduire A1 puis A2 par blocs de cinq epochs. Avant le passage à A2, contrôler que le ZIP de reprise A1 est bien sauvegardé ; la cellule de confirmation doit être mise à `True` uniquement après vérification.
5. Exécuter les sections d'analyse et d'évaluation. Les résultats A1/A2 sont archivés dans `YOLOP_CBAM_FINAL.zip`. L'évaluation A0 a été effectuée séparément ; elle n'est pas relancée dans le notebook livré.
6. Pour reproduire B1/B2, utiliser la dernière partie du notebook dans une nouvelle session, avec `YOLOP_CBAM_FINAL.zip` ajouté en Input. Les cellules de restauration et de préparation du dataset précèdent le fine-tuning FPN. L'archive finale B contient les résultats et les checkpoints disponibles.

Le commit YOLOP utilisé pendant les expériences est `8d8f68df318c71f01d6f813c024df646c7d1978f`. Pour une réplication stricte sur une session neuve, renseigner ce commit dans la cellule de clonage si la branche officielle a évolué. Le notebook vérifie l'empreinte SHA-256 des poids officiels et conserve les splits, paramètres et historiques dans ses archives de reprise.

**Important :** les données BDD100K et les archives volumineuses de poids entraînés ne sont pas incluses dans cette livraison GitHub. Le notebook télécharge les ressources nécessaires et permet de régénérer les checkpoints. Si une session est interrompue, sauvegarder le ZIP de reprise hors de `/kaggle/working` avant de fermer la session.

Les résultats bruts sont consultables dans [metrics.csv](results/metrics.csv) ; les métriques de qualité y sont exprimées entre 0 et 1. Les tableaux ci-dessus les convertissent en pourcentage.

## 7. Références

- Wu et al., *YOLOP: You Only Look Once for Panoptic Driving Perception*, [article](https://arxiv.org/abs/2108.11250) · [code original](https://github.com/hustvl/YOLOP).
- Woo et al., *CBAM: Convolutional Block Attention Module*, ECCV 2018, [article](https://arxiv.org/abs/1807.06521).
- Yu et al., *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*, CVPR 2020, [article](https://arxiv.org/abs/1805.04687) · [dataset](https://bdd-data.berkeley.edu/).

Ce dépôt est une adaptation académique de YOLOP. Le crédit de l'architecture et du code originaux revient à leurs auteurs respectifs.
