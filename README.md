# Un modèle tabulaire de fondation sans entraînement (TabICL, équivalent ouvert de TabPFN-4) bat-il XGBoost sur des tables de crédit, y compris avec découpage temporel ?

> **En bref.** TabICL égale XGBoost réglé sans le dépasser, et reste dans la marge en découpage temporel. Il est moins bien calibré et bien plus lent à servir. Rien n'est établi sur TabPFN-4. ROC-AUC (table temporelle) : 0,698 [0,691 ; 0,704] pour TabICL (apprentissage dans le contexte), contre 0,701 [0,694 ; 0,707] pour XGBoost réglé (30000 exemples de test, échelle complète).

## Sommaire

1. [La question](#la-question)
2. [Le protocole](#le-protocole)
3. [Les résultats](#les-résultats)
4. [Ce qu'il faut retenir](#ce-quil-faut-retenir)
5. [Rejouer l'expérience](#rejouer-lexpérience)
6. [Contenu du dépôt](#contenu-du-dépôt)
7. [Références](#références)
8. [Glossaire](#glossaire)

## La question

L'expérience pose une question simple : un modèle pré-entraîné capable de prédire sans apprendre sur la table (TabICL, un équivalent ouvert de TabPFN-4) classe-t-il les risques de défaut de crédit aussi bien que XGBoost, la référence habituelle, une fois celui-ci bien réglé ? TabICL lit les exemples étiquetés « en contexte » et prédit en une seule passe, sans entraînement ni réglage. On compare les deux sur deux tables publiques : l'une découpée au hasard, l'autre découpée dans le temps (on prédit la période la plus récente, comme en production). Les résultats disent si TabICL gagne nettement en découpage aléatoire, s'il reste à moins de 0,01 d'AUC en découpage temporel, et si ses probabilités sont aussi fiables. Ils ne disent rien de TabPFN-4 lui-même.

**Hypothèse testée.** Sur des tables de crédit de 50 000 lignes d'apprentissage ou plus, TabICL obtient un ROC-AUC supérieur d'au moins 0,01 à XGBoost réglé en découpage IID, et un écart de ≥ -0,01 en découpage temporel, avec une calibration (ECE) comparable ; l'équivalent ouvert n'est pas TabPFN-4 lui-même (API fermée), donc le résultat n'établit rien sur ce dernier.

| | Référence | Nouvelle approche |
|---|---|---|
| **Approche** | XGBoost réglé | TabICL (modèle tabulaire de fondation, apprentissage dans le contexte) |
| **Principe** | Arbres de gradient boosting avec recherche d'hyperparamètres légère sur un pli de validation. | Modèle pré-entraîné qui prédit en lisant les lignes d'apprentissage en contexte, sans mise à jour de poids. |
| **Mise en œuvre** | xgboost.XGBClassifier (API scikit-learn), hist, early stopping sur validation, recherche aléatoire de 12 configurations (profondeur, learning rate, subsample, colsample, min_child_weight), catégorielles encodées en ordinal, scale_pos_weight non utilisé. | paquet PyPI tabicl (dépôt soda-inria/tabicl), TabICLClassifier avec le checkpoint par défaut téléchargé depuis le dépôt jingang/TabICL-clf ; n_estimators=4, device cuda si disponible ; lecture de la fiche pour la version du checkpoint. |
| **Modèles** | — | [`jingang/TabICL-clf`](https://huggingface.co/jingang/TabICL-clf) |

## Le protocole

```mermaid
flowchart LR
    D["Jeu public<br/>TabArena/BeyondArena"] --> S["Même découpage<br/>30000 exemples de test"]
    S --> R["Référence<br/>XGBoost réglé"]
    S --> N["Nouvelle approche<br/>TabICL modèle tabulaire de fondation, apprentissage dans le…"]
    R --> M["Mêmes métriques<br/>ROC-AUC table temporelle, Average precision, ECE 15 intervalles, Scor…"]
    N --> M
    M --> C["Comparaison<br/>intervalles de confiance à 95 %"]
```

- **Données** : [`TabArena/BeyondArena`](https://huggingface.co/datasets/TabArena/BeyondArena) (configuration `give_me_some_credit`), évaluation sur le découpage `train` (30000 exemples). Scoring de crédit de particuliers avec défaut rare, un cas IID (give_me_some_credit) et un cas temporel (lending_club, 1,06 M lignes), proches des tables de scoring en services financiers.
- **Écarts avec des données réelles** : Données américaines anciennes, anglais, variables différentes ; licence « droits des auteurs d'origine » à contrôler table par table ; les plis officiels de BeyondArena ne sont pas reproduits (découpage maison dans l'unique split train).
- **Déroulé** : On utilise deux tables du banc BeyondArena, lues chacune dans son unique split train. give_me_some_credit est découpée au hasard de façon stratifiée (60 000 lignes d'apprentissage, 15 000 de validation, 30 000 de test à l'échelle complète). lending_club est découpée dans le temps sur issue_d : 100 000 lignes d'apprentissage, 20 000 de validation, puis les 30 000 lignes les plus récentes en test ; les variables postérieures à l'octroi sont exclues. XGBoost (hist) est réglé par une recherche aléatoire de 12 configurations, avec arrêt précoce sur la validation. TabICL (n_estimators=4, poids épinglés) reçoit en contexte les mêmes lignes d'apprentissage (50 000 au plus), avec imputation médiane apprise sur ce contexte. On mesure sur les mêmes lignes de test le ROC-AUC (métrique principale), l'average precision, l'ECE à 15 intervalles, le score de Brier, le temps et la latence. Les intervalles sont obtenus par bootstrap (500 tirages), et l'écart d'AUC par un bootstrap apparié.
- **Deux échelles, un seul code** : l'échelle réduite (500 exemples, CPU, 3 min) valide la mécanique ; l'échelle complète (GPU T4 (Google Colab), 28 min) donne les résultats.

![Taux d'événement par sous-ensemble](figures/event_rates.png)

*Taux d'événement par sous-ensemble (gauche) et par mois sur la table temporelle (droite). Un écart entre apprentissage et test signale une dérive que le découpage temporel met à l'épreuve.*

**Les métriques**

| Métrique | Ce qu'elle mesure | Meilleur si |
|---|---|---|
| ROC-AUC (table temporelle) ★ | Probabilité qu'un défaut tiré au hasard reçoive un score plus élevé qu'un non-défaut, sur la période de test la plus récente (0,5 = hasard). | plus haut |
| Average precision | Aire sous la courbe précision-rappel, qui montre si les événements rares sont bien repérés en tête du classement. | plus haut |
| ECE (15 intervalles) | Écart moyen entre la probabilité annoncée et la fréquence réellement observée. | plus bas |
| Score de Brier | Erreur quadratique moyenne des probabilités prédites par rapport aux issues 0/1. | plus bas |
| Temps total (s) | Durée de la recherche d'hyperparamètres et de la prédiction (XGBoost), ou de la mise en contexte et de la prédiction (TabICL), sur la table principale. | plus bas |
| ROC-AUC (table IID) | ROC-AUC sur la table découpée au hasard ; vaut None sur les données internes. | plus haut |
| ECE (table IID) | Erreur de calibration sur la table découpée au hasard ; vaut None sur les données internes. | plus bas |

★ métrique principale : c'est elle qui tranche la question.

## Les résultats

| Approche | ROC-AUC (table temporelle) ★ ↑ | Average precision ↑ | ECE (15 intervalles) ↓ | Score de Brier ↓ | Temps total (s) ↓ | ROC-AUC (table IID) ↑ | ECE (table IID) ↓ | Latence médiane (ms) ↓ |
|---|---|---|---|---|---|---|---|---|
| XGBoost réglé (référence) | **0,701 [0,694 ; 0,707]** | **0,423 [0,411 ; 0,434]** | **0,0157 [0,0126 ; 0,0205]** | **0,169 [0,166 ; 0,171]** | **33,8** | 0,871 [0,864 ; 0,879] | **0,00418 [0,00323 ; 0,00731]** | 4,43 |
| TabICL (apprentissage dans le contexte) (nouvelle approche) | 0,698 [0,691 ; 0,704] | 0,421 [0,409 ; 0,432] | 0,0283 [0,0247 ; 0,0334] | 0,17 [0,167 ; 0,172] | 105 | **0,872 [0,864 ; 0,88]** | 0,0102 [0,00829 ; 0,013] | 4,1e+04 |

★ métrique principale · ↑ plus haut = meilleur · ↓ plus bas = meilleur · entre crochets : intervalle de confiance à 95 % (bootstrap) · en gras : la meilleure valeur.

![Valeur de chaque métrique par approche](figures/comparison.png)

*Valeur de chaque métrique par approche (★ : métrique principale, à maximiser) ; les barres d'erreur donnent l'intervalle de confiance à 95 % sur 30000 exemples de test.*

![Diagramme de fiabilité sur le test](figures/reliability.png)

*Diagramme de fiabilité sur le test : chaque point est un groupe de lignes de même niveau de score. Plus la courbe colle à la diagonale, plus les probabilités sont fiables telles quelles.*

![ROC-AUC des deux approches dans chaque cinquième chronologique du test](figures/auc_by_period.png)

*ROC-AUC des deux approches dans chaque cinquième chronologique du test : un écart qui varie d'une tranche à l'autre indique une sensibilité différente à la dérive.*

**Lecture** (confiance moyenne). À l'échelle complète (phase publique, GPU T4), TabICL est à parité avec XGBoost réglé sur la table IID : AUC 0,872 contre 0,871, écart +0,001 [−0,0007 ; +0,0024], donc aucun gain de 0,01. Sur la table temporelle, il reste dans la marge de non-infériorité (écart −0,003 [−0,006 ; −0,001]), mais légèrement en dessous. Ses probabilités sont moins bien calibrées (ECE 0,028 contre 0,016 en temporel) et il coûte environ 41 s par lot de 100 lignes contre 4 ms. Le contexte de TabICL est plafonné à la moitié des lignes d'apprentissage en temporel, avec une seule graine. L'échelle réduite donnait TabICL devant en temporel (bruit d'un échantillon de 500 lignes), tendance renversée à l'échelle complète. Ces résultats portent sur TabICL, pas sur TabPFN-4, et ne se comparent pas aux scores Elo de la source.

## Ce qu'il faut retenir

**Réserves**

- Les probabilités de TabICL sont nettement moins bien calibrées que celles de XGBoost, même si l'étiquette « comparable » dit le contraire. Il faut les recalibrer avant de fixer un seuil ou une provision.
- TabICL a vu au plus la moitié des lignes d'apprentissage de XGBoost sur la table temporelle. Le léger retard mesuré peut venir en partie de ce plafond, pas seulement du modèle.

**Limites**

- TabICL n'est qu'un équivalent ouvert : les résultats ne disent rien de TabPFN-4, dont l'API et l'architecture ne sont pas accessibles.
- La révision épinglée de jingang/TabICL-clf ne contient aucun fichier de poids que tabicl 2.x accepte. Les poids viennent donc de la révision actuelle de jingang/TabICL, tracée dans les notes.
- Les plis officiels de BeyondArena ne sont pas reproduits. Les tables sont anciennes et américaines, et leurs variables diffèrent de celles d'un environnement cible.
- À l'échelle réduite, avec 500 lignes de test et peu d'événements, les intervalles sont larges et les verdicts souvent non concluants.
- Le contexte de TabICL est plafonné à 50 000 lignes, et ses manquants sont imputés par la médiane, alors que XGBoost les gère nativement.

**Pistes d'amélioration**

- TabICL égale XGBoost en IID et reste dans la marge en temporel, avec un retard faible mais réel. Aucun gain d'AUC n'est démontré.
- Les intervalles sous-estiment l'incertitude totale. Des écarts de l'ordre de 0,003 d'AUC sont à la limite de ce que ce protocole distingue.
- L'ordre de grandeur est solide : TabICL met plusieurs dizaines de secondes par lot de 100 lignes, XGBoost quelques millisecondes. Le p95 chiffré ne repose que sur 3 mesures.
- Ces exemples de désaccords illustrent des profils, ils ne prouvent pas que TabICL se trompe moins.
- Le traitement des catégories et des manquants peut avoir légèrement défavorisé TabICL.

## Rejouer l'expérience

```mermaid
flowchart LR
    A["1. Jeu public<br/>se faire une conviction"] --> B["2. Vos données<br/>même protocole, même code"]
    B --> C["3. Décision<br/>sur vos métriques métier"]
```

### Sur le jeu public

```bash
pip install -r requirements.txt
jupyter lab experiment.ipynb
```

Dans la cellule de paramètres : `PHASE = "public"`, puis `SCALE = "reduced"` (quelques minutes sur CPU, pour vérifier) ou `SCALE = "full"` (résultats publiés ; GPU T4 (Google Colab), 28 min). Les résultats sont écrits dans `outputs/results_public.json`, les figures dans `outputs/figures/` (les résultats publiés en sont une copie, dans `results/` et `figures/`).

### Sur vos données (environnement de services financiers)

Le même protocole, sur vos données, dans votre environnement : seule la cellule `PRIVATE_CONFIG` s'adapte. Le code de cette phase a été exécuté de bout en bout sur un jeu factice écrit comme un vrai export (dossier de fichiers, CSV « ; » en Windows-1252, colonnes à faire correspondre), contre un service simulé à la convention OpenAI (clé lue dans un fichier de secret), modèles chargés hors ligne.

**1. Préparer le jeu de données.** Colonnes attendues (les noms peuvent différer : on les fait correspondre dans `PRIVATE_CONFIG["columns"]`) :

| Colonne attendue | Type | Contenu |
|---|---|---|
| `target` | int | Événement à prédire (défaut, fraude confirmée ou souscription) |
| `observation_date` | datetime | Date d'observation pour le découpage temporel |
| `customer_id` | string | Identifiant pseudonymisé pour éviter les fuites entre apprentissage et test |
| `features` | numeric/categorical | Variables explicatives telles que disponibles à la date d'observation |

Volume conseillé : Au moins 100 000 lignes avec ≥ 1 000 événements positifs, dont 20 % les plus récents en test.

**Conditions pour que la comparaison soit concluante**

- Découpage temporel strict, test sur la période la plus récente.
- Aucun client commun entre apprentissage et test.
- Au moins 1 000 événements positifs dans l'apprentissage et 200 en test.
- Variables calculées uniquement avec l'information disponible à la date de décision.
- Exclure les attributs protégés des variables, les garder à part pour l'analyse d'équité.
- Pseudonymiser les identifiants.

**Constituer l'extraction.** Extraire la table de modélisation existante avec sa date d'observation, pseudonymiser les identifiants, figer les variables à la date de décision, séparer par période, et conserver le même jeu de variables pour les deux modèles.

**2. Rendre les modèles disponibles hors ligne** (si l'environnement n'a pas accès à Internet) :

```bash
python download_models.py ./models --scale full   # sur un poste connecté
```

puis copier le dossier dans l'environnement et le désigner par `LOCAL_MODELS_DIR`. Les révisions téléchargées sont celles des résultats publiés.

**3. Configurer** l'environnement du notebook à partir de `private.env.example` (ou directement la cellule `PRIVATE_CONFIG`). Jamais de clé dans le notebook : une variable, un fichier de secret monté ou la saisie masquée.

| Variable | Rôle |
|---|---|
| `PRIVATE_DATA` | jeu de données : fichier ou dossier (csv, tsv, parquet, jsonl, json, xlsx) ; `fake` pour tester le code sur un jeu factice |
| `LOCAL_MODELS_DIR` | (facultatif) dossier des poids copiés localement (`org--nom/`), pour travailler sans Internet |
| `HTTPS_PROXY, SSL_CERT_FILE, PIP_INDEX_URL` | (facultatif) proxy, autorité de certification et miroir PyPI d'entreprise |
| `SERVICE_TIMEOUT_S, SERVICE_MAX_RETRIES` | (facultatif) délai (120 s) et tentatives (3) par appel de service |

**4. Lancer** avec `PHASE = "private"` (et `SCALE = "full"`). La cellule d'initialisation affiche une liste de contrôle (jeu, colonnes, modèles, services) et s'arrête sur ce qui manque, avant tout calcul. Les résultats sont écrits dans `outputs/results_private.json` (avec versions, machine, graine et empreinte des données).

**5. Interpréter.** Métriques métier à suivre : ROC-AUC, gain à taux d'alerte fixé, ECE, stabilité de l'AUC dans le temps, temps d'inférence, explicabilité (SHAP) par rapport à XGBoost.

**Garde-fous.** Données pseudonymisées et traitées uniquement en local (aucune API externe), variables sensibles exclues, attention à la conformité de la décision (scoring de crédit à haut risque) et à l'explicabilité exigée. En phase `private`, le notebook refuse les services publics (OpenAI, Anthropic, Mistral, Hugging Face…) et le HTTP non chiffré, n'affiche aucune donnée brute et coupe la télémétrie des bibliothèques ; avec `LOCAL_MODELS_DIR`, il travaille sans accès à Internet.

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `experiment.ipynb` | le notebook : question, données, deux approches, évaluation, analyse, bilan (sorties incluses) |
| `helpers.py` | fonctions communes : phases et échelles, services internes, lecture des données, mesures, figures |
| `results/results.json` | résultats publiés (échelle complète) : métriques, intervalles, latences, versions et machine |
| `results/results_reduced_scale.json` | résultats de l'échelle réduite (validation de la mécanique, CPU) |
| `figures/` | figures du notebook reprises dans ce README |
| `requirements.txt` | versions exactes des bibliothèques utilisées |
| `private.env.example` | variables d'environnement pour exécuter le notebook sur vos données |
| `download_models.py` | téléchargement des poids des modèles, pour un environnement sans Internet |

## Références

**Sources de l'approche**

- [Prior Labs Releases TabPFN-4: A Tabular Foundation Model That Uses 10M Rows as Context in One Forward Pass](https://www.marktechpost.com/2026/12/02/prior-labs-tabpfn-4-tabular-foundation-model-10-million-rows/)

**Autres jeux de données examinés**

| Jeu | Accès | Intérêt | Pourquoi pas ici |
|---|---|---|---|
| [scikit-learn/credit-card-clients](https://huggingface.co/datasets/scikit-learn/credit-card-clients) | Hugging Face, libre | 30 000 lignes, CC0. | Trop petit pour le régime étudié ; attributs sensibles. |
| [jlh/home-credit](https://huggingface.co/datasets/jlh/home-credit) | Hugging Face, libre | Copie Home Credit. | Contenu non vérifié ; BeyondArena couvre la même source. |
| [Prior-Labs TabPFN-4 (API)](https://www.marktechpost.com/2026/12/02/prior-labs-tabpfn-4-tabular-foundation-model-10-million-rows/) | payant | Modèle de la fiche, API seule. | Pas de poids ni d'accès sans compte ; remplacé par TabICL. |

**Licences**

- Jeu de données `TabArena/BeyondArena` : other
- `jingang/TabICL-clf` : bsd-3-clause
- Vérifier la licence de chaque modèle avant tout usage au-delà de l'évaluation.

## Glossaire

| Terme | Définition |
|---|---|
| **Apprentissage dans le contexte** | Le modèle reçoit les exemples étiquetés en entrée et prédit directement, sans modifier ses poids. |
| **Modèle tabulaire de fondation** | Réseau pré-entraîné sur de très nombreuses tables (souvent synthétiques), réutilisable tel quel sur une nouvelle table. |
| **Gradient boosting (XGBoost)** | Suite d'arbres de décision : chacun corrige les erreurs des précédents. |
| **Arrêt précoce** | On arrête d'ajouter des arbres dès que le score de validation ne progresse plus, ce qui limite le surapprentissage. |
| **Découpage temporel** | On apprend sur le passé et on teste sur la période la plus récente, sans aucune date commune entre les deux. |
| **Calibration (ECE)** | Une probabilité de 10 % doit correspondre à environ 10 % d'événements observés ; l'ECE mesure l'écart à cet idéal. |
| **Bootstrap** | On retire de nombreuses fois les lignes de test au hasard, avec remise, pour mesurer à quel point un chiffre dépend de l'échantillon. |
| **Non-infériorité** | Critère qui vérifie qu'une approche ne fait pas pire qu'une autre au-delà d'une marge fixée d'avance (ici 0,01 d'AUC). |
| **Contrôle positif** | Test sur une tâche facile qui vérifie que le modèle fonctionne avant de le juger sur la vraie tâche. |
