# Kalpe Finance

Application web multi-utilisateurs d'analyse budgétaire (projet individuel).
Elle importe des relevés Wave, Orange Money et Banque, classe les dépenses par catégorie, apprend les corrections de l'utilisateur et affiche une prévision du budget avec alertes de plafond.

## Installation et lancement

### Avec Docker (5 commandes)

1. `git clone https://github.com/Aziznd05/kalpe-finance-NDIAYE-Abdou-Aziz.git`
2. `cd kalpe-finance-NDIAYE-Abdou-Aziz`
3. `cp .env.example .env`
4. Décompresser `kalpe_datasets.zip` dans `data/` (voir section Données)
5. `docker compose up --build`

Application disponible sur `http://localhost:8000`.

### En local sans Docker

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = "."
uvicorn app.main:app --reload --port 8000
```

## Compte de démonstration

1. Ouvrir `http://localhost:8000/register`
2. Créer un compte, par exemple :
   - Identifiant : `U0601` (ou `U0602`, `U0603`, etc.)
   - Email et mot de passe : votre choix
3. Aller sur `/dashboard`
4. Importer les fichiers de `data/exports_bruts/` :
   - Wave : `U0601_wave_2026T1.csv` puis `U0601_wave_mars_juin.csv`
   - Orange Money : `U0601_orange_money.csv`
   - Banque : `U0601_banque.csv`

Le doublon du mois de mars entre les deux fichiers Wave est retiré automatiquement.

## Données

L'archive `kalpe_datasets.zip` n'est pas versée dans le dépôt (ne pas commiter `transactions_train.csv`).
La décompresser de façon à obtenir :

```text
data/
  transactions_train.csv
  transactions_test.csv
  corrections_utilisateurs.csv
  budgets.csv
  utilisateurs.csv
  categories.csv
  calendrier_evenements.csv
  exports_bruts/
```

Le fichier `config/categories.csv` est embarqué dans le dépôt pour le démarrage de l'application.

## Fonctionnalités (EF1 à EF8)

- EF1 : inscription, connexion, déconnexion, mots de passe hachés, page privée protégée
- EF2 : cloisonnement des données entre utilisateurs (403/404)
- EF3 : import des trois formats Wave, Orange Money et Banque avec lignes rejetées listées
- EF4 : import sans doublon (mars Wave compté une seule fois)
- EF5 : catégorisation automatique avec score de confiance
- EF6 : correction apprise par utilisateur, prioritaire sur le modèle
- EF7 : prévision du budget juillet 2026 par catégorie et au total
- EF8 : tableau de bord, filtres de période, alertes de dépassement de plafond

## Fichiers de prédictions

Dans `predictions/` :

- `categories_test.csv` : 64 465 lignes
- `corrections_rejeu.csv` : 7 023 lignes
- `budget_juillet_2026.csv` : 6 240 lignes

## Tests

```powershell
$env:PYTHONPATH = "."
pytest -v
```

9 tests automatiques couvrent EF1 à EF6 ainsi que la performance d'import de 1 000 lignes en moins de 10 secondes.

## Déclaration IA

Des outils d'IA (ChatGPT, Claude, Gemini) ont été utilisés comme aide au codage, au débogage et à la documentation.

## Structure du dépôt

```text
app/            application FastAPI (auth, import, catégorisation, corrections, dashboard)
config/         categories.csv de référence
ml/             audit anomalies, baseline, entraînement, rejeu corrections, prévision
notebooks/      exploration et analyse d'erreurs
predictions/    les 3 fichiers CSV notés
tests/          tests pytest
docs/           rapport final PDF
```
