# 🐜 Algorithme de Fourmi pour OpenStreetMap

Projet d'optimisation de parcours utilisant l'algorithme de colonie de fourmis (ACO) pour résoudre le problème du voyageur de commerce sur OpenStreetMap.

## Installation

# Python 3.11.9
1. Installer les dépendances :
```bash
pip install -r requirements.txt
```

## Utilisation

1. Démarrer le serveur Flask :
```bash
python app.py
```

2. Ouvrir un navigateur et accéder à :
```
http://localhost:5000
```

3. Ajouter des adresses dans l'interface
4. Configurer les paramètres de l'algorithme (optionnel)
5. Cliquer sur "Résoudre" pour lancer l'optimisation

## Paramètres de l'algorithme

- **Nombre de fourmis** : Nombre de solutions explorées à chaque itération
- **Nombre d'itérations** : Nombre de cycles d'optimisation
- **Alpha** : Poids de la phéromone (influence des meilleures solutions)
- **Beta** : Poids de la distance (influence de l'heuristique)
- **Évaporation** : Taux d'évaporation des phéromones

## Structure du projet

- `aco_algorithm.py` : Implémentation de l'algorithme ACO
- `app.py` : Serveur Flask avec API REST
- `index.html` : Interface web
- `requirements.txt` : Dépendances Python

