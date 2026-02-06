"""
Algorithme de Colonie de Fourmis (ACO) pour résoudre le problème du voyageur de commerce (TSP)
"""
import random
import math
from typing import List, Tuple, Dict
import numpy as np


class AntColonyOptimizer:
    def __init__(
        self,
        distance_matrix: np.ndarray,
        n_ants: int = 20,
        n_iterations: int = 100,
        alpha: float = 1.0,  # Importance de la phéromone
        beta: float = 2.0,   # Importance de la distance
        evaporation: float = 0.5,  # Taux d'évaporation
        Q: float = 100.0,    # Quantité de phéromone déposée
        initial_pheromone: float = 1.0
    ):
        """
        Initialise l'algorithme ACO
        
        Args:
            distance_matrix: Matrice des distances entre tous les points
            n_ants: Nombre de fourmis
            n_iterations: Nombre d'itérations
            alpha: Poids de la phéromone
            beta: Poids de la distance (heuristique)
            evaporation: Taux d'évaporation des phéromones
            Q: Quantité de phéromone déposée
            initial_pheromone: Niveau initial de phéromone
        """
        self.distance_matrix = distance_matrix
        self.n_cities = len(distance_matrix)
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.evaporation = evaporation
        self.Q = Q
        
        # Initialiser la matrice de phéromones
        self.pheromone = np.ones((self.n_cities, self.n_cities)) * initial_pheromone
        
        # Historique pour la visualisation
        self.history = []
        
    def calculate_probability(self, current_city: int, unvisited: List[int]) -> np.ndarray:
        """
        Calcule les probabilités de choisir chaque ville non visitée
        
        Args:
            current_city: Ville actuelle
            unvisited: Liste des villes non visitées
            
        Returns:
            Array de probabilités normalisées
        """
        if not unvisited:
            return np.array([])
        
        probabilities = []
        for city in unvisited:
            # Éviter la division par zéro
            distance = max(self.distance_matrix[current_city][city], 0.0001)
            heuristic = 1.0 / distance
            
            pheromone_level = self.pheromone[current_city][city]
            
            # Formule ACO : (phéromone^alpha) * (heuristique^beta)
            prob = (pheromone_level ** self.alpha) * (heuristic ** self.beta)
            probabilities.append(prob)
        
        probabilities = np.array(probabilities)
        # Normaliser
        total = probabilities.sum()
        if total > 0:
            probabilities = probabilities / total
        else:
            probabilities = np.ones(len(probabilities)) / len(probabilities)
        
        return probabilities
    
    def select_next_city(self, current_city: int, unvisited: List[int]) -> int:
        """
        Sélectionne la prochaine ville selon les probabilités
        
        Args:
            current_city: Ville actuelle
            unvisited: Liste des villes non visitées
            
        Returns:
            Index de la prochaine ville
        """
        if not unvisited:
            return -1
        
        probabilities = self.calculate_probability(current_city, unvisited)
        
        # Sélection par roulette
        r = random.random()
        cumulative = 0
        for i, prob in enumerate(probabilities):
            cumulative += prob
            if r <= cumulative:
                return unvisited[i]
        
        # Fallback
        return unvisited[-1]
    
    def construct_solution(self) -> Tuple[List[int], float]:
        """
        Construit une solution complète pour une fourmi
        
        Returns:
            Tuple (chemin, distance totale)
        """
        # Chaque fourmi commence à une ville aléatoire
        start_city = random.randint(0, self.n_cities - 1)
        path = [start_city]
        unvisited = list(range(self.n_cities))
        unvisited.remove(start_city)
        
        current_city = start_city
        
        # Construire le chemin
        while unvisited:
            next_city = self.select_next_city(current_city, unvisited)
            path.append(next_city)
            unvisited.remove(next_city)
            current_city = next_city
        
        # Calculer la distance totale
        total_distance = 0
        for i in range(len(path)):
            from_city = path[i]
            to_city = path[(i + 1) % len(path)]  # Retour au départ
            total_distance += self.distance_matrix[from_city][to_city]
        
        return path, total_distance
    
    def update_pheromones(self, solutions: List[Tuple[List[int], float]]):
        """
        Met à jour les phéromones selon les solutions des fourmis
        
        Args:
            solutions: Liste de (chemin, distance) pour chaque fourmi
        """
        # Évaporation
        self.pheromone *= (1 - self.evaporation)
        
        # Dépôt de phéromones
        for path, distance in solutions:
            if distance > 0:
                pheromone_deposit = self.Q / distance
                for i in range(len(path)):
                    from_city = path[i]
                    to_city = path[(i + 1) % len(path)]
                    self.pheromone[from_city][to_city] += pheromone_deposit
                    # Symétrie
                    self.pheromone[to_city][from_city] += pheromone_deposit
    
    def solve(self) -> Tuple[List[int], float, List[Dict]]:
        """
        Exécute l'algorithme ACO
        
        Returns:
            Tuple (meilleur chemin, meilleure distance, historique)
        """
        best_path = None
        best_distance = float('inf')
        
        for iteration in range(self.n_iterations):
            # Toutes les fourmis construisent une solution
            solutions = []
            all_paths_this_iteration = []  # Stocker tous les chemins de cette itération
            
            for _ in range(self.n_ants):
                path, distance = self.construct_solution()
                solutions.append((path, distance))
                all_paths_this_iteration.append(path.copy())
                
                # Mettre à jour la meilleure solution
                if distance < best_distance:
                    best_distance = distance
                    best_path = path.copy()
            
            # Mettre à jour les phéromones
            self.update_pheromones(solutions)
            
            # Enregistrer l'historique avec les phéromones et tous les chemins
            avg_distance = np.mean([d for _, d in solutions])
            
            # Créer une copie de la matrice de phéromone pour cette itération
            pheromone_matrix = self.pheromone.copy()
            
            self.history.append({
                'iteration': iteration + 1,
                'best_distance': best_distance,
                'average_distance': avg_distance,
                'best_path': best_path.copy() if best_path else [],
                'all_paths': all_paths_this_iteration,  # Tous les chemins explorés
                'pheromone_matrix': pheromone_matrix.tolist()  # Matrice de phéromone
            })
        
        return best_path, best_distance, self.history

