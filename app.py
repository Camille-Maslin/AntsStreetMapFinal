"""
Serveur Flask pour l'algorithme de fourmi avec OpenStreetMap
"""
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import requests
import numpy as np
import math
from aco_algorithm import AntColonyOptimizer
import json
import os

app = Flask(__name__)
CORS(app)

# Cache pour les géocodages
geocode_cache = {}
distance_cache = {}


def geocode_address(address: str) -> dict:
    """
    Géocode une adresse en utilisant Nominatim (OpenStreetMap)
    
    Args:
        address: Adresse à géocoder
        
    Returns:
        Dict avec 'lat', 'lon', 'display_name'
    """
    if address in geocode_cache:
        return geocode_cache[address]
    
    try:
        url = "https://nominatim.openstreetmap.org/search"
        params = {
            'q': address,
            'format': 'json',
            'limit': 1
        }
        headers = {
            'User-Agent': 'AntsStreetMap/1.0'
        }
        
        response = requests.get(url, params=params, headers=headers, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data:
            result = {
                'lat': float(data[0]['lat']),
                'lon': float(data[0]['lon']),
                'display_name': data[0]['display_name']
            }
            geocode_cache[address] = result
            return result
        else:
            return None
    except Exception as e:
        print(f"Erreur de géocodage pour {address}: {e}")
        return None


def get_route_osrm(lat1: float, lon1: float, lat2: float, lon2: float) -> dict:
    """
    Obtient la route et la distance entre deux points en utilisant OSRM
    
    Args:
        lat1, lon1: Coordonnées du premier point
        lat2, lon2: Coordonnées du second point
        
    Returns:
        Dict avec 'distance' (mètres) et 'geometry' (liste de [lat, lon])
    """
    cache_key = f"{lat1},{lon1},{lat2},{lon2}"
    if cache_key in distance_cache:
        return distance_cache[cache_key]
    
    try:
        # Utiliser l'API OSRM pour obtenir la route réelle
        url = f"http://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}"
        params = {'overview': 'full', 'geometries': 'geojson'}
        
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data['code'] == 'Ok' and data['routes']:
            route_data = data['routes'][0]
            distance = route_data['distance']  # Distance en mètres
            
            # Extraire la géométrie (coordonnées en [lon, lat])
            geometry = route_data['geometry']['coordinates']
            # Convertir en [lat, lon] pour Leaflet
            route_coords = [[coord[1], coord[0]] for coord in geometry]
            
            result = {
                'distance': distance,
                'geometry': route_coords
            }
            distance_cache[cache_key] = result
            return result
        else:
            # Fallback: distance à vol d'oiseau avec ligne droite
            dist = calculate_distance_haversine(lat1, lon1, lat2, lon2)
            return {
                'distance': dist,
                'geometry': [[lat1, lon1], [lat2, lon2]]
            }
    except Exception as e:
        print(f"Erreur OSRM, utilisation de Haversine: {e}")
        dist = calculate_distance_haversine(lat1, lon1, lat2, lon2)
        return {
            'distance': dist,
            'geometry': [[lat1, lon1], [lat2, lon2]]
        }


def calculate_distance_osrm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calcule la distance entre deux points en utilisant OSRM
    
    Args:
        lat1, lon1: Coordonnées du premier point
        lat2, lon2: Coordonnées du second point
        
    Returns:
        Distance en mètres
    """
    route_data = get_route_osrm(lat1, lon1, lat2, lon2)
    return route_data['distance']


def calculate_distance_haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calcule la distance à vol d'oiseau entre deux points (formule de Haversine)
    
    Args:
        lat1, lon1: Coordonnées du premier point
        lat2, lon2: Coordonnées du second point
        
    Returns:
        Distance en mètres
    """
    R = 6371000  # Rayon de la Terre en mètres
    
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    
    a = math.sin(delta_phi / 2) ** 2 + \
        math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    
    return R * c


@app.route('/')
def index():
    """Serve la page principale"""
    return send_from_directory('.', 'index.html')


@app.route('/geocode', methods=['POST'])
def geocode():
    """Géocode une adresse"""
    data = request.json
    address = data.get('address', '')
    
    if not address:
        return jsonify({'error': 'Adresse manquante'}), 400
    
    result = geocode_address(address)
    
    if result:
        return jsonify(result)
    else:
        return jsonify({'error': 'Adresse non trouvée'}), 404


@app.route('/solve', methods=['POST'])
def solve():
    """Résout le problème TSP avec l'algorithme de fourmi"""
    data = request.json
    addresses = data.get('addresses', [])
    params = data.get('parameters', {})
    
    if len(addresses) < 2:
        return jsonify({'error': 'Au moins 2 adresses sont nécessaires'}), 400
    
    # Géocoder toutes les adresses
    coordinates = []
    address_info = []
    
    for addr in addresses:
        geo = geocode_address(addr)
        if geo:
            coordinates.append((geo['lat'], geo['lon']))
            address_info.append({
                'address': addr,
                'lat': geo['lat'],
                'lon': geo['lon'],
                'display_name': geo['display_name']
            })
        else:
            return jsonify({'error': f'Impossible de géocoder: {addr}'}), 400
    
    n = len(coordinates)
    
    # Construire la matrice de distances et stocker les routes
    distance_matrix = np.zeros((n, n))
    route_geometries = {}  # Stocker les géométries de routes
    
    for i in range(n):
        for j in range(n):
            if i != j:
                # Obtenir la route réelle via OSRM
                route_data = get_route_osrm(
                    coordinates[i][0], coordinates[i][1],
                    coordinates[j][0], coordinates[j][1]
                )
                distance_matrix[i][j] = route_data['distance']
                route_geometries[(i, j)] = route_data['geometry']
    
    # Paramètres de l'algorithme
    n_ants = params.get('n_ants', 20)
    n_iterations = params.get('n_iterations', 100)
    alpha = params.get('alpha', 1.0)
    beta = params.get('beta', 2.0)
    evaporation = params.get('evaporation', 0.5)
    
    # Exécuter l'algorithme ACO
    aco = AntColonyOptimizer(
        distance_matrix=distance_matrix,
        n_ants=n_ants,
        n_iterations=n_iterations,
        alpha=alpha,
        beta=beta,
        evaporation=evaporation
    )
    
    best_path, best_distance, history = aco.solve()
    
    # Construire la réponse avec les informations complètes
    result_path = []
    for idx in best_path:
        result_path.append(address_info[idx])
    
    # Ajouter le retour au point de départ
    result_path.append(result_path[0])
    
    # Construire la géométrie complète de la route optimale
    full_route_geometry = []
    for i in range(len(best_path)):
        from_idx = best_path[i]
        to_idx = best_path[(i + 1) % len(best_path)]
        
        # Récupérer la géométrie de cette section (peut être dans un sens ou l'autre)
        section_geometry = None
        if (from_idx, to_idx) in route_geometries:
            section_geometry = route_geometries[(from_idx, to_idx)]
        elif (to_idx, from_idx) in route_geometries:
            # Inverser la géométrie si nécessaire
            section_geometry = route_geometries[(to_idx, from_idx)][::-1]
        
        if section_geometry:
            # Éviter les doublons en ne prenant pas le premier point (sauf pour la première section)
            if i == 0:
                full_route_geometry.extend(section_geometry)
            else:
                full_route_geometry.extend(section_geometry[1:])
        else:
            # Fallback si la route n'est pas en cache
            full_route_geometry.append([coordinates[from_idx][0], coordinates[from_idx][1]])
            full_route_geometry.append([coordinates[to_idx][0], coordinates[to_idx][1]])
    
    # Formater l'historique pour la visualisation avec les phéromones
    history_formatted = []
    for h in history:
        # Convertir la matrice de phéromone en format utilisable
        pheromone_edges = []
        n = len(coordinates)
        pheromone_matrix = np.array(h['pheromone_matrix'])
        
        # Normaliser les phéromones pour la visualisation (0-1)
        if pheromone_matrix.max() > pheromone_matrix.min():
            normalized_pheromone = (pheromone_matrix - pheromone_matrix.min()) / (pheromone_matrix.max() - pheromone_matrix.min())
        else:
            normalized_pheromone = pheromone_matrix
        
        # Créer la liste des arêtes avec leurs niveaux de phéromone
        for i in range(n):
            for j in range(i + 1, n):  # Éviter les doublons (i,j) et (j,i)
                # Vérifier si on a la géométrie pour cette arête (peut être dans un sens ou l'autre)
                geometry = None
                if (i, j) in route_geometries:
                    geometry = route_geometries[(i, j)]
                elif (j, i) in route_geometries:
                    geometry = route_geometries[(j, i)]
                
                if geometry:
                    # Utiliser la moyenne des phéromones dans les deux sens
                    pheromone_level = float((normalized_pheromone[i][j] + normalized_pheromone[j][i]) / 2)
                    pheromone_edges.append({
                        'from': i,
                        'to': j,
                        'pheromone': pheromone_level,
                        'geometry': geometry
                    })
        
        # Convertir les chemins en format avec adresses
        best_path_addresses = [address_info[i] for i in h['best_path']] if h['best_path'] else []
        all_paths_addresses = [[address_info[i] for i in path] for path in h['all_paths']] if h.get('all_paths') else []
        
        history_formatted.append({
            'iteration': h['iteration'],
            'best_distance': h['best_distance'],
            'average_distance': h['average_distance'],
            'path': best_path_addresses,
            'all_paths': all_paths_addresses,
            'pheromone_edges': pheromone_edges  # Arêtes avec niveaux de phéromone
        })
    
    return jsonify({
        'path': result_path,
        'distance': best_distance,
        'distance_km': best_distance / 1000,
        'history': history_formatted,
        'coordinates': coordinates,
        'route_geometry': full_route_geometry,  # Géométrie complète de la route optimale
        'route_geometries': {f"{k[0]}-{k[1]}": v for k, v in route_geometries.items()},  # Toutes les géométries
        'best_path_indices': best_path  # Indices du meilleur chemin pour la reconstruction
    })


if __name__ == '__main__':
    print("Démarrage du serveur Flask...")
    print("Accédez à http://localhost:5000")
    app.run(debug=True, port=5000)

