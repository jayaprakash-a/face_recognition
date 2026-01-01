"""Face clustering module using embeddings and DBSCAN"""

import os
import logging
import shutil
from typing import List, Dict, Any, Tuple
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
from facenet_pytorch import InceptionResnetV1
from sklearn.cluster import DBSCAN
import pickle

from .utils import (
    load_config, get_image_paths, ensure_dir, 
    get_dataset_statistics, print_dataset_statistics
)


class FaceClusterer:
    """Face clustering using embeddings and DBSCAN"""
    
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        """
        Initialize face clusterer.
        
        Args:
            config: Configuration dictionary
            logger: Logger instance
        """
        self.config = config
        self.logger = logger
        self.embedding_config = config['embedding']
        self.clustering_config = config['clustering']
        
        # Set device
        device_name = self.embedding_config.get('device', 'cuda')
        self.device = torch.device(
            device_name if torch.cuda.is_available() and device_name == 'cuda' else 'cpu'
        )
        self.logger.info(f"Using device: {self.device}")
        
        # Initialize embedding model (FaceNet pretrained on VGGFace2)
        self.model = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
        self.logger.info("FaceNet embedding model initialized")
    
    def get_embedding(self, image_path: str) -> np.ndarray:
        """
        Get face embedding for an image.
        
        Args:
            image_path: Path to face image
            
        Returns:
            Face embedding vector
        """
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image = image.resize((160, 160))
            
            # Convert to tensor
            image_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()
            image_tensor = (image_tensor - 127.5) / 128.0
            image_tensor = image_tensor.unsqueeze(0).to(self.device)
            
            # Get embedding
            with torch.no_grad():
                embedding = self.model(image_tensor)
            
            return embedding.cpu().numpy().flatten()
            
        except Exception as e:
            self.logger.error(f"Error getting embedding for {image_path}: {str(e)}")
            return None
    
    def get_embeddings_batch(self, image_paths: List[str]) -> Tuple[np.ndarray, List[str]]:
        """
        Get embeddings for a batch of images.
        
        Args:
            image_paths: List of image paths
            
        Returns:
            Tuple of (embeddings array, valid image paths)
        """
        embeddings = []
        valid_paths = []
        
        self.logger.info("Generating face embeddings...")
        
        for image_path in tqdm(image_paths, desc="Computing embeddings"):
            embedding = self.get_embedding(image_path)
            if embedding is not None:
                embeddings.append(embedding)
                valid_paths.append(image_path)
        
        embeddings_array = np.array(embeddings)
        self.logger.info(f"Generated {len(embeddings)} embeddings")
        
        return embeddings_array, valid_paths
    
    def cluster_faces(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Cluster face embeddings using DBSCAN.
        
        Args:
            embeddings: Array of face embeddings
            
        Returns:
            Cluster labels for each embedding
        """
        self.logger.info("Clustering faces...")
        
        # Initialize DBSCAN
        clusterer = DBSCAN(
            eps=self.clustering_config['eps'],
            min_samples=self.clustering_config['min_samples'],
            metric=self.clustering_config['metric'],
            n_jobs=-1
        )
        
        # Fit and predict clusters
        labels = clusterer.fit_predict(embeddings)
        
        # Get statistics
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        
        self.logger.info(f"Found {n_clusters} clusters")
        self.logger.info(f"Noise points: {n_noise}")
        
        return labels
    
    def organize_clusters(self, image_paths: List[str], labels: np.ndarray, 
                         output_dir: str) -> Dict[str, Any]:
        """
        Organize clustered faces into directories.
        Each directory name becomes the label for that person.
        
        Args:
            image_paths: List of image paths
            labels: Cluster labels
            output_dir: Output directory for organized faces
            
        Returns:
            Dictionary with clustering statistics
        """
        self.logger.info("Organizing faces into identity folders...")
        
        # Ensure output directory exists
        ensure_dir(output_dir)
        
        # Group images by cluster
        clusters = {}
        for image_path, label in zip(image_paths, labels):
            if label not in clusters:
                clusters[label] = []
            clusters[label].append(image_path)
        
        # Filter small clusters
        min_cluster_size = self.clustering_config.get('min_cluster_size', 5)
        
        stats = {
            'total_clusters': 0,
            'total_images_clustered': 0,
            'noise_images': 0,
            'small_clusters_filtered': 0
        }
        
        # Copy images to cluster directories
        for label, images in tqdm(clusters.items(), desc="Organizing clusters"):
            if label == -1:
                # Noise points
                stats['noise_images'] = len(images)
                cluster_dir = os.path.join(output_dir, "noise")
            else:
                # Check cluster size
                if len(images) < min_cluster_size:
                    stats['small_clusters_filtered'] += 1
                    self.logger.debug(f"Skipping cluster {label} with only {len(images)} images")
                    continue
                
                # Create directory for this identity
                # Format: person_000, person_001, etc.
                cluster_dir = os.path.join(output_dir, f"person_{label:03d}")
                stats['total_clusters'] += 1
                stats['total_images_clustered'] += len(images)
            
            ensure_dir(cluster_dir)
            
            # Copy images
            for i, image_path in enumerate(images):
                filename = f"{i:04d}_{os.path.basename(image_path)}"
                dest_path = os.path.join(cluster_dir, filename)
                shutil.copy2(image_path, dest_path)
        
        self.logger.info(f"Organized {stats['total_images_clustered']} images into {stats['total_clusters']} identity folders")
        
        return stats
    
    def save_embeddings(self, embeddings: np.ndarray, labels: np.ndarray, 
                       image_paths: List[str], save_path: str) -> None:
        """
        Save embeddings and labels for future use.
        
        Args:
            embeddings: Face embeddings
            labels: Cluster labels
            image_paths: Image paths
            save_path: Path to save pickle file
        """
        data = {
            'embeddings': embeddings,
            'labels': labels,
            'image_paths': image_paths
        }
        
        ensure_dir(os.path.dirname(save_path))
        
        with open(save_path, 'wb') as f:
            pickle.dump(data, f)
        
        self.logger.info(f"Saved embeddings to {save_path}")


def run_face_clustering(config_path: str = "config/config.yaml") -> None:
    """
    Run face clustering pipeline.
    
    Args:
        config_path: Path to configuration file
    """
    # Load configuration
    config = load_config(config_path)
    
    # Setup logging
    from .utils import setup_logging
    logger = setup_logging(config)
    
    logger.info("="*50)
    logger.info("STARTING FACE CLUSTERING")
    logger.info("="*50)
    
    # Initialize clusterer
    clusterer = FaceClusterer(config, logger)
    
    # Get paths from config
    input_dir = config['paths']['detected_faces']
    output_dir = config['paths']['clustered_faces']
    models_dir = config['paths']['models']
    
    # Get all face images
    image_paths = get_image_paths(input_dir)
    
    if len(image_paths) == 0:
        logger.error(f"No face images found in {input_dir}")
        logger.error("Please run face detection first!")
        return
    
    logger.info(f"Found {len(image_paths)} face images")
    
    # Generate embeddings
    embeddings, valid_paths = clusterer.get_embeddings_batch(image_paths)
    
    # Cluster faces
    labels = clusterer.cluster_faces(embeddings)
    
    # Save embeddings
    embeddings_path = os.path.join(models_dir, "face_embeddings.pkl")
    clusterer.save_embeddings(embeddings, labels, valid_paths, embeddings_path)
    
    # Organize into directories
    stats = clusterer.organize_clusters(valid_paths, labels, output_dir)
    
    # Print statistics
    logger.info("="*50)
    logger.info("CLUSTERING STATISTICS")
    logger.info("="*50)
    logger.info(f"Total identities found: {stats['total_clusters']}")
    logger.info(f"Total images clustered: {stats['total_images_clustered']}")
    logger.info(f"Noise images: {stats['noise_images']}")
    logger.info(f"Small clusters filtered: {stats['small_clusters_filtered']}")
    logger.info("="*50)
    
    # Print dataset statistics
    dataset_stats = get_dataset_statistics(output_dir)
    print_dataset_statistics(dataset_stats)


if __name__ == "__main__":
    run_face_clustering()
