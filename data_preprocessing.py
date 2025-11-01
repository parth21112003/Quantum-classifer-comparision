"""
Data Input and Preprocessing Module
Handles data loading, normalization, and preparation for quantum encoding
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_moons, make_circles, make_classification
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

class DataPreprocessor:
    def __init__(self, dataset_type='moons', n_samples=100, noise=0.1, random_state=42):
        """
        Initialize the data preprocessor
        
        Args:
            dataset_type (str): Type of dataset ('moons', 'circles', 'custom')
            n_samples (int): Number of samples to generate
            noise (float): Noise level in the dataset
            random_state (int): Random state for reproducibility
        """
        self.dataset_type = dataset_type
        self.n_samples = n_samples
        self.noise = noise
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def generate_dataset(self):
        """Generate the specified dataset"""
        np.random.seed(self.random_state)
        
        if self.dataset_type == 'moons':
            self.X, self.y = make_moons(n_samples=self.n_samples, noise=self.noise, random_state=self.random_state)
        elif self.dataset_type == 'circles':
            self.X, self.y = make_circles(n_samples=self.n_samples, noise=self.noise, random_state=self.random_state)
        elif self.dataset_type == 'classification':
            self.X, self.y = make_classification(n_samples=self.n_samples, n_features=2, n_redundant=0, 
                                               n_informative=2, n_clusters_per_class=1, random_state=self.random_state)
        else:
            raise ValueError(f"Unknown dataset type: {self.dataset_type}")
            
        return self.X, self.y
    
    def load_custom_dataset(self, filepath):
        """Load custom dataset from CSV file"""
        try:
            data = pd.read_csv(filepath)
            self.X = data.iloc[:, :-1].values  # All columns except last
            self.y = data.iloc[:, -1].values   # Last column as labels
            return self.X, self.y
        except Exception as e:
            print(f"Error loading custom dataset: {e}")
            return None, None
    
    def normalize_data(self, method='standard'):
        """Normalize the data for quantum encoding"""
        if self.X is None:
            raise ValueError("No data loaded. Generate or load dataset first.")
        
        if method == 'standard':
            self.scaler = StandardScaler()
            self.X = self.scaler.fit_transform(self.X)
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
            self.X = self.scaler.fit_transform(self.X)
        elif method == 'quantum':
            # Normalize to [0, π] for angle encoding
            self.X = (self.X - self.X.min()) / (self.X.max() - self.X.min()) * np.pi
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        return self.X
    
    def split_data(self, test_size=0.3, random_state=42):
        """Split data into training and testing sets"""
        if self.X is None or self.y is None:
            raise ValueError("No data loaded. Generate or load dataset first.")
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
        )
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def visualize_dataset(self, title=None):
        """Visualize the dataset"""
        if self.X is None or self.y is None:
            raise ValueError("No data loaded. Generate or load dataset first.")
        
        plt.figure(figsize=(10, 6))
        scatter = plt.scatter(self.X[:, 0], self.X[:, 1], c=self.y, cmap='viridis', alpha=0.7, s=50)
        plt.colorbar(scatter)
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.title(title or f'{self.dataset_type.title()} Dataset (n={len(self.X)})')
        plt.grid(True, alpha=0.3)
        plt.show()
        
        # Print dataset statistics
        print(f"Dataset Statistics:")
        print(f"  - Total samples: {len(self.X)}")
        print(f"  - Features: {self.X.shape[1]}")
        print(f"  - Classes: {len(np.unique(self.y))}")
        print(f"  - Class distribution: {np.bincount(self.y)}")
        print(f"  - Feature ranges: [{self.X.min():.3f}, {self.X.max():.3f}]")
    
    def get_data_summary(self):
        """Get summary statistics of the dataset"""
        if self.X is None or self.y is None:
            return None
        
        return {
            'n_samples': len(self.X),
            'n_features': self.X.shape[1],
            'n_classes': len(np.unique(self.y)),
            'class_distribution': np.bincount(self.y).tolist(),
            'feature_ranges': [self.X.min(), self.X.max()],
            'feature_means': self.X.mean(axis=0).tolist(),
            'feature_stds': self.X.std(axis=0).tolist()
        }

def main():
    """Example usage of the DataPreprocessor"""
    # Create preprocessor
    preprocessor = DataPreprocessor(dataset_type='moons', n_samples=200, noise=0.1)
    
    # Generate dataset
    X, y = preprocessor.generate_dataset()
    
    # Normalize data
    X_normalized = preprocessor.normalize_data(method='quantum')
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data()
    
    # Visualize
    preprocessor.visualize_dataset("Original Moons Dataset")
    
    # Print summary
    summary = preprocessor.get_data_summary()
    print("\nData Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    main()
