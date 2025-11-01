"""
Simplified Quantum Support Vector Machine (QSVM) Classifier
"""

import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import ZZFeatureMap, PauliFeatureMap
from qiskit.quantum_info import Statevector
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
import seaborn as sns
from typing import List, Tuple, Optional, Dict, Any
import time

class SimpleQuantumSVM:
    def __init__(self, n_qubits: int = 2, feature_map_type: str = 'ZZ', 
                 reps: int = 2, C: float = 1.0, gamma: str = 'scale'):
        """
        Initialize the Simplified Quantum SVM
        
        Args:
            n_qubits (int): Number of qubits
            feature_map_type (str): Type of feature map ('ZZ', 'Pauli', 'Custom')
            reps (int): Number of repetitions in feature map
            C (float): Regularization parameter
            gamma (str): Kernel coefficient
        """
        self.n_qubits = n_qubits
        self.feature_map_type = feature_map_type
        self.reps = reps
        self.C = C
        self.gamma = gamma
        
        # Initialize components
        self.feature_map = None
        self.classical_svm = None
        
        # Results
        self.kernel_matrix = None
        self.training_time = 0
        self.test_accuracy = 0
        self.support_vectors = None
        
        self._build_feature_map()
    
    def _build_feature_map(self):
        """Build the quantum feature map"""
        if self.feature_map_type == 'ZZ':
            self.feature_map = ZZFeatureMap(feature_dimension=self.n_qubits, reps=self.reps)
        elif self.feature_map_type == 'Pauli':
            self.feature_map = PauliFeatureMap(feature_dimension=self.n_qubits, reps=self.reps)
        elif self.feature_map_type == 'Custom':
            self.feature_map = self._create_custom_feature_map()
        else:
            raise ValueError(f"Unknown feature map type: {self.feature_map_type}")
    
    def _create_custom_feature_map(self) -> QuantumCircuit:
        """Create a custom feature map"""
        feature_map = QuantumCircuit(self.n_qubits)
        
        # Add data encoding
        for i in range(self.n_qubits):
            feature_map.ry(f'x{i}', i)
        
        # Add entangling layers
        for rep in range(self.reps):
            for i in range(self.n_qubits - 1):
                feature_map.cx(i, i + 1)
            if self.n_qubits > 2:
                feature_map.cx(self.n_qubits - 1, 0)
        
        return feature_map
    
    def prepare_data(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare data for quantum encoding
        
        Args:
            X (np.ndarray): Input features
            y (np.ndarray): Target labels
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Prepared data
        """
        # Normalize data to [0, 2π] for quantum feature maps
        X_min, X_max = X.min(), X.max()
        X_prepared = 2 * np.pi * (X - X_min) / (X_max - X_min)
        
        return X_prepared, y
    
    def _compute_quantum_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """Compute quantum kernel matrix between two datasets"""
        n1, n2 = len(X1), len(X2)
        kernel_matrix = np.zeros((n1, n2))
        
        for i, x1 in enumerate(X1):
            for j, x2 in enumerate(X2):
                # Create circuits for both data points
                circuit1 = self._create_data_circuit(x1)
                circuit2 = self._create_data_circuit(x2)
                
                # Get quantum states
                state1 = Statevector.from_instruction(circuit1)
                state2 = Statevector.from_instruction(circuit2)
                
                # Compute fidelity (overlap)
                fidelity = abs(state1.inner(state2))**2
                kernel_matrix[i, j] = fidelity
        
        return kernel_matrix
    
    def _create_data_circuit(self, x: np.ndarray) -> QuantumCircuit:
        """Create quantum circuit for a data point"""
        circuit = QuantumCircuit(self.n_qubits)
        
        # Apply feature map with data
        for i, xi in enumerate(x[:self.n_qubits]):
            circuit.ry(xi, i)
        
        # Add entangling layers
        for rep in range(self.reps):
            for i in range(self.n_qubits - 1):
                circuit.cx(i, i + 1)
            if self.n_qubits > 2:
                circuit.cx(self.n_qubits - 1, 0)
        
        return circuit
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_test: np.ndarray = None, y_test: np.ndarray = None) -> Dict[str, Any]:
        """
        Train the quantum SVM
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training labels
            X_test (np.ndarray): Test features (optional)
            y_test (np.ndarray): Test labels (optional)
            
        Returns:
            Dict[str, Any]: Training results
        """
        start_time = time.time()
        
        # Prepare data
        X_train_prep, y_train_prep = self.prepare_data(X_train, y_train)
        
        # Store training data for prediction
        self._X_train_prep = X_train_prep
        self._y_train_prep = y_train_prep
        
        # Compute quantum kernel matrix
        self.kernel_matrix = self._compute_quantum_kernel(X_train_prep, X_train_prep)
        
        # Train classical SVM with quantum kernel
        self.classical_svm = SVC(kernel='precomputed', C=self.C)
        self.classical_svm.fit(self.kernel_matrix, y_train_prep)
        
        self.training_time = time.time() - start_time
        
        # Get support vectors
        self.support_vectors = self.classical_svm.support_vectors_
        
        # Evaluate on test set if provided
        results = {
            'training_time': self.training_time,
            'kernel_matrix': self.kernel_matrix,
            'support_vectors': self.support_vectors,
            'n_support_vectors': len(self.support_vectors) if self.support_vectors is not None else 0
        }
        
        if X_test is not None and y_test is not None:
            X_test_prep, y_test_prep = self.prepare_data(X_test, y_test)
            
            # Compute test kernel matrix
            test_kernel = self._compute_quantum_kernel(X_test_prep, X_train_prep)
            
            # Make predictions
            y_pred_qsvm = self.classical_svm.predict(test_kernel)
            qsvm_accuracy = accuracy_score(y_test_prep, y_pred_qsvm)
            
            # Train classical SVM for comparison
            classical_svm = SVC(kernel='rbf', C=self.C, gamma=self.gamma)
            classical_svm.fit(X_train, y_train)
            y_pred_classical = classical_svm.predict(X_test)
            classical_accuracy = accuracy_score(y_test, y_pred_classical)
            
            results.update({
                'qsvm_test_accuracy': qsvm_accuracy,
                'classical_test_accuracy': classical_accuracy,
                'qsvm_predictions': y_pred_qsvm,
                'classical_predictions': y_pred_classical
            })
        
        return results
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data
        
        Args:
            X (np.ndarray): Input features
            
        Returns:
            np.ndarray: Predictions
        """
        if self.classical_svm is None:
            raise ValueError("Model must be trained before making predictions")
        
        X_prep, _ = self.prepare_data(X, np.zeros(len(X)))
        
        # Compute kernel matrix with training data
        # For simplicity, we'll use a subset of training data
        if hasattr(self, '_X_train_prep'):
            test_kernel = self._compute_quantum_kernel(X_prep, self._X_train_prep)
            return self.classical_svm.predict(test_kernel)
        else:
            raise ValueError("Training data not available for prediction")
    
    def visualize_kernel_matrix(self, title: str = "Quantum Kernel Matrix"):
        """Visualize the quantum kernel matrix"""
        if self.kernel_matrix is None:
            print("No kernel matrix available. Train the model first.")
            return
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(self.kernel_matrix, annot=False, cmap='viridis', 
                   square=True, cbar_kws={'label': 'Kernel Value'})
        plt.title(title)
        plt.xlabel('Training Sample Index')
        plt.ylabel('Training Sample Index')
        plt.tight_layout()
        plt.show()
        
        # Print kernel matrix statistics
        print(f"Kernel Matrix Statistics:")
        print(f"  Shape: {self.kernel_matrix.shape}")
        print(f"  Min value: {self.kernel_matrix.min():.4f}")
        print(f"  Max value: {self.kernel_matrix.max():.4f}")
        print(f"  Mean value: {self.kernel_matrix.mean():.4f}")
        print(f"  Std value: {self.kernel_matrix.std():.4f}")
    
    def visualize_feature_map(self, title: str = "Quantum Feature Map"):
        """Visualize the quantum feature map circuit"""
        if self.feature_map is None:
            print("Feature map not built yet")
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        self.feature_map.draw(output='mpl', ax=ax)
        ax.set_title(title)
        plt.tight_layout()
        plt.show()
    
    def plot_decision_boundary(self, X: np.ndarray, y: np.ndarray,
                            resolution: int = 25, title: str = "QSVM Decision Boundary"):
        """
        Plot decision boundary

        Args:
            X (np.ndarray): Input features
            y (np.ndarray): True labels
            resolution (int): Resolution of the grid (lower -> faster)
            title (str): Plot title
        """
        if self.classical_svm is None:
            print("Model must be trained first")
            return

        # Create a mesh grid
        x_min, x_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
        y_min, y_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution),
                            np.linspace(y_min, y_max, resolution))

        # Make predictions on the grid
        grid_points = np.c_[xx.ravel(), yy.ravel()]

        try:
            Z = self.predict(grid_points)
            Z = Z.reshape(xx.shape)
        except Exception as e:
            print(f"Error computing QSVM predictions for decision boundary: {e}")
            print("Try reducing the resolution or ensure the model was trained correctly.")
            return

        # Plot
        plt.figure(figsize=(10, 8))

        # Quantum SVM decision boundary
        plt.contourf(xx, yy, Z, alpha=0.4, cmap='viridis')
        scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', s=50, edgecolors='black')
        plt.colorbar(scatter)
        plt.title(title)
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    
    def analyze_kernel_properties(self) -> Dict[str, Any]:
        """Analyze properties of the quantum kernel"""
        if self.kernel_matrix is None:
            return {}
        
        # Compute eigenvalues
        eigenvalues = np.linalg.eigvals(self.kernel_matrix)
        
        # Check if kernel is positive definite
        is_positive_definite = np.all(eigenvalues > 1e-10)
        
        # Compute condition number
        condition_number = np.linalg.cond(self.kernel_matrix)
        
        return {
            'n_qubits': self.n_qubits,
            'feature_map_type': self.feature_map_type,
            'reps': self.reps,
            'kernel_matrix_shape': self.kernel_matrix.shape,
            'is_positive_definite': is_positive_definite,
            'condition_number': condition_number,
            'min_eigenvalue': np.min(eigenvalues),
            'max_eigenvalue': np.max(eigenvalues),
            'eigenvalue_ratio': np.max(eigenvalues) / np.min(eigenvalues) if np.min(eigenvalues) > 0 else np.inf
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the model"""
        return {
            'n_qubits': self.n_qubits,
            'feature_map_type': self.feature_map_type,
            'reps': self.reps,
            'C': self.C,
            'gamma': self.gamma,
            'feature_map_depth': self.feature_map.depth() if self.feature_map else 0,
            'feature_map_gate_count': len(self.feature_map.data) if self.feature_map else 0
        }

def main():
    """Example usage of the SimpleQuantumSVM"""
    from sklearn.datasets import make_moons
    from sklearn.model_selection import train_test_split
    
    # Generate data
    X, y = make_moons(n_samples=100, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Create and train QSVM
    qsvm = SimpleQuantumSVM(n_qubits=2, feature_map_type='ZZ', reps=2, C=1.0)
    
    print("QSVM Model Info:")
    for key, value in qsvm.get_model_info().items():
        print(f"  {key}: {value}")
    
    # Train the model
    results = qsvm.train(X_train, y_train, X_test, y_test)
    
    print(f"\nTraining Results:")
    print(f"  Training time: {results['training_time']:.2f} seconds")
    print(f"  QSVM test accuracy: {results['qsvm_test_accuracy']:.4f}")
    print(f"  Classical SVM test accuracy: {results['classical_test_accuracy']:.4f}")
    print(f"  Number of support vectors: {results['n_support_vectors']}")
    
    # Visualize results
    qsvm.visualize_feature_map()
    qsvm.visualize_kernel_matrix()
    qsvm.plot_decision_boundary(X_test, y_test)
    
    # Analyze kernel properties
    kernel_props = qsvm.analyze_kernel_properties()
    print(f"\nKernel Properties:")
    for key, value in kernel_props.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    main()
