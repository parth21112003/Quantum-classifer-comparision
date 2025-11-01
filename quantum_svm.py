"""
Quantum Support Vector Machine (QSVM) Classifier
Implements quantum kernel methods for classification
"""

import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import ZZFeatureMap, PauliFeatureMap, EfficientSU2
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVM
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
import seaborn as sns
from typing import List, Tuple, Optional, Dict, Any
import time

class QuantumSVM:
    def __init__(self, n_qubits: int = 2, feature_map_type: str = 'ZZ', 
                 reps: int = 2, C: float = 1.0, gamma: str = 'scale'):
        """
        Initialize the Quantum SVM
        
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
        self.quantum_kernel = None
        self.qsvm = None
        self.classical_svm = None
        
        # Results
        self.kernel_matrix = None
        self.training_time = 0
        self.test_accuracy = 0
        self.support_vectors = None
        
        self._build_feature_map()
        self._build_kernel()
    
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
    
    def _build_kernel(self):
        """Build the quantum kernel"""
        self.quantum_kernel = FidelityQuantumKernel(feature_map=self.feature_map)
        
        # Create QSVM
        self.qsvm = QSVM(quantum_kernel=self.quantum_kernel)
        
        # Create classical SVM for comparison
        self.classical_svm = SVC(kernel='rbf', C=self.C, gamma=self.gamma)
    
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
        
        # Train quantum SVM
        self.qsvm.fit(X_train_prep, y_train_prep)
        
        # Train classical SVM for comparison
        self.classical_svm.fit(X_train, y_train)
        
        self.training_time = time.time() - start_time
        
        # Compute kernel matrix
        self.kernel_matrix = self.quantum_kernel.evaluate(X_train_prep)
        
        # Get support vectors
        self.support_vectors = self.qsvm.support_vectors_
        
        # Evaluate on test set if provided
        results = {
            'training_time': self.training_time,
            'kernel_matrix': self.kernel_matrix,
            'support_vectors': self.support_vectors,
            'n_support_vectors': len(self.support_vectors) if self.support_vectors is not None else 0
        }
        
        if X_test is not None and y_test is not None:
            X_test_prep, y_test_prep = self.prepare_data(X_test, y_test)
            
            # Quantum SVM predictions
            y_pred_qsvm = self.qsvm.predict(X_test_prep)
            qsvm_accuracy = accuracy_score(y_test_prep, y_pred_qsvm)
            
            # Classical SVM predictions
            y_pred_classical = self.classical_svm.predict(X_test)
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
        if self.qsvm is None:
            raise ValueError("Model must be trained before making predictions")
        
        X_prep, _ = self.prepare_data(X, np.zeros(len(X)))
        return self.qsvm.predict(X_prep)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities (distance to decision boundary)
        
        Args:
            X (np.ndarray): Input features
            
        Returns:
            np.ndarray: Decision function values
        """
        if self.qsvm is None:
            raise ValueError("Model must be trained before making predictions")
        
        X_prep, _ = self.prepare_data(X, np.zeros(len(X)))
        return self.qsvm.decision_function(X_prep)
    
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
                              resolution: int = 50, title: str = "QSVM Decision Boundary"):
        """
        Plot decision boundary
        
        Args:
            X (np.ndarray): Input features
            y (np.ndarray): True labels
            resolution (int): Resolution of the grid
            title (str): Plot title
        """
        if self.qsvm is None:
            print("Model must be trained first")
            return
        
        # Create a mesh grid
        x_min, x_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
        y_min, y_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution),
                            np.linspace(y_min, y_max, resolution))
        
        # Make predictions on the grid
        grid_points = np.c_[xx.ravel(), yy.ravel()]
        Z = self.predict(grid_points)
        Z = Z.reshape(xx.shape)
        
        # Plot
        plt.figure(figsize=(12, 5))
        
        # Quantum SVM decision boundary
        plt.subplot(1, 2, 1)
        plt.contourf(xx, yy, Z, alpha=0.4, cmap='viridis')
        scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', s=50, edgecolors='black')
        plt.colorbar(scatter)
        plt.title(f"{title} (Quantum)")
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.grid(True, alpha=0.3)
        
        # Classical SVM decision boundary
        plt.subplot(1, 2, 2)
        Z_classical = self.classical_svm.predict(grid_points)
        Z_classical = Z_classical.reshape(xx.shape)
        plt.contourf(xx, yy, Z_classical, alpha=0.4, cmap='viridis')
        scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', s=50, edgecolors='black')
        plt.colorbar(scatter)
        plt.title(f"{title} (Classical)")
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
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> Dict[str, Any]:
        """
        Perform cross-validation
        
        Args:
            X (np.ndarray): Input features
            y (np.ndarray): Target labels
            cv (int): Number of cross-validation folds
            
        Returns:
            Dict[str, Any]: Cross-validation results
        """
        X_prep, y_prep = self.prepare_data(X, y)
        
        # Quantum SVM cross-validation
        qsvm_scores = cross_val_score(self.qsvm, X_prep, y_prep, cv=cv, scoring='accuracy')
        
        # Classical SVM cross-validation
        classical_scores = cross_val_score(self.classical_svm, X, y, cv=cv, scoring='accuracy')
        
        return {
            'qsvm_cv_scores': qsvm_scores.tolist(),
            'qsvm_cv_mean': qsvm_scores.mean(),
            'qsvm_cv_std': qsvm_scores.std(),
            'classical_cv_scores': classical_scores.tolist(),
            'classical_cv_mean': classical_scores.mean(),
            'classical_cv_std': classical_scores.std()
        }
    
    def evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate the trained model
        
        Args:
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test labels
            
        Returns:
            Dict[str, Any]: Evaluation results
        """
        if self.qsvm is None:
            raise ValueError("Model must be trained before evaluation")
        
        X_test_prep, y_test_prep = self.prepare_data(X_test, y_test)
        
        # Quantum SVM evaluation
        y_pred_qsvm = self.predict(X_test_prep)
        qsvm_results = {
            'accuracy': accuracy_score(y_test_prep, y_pred_qsvm),
            'classification_report': classification_report(y_test_prep, y_pred_qsvm, output_dict=True),
            'confusion_matrix': confusion_matrix(y_test_prep, y_pred_qsvm).tolist(),
            'predictions': y_pred_qsvm.tolist()
        }
        
        # Classical SVM evaluation
        y_pred_classical = self.classical_svm.predict(X_test)
        classical_results = {
            'accuracy': accuracy_score(y_test, y_pred_classical),
            'classification_report': classification_report(y_test, y_pred_classical, output_dict=True),
            'confusion_matrix': confusion_matrix(y_test, y_pred_classical).tolist(),
            'predictions': y_pred_classical.tolist()
        }
        
        return {
            'quantum_svm': qsvm_results,
            'classical_svm': classical_results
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
    """Example usage of the QuantumSVM"""
    from sklearn.datasets import make_moons
    from sklearn.model_selection import train_test_split
    
    # Generate data
    X, y = make_moons(n_samples=100, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Create and train QSVM
    qsvm = QuantumSVM(n_qubits=2, feature_map_type='ZZ', reps=2, C=1.0)
    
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
    
    # Evaluate model
    evaluation = qsvm.evaluate_model(X_test, y_test)
    print(f"\nModel Evaluation:")
    print(f"  QSVM Accuracy: {evaluation['quantum_svm']['accuracy']:.4f}")
    print(f"  Classical SVM Accuracy: {evaluation['classical_svm']['accuracy']:.4f}")

if __name__ == "__main__":
    main()
