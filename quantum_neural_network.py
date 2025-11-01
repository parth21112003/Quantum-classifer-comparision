"""
Quantum Neural Network (QNN) Classifier
Implements a Parameterized Quantum Circuit for classification
"""

import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.neural_networks import SamplerQNN, EstimatorQNN
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.circuit.library import RawFeatureVector
from scipy.optimize import minimize
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
from typing import List, Tuple, Optional, Dict, Any
import time

class QuantumNeuralNetwork:
    def __init__(self, n_qubits: int = 2, n_layers: int = 2, 
                 optimizer: str = 'COBYLA', max_iterations: int = 100,
                 encoding_type: str = 'angle'):
        """
        Initialize the Quantum Neural Network
        
        Args:
            n_qubits (int): Number of qubits
            n_layers (int): Number of variational layers
            optimizer (str): Optimizer to use ('COBYLA', 'SPSA', 'ADAM')
            max_iterations (int): Maximum number of optimization iterations
            encoding_type (str): Type of data encoding
        """
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.optimizer_name = optimizer
        self.max_iterations = max_iterations
        self.encoding_type = encoding_type
        
        # Initialize components
        self.feature_map = None
        self.ansatz = None
        self.qnn = None
        self.vqc = None
        self.optimizer = None
        self.training_history = []
        self.decision_boundary_history = []
        
        # Results
        self.trained_weights = None
        self.training_time = 0
        self.test_accuracy = 0
        
        self._setup_optimizer()
        self._build_circuit()
    
    def _setup_optimizer(self):
        """Setup the optimizer"""
        if self.optimizer_name == 'COBYLA':
            self.optimizer = 'COBYLA'
        elif self.optimizer_name == 'SPSA':
            self.optimizer = 'SPSA'
        elif self.optimizer_name == 'ADAM':
            self.optimizer = 'ADAM'
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer_name}")
    
    def _build_circuit(self):
        """Build the quantum circuit components"""
        # Feature map for data encoding
        if self.encoding_type == 'angle':
            self.feature_map = self._create_angle_feature_map()
        else:
            self.feature_map = RawFeatureVector(feature_dimension=2**self.n_qubits)
        
        # Variational ansatz
        self.ansatz = self._create_variational_ansatz()
        
        # Create the quantum neural network
        self.qnn = SamplerQNN(
            circuit=self.ansatz,
            input_params=self.feature_map.parameters,
            weight_params=self.ansatz.parameters,
            interpret=lambda x: np.argmax(x)
        )
        
        # Create VQC with a simple optimizer
        try:
            from qiskit.algorithms.optimizers import COBYLA
            optimizer = COBYLA(maxiter=self.max_iterations)
        except ImportError:
            # Fallback to a simple optimizer
            optimizer = None
        
        self.vqc = VQC(
            feature_map=self.feature_map,
            ansatz=self.ansatz,
            optimizer=optimizer,
            callback=self._callback
        )
    
    def _create_angle_feature_map(self) -> QuantumCircuit:
        """Create angle encoding feature map"""
        feature_map = QuantumCircuit(self.n_qubits)
        
        # Add parameters for each feature
        for i in range(self.n_qubits):
            param = Parameter(f'x{i}')
            feature_map.ry(param, i)
        
        return feature_map
    
    def _create_variational_ansatz(self) -> QuantumCircuit:
        """Create variational ansatz circuit"""
        ansatz = QuantumCircuit(self.n_qubits)
        
        # Add variational layers
        for layer in range(self.n_layers):
            # Rotation gates
            for i in range(self.n_qubits):
                param_y = Parameter(f'θ_y_{layer}_{i}')
                param_z = Parameter(f'θ_z_{layer}_{i}')
                ansatz.ry(param_y, i)
                ansatz.rz(param_z, i)
            
            # Entangling gates
            for i in range(self.n_qubits - 1):
                ansatz.cx(i, i + 1)
            
            # Ring connectivity
            if self.n_qubits > 2:
                ansatz.cx(self.n_qubits - 1, 0)
        
        return ansatz
    
    def _callback(self, weights, obj_func_eval):
        """Callback function for optimization tracking"""
        self.training_history.append(obj_func_eval)
    
    def prepare_data(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare data for quantum encoding
        
        Args:
            X (np.ndarray): Input features
            y (np.ndarray): Target labels
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Prepared data
        """
        # Normalize data for quantum encoding
        if self.encoding_type == 'angle':
            # Normalize to [0, π] for angle encoding
            X_prepared = (X - X.min()) / (X.max() - X.min()) * np.pi
        else:
            # For amplitude encoding, normalize to unit vectors
            X_prepared = X / np.linalg.norm(X, axis=1, keepdims=True)
        
        return X_prepared, y
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_test: np.ndarray = None, y_test: np.ndarray = None) -> Dict[str, Any]:
        """
        Train the quantum neural network
        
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
        
        # Train the VQC
        self.vqc.fit(X_train_prep, y_train_prep)
        
        self.training_time = time.time() - start_time
        self.trained_weights = self.vqc.weights
        
        # Evaluate on test set if provided
        results = {
            'training_time': self.training_time,
            'training_history': self.training_history,
            'trained_weights': self.trained_weights
        }
        
        if X_test is not None and y_test is not None:
            X_test_prep, y_test_prep = self.prepare_data(X_test, y_test)
            y_pred = self.vqc.predict(X_test_prep)
            self.test_accuracy = accuracy_score(y_test_prep, y_pred)
            results['test_accuracy'] = self.test_accuracy
            results['predictions'] = y_pred
        
        return results
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data
        
        Args:
            X (np.ndarray): Input features
            
        Returns:
            np.ndarray: Predictions
        """
        if self.vqc is None:
            raise ValueError("Model must be trained before making predictions")
        
        X_prep, _ = self.prepare_data(X, np.zeros(len(X)))
        return self.vqc.predict(X_prep)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities
        
        Args:
            X (np.ndarray): Input features
            
        Returns:
            np.ndarray: Prediction probabilities
        """
        if self.vqc is None:
            raise ValueError("Model must be trained before making predictions")
        
        X_prep, _ = self.prepare_data(X, np.zeros(len(X)))
        return self.vqc.predict_proba(X_prep)
    
    def visualize_training_progress(self):
        """Visualize training progress"""
        if not self.training_history:
            print("No training history available")
            return
        
        plt.figure(figsize=(12, 4))
        
        # Training loss
        plt.subplot(1, 2, 1)
        plt.plot(self.training_history, 'b-', linewidth=2)
        plt.title('QNN Training Progress')
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        
        # Training loss (log scale)
        plt.subplot(1, 2, 2)
        plt.semilogy(self.training_history, 'r-', linewidth=2)
        plt.title('QNN Training Progress (Log Scale)')
        plt.xlabel('Iteration')
        plt.ylabel('Loss (log scale)')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def visualize_circuit(self, title: str = "QNN Circuit"):
        """Visualize the quantum circuit"""
        if self.ansatz is None:
            print("Circuit not built yet")
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        self.ansatz.draw(output='mpl', ax=ax)
        ax.set_title(title)
        plt.tight_layout()
        plt.show()
    
    def plot_decision_boundary(self, X: np.ndarray, y: np.ndarray, 
                              resolution: int = 50, title: str = "QNN Decision Boundary"):
        """
        Plot decision boundary
        
        Args:
            X (np.ndarray): Input features
            y (np.ndarray): True labels
            resolution (int): Resolution of the grid
            title (str): Plot title
        """
        if self.vqc is None:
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
        plt.figure(figsize=(10, 8))
        plt.contourf(xx, yy, Z, alpha=0.4, cmap='viridis')
        scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', s=50, edgecolors='black')
        plt.colorbar(scatter)
        plt.title(title)
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def get_circuit_info(self) -> Dict[str, Any]:
        """Get information about the quantum circuit"""
        if self.ansatz is None:
            return {}
        
        return {
            'n_qubits': self.n_qubits,
            'n_layers': self.n_layers,
            'n_parameters': len(self.ansatz.parameters),
            'circuit_depth': self.ansatz.depth(),
            'gate_count': len(self.ansatz.data),
            'encoding_type': self.encoding_type,
            'optimizer': self.optimizer_name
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
        if self.vqc is None:
            raise ValueError("Model must be trained before evaluation")
        
        y_pred = self.predict(X_test)
        
        results = {
            'accuracy': accuracy_score(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'predictions': y_pred.tolist()
        }
        
        return results

def main():
    """Example usage of the QuantumNeuralNetwork"""
    from sklearn.datasets import make_moons
    from sklearn.model_selection import train_test_split
    
    # Generate data
    X, y = make_moons(n_samples=100, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Create and train QNN
    qnn = QuantumNeuralNetwork(n_qubits=2, n_layers=2, optimizer='COBYLA', max_iterations=50)
    
    print("QNN Circuit Info:")
    for key, value in qnn.get_circuit_info().items():
        print(f"  {key}: {value}")
    
    # Train the model
    results = qnn.train(X_train, y_train, X_test, y_test)
    
    print(f"\nTraining Results:")
    print(f"  Training time: {results['training_time']:.2f} seconds")
    print(f"  Test accuracy: {results['test_accuracy']:.4f}")
    
    # Visualize results
    qnn.visualize_training_progress()
    qnn.visualize_circuit()
    qnn.plot_decision_boundary(X_test, y_test)
    
    # Evaluate model
    evaluation = qnn.evaluate_model(X_test, y_test)
    print(f"\nModel Evaluation:")
    print(f"  Accuracy: {evaluation['accuracy']:.4f}")
    print(f"  Classification Report:")
    for class_label, metrics in evaluation['classification_report'].items():
        if isinstance(metrics, dict):
            print(f"    Class {class_label}: {metrics}")

if __name__ == "__main__":
    main()
