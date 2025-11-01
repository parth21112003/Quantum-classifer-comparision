"""
Quantum State Encoding and Visualization Module
Implements amplitude and angle encoding for classical data to quantum states
"""

import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit.visualization import plot_state_city, plot_histogram, plot_bloch_multivector
from qiskit.circuit.library import ZZFeatureMap, PauliFeatureMap
import seaborn as sns
from typing import List, Tuple, Optional

class QuantumEncoder:
    def __init__(self, n_qubits: int = 2, encoding_type: str = 'angle'):
        """
        Initialize the quantum encoder
        
        Args:
            n_qubits (int): Number of qubits to use
            encoding_type (str): Type of encoding ('angle', 'amplitude', 'pauli')
        """
        self.n_qubits = n_qubits
        self.encoding_type = encoding_type
        self.circuits = []
        self.states = []
        
    def angle_encoding(self, data: np.ndarray) -> List[QuantumCircuit]:
        """
        Encode classical data using angle encoding
        
        Args:
            data (np.ndarray): Input data points
            
        Returns:
            List[QuantumCircuit]: List of quantum circuits for each data point
        """
        circuits = []
        
        for point in data:
            qc = QuantumCircuit(self.n_qubits)
            
            # Apply rotation gates based on data values
            for i, value in enumerate(point[:self.n_qubits]):
                qc.ry(value, i)
            
            # If we have more data dimensions than qubits, use additional rotations
            if len(point) > self.n_qubits:
                for i, value in enumerate(point[self.n_qubits:]):
                    qubit_idx = i % self.n_qubits
                    qc.rz(value, qubit_idx)
            
            circuits.append(qc)
        
        self.circuits = circuits
        return circuits
    
    def amplitude_encoding(self, data: np.ndarray) -> List[QuantumCircuit]:
        """
        Encode classical data using amplitude encoding
        
        Args:
            data (np.ndarray): Input data points
            
        Returns:
            List[QuantumCircuit]: List of quantum circuits for each data point
        """
        circuits = []
        
        for point in data:
            # Normalize the data point
            normalized_point = point / np.linalg.norm(point)
            
            # Create quantum circuit
            qc = QuantumCircuit(self.n_qubits)
            
            # For amplitude encoding, we need to prepare the state
            # This is a simplified version - in practice, you'd use more sophisticated methods
            for i, amplitude in enumerate(normalized_point[:2**self.n_qubits]):
                if i < 2**self.n_qubits and amplitude != 0:
                    # Convert index to binary and apply X gates
                    binary = format(i, f'0{self.n_qubits}b')
                    for j, bit in enumerate(binary):
                        if bit == '1':
                            qc.x(j)
                    
                    # Apply rotation based on amplitude
                    angle = 2 * np.arccos(abs(amplitude))
                    qc.ry(angle, 0)
                    
                    # Reset for next iteration
                    for j, bit in enumerate(binary):
                        if bit == '1':
                            qc.x(j)
            
            circuits.append(qc)
        
        self.circuits = circuits
        return circuits
    
    def pauli_encoding(self, data: np.ndarray) -> List[QuantumCircuit]:
        """
        Encode classical data using Pauli feature map
        
        Args:
            data (np.ndarray): Input data points
            
        Returns:
            List[QuantumCircuit]: List of quantum circuits for each data point
        """
        circuits = []
        
        for point in data:
            # Use Qiskit's built-in Pauli feature map
            feature_map = PauliFeatureMap(feature_dimension=len(point), reps=1)
            
            # Create parameterized circuit
            qc = QuantumCircuit(self.n_qubits)
            
            # Apply the feature map with data as parameters
            for i, value in enumerate(point):
                if i < self.n_qubits:
                    qc.ry(value, i)
                else:
                    # Apply additional rotations for higher dimensions
                    qubit_idx = i % self.n_qubits
                    qc.rz(value, qubit_idx)
            
            circuits.append(qc)
        
        self.circuits = circuits
        return circuits
    
    def encode_data(self, data: np.ndarray) -> List[QuantumCircuit]:
        """
        Encode data using the specified encoding method
        
        Args:
            data (np.ndarray): Input data points
            
        Returns:
            List[QuantumCircuit]: List of quantum circuits
        """
        if self.encoding_type == 'angle':
            return self.angle_encoding(data)
        elif self.encoding_type == 'amplitude':
            return self.amplitude_encoding(data)
        elif self.encoding_type == 'pauli':
            return self.pauli_encoding(data)
        else:
            raise ValueError(f"Unknown encoding type: {self.encoding_type}")
    
    def get_quantum_states(self, circuits: List[QuantumCircuit]) -> List[Statevector]:
        """
        Get quantum states from circuits
        
        Args:
            circuits (List[QuantumCircuit]): List of quantum circuits
            
        Returns:
            List[Statevector]: List of quantum states
        """
        states = []
        for qc in circuits:
            state = Statevector.from_instruction(qc)
            states.append(state)
        
        self.states = states
        return states
    
    def visualize_circuit(self, circuit: QuantumCircuit, title: str = "Quantum Circuit"):
        """
        Visualize a quantum circuit
        
        Args:
            circuit (QuantumCircuit): Circuit to visualize
            title (str): Title for the plot
        """
        fig, ax = plt.subplots(figsize=(10, 4))
        circuit.draw(output='mpl', ax=ax)
        ax.set_title(title)
        plt.tight_layout()
        plt.show()
    
    def visualize_state(self, state: Statevector, title: str = "Quantum State"):
        """
        Visualize a quantum state
        
        Args:
            state (Statevector): Quantum state to visualize
            title (str): Title for the plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # State vector visualization - use manual plotting instead of plot_state_city
        state_data = state.data
        real_parts = np.real(state_data)
        imag_parts = np.imag(state_data)
        
        # Plot real and imaginary parts
        x_pos = np.arange(len(state_data))
        ax1.bar(x_pos - 0.2, real_parts, 0.4, label='Real', alpha=0.7)
        ax1.bar(x_pos + 0.2, imag_parts, 0.4, label='Imaginary', alpha=0.7)
        ax1.set_title(f"{title} - State Vector")
        ax1.set_xlabel("Computational Basis State")
        ax1.set_ylabel("Amplitude")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Bloch sphere visualization (for single qubit states)
        if len(state) == 2:
            try:
                plot_bloch_multivector(state, ax=ax2)
                ax2.set_title(f"{title} - Bloch Sphere")
            except:
                # Fallback to probability distribution if Bloch sphere fails
                probs = state.probabilities()
                ax2.bar(range(len(probs)), probs, alpha=0.7)
                ax2.set_title(f"{title} - Probability Distribution")
                ax2.set_xlabel("Computational Basis State")
                ax2.set_ylabel("Probability")
        else:
            # For multi-qubit states, show probability distribution
            probs = state.probabilities()
            ax2.bar(range(len(probs)), probs, alpha=0.7)
            ax2.set_title(f"{title} - Probability Distribution")
            ax2.set_xlabel("Computational Basis State")
            ax2.set_ylabel("Probability")
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def visualize_encoding_comparison(self, data: np.ndarray, sample_indices: List[int] = None):
        """
        Visualize different encoding methods for comparison
        
        Args:
            data (np.ndarray): Input data
            sample_indices (List[int]): Indices of samples to visualize
        """
        if sample_indices is None:
            sample_indices = [0, 1, 2] if len(data) >= 3 else list(range(len(data)))
        
        encoding_types = ['angle', 'amplitude', 'pauli']
        
        fig, axes = plt.subplots(len(sample_indices), len(encoding_types), 
                                figsize=(15, 5 * len(sample_indices)))
        
        if len(sample_indices) == 1:
            axes = axes.reshape(1, -1)
        
        for i, sample_idx in enumerate(sample_indices):
            for j, enc_type in enumerate(encoding_types):
                # Create encoder with different encoding type
                encoder = QuantumEncoder(n_qubits=self.n_qubits, encoding_type=enc_type)
                circuits = encoder.encode_data(data[sample_idx:sample_idx+1])
                states = encoder.get_quantum_states(circuits)
                
                # Visualize the state
                state = states[0]
                probs = state.probabilities()
                
                axes[i, j].bar(range(len(probs)), probs, alpha=0.7)
                axes[i, j].set_title(f"Sample {sample_idx} - {enc_type.title()} Encoding")
                axes[i, j].set_xlabel("Computational Basis State")
                axes[i, j].set_ylabel("Probability")
                axes[i, j].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def analyze_encoding_properties(self, data: np.ndarray) -> dict:
        """
        Analyze properties of different encoding methods
        
        Args:
            data (np.ndarray): Input data
            
        Returns:
            dict: Analysis results
        """
        results = {}
        
        for enc_type in ['angle', 'amplitude', 'pauli']:
            encoder = QuantumEncoder(n_qubits=self.n_qubits, encoding_type=enc_type)
            circuits = encoder.encode_data(data)
            states = encoder.get_quantum_states(circuits)
            
            # Calculate properties
            entropies = [state.entropy() for state in states]
            purities = [state.purity() for state in states]
            
            results[enc_type] = {
                'avg_entropy': np.mean(entropies),
                'std_entropy': np.std(entropies),
                'avg_purity': np.mean(purities),
                'std_purity': np.std(purities),
                'circuit_depth': np.mean([qc.depth() for qc in circuits]),
                'gate_count': np.mean([len(qc.data) for qc in circuits])
            }
        
        return results

def main():
    """Example usage of the QuantumEncoder"""
    # Generate sample data
    from sklearn.datasets import make_moons
    X, y = make_moons(n_samples=10, noise=0.1, random_state=42)
    
    # Normalize data for quantum encoding
    X_normalized = (X - X.min()) / (X.max() - X.min()) * np.pi
    
    # Create encoder
    encoder = QuantumEncoder(n_qubits=2, encoding_type='angle')
    
    # Encode data
    circuits = encoder.encode_data(X_normalized)
    states = encoder.get_quantum_states(circuits)
    
    # Visualize first circuit
    encoder.visualize_circuit(circuits[0], "First Data Point - Angle Encoding")
    
    # Visualize first state
    encoder.visualize_state(states[0], "First Data Point - Quantum State")
    
    # Compare encoding methods
    encoder.visualize_encoding_comparison(X_normalized)
    
    # Analyze encoding properties
    analysis = encoder.analyze_encoding_properties(X_normalized)
    print("Encoding Analysis:")
    for enc_type, props in analysis.items():
        print(f"\n{enc_type.title()} Encoding:")
        for prop, value in props.items():
            print(f"  {prop}: {value:.4f}")

if __name__ == "__main__":
    main()
