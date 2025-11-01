"""
Demo script for Quantum Data Visualizer and Classifier
Quick demonstration of the main features
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def run_demo():
    """Run a comprehensive demo of the quantum ML system"""
    print("Quantum Data Visualizer and Classifier - Demo")
    print("=" * 50)
    
    # Step 1: Generate and preprocess data
    print("\n1. Generating and preprocessing data...")
    from data_preprocessing import DataPreprocessor
    
    # Use larger dataset for comprehensive analysis
    preprocessor = DataPreprocessor(dataset_type='moons', n_samples=500, noise=0.15, random_state=42)
    X, y = preprocessor.generate_dataset()
    X_normalized = preprocessor.normalize_data(method='quantum')
    X_train, X_test, y_train, y_test = preprocessor.split_data()
    
    print(f"   Dataset shape: {X.shape}")
    print(f"   Training samples: {len(X_train)}")
    print(f"   Test samples: {len(X_test)}")
    
    # Visualize dataset
    preprocessor.visualize_dataset("Complete Analysis - Moons Dataset")
    
    # Step 2: Quantum encoding demonstration
    print("\n2. Demonstrating quantum encoding...")
    from quantum_encoding import QuantumEncoder
    
    encoder = QuantumEncoder(n_qubits=2, encoding_type='angle')
    circuits = encoder.encode_data(X_normalized[:10])  # Use first 10 samples for visualization
    states = encoder.get_quantum_states(circuits)
    
    print(f"   Encoded {len(circuits)} data points into quantum circuits")
    print(f"   Generated {len(states)} quantum states")
    
    # Visualize first circuit and state
    encoder.visualize_circuit(circuits[0], "Complete Analysis - First Data Point Encoding")
    encoder.visualize_state(states[0], "Complete Analysis - First Quantum State")
    
    # Step 3: Quantum Neural Network
    print("\n3. Training Quantum Neural Network...")
    from quantum_neural_network_simple import SimpleQuantumNeuralNetwork
    
    # Use more iterations and layers for better performance on larger dataset
    qnn = SimpleQuantumNeuralNetwork(n_qubits=2, n_layers=3, max_iterations=100)
    qnn_results = qnn.train(X_train, y_train, X_test, y_test)
    
    print(f"   QNN Training time: {qnn_results['training_time']:.2f} seconds")
    print(f"   QNN Test accuracy: {qnn_results['test_accuracy']:.4f}")
    
    # Visualize QNN results
    qnn.visualize_training_progress()
    qnn.plot_decision_boundary(X_test, y_test, title="Complete Analysis - QNN Decision Boundary")
    
    # Step 4: Quantum Support Vector Machine
    print("\n4. Training Quantum Support Vector Machine...")
    from quantum_svm_simple import SimpleQuantumSVM
    
    # Use more repetitions for better feature mapping on larger dataset
    qsvm = SimpleQuantumSVM(n_qubits=2, feature_map_type='ZZ', reps=3, C=10.0)
    qsvm_results = qsvm.train(X_train, y_train, X_test, y_test)
    
    print(f"   QSVM Training time: {qsvm_results['training_time']:.2f} seconds")
    print(f"   QSVM Test accuracy: {qsvm_results['qsvm_test_accuracy']:.4f}")
    
    # Visualize QSVM results
    qsvm.visualize_kernel_matrix(title="Complete Analysis - Quantum Kernel Matrix")
    qsvm.plot_decision_boundary(X_test, y_test, title="Complete Analysis - QSVM Decision Boundary")
    
    # Step 5: Performance analysis
    print("\n5. Running comprehensive performance analysis...")
    from performance_analysis import PerformanceAnalyzer
    
    analyzer = PerformanceAnalyzer()
    analysis_results = analyzer.run_comprehensive_comparison(
        X_train, y_train, X_test, y_test, "Complete Moons Dataset Analysis"
    )
    
    # Create performance dashboard
    analyzer.create_performance_dashboard(analysis_results)
    
    # Generate and display report
    report = analyzer.generate_report(analysis_results)
    print("\n" + "="*60)
    print("COMPREHENSIVE PERFORMANCE ANALYSIS REPORT")
    print("="*60)
    print(report)
    
    print("\nDemo completed successfully!")
    print("Check the generated plots for visualizations.")

def run_quick_demo():
    """Run a quick demo with minimal output"""
    print("Quick Demo - Quantum ML Classifier")
    print("=" * 40)
    
    # Generate larger dataset for better results
    X, y = make_moons(n_samples=200, noise=0.15, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Normalize data
    X_train_norm = (X_train - X_train.min()) / (X_train.max() - X_train.min()) * np.pi
    X_test_norm = (X_test - X_test.min()) / (X_test.max() - X_test.min()) * np.pi
    
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    
    # Quick QNN test
    print("\nTesting Quantum Neural Network...")
    from quantum_neural_network_simple import SimpleQuantumNeuralNetwork
    
    qnn = SimpleQuantumNeuralNetwork(n_qubits=2, n_layers=2, max_iterations=50)
    qnn_results = qnn.train(X_train_norm, y_train, X_test_norm, y_test)
    
    print(f"QNN Accuracy: {qnn_results['test_accuracy']:.3f}")
    print(f"QNN Time: {qnn_results['training_time']:.2f}s")
    
    # Quick QSVM test
    print("\nTesting Quantum SVM...")
    from quantum_svm_simple import SimpleQuantumSVM
    
    qsvm = SimpleQuantumSVM(n_qubits=2, feature_map_type='ZZ', reps=2, C=5.0)
    qsvm_results = qsvm.train(X_train_norm, y_train, X_test_norm, y_test)
    
    print(f"QSVM Accuracy: {qsvm_results['qsvm_test_accuracy']:.3f}")
    print(f"QSVM Time: {qsvm_results['training_time']:.2f}s")
    
    print("\nQuick demo completed!")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--quick':
        run_quick_demo()
    else:
        run_demo()
