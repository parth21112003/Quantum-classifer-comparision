import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_moons, make_circles, make_classification
from sklearn.model_selection import train_test_split
import ipywidgets as widgets
from IPython.display import display, clear_output
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import DataPreprocessor
from quantum_encoding import QuantumEncoder
from quantum_neural_network_simple import SimpleQuantumNeuralNetwork
from quantum_svm_simple import SimpleQuantumSVM
from performance_analysis import PerformanceAnalyzer

class QuantumMLApp:
    def __init__(self):
        """Initialize the Quantum ML Application"""
        self.data_preprocessor = None
        self.quantum_encoder = None
        self.qnn = None
        self.qsvm = None
        self.analyzer = None
        
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.results = {}
        
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the user interface"""
        # Dataset selection
        self.dataset_widget = widgets.Dropdown(
            options=['moons', 'circles', 'classification'],
            value='moons',
            description='Dataset:',
            style={'description_width': 'initial'}
        )
        
        # Dataset parameters
        self.n_samples_widget = widgets.IntSlider(
            value=100,
            min=50,
            max=500,
            step=50,
            description='Samples:',
            style={'description_width': 'initial'}
        )
        
        self.noise_widget = widgets.FloatSlider(
            value=0.1,
            min=0.0,
            max=0.5,
            step=0.05,
            description='Noise:',
            style={'description_width': 'initial'}
        )
        
        # Quantum parameters
        self.n_qubits_widget = widgets.IntSlider(
            value=2,
            min=2,
            max=4,
            step=1,
            description='Qubits:',
            style={'description_width': 'initial'}
        )
        
        self.encoding_widget = widgets.Dropdown(
            options=['angle', 'amplitude', 'pauli'],
            value='angle',
            description='Encoding:',
            style={'description_width': 'initial'}
        )
        
        # QNN parameters
        self.qnn_layers_widget = widgets.IntSlider(
            value=2,
            min=1,
            max=5,
            step=1,
            description='QNN Layers:',
            style={'description_width': 'initial'}
        )
        
        self.qnn_optimizer_widget = widgets.Dropdown(
            options=['COBYLA', 'SPSA', 'ADAM'],
            value='COBYLA',
            description='QNN Optimizer:',
            style={'description_width': 'initial'}
        )
        
        self.qnn_iterations_widget = widgets.IntSlider(
            value=50,
            min=10,
            max=200,
            step=10,
            description='QNN Iterations:',
            style={'description_width': 'initial'}
        )
        
        # QSVM parameters
        self.qsvm_feature_map_widget = widgets.Dropdown(
            options=['ZZ', 'Pauli', 'Custom'],
            value='ZZ',
            description='QSVM Feature Map:',
            style={'description_width': 'initial'}
        )
        
        self.qsvm_reps_widget = widgets.IntSlider(
            value=2,
            min=1,
            max=5,
            step=1,
            description='QSVM Reps:',
            style={'description_width': 'initial'}
        )
        
        # Buttons
        self.generate_data_button = widgets.Button(
            description='Generate Dataset',
            button_style='primary',
            layout=widgets.Layout(width='150px')
        )
        
        self.visualize_encoding_button = widgets.Button(
            description='Visualize Encoding',
            button_style='info',
            layout=widgets.Layout(width='150px')
        )
        
        self.train_models_button = widgets.Button(
            description='Train Models',
            button_style='success',
            layout=widgets.Layout(width='150px')
        )
        
        self.analyze_performance_button = widgets.Button(
            description='Analyze Performance',
            button_style='warning',
            layout=widgets.Layout(width='150px')
        )
        
        self.run_full_analysis_button = widgets.Button(
            description='Run Full Analysis',
            button_style='danger',
            layout=widgets.Layout(width='150px')
        )
        
        # Output area
        self.output = widgets.Output()
        
        # Connect button events
        self.generate_data_button.on_click(self.generate_dataset)
        self.visualize_encoding_button.on_click(self.visualize_encoding)
        self.train_models_button.on_click(self.train_models)
        self.analyze_performance_button.on_click(self.analyze_performance)
        self.run_full_analysis_button.on_click(self.run_full_analysis)
        
        # Layout
        self.setup_layout()
    
    def setup_layout(self):
        """Setup the layout of the UI"""
        # Dataset controls
        dataset_controls = widgets.VBox([
            widgets.HTML("<h3>Dataset Configuration</h3>"),
            self.dataset_widget,
            self.n_samples_widget,
            self.noise_widget,
            self.generate_data_button
        ])
        
        # Quantum encoding controls
        encoding_controls = widgets.VBox([
            widgets.HTML("<h3>Quantum Encoding</h3>"),
            self.n_qubits_widget,
            self.encoding_widget,
            self.visualize_encoding_button
        ])
        
        # QNN controls
        qnn_controls = widgets.VBox([
            widgets.HTML("<h3>Quantum Neural Network</h3>"),
            self.qnn_layers_widget,
            self.qnn_optimizer_widget,
            self.qnn_iterations_widget
        ])
        
        # QSVM controls
        qsvm_controls = widgets.VBox([
            widgets.HTML("<h3>Quantum SVM</h3>"),
            self.qsvm_feature_map_widget,
            self.qsvm_reps_widget
        ])
        
        # Analysis controls
        analysis_controls = widgets.VBox([
            widgets.HTML("<h3>Analysis</h3>"),
            self.train_models_button,
            self.analyze_performance_button,
            self.run_full_analysis_button
        ])
        
        # Main layout
        controls = widgets.HBox([
            dataset_controls,
            encoding_controls,
            qnn_controls,
            qsvm_controls,
            analysis_controls
        ])
        
        self.app_layout = widgets.VBox([
            widgets.HTML("<h1>Quantum Data Visualizer and Classifier</h1>"),
            controls,
            self.output
        ])
    
    def display(self):
        """Display the application"""
        display(self.app_layout)
    
    def generate_dataset(self, button):
        """Generate and visualize the dataset"""
        with self.output:
            clear_output(wait=True)
            print("Generating dataset...")
            
            # Create data preprocessor
            self.data_preprocessor = DataPreprocessor(
                dataset_type=self.dataset_widget.value,
                n_samples=self.n_samples_widget.value,
                noise=self.noise_widget.value,
                random_state=42
            )
            
            # Generate dataset
            X, y = self.data_preprocessor.generate_dataset()
            
            # Normalize data
            X_normalized = self.data_preprocessor.normalize_data(method='quantum')
            
            # Split data
            self.X_train, self.X_test, self.y_train, self.y_test = self.data_preprocessor.split_data()
            
            # Visualize dataset
            self.data_preprocessor.visualize_dataset(f"{self.dataset_widget.value.title()} Dataset")
            
            # Print summary
            summary = self.data_preprocessor.get_data_summary()
            print(f"\nDataset Summary:")
            for key, value in summary.items():
                print(f"  {key}: {value}")
            
            print(f"\nDataset generated successfully!")
            print(f"Training samples: {len(self.X_train)}")
            print(f"Test samples: {len(self.X_test)}")
    
    def visualize_encoding(self, button):
        """Visualize quantum encoding"""
        if self.data_preprocessor is None:
            with self.output:
                print("Please generate dataset first!")
            return
        
        with self.output:
            clear_output(wait=True)
            print("Visualizing quantum encoding...")
            
            # Create quantum encoder
            self.quantum_encoder = QuantumEncoder(
                n_qubits=self.n_qubits_widget.value,
                encoding_type=self.encoding_widget.value
            )
            
            # Prepare data
            X_normalized = (self.X_train - self.X_train.min()) / (self.X_train.max() - self.X_train.min()) * np.pi
            
            # Encode data
            circuits = self.quantum_encoder.encode_data(X_normalized)
            states = self.quantum_encoder.get_quantum_states(circuits)
            
            # Visualize first few circuits and states
            print("Visualizing quantum circuits and states...")
            
            # Show first circuit
            self.quantum_encoder.visualize_circuit(circuits[0], f"First Data Point - {self.encoding_widget.value.title()} Encoding")
            
            # Show first state
            self.quantum_encoder.visualize_state(states[0], f"First Data Point - Quantum State")
            
            # Compare encoding methods
            self.quantum_encoder.visualize_encoding_comparison(X_normalized, [0, 1, 2])
            
            # Analyze encoding properties
            analysis = self.quantum_encoder.analyze_encoding_properties(X_normalized)
            print(f"\nEncoding Analysis:")
            for enc_type, props in analysis.items():
                print(f"\n{enc_type.title()} Encoding:")
                for prop, value in props.items():
                    print(f"  {prop}: {value:.4f}")
    
    def train_models(self, button):
        """Train and visualize Quantum Neural Network (QNN) and Quantum SVM (QSVM)"""
        if self.data_preprocessor is None:
            with self.output:
                print("Please generate dataset first!")
            return

        with self.output:
            clear_output(wait=True)
            print("Training quantum models...")
            print("=" * 50)

            # Normalize again for safety (like in demo.py)
            X_train_norm = (self.X_train - self.X_train.min()) / (self.X_train.max() - self.X_train.min()) * np.pi
            X_test_norm = (self.X_test - self.X_test.min()) / (self.X_test.max() - self.X_test.min()) * np.pi

            # --------------------------
            # Train Quantum Neural Network
            # --------------------------
            print("\nTraining Quantum Neural Network (QNN)...")
            from quantum_neural_network_simple import SimpleQuantumNeuralNetwork

            self.qnn = SimpleQuantumNeuralNetwork(
                n_qubits=self.n_qubits_widget.value,
                n_layers=self.qnn_layers_widget.value,
                max_iterations=self.qnn_iterations_widget.value,
                encoding_type=self.encoding_widget.value
            )

            qnn_results = self.qnn.train(X_train_norm, self.y_train, X_test_norm, self.y_test)
            print(f"QNN Training time: {qnn_results['training_time']:.2f} seconds")
            print(f"QNN Test accuracy: {qnn_results['test_accuracy']:.4f}")

            # Visualize QNN results
            try:
                self.qnn.visualize_training_progress()
                self.qnn.plot_decision_boundary(X_test_norm, self.y_test, title="QNN Decision Boundary")
            except Exception as e:
                print(f"QNN visualization error: {e}")

            # --------------------------
            # Train Quantum Support Vector Machine
            # --------------------------
            print("\Training Quantum Support Vector Machine (QSVM)...")
            from quantum_svm_simple import SimpleQuantumSVM

            self.qsvm = SimpleQuantumSVM(
                n_qubits=self.n_qubits_widget.value,
                feature_map_type=self.qsvm_feature_map_widget.value,
                reps=self.qsvm_reps_widget.value,
                C=10.0  # strong margin for better visuals, like in demo.py
            )

            qsvm_results = self.qsvm.train(X_train_norm, self.y_train, X_test_norm, self.y_test)
            print(f"QSVM Training time: {qsvm_results['training_time']:.2f} seconds")
            print(f"QSVM Test accuracy: {qsvm_results['qsvm_test_accuracy']:.4f}")

            # Visualize QSVM results (kernel + boundary)
            try:
                print("\n🔹 Visualizing QSVM Kernel Matrix...")
                self.qsvm.visualize_kernel_matrix(title="Quantum Kernel Matrix")

                print("\n🔹 Visualizing QSVM Decision Boundary...")
                self.qsvm.plot_decision_boundary(X_test_norm, self.y_test, title="QSVM Decision Boundary")
            except Exception as e:
                print(f"QSVM visualization error: {e}")

            # Store results for performance analysis
            self.results = {
                "qnn": qnn_results,
                "qsvm": qsvm_results
            }

            print("\nAll models trained and visualized successfully ")
            print("=" * 50)

    
    def analyze_performance(self, button):
        """Analyze model performance"""
        if not self.results:
            with self.output:
                print("Please train models first!")
            return
        
        with self.output:
            clear_output(wait=True)
            print("Analyzing performance...")
            
            # Create analyzer
            self.analyzer = PerformanceAnalyzer()
            
            # Run comprehensive comparison
            analysis_results = self.analyzer.run_comprehensive_comparison(
                self.X_train, self.y_train, self.X_test, self.y_test,
                f"{self.dataset_widget.value.title()} Dataset"
            )
            
            # Create performance dashboard
            self.analyzer.create_performance_dashboard(analysis_results)
            
            # Generate and display report
            report = self.analyzer.generate_report(analysis_results)
            print(report)
    
    def run_full_analysis(self, button):
        """Run complete analysis pipeline"""
        with self.output:
            clear_output(wait=True)
            print("Running full analysis pipeline...")
            
            # Step 1: Generate dataset
            print("Step 1: Generating dataset...")
            self.generate_dataset(None)
            
            # Step 2: Visualize encoding
            print("\nStep 2: Visualizing quantum encoding...")
            self.visualize_encoding(None)
            
            # Step 3: Train models
            print("\nStep 3: Training quantum models...")
            self.train_models(None)
            
            # Step 4: Analyze performance
            print("\nStep 4: Analyzing performance...")
            self.analyze_performance(None)
            
            print("\nFull analysis completed!")

def create_demo_notebook():
    """Create a demo notebook for the application"""
    demo_code = '''
# Quantum Data Visualizer and Classifier - Demo

## Introduction
This notebook demonstrates the Quantum Data Visualizer and Classifier, a comprehensive tool for:
- Transforming classical datasets into quantum states
- Visualizing quantum encoding methods
- Training Quantum Neural Networks (QNN) and Quantum Support Vector Machines (QSVM)
- Comparing quantum and classical machine learning approaches

## Setup
```python
# Import required libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

# Import our quantum ML modules
from data_preprocessing import DataPreprocessor
from quantum_encoding import QuantumEncoder
from quantum_neural_network_simple import SimpleQuantumNeuralNetwork
from quantum_svm_simple import SimpleQuantumSVM
from performance_analysis import PerformanceAnalyzer
```

## 1. Data Generation and Preprocessing
```python
# Generate moons dataset
X, y = make_moons(n_samples=200, noise=0.1, random_state=42)

# Create and use data preprocessor
preprocessor = DataPreprocessor(dataset_type='moons', n_samples=200, noise=0.1)
X, y = preprocessor.generate_dataset()
X_normalized = preprocessor.normalize_data(method='quantum')

# Split data
X_train, X_test, y_train, y_test = preprocessor.split_data()

# Visualize dataset
preprocessor.visualize_dataset("Moons Dataset")
```

## 2. Quantum State Encoding
```python
# Create quantum encoder
encoder = QuantumEncoder(n_qubits=2, encoding_type='angle')

# Encode data
circuits = encoder.encode_data(X_normalized)
states = encoder.get_quantum_states(circuits)

# Visualize encoding
encoder.visualize_circuit(circuits[0], "First Data Point - Angle Encoding")
encoder.visualize_state(states[0], "First Data Point - Quantum State")
encoder.visualize_encoding_comparison(X_normalized)
```

## 3. Quantum Neural Network
```python
# Create and train QNN
qnn = SimpleQuantumNeuralNetwork(n_qubits=2, n_layers=2, max_iterations=50)
results = qnn.train(X_train, y_train, X_test, y_test)

# Visualize results
qnn.visualize_training_progress()
qnn.visualize_circuit()
qnn.plot_decision_boundary(X_test, y_test)
```

## 4. Quantum Support Vector Machine
```python
# Create and train QSVM
qsvm = SimpleQuantumSVM(n_qubits=2, feature_map_type='ZZ', reps=2)
results = qsvm.train(X_train, y_train, X_test, y_test)

# Visualize results
qsvm.visualize_feature_map()
qsvm.visualize_kernel_matrix()
qsvm.plot_decision_boundary(X_test, y_test)
```

## 5. Performance Analysis
```python
# Create analyzer and run comparison
analyzer = PerformanceAnalyzer()
results = analyzer.run_comprehensive_comparison(X_train, y_train, X_test, y_test, "Moons Dataset")

# Create performance dashboard
analyzer.create_performance_dashboard()

# Generate report
report = analyzer.generate_report()
print(report)
```

## 6. Interactive Application
```python
# Launch interactive application
from main import QuantumMLApp

app = QuantumMLApp()
app.display()
```

## Key Features Demonstrated:
1. **Data Preprocessing**: Normalization and preparation for quantum encoding
2. **Quantum Encoding**: Multiple encoding methods (angle, amplitude, Pauli)
3. **Quantum Neural Networks**: Parameterized quantum circuits with optimization
4. **Quantum SVM**: Quantum kernel methods for classification
5. **Performance Analysis**: Comprehensive comparison with classical methods
6. **Interactive Visualization**: Real-time parameter adjustment and visualization

## Expected Results:
- Quantum models should achieve competitive accuracy with classical methods
- Training time will be significantly higher for quantum models
- Quantum advantage may be observed with specific configurations
- Visualization provides insights into quantum state properties and decision boundaries
'''
    
    with open('demo_notebook.ipynb', 'w') as f:
        f.write(demo_code)

def main():
    """Main function to run the application"""
    print("Quantum Data Visualizer and Classifier")
    print("=====================================")
    print()
    print("This application provides:")
    print("1. Data preprocessing and visualization")
    print("2. Quantum state encoding and visualization")
    print("3. Quantum Neural Network (QNN) training")
    print("4. Quantum Support Vector Machine (QSVM) training")
    print("5. Performance analysis and comparison")
    print("6. Interactive parameter adjustment")
    print()
    print("To run the interactive application, use:")
    print("  app = QuantumMLApp()")
    print("  app.display()")
    print()
    print("To run a quick demo, use:")
    print("  python main.py --demo")
    print()
    
    # Create demo notebook
    create_demo_notebook()
    print("Demo notebook created: demo_notebook.ipynb")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--demo':
        # Run a quick demo
        print("Running quick demo...")
        
        # Generate data
        X, y = make_moons(n_samples=100, noise=0.1, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # Quick QNN demo
        print("Training QNN...")
        qnn = SimpleQuantumNeuralNetwork(n_qubits=2, n_layers=2, max_iterations=20)
        qnn_results = qnn.train(X_train, y_train, X_test, y_test)
        
        # Quick QSVM demo
        print("Training QSVM...")
        qsvm = SimpleQuantumSVM(n_qubits=2, feature_map_type='ZZ', reps=2)
        qsvm_results = qsvm.train(X_train, y_train, X_test, y_test)
        
        print(f"Demo Results:")
        print(f"QNN Accuracy: {qnn_results['test_accuracy']:.4f}")
        print(f"QSVM Accuracy: {qsvm_results['qsvm_test_accuracy']:.4f}")
        print("Demo completed!")
    else:
        main()
