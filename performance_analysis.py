"""
Performance Analysis and Comparison Module
Compares Classical SVM, Quantum SVM, and Quantum Neural Network
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import cross_val_score, validation_curve
import time
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')

from quantum_neural_network_simple import SimpleQuantumNeuralNetwork
from quantum_svm_simple import SimpleQuantumSVM

class PerformanceAnalyzer:
    def __init__(self, random_state: int = 42):
        """
        Initialize the performance analyzer
        
        Args:
            random_state (int): Random state for reproducibility
        """
        self.random_state = random_state
        self.results = {}
        self.comparison_data = None
        
    def run_comprehensive_comparison(self, X_train: np.ndarray, y_train: np.ndarray,
                                   X_test: np.ndarray, y_test: np.ndarray,
                                   dataset_name: str = "Dataset") -> Dict[str, Any]:

        print(f"Running comprehensive comparison on {dataset_name}...")
        
        results = {
            'dataset_name': dataset_name,
            'n_train_samples': len(X_train),
            'n_test_samples': len(X_test),
            'n_features': X_train.shape[1],
            'n_classes': len(np.unique(y_train))
        }
        
        # 1. Quantum SVM
        print("Training Quantum SVM...")
        qsvm_results = self._evaluate_quantum_svm(X_train, y_train, X_test, y_test)
        results['quantum_svm'] = qsvm_results
        
        # 2. Quantum Neural Network
        print("Training Quantum Neural Network...")
        qnn_results = self._evaluate_quantum_neural_network(X_train, y_train, X_test, y_test)
        results['quantum_neural_network'] = qnn_results
        
        # 3. Cross-validation comparison
        print("Running cross-validation...")
        cv_results = self._run_cross_validation_comparison(X_train, y_train)
        results['cross_validation'] = cv_results
        
        # 4. Performance metrics comparison
        performance_comparison = self._compare_performance_metrics(results)
        results['performance_comparison'] = performance_comparison
        
        self.results = results
        return results
    
    def _evaluate_classical_svm(self, X_train: np.ndarray, y_train: np.ndarray,
                               X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Evaluate Classical SVM"""
        start_time = time.time()
        
        # Train with different kernels
        kernels = ['linear', 'rbf', 'poly']
        best_accuracy = 0
        best_model = None
        best_kernel = None
        
        for kernel in kernels:
            model = SVC(kernel=kernel, random_state=self.random_state)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_model = model
                best_kernel = kernel
        
        training_time = time.time() - start_time
        
        # Get detailed metrics
        y_pred = best_model.predict(X_test)
        metrics = self._calculate_metrics(y_test, y_pred)
        
        return {
            'model_type': 'Classical SVM',
            'kernel': best_kernel,
            'training_time': training_time,
            'test_accuracy': best_accuracy,
            'metrics': metrics,
            'predictions': y_pred.tolist(),
            'support_vectors': len(best_model.support_vectors_)
        }
    
    def _evaluate_quantum_svm(self, X_train: np.ndarray, y_train: np.ndarray,
                             X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Evaluate Quantum SVM"""
        start_time = time.time()
        
        # Try different feature maps
        feature_maps = ['ZZ', 'Pauli']
        best_accuracy = 0
        best_model = None
        best_feature_map = None
        
        for feature_map in feature_maps:
            try:
                model = SimpleQuantumSVM(n_qubits=2, feature_map_type=feature_map, reps=2)
                model.train(X_train, y_train, X_test, y_test)
                
                if model.test_accuracy > best_accuracy:
                    best_accuracy = model.test_accuracy
                    best_model = model
                    best_feature_map = feature_map
            except Exception as e:
                print(f"Error with {feature_map} feature map: {e}")
                continue
        
        training_time = time.time() - start_time
        
        if best_model is None:
            return {
                'model_type': 'Quantum SVM',
                'feature_map': 'Failed',
                'training_time': training_time,
                'test_accuracy': 0,
                'metrics': {},
                'predictions': [],
                'support_vectors': 0,
                'error': 'All feature maps failed'
            }
        
        # Get detailed metrics
        y_pred = best_model.predict(X_test)
        metrics = self._calculate_metrics(y_test, y_pred)
        
        return {
            'model_type': 'Quantum SVM',
            'feature_map': best_feature_map,
            'training_time': training_time,
            'test_accuracy': best_accuracy,
            'metrics': metrics,
            'predictions': y_pred.tolist(),
            'support_vectors': best_model.support_vectors.shape[0] if best_model.support_vectors is not None else 0,
            'kernel_properties': best_model.analyze_kernel_properties()
        }
    
    def _evaluate_quantum_neural_network(self, X_train: np.ndarray, y_train: np.ndarray,
                                        X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Evaluate Quantum Neural Network"""
        start_time = time.time()
        
        # Try different optimizers
        optimizers = ['COBYLA', 'SPSA']
        best_accuracy = 0
        best_model = None
        best_optimizer = None
        
        for optimizer in optimizers:
            try:
                model = SimpleQuantumNeuralNetwork(n_qubits=2, n_layers=2, max_iterations=50)
                model.train(X_train, y_train, X_test, y_test)
                
                if model.test_accuracy > best_accuracy:
                    best_accuracy = model.test_accuracy
                    best_model = model
                    best_optimizer = optimizer
            except Exception as e:
                print(f"Error with {optimizer} optimizer: {e}")
                continue
        
        training_time = time.time() - start_time
        
        if best_model is None:
            return {
                'model_type': 'Quantum Neural Network',
                'optimizer': 'Failed',
                'training_time': training_time,
                'test_accuracy': 0,
                'metrics': {},
                'predictions': [],
                'circuit_info': {},
                'error': 'All optimizers failed'
            }
        
        # Get detailed metrics
        y_pred = best_model.predict(X_test)
        metrics = self._calculate_metrics(y_test, y_pred)
        
        return {
            'model_type': 'Quantum Neural Network',
            'optimizer': best_optimizer,
            'training_time': training_time,
            'test_accuracy': best_accuracy,
            'metrics': metrics,
            'predictions': y_pred.tolist(),
            'circuit_info': best_model.get_circuit_info(),
            'training_history': best_model.training_history
        }
    
    def _run_cross_validation_comparison(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> Dict[str, Any]:
        """Run cross-validation comparison for quantum methods only"""
        cv_results = {}
        
        # Quantum SVM CV
        try:
            qsvm = SimpleQuantumSVM(n_qubits=2, feature_map_type='ZZ', reps=2)
            # For simplified version, we'll do manual cross-validation
            from sklearn.model_selection import KFold
            kf = KFold(n_splits=cv, shuffle=True, random_state=42)
            qsvm_scores = []
            
            for train_idx, val_idx in kf.split(X):
                X_train_cv, X_val_cv = X[train_idx], X[val_idx]
                y_train_cv, y_val_cv = y[train_idx], y[val_idx]
                
                qsvm_temp = SimpleQuantumSVM(n_qubits=2, feature_map_type='ZZ', reps=2)
                qsvm_temp.train(X_train_cv, y_train_cv, X_val_cv, y_val_cv)
                qsvm_scores.append(qsvm_temp.test_accuracy)
            
            cv_results['quantum_svm'] = {
                'scores': qsvm_scores,
                'mean': np.mean(qsvm_scores),
                'std': np.std(qsvm_scores)
            }
        except Exception as e:
            cv_results['quantum_svm'] = {'error': str(e)}
        
        # Quantum Neural Network CV
        try:
            from sklearn.model_selection import KFold
            kf = KFold(n_splits=cv, shuffle=True, random_state=42)
            qnn_scores = []
            
            for train_idx, val_idx in kf.split(X):
                X_train_cv, X_val_cv = X[train_idx], X[val_idx]
                y_train_cv, y_val_cv = y[train_idx], y[val_idx]
                
                qnn_temp = SimpleQuantumNeuralNetwork(n_qubits=2, n_layers=2, max_iterations=30)
                qnn_temp.train(X_train_cv, y_train_cv, X_val_cv, y_val_cv)
                qnn_scores.append(qnn_temp.test_accuracy)
            
            cv_results['quantum_neural_network'] = {
                'scores': qnn_scores,
                'mean': np.mean(qnn_scores),
                'std': np.std(qnn_scores)
            }
        except Exception as e:
            cv_results['quantum_neural_network'] = {'error': str(e)}
        
        return cv_results
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive metrics"""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1_score': f1_score(y_true, y_pred, average='weighted')
        }
    
    def _compare_performance_metrics(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Compare performance metrics across quantum models"""
        models = ['quantum_svm', 'quantum_neural_network']
        comparison = {}
        
        for model in models:
            if model in results and 'error' not in results[model]:
                comparison[model] = {
                    'accuracy': results[model]['test_accuracy'],
                    'training_time': results[model]['training_time'],
                    'precision': results[model]['metrics'].get('precision', 0),
                    'recall': results[model]['metrics'].get('recall', 0),
                    'f1_score': results[model]['metrics'].get('f1_score', 0)
                }
        
        return comparison
    
    def create_performance_dashboard(self, results: Dict[str, Any] = None):
        """Create comprehensive performance dashboard"""
        if results is None:
            results = self.results
        
        if not results:
            print("No results available. Run comparison first.")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'Performance Analysis Dashboard - {results["dataset_name"]}', fontsize=16)
        
        # 1. Accuracy Comparison
        self._plot_accuracy_comparison(axes[0, 0], results)
        
        # 2. Training Time Comparison
        self._plot_training_time_comparison(axes[0, 1], results)
        
        # 3. Metrics Radar Chart
        self._plot_metrics_radar(axes[0, 2], results)
        
        # 4. Cross-Validation Results
        self._plot_cross_validation(axes[1, 0], results)
        
        # 5. Confusion Matrices
        self._plot_confusion_matrices(axes[1, 1], results)
        
        # 6. Model Complexity Analysis
        self._plot_model_complexity(axes[1, 2], results)
        
        plt.tight_layout()
        plt.show()
    
    def _plot_accuracy_comparison(self, ax, results):
        """Plot accuracy comparison for quantum methods"""
        models = []
        accuracies = []
        
        for model_name in ['quantum_svm', 'quantum_neural_network']:
            if model_name in results and 'error' not in results[model_name]:
                models.append(results[model_name]['model_type'])
                accuracies.append(results[model_name]['test_accuracy'])
        
        bars = ax.bar(models, accuracies, color=['lightcoral', 'lightgreen'])
        ax.set_title('Quantum Methods - Test Accuracy Comparison')
        ax.set_ylabel('Accuracy')
        ax.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{acc:.3f}', ha='center', va='bottom')
    
    def _plot_training_time_comparison(self, ax, results):
        """Plot training time comparison for quantum methods"""
        models = []
        times = []
        
        for model_name in ['quantum_svm', 'quantum_neural_network']:
            if model_name in results and 'error' not in results[model_name]:
                models.append(results[model_name]['model_type'])
                times.append(results[model_name]['training_time'])
        
        bars = ax.bar(models, times, color=['lightcoral', 'lightgreen'])
        ax.set_title('Quantum Methods - Training Time Comparison')
        ax.set_ylabel('Time (seconds)')
        ax.set_yscale('log')
        
        # Add value labels on bars
        for bar, time_val in zip(bars, times):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1,
                   f'{time_val:.2f}s', ha='center', va='bottom')
    
    def _plot_metrics_radar(self, ax, results):
        """Plot metrics comparison for quantum methods"""
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        models = []
        data = []
        
        for model_name in ['quantum_svm', 'quantum_neural_network']:
            if model_name in results and 'error' not in results[model_name]:
                models.append(results[model_name]['model_type'])
                model_metrics = []
                for metric in metrics:
                    model_metrics.append(results[model_name]['metrics'].get(metric, 0))
                data.append(model_metrics)
        
        if not data:
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
            return
        
        # Create a simple bar chart instead of radar chart for compatibility
        x = np.arange(len(metrics))
        width = 0.35
        
        colors = ['lightcoral', 'lightgreen']
        for i, (model_data, color) in enumerate(zip(data, colors)):
            ax.bar(x + i * width, model_data, width, label=models[i], color=color, alpha=0.7)
        
        ax.set_xlabel('Metrics')
        ax.set_ylabel('Score')
        ax.set_title('Quantum Methods - Metrics Comparison')
        ax.set_xticks(x + width/2)
        ax.set_xticklabels(metrics)
        ax.legend()
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
    
    def _plot_cross_validation(self, ax, results):
        """Plot cross-validation results for quantum methods"""
        if 'cross_validation' not in results:
            ax.text(0.5, 0.5, 'No CV data available', ha='center', va='center', transform=ax.transAxes)
            return
        
        cv_data = results['cross_validation']
        models = []
        means = []
        stds = []
        
        for model_name in ['quantum_svm', 'quantum_neural_network']:
            if model_name in cv_data and 'error' not in cv_data[model_name]:
                models.append(model_name.replace('_', ' ').title())
                means.append(cv_data[model_name]['mean'])
                stds.append(cv_data[model_name]['std'])
        
        if not models:
            ax.text(0.5, 0.5, 'No CV data available', ha='center', va='center', transform=ax.transAxes)
            return
        
        x = np.arange(len(models))
        bars = ax.bar(x, means, yerr=stds, capsize=5, color=['lightcoral', 'lightgreen'])
        ax.set_title('Quantum Methods - Cross-Validation Results')
        ax.set_ylabel('Accuracy')
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylim(0, 1)
    
    def _plot_confusion_matrices(self, ax, results):
        """Plot confusion matrices"""
        # This would require access to y_test, which we don't have in this context
        ax.text(0.5, 0.5, 'Confusion matrices\nwould be shown here\nwith test data', 
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Confusion Matrices')
    
    def _plot_model_complexity(self, ax, results):
        """Plot model complexity analysis for quantum methods"""
        models = []
        complexities = []
        
        for model_name in ['quantum_svm', 'quantum_neural_network']:
            if model_name in results and 'error' not in results[model_name]:
                models.append(results[model_name]['model_type'])
                
                if model_name == 'quantum_svm':
                    complexity = results[model_name]['support_vectors']
                elif model_name == 'quantum_neural_network':
                    complexity = results[model_name]['circuit_info'].get('n_parameters', 0)
                
                complexities.append(complexity)
        
        if not models:
            ax.text(0.5, 0.5, 'No complexity data available', ha='center', va='center', transform=ax.transAxes)
            return
        
        bars = ax.bar(models, complexities, color=['lightcoral', 'lightgreen'])
        ax.set_title('Quantum Methods - Model Complexity')
        ax.set_ylabel('Complexity Measure')
        
        # Add value labels on bars
        for bar, complexity in zip(bars, complexities):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(complexities) * 0.01,
                   f'{complexity}', ha='center', va='bottom')
    
    def generate_report(self, results: Dict[str, Any] = None) -> str:
        """Generate a comprehensive text report"""
        if results is None:
            results = self.results
        
        if not results:
            return "No results available. Run comparison first."
        
        report = f"""
QUANTUM MACHINE LEARNING PERFORMANCE ANALYSIS REPORT
==================================================

Dataset: {results['dataset_name']}
Training Samples: {results['n_train_samples']}
Test Samples: {results['n_test_samples']}
Features: {results['n_features']}
Classes: {results['n_classes']}

QUANTUM METHODS PERFORMANCE COMPARISON
--------------------------------------
"""
        
        for model_name in ['quantum_svm', 'quantum_neural_network']:
            if model_name in results:
                model_data = results[model_name]
                if 'error' in model_data:
                    report += f"\n{model_data['model_type']}: FAILED - {model_data['error']}\n"
                else:
                    report += f"""
{model_data['model_type']}:
  - Test Accuracy: {model_data['test_accuracy']:.4f}
  - Training Time: {model_data['training_time']:.2f} seconds
  - Precision: {model_data['metrics'].get('precision', 0):.4f}
  - Recall: {model_data['metrics'].get('recall', 0):.4f}
  - F1-Score: {model_data['metrics'].get('f1_score', 0):.4f}
"""
        
        # Cross-validation results
        if 'cross_validation' in results:
            report += "\nCROSS-VALIDATION RESULTS\n------------------------\n"
            cv_data = results['cross_validation']
            for model_name in ['quantum_svm', 'quantum_neural_network']:
                if model_name in cv_data and 'error' not in cv_data[model_name]:
                    cv_model = cv_data[model_name]
                    report += f"{model_name.replace('_', ' ').title()}: {cv_model['mean']:.4f} ± {cv_model['std']:.4f}\n"
        
        # Recommendations
        report += "\nRECOMMENDATIONS\n---------------\n"
        
        # Find best performing quantum model
        best_accuracy = 0
        best_model = None
        for model_name in ['quantum_svm', 'quantum_neural_network']:
            if model_name in results and 'error' not in results[model_name]:
                if results[model_name]['test_accuracy'] > best_accuracy:
                    best_accuracy = results[model_name]['test_accuracy']
                    best_model = results[model_name]['model_type']
        
        if best_model:
            report += f"• Best performing quantum model: {best_model} (Accuracy: {best_accuracy:.4f})\n"
        
        # Quantum methods comparison
        if 'quantum_svm' in results and 'quantum_neural_network' in results:
            qsvm_acc = results['quantum_svm'].get('test_accuracy', 0)
            qnn_acc = results['quantum_neural_network'].get('test_accuracy', 0)
            qsvm_time = results['quantum_svm'].get('training_time', 0)
            qnn_time = results['quantum_neural_network'].get('training_time', 0)
            
            if qsvm_acc > qnn_acc:
                report += f"• QSVM shows better accuracy ({qsvm_acc:.4f} vs {qnn_acc:.4f})\n"
            elif qnn_acc > qsvm_acc:
                report += f"• QNN shows better accuracy ({qnn_acc:.4f} vs {qsvm_acc:.4f})\n"
            else:
                report += f"• Both quantum methods show similar accuracy ({qsvm_acc:.4f})\n"
            
            if qsvm_time < qnn_time:
                report += f"• QSVM is faster to train ({qsvm_time:.2f}s vs {qnn_time:.2f}s)\n"
            elif qnn_time < qsvm_time:
                report += f"• QNN is faster to train ({qnn_time:.2f}s vs {qsvm_time:.2f}s)\n"
            else:
                report += f"• Both methods have similar training times\n"
        
        report += "\n• Consider different quantum feature maps and circuit depths for optimization\n"
        report += "• Quantum methods show promise for specific types of data patterns\n"
        
        return report

def main():
    """Example usage of the PerformanceAnalyzer"""
    from sklearn.datasets import make_moons
    from sklearn.model_selection import train_test_split
    
    # Generate data
    X, y = make_moons(n_samples=100, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Create analyzer
    analyzer = PerformanceAnalyzer()
    
    # Run comprehensive comparison
    results = analyzer.run_comprehensive_comparison(X_train, y_train, X_test, y_test, "Moons Dataset")
    
    # Create dashboard
    analyzer.create_performance_dashboard()
    
    # Generate report
    report = analyzer.generate_report()
    print(report)

if __name__ == "__main__":
    main()
