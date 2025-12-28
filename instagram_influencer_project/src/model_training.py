"""
Instagram Fake Account Detection - Model Training Module
This module handles training, evaluation, and saving of machine learning models.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

class ModelTrainer:
    def __init__(self, output_path='saved_model/'):
        """
        Initialize the ModelTrainer class.

        Args:
            output_path (str): Path to save trained models
        """
        self.output_path = output_path
        self.models = {}
        self.results = {}

        # Create output directory if it doesn't exist
        if not os.path.exists(output_path):
            os.makedirs(output_path)

    def initialize_models(self):
        """Initialize different machine learning models."""
        print("Initializing models...")

        self.models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                random_state=42
            ),
            'SVM': SVC(
                kernel='rbf',
                C=1.0,
                probability=True,
                random_state=42
            )
        }

        print(f"✓ Initialized {len(self.models)} models")

    def train_models(self, X_train, y_train):
        """Train all initialized models."""
        print("Training models...")

        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            try:
                model.fit(X_train, y_train)
                print(f"✓ {name} trained successfully")
            except Exception as e:
                print(f"Error training {name}: {e}")
                continue

    def evaluate_models(self, X_val, y_val):
        """Evaluate all trained models on validation data."""
        print("Evaluating models...")

        self.results = {}

        for name, model in self.models.items():
            if not hasattr(model, 'predict'):
                continue

            print(f"\nEvaluating {name}...")
            try:
                # Make predictions
                y_pred = model.predict(X_val)
                y_pred_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, 'predict_proba') else None

                # Calculate metrics
                accuracy = accuracy_score(y_val, y_pred)
                precision = precision_score(y_val, y_pred)
                recall = recall_score(y_val, y_pred)
                f1 = f1_score(y_val, y_pred)
                auc = roc_auc_score(y_val, y_pred_proba) if y_pred_proba is not None else None

                # Store results
                self.results[name] = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'auc': auc,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba
                }

                # Print results
                print(f"  Accuracy: {accuracy:.4f}")
                print(f"  Precision: {precision:.4f}")
                print(f"  Recall: {recall:.4f}")
                print(f"  F1-Score: {f1:.4f}")
                if auc:
                    print(f"  AUC-ROC: {auc:.4f}")

            except Exception as e:
                print(f"Error evaluating {name}: {e}")
                continue

    def plot_confusion_matrices(self, y_val):
        """Plot confusion matrices for all models."""
        print("Creating confusion matrix plots...")

        num_models = len(self.results)
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()

        for i, (name, result) in enumerate(self.results.items()):
            if i >= 4:  # Max 4 plots
                break

            cm = confusion_matrix(y_val, result['predictions'])

            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
            axes[i].set_title(f'{name} Confusion Matrix')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')

        plt.tight_layout()
        plt.savefig(f'{self.output_path}confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_feature_importance(self, X_train):
        """Plot feature importance for tree-based models."""
        print("Creating feature importance plots...")

        # Get feature names
        feature_names = X_train.columns.tolist()

        # Create subplots for Random Forest and Gradient Boosting
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        tree_models = {
            'Random Forest': self.models.get('Random Forest'),
            'Gradient Boosting': self.models.get('Gradient Boosting')
        }

        for i, (name, model) in enumerate(tree_models.items()):
            if model is None or not hasattr(model, 'feature_importances_'):
                continue

            # Get feature importances
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]

            # Plot
            axes[i].bar(range(len(importances)), importances[indices])
            axes[i].set_xticks(range(len(importances)))
            axes[i].set_xticklabels([feature_names[j] for j in indices], rotation=45, ha='right')
            axes[i].set_title(f'{name} - Feature Importance')
            axes[i].set_ylabel('Importance Score')

        plt.tight_layout()
        plt.savefig(f'{self.output_path}feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()

    def print_model_comparison(self):
        """Print a comparison table of all model results."""
        print("\n" + "="*80)
        print("MODEL PERFORMANCE COMPARISON")
        print("="*80)

        print(f"{'Model':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'AUC-ROC':<10}")
        print("-" * 80)

        for name, result in self.results.items():
            auc_str = f"{result['auc']:.4f}" if result['auc'] else "N/A"
            print(f"{name:<20} {result['accuracy']:.4f}     {result['precision']:.4f}     "
                  f"{result['recall']:.4f}     {result['f1_score']:.4f}     {auc_str}")

        print("-" * 80)

        # Find best model
        if self.results:
            best_model = max(self.results.items(), key=lambda x: x[1]['f1_score'])
            print(f"\n🏆 Best Model: {best_model[0]} (F1-Score: {best_model[1]['f1_score']:.4f})")

    def save_best_model(self, X_train, y_train):
        """Train and save the best performing model."""
        print("Training and saving the best model...")

        if not self.results:
            print("No model results available")
            return

        # Find best model based on F1-score
        best_model_name = max(self.results.items(), key=lambda x: x[1]['f1_score'])[0]
        best_model = self.models[best_model_name]

        # Retrain on full training data
        print(f"Retraining {best_model_name} on full training data...")
        try:
            best_model.fit(X_train, y_train)

            # Save the model
            model_filename = f'{self.output_path}best_fake_account_detector.joblib'
            joblib.dump(best_model, model_filename)

            # Save feature names for later use in the web app
            feature_names = X_train.columns.tolist()
            joblib.dump(feature_names, f'{self.output_path}feature_names.joblib')

            print(f"✓ Best model ({best_model_name}) saved to {model_filename}")
            return best_model_name, model_filename

        except Exception as e:
            print(f"Error saving best model: {e}")
            return None, None

    def run_training_pipeline(self, X_train, X_val, y_train, y_val):
        """Run the complete model training pipeline."""
        print("Starting model training pipeline...")

        # Initialize models
        self.initialize_models()

        # Train models
        self.train_models(X_train, y_train)

        # Evaluate models
        self.evaluate_models(X_val, y_val)

        # Print comparison
        self.print_model_comparison()

        # Plot confusion matrices
        self.plot_confusion_matrices(y_val)

        # Save best model
        best_model_name, model_path = self.save_best_model(X_train, y_train)

        print("✓ Model training pipeline completed!")
        return best_model_name, model_path

def main():
    """Main function for testing model training."""
    # This would typically be called from main.py with preprocessed data
    print("Model trainer module - run from main.py with preprocessed data")

if __name__ == "__main__":
    main()
