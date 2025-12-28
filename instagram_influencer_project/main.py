"""
Instagram Fake Account Detection - Main Pipeline
This script orchestrates the complete machine learning pipeline from data preprocessing
to model training and evaluation.
"""

import sys
import os
from src.data_preprocessing import DataPreprocessor
from src.model_training import ModelTrainer
import joblib

def run_complete_pipeline():
    """Run the complete ML pipeline."""
    print("=" * 80)
    print("INSTAGRAM FAKE ACCOUNT DETECTION - COMPLETE PIPELINE")
    print("=" * 80)

    # Step 1: Data Preprocessing
    print("\n📊 STEP 1: DATA PREPROCESSING")
    print("-" * 50)

    preprocessor = DataPreprocessor()
    X_train, X_val, y_train, y_val, X_test, y_test = preprocessor.run_preprocessing_pipeline()

    if X_train is None:
        print("❌ Pipeline failed at data preprocessing step")
        return False

    # Step 2: Model Training and Evaluation
    print("\n🤖 STEP 2: MODEL TRAINING AND EVALUATION")
    print("-" * 50)

    trainer = ModelTrainer()
    best_model_name, model_path = trainer.run_training_pipeline(X_train, X_val, y_train, y_val)

    if best_model_name is None:
        print("❌ Pipeline failed at model training step")
        return False

    # Step 3: Final Model Evaluation on Test Set
    print("\n🧪 STEP 3: FINAL MODEL EVALUATION ON TEST SET")
    print("-" * 50)

    try:
        # Load the best model
        best_model = joblib.load(model_path)
        print(f"✓ Loaded best model: {best_model_name}")

        # Make predictions on test set
        test_predictions = best_model.predict(X_test)
        test_probabilities = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, 'predict_proba') else None

        # Calculate final metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

        accuracy = accuracy_score(y_test, test_predictions)
        precision = precision_score(y_test, test_predictions)
        recall = recall_score(y_test, test_predictions)
        f1 = f1_score(y_test, test_predictions)
        auc = roc_auc_score(y_test, test_probabilities) if test_probabilities is not None else None

        print("📊 FINAL TEST SET RESULTS:")
        print("-" * 30)
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        if auc:
            print(f"  AUC-ROC:   {auc:.4f}")

        # Show some predictions
        print("\n🔍 SAMPLE PREDICTIONS:")
        print("-" * 30)
        sample_indices = np.random.choice(len(X_test), min(5, len(X_test)), replace=False)
        for idx in sample_indices:
            actual = "Fake" if y_test.iloc[idx] == 1 else "Genuine"
            predicted = "Fake" if test_predictions[idx] == 1 else "Genuine"
            confidence = test_probabilities[idx] if test_probabilities is not None else "N/A"
            print(f"  Account {idx}: Actual={actual}, Predicted={predicted}, Confidence={confidence}")

        print("\n✅ PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"🎯 Best Model: {best_model_name}")
        print(f"📁 Model saved at: {model_path}")
        print(f"📊 Final F1-Score on test set: {f1:.4f}")

        return True

    except Exception as e:
        print(f"❌ Error in final evaluation: {e}")
        return False

def run_eda_only():
    """Run only the exploratory data analysis."""
    print("=" * 80)
    print("INSTAGRAM FAKE ACCOUNT DETECTION - EDA ONLY")
    print("=" * 80)

    try:
        from eda import InstagramEDA
        eda_analyzer = InstagramEDA()
        eda_analyzer.run_complete_eda()
        print("\n✅ EDA completed successfully!")
        return True
    except ImportError as e:
        print(f"❌ Error: Could not import eda module: {e}")
        return False
    except Exception as e:
        print(f"❌ Error running EDA: {e}")
        return False

def run_preprocessing_only():
    """Run only the data preprocessing."""
    print("=" * 80)
    print("INSTAGRAM FAKE ACCOUNT DETECTION - PREPROCESSING ONLY")
    print("=" * 80)

    preprocessor = DataPreprocessor()
    X_train, X_val, y_train, y_val, X_test, y_test = preprocessor.run_preprocessing_pipeline()

    if X_train is not None:
        print("\n✅ Preprocessing completed successfully!")
        print(f"📊 Training set shape: {X_train.shape}")
        print(f"📊 Validation set shape: {X_val.shape}")
        print(f"📊 Test set shape: {X_test.shape}")
        return True

    return False

def main():
    """Main function with menu for different pipeline options."""
    print("🚀 INSTAGRAM FAKE ACCOUNT DETECTION PROJECT")
    print("=" * 80)
    print("Choose an option:")
    print("1. Run complete pipeline (EDA + Preprocessing + Training + Evaluation)")
    print("2. Run EDA only")
    print("3. Run preprocessing only")
    print("4. Exit")

    try:
        choice = input("\nEnter your choice (1-4): ").strip()

        if choice == '1':
            success = run_complete_pipeline()
        elif choice == '2':
            success = run_eda_only()
        elif choice == '3':
            success = run_preprocessing_only()
        elif choice == '4':
            print("👋 Goodbye!")
            return
        else:
            print("❌ Invalid choice. Please enter 1, 2, 3, or 4.")
            return

        if not success:
            sys.exit(1)

    except KeyboardInterrupt:
        print("\n\n👋 Operation cancelled by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
