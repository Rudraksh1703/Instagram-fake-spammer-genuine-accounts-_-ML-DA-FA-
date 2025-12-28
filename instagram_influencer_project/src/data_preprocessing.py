"""
Instagram Fake Account Detection - Data Preprocessing Module
This module handles data cleaning, feature engineering, and preparation for model training.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

class DataPreprocessor:
    def __init__(self, data_path='data/', output_path='saved_model/'):
        """
        Initialize the DataPreprocessor class.

        Args:
            data_path (str): Path to the data directory
            output_path (str): Path to save preprocessed data and scalers
        """
        self.data_path = data_path
        self.output_path = output_path
        self.train_df = None
        self.test_df = None
        self.scaler = StandardScaler()

        # Create output directory if it doesn't exist
        if not os.path.exists(output_path):
            os.makedirs(output_path)

    def load_data(self):
        """Load training and test datasets."""
        try:
            self.train_df = pd.read_csv(f'{self.data_path}train.csv')
            self.test_df = pd.read_csv(f'{self.data_path}test.csv')
            print("✓ Data loaded successfully!")
            return True
        except FileNotFoundError as e:
            print(f"Error loading data: {e}")
            return False

    def handle_missing_values(self):
        """Handle missing values in the dataset."""
        print("Checking for missing values...")

        # Check for missing values in training data
        missing_train = self.train_df.isnull().sum()
        missing_test = self.test_df.isnull().sum()

        print(f"Missing values in training data: {missing_train.sum()}")
        print(f"Missing values in test data: {missing_test.sum()}")

        # Since this is a clean dataset, we don't expect missing values
        # But let's handle them if they exist
        if missing_train.sum() > 0 or missing_test.sum() > 0:
            print("Found missing values. Handling them...")
            self.train_df = self.train_df.fillna(self.train_df.median())
            self.test_df = self.test_df.fillna(self.test_df.median())
            print("✓ Missing values handled using median imputation")
        else:
            print("✓ No missing values found")

    def perform_feature_engineering(self):
        """Create new features that might be useful for prediction."""
        print("Performing feature engineering...")

        # Create follower-to-following ratio (accounts with high follower/following ratios might be suspicious)
        self.train_df['follower_following_ratio'] = self.train_df['#followers'] / (self.train_df['#follows'] + 1)

        # Create posts per follower ratio (might indicate bot-like behavior)
        self.train_df['posts_per_follower'] = self.train_df['#posts'] / (self.train_df['#followers'] + 1)

        # Create engagement rate proxy (average likes per post - though we don't have likes data)
        # We'll use followers as a proxy for now

        # Apply same transformations to test data
        self.test_df['follower_following_ratio'] = self.test_df['#followers'] / (self.test_df['#follows'] + 1)
        self.test_df['posts_per_follower'] = self.test_df['#posts'] / (self.test_df['#followers'] + 1)

        print("✓ Feature engineering completed")

    def select_features(self):
        """Select and prepare features for model training."""
        print("Selecting features...")

        # Define feature columns (excluding the target 'fake' column)
        self.feature_columns = [
            'profile pic', 'nums/length username', 'fullname words', 'nums/length fullname',
            'name==username', 'description length', 'external URL', 'private',
            '#posts', '#followers', '#follows', 'follower_following_ratio', 'posts_per_follower'
        ]

        # Check if all features exist
        missing_features = [col for col in self.feature_columns if col not in self.train_df.columns]
        if missing_features:
            print(f"Warning: Missing features: {missing_features}")
            self.feature_columns = [col for col in self.feature_columns if col in self.train_df.columns]

        print(f"✓ Selected {len(self.feature_columns)} features for training")
        return self.feature_columns

    def scale_features(self, X_train, X_test):
        """Scale numerical features using StandardScaler."""
        print("Scaling features...")

        # Identify numerical columns for scaling
        numerical_columns = [
            'nums/length username', 'fullname words', 'nums/length fullname',
            'description length', '#posts', '#followers', '#follows',
            'follower_following_ratio', 'posts_per_follower'
        ]

        # Only scale columns that exist in our dataset
        numerical_columns = [col for col in numerical_columns if col in X_train.columns]

        if numerical_columns:
            # Fit scaler on training data and transform both train and test
            X_train_scaled = X_train.copy()
            X_test_scaled = X_test.copy()

            X_train_scaled[numerical_columns] = self.scaler.fit_transform(X_train[numerical_columns])
            X_test_scaled[numerical_columns] = self.scaler.transform(X_test[numerical_columns])

            print(f"✓ Scaled {len(numerical_columns)} numerical features")
            return X_train_scaled, X_test_scaled
        else:
            print("✓ No numerical features to scale")
            return X_train, X_test

    def split_data(self, test_size=0.2, random_state=42):
        """Split the data into training and validation sets."""
        print("Splitting data into train and validation sets...")

        if self.train_df is None:
            print("Error: No training data loaded")
            return None, None, None, None

        # Prepare features and target
        X = self.train_df[self.feature_columns]
        y = self.train_df['fake']

        # Split the data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"✓ Training set: {X_train.shape}")
        print(f"✓ Validation set: {X_val.shape}")
        print(f"✓ Class distribution in training set: {y_train.value_counts().to_dict()}")
        print(f"✓ Class distribution in validation set: {y_val.value_counts().to_dict()}")

        return X_train, X_val, y_train, y_val

    def prepare_test_data(self):
        """Prepare test data for prediction."""
        print("Preparing test data...")

        if self.test_df is None:
            print("Error: No test data loaded")
            return None, None

        X_test = self.test_df[self.feature_columns]
        y_test = self.test_df['fake']

        print(f"✓ Test set prepared: {X_test.shape}")
        return X_test, y_test

    def save_preprocessor(self):
        """Save the fitted scaler for later use."""
        try:
            joblib.dump(self.scaler, f'{self.output_path}scaler.joblib')
            print(f"✓ Scaler saved to {self.output_path}scaler.joblib")
        except Exception as e:
            print(f"Error saving scaler: {e}")

    def run_preprocessing_pipeline(self):
        """Run the complete preprocessing pipeline."""
        print("Starting data preprocessing pipeline...")

        if not self.load_data():
            return None, None, None, None, None, None

        # Run preprocessing steps
        self.handle_missing_values()
        self.perform_feature_engineering()
        features = self.select_features()

        # Split training data
        X_train, X_val, y_train, y_val = self.split_data()

        # Scale features
        X_train_scaled, X_val_scaled = self.scale_features(X_train, X_val)

        # Prepare test data
        X_test, y_test = self.prepare_test_data()

        # Save preprocessor
        self.save_preprocessor()

        print("✓ Data preprocessing pipeline completed!")
        return X_train_scaled, X_val_scaled, y_train, y_val, X_test, y_test

def main():
    """Main function for testing the preprocessor."""
    preprocessor = DataPreprocessor()
    X_train, X_val, y_train, y_val, X_test, y_test = preprocessor.run_preprocessing_pipeline()

    if X_train is not None:
        print(f"\nPreprocessing completed successfully!")
        print(f"Training features shape: {X_train.shape}")
        print(f"Validation features shape: {X_val.shape}")
        print(f"Test features shape: {X_test.shape}")

if __name__ == "__main__":
    main()
