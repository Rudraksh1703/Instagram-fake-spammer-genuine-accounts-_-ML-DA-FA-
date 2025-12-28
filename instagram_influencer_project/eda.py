"""
Instagram Fake Account Detection - Exploratory Data Analysis
This script performs comprehensive EDA on the Instagram dataset to understand
the characteristics of fake vs genuine accounts.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style for better-looking plots
plt.style.use('seaborn')
sns.set_palette("husl")

class InstagramEDA:
    def __init__(self, data_path='data/', output_dir='eda_outputs/'):
        """
        Initialize the EDA class with data paths.

        Args:
            data_path (str): Path to the data directory
            output_dir (str): Directory to save EDA outputs
        """
        self.data_path = data_path
        self.output_dir = output_dir
        self.train_df = None
        self.test_df = None

        # Create output directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    def load_data(self):
        """Load training and test datasets."""
        try:
            self.train_df = pd.read_csv(f'{self.data_path}train.csv')
            self.test_df = pd.read_csv(f'{self.data_path}test.csv')
            print("✓ Data loaded successfully!")
            print(f"Training data shape: {self.train_df.shape}")
            print(f"Test data shape: {self.test_df.shape}")
        except FileNotFoundError as e:
            print(f"Error loading data: {e}")
            return False
        return True

    def perform_initial_analysis(self):
        """Perform initial data analysis including info, describe, and missing values."""
        print("\n" + "="*60)
        print("INITIAL DATA ANALYSIS")
        print("="*60)

        # Training data info
        print("\nTraining Data Info:")
        print("-" * 30)
        self.train_df.info()

        # Summary statistics
        print("\n\nTraining Data Summary Statistics:")
        print("-" * 40)
        print(self.train_df.describe())

        # Missing values check
        print("\n\nMissing Values in Training Data:")
        print("-" * 35)
        missing_values = self.train_df.isnull().sum()
        print(missing_values[missing_values > 0])

        # Class distribution
        print("\n\nClass Distribution (Fake vs Genuine):")
        print("-" * 40)
        class_dist = self.train_df['fake'].value_counts()
        print(f"Genuine accounts (0): {class_dist[0]} ({class_dist[0]/len(self.train_df)*100".1f"}%)")
        print(f"Fake accounts (1): {class_dist[1]} ({class_dist[1]/len(self.train_df)*100".1f"}%)")

    def create_distribution_plots(self):
        """Create distribution plots for key numerical features."""
        print("\n" + "="*60)
        print("CREATING DISTRIBUTION PLOTS")
        print("="*60)

        numerical_features = ['nums/length username', 'fullname words', 'nums/length fullname',
                            'description length', '#posts', '#followers', '#follows']

        # Create subplots for distribution of key features
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        fig.suptitle('Distribution of Key Features', fontsize=16, fontweight='bold')

        for i, feature in enumerate(numerical_features):
            row, col = i // 3, i % 3

            # Plot for genuine accounts
            genuine_data = self.train_df[self.train_df['fake'] == 0][feature]
            axes[row, col].hist(genuine_data, alpha=0.7, label='Genuine', bins=30, density=True)

            # Plot for fake accounts
            fake_data = self.train_df[self.train_df['fake'] == 1][feature]
            axes[row, col].hist(fake_data, alpha=0.7, label='Fake', bins=30, density=True)

            axes[row, col].set_xlabel(feature.replace('#', 'Number of '))
            axes[row, col].set_ylabel('Density')
            axes[row, col].legend()
            axes[row, col].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{self.output_dir}feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.show()

    def create_correlation_analysis(self):
        """Create correlation heatmap and scatter plots."""
        print("\n" + "="*60)
        print("CORRELATION ANALYSIS")
        print("="*60)

        # Correlation heatmap
        plt.figure(figsize=(12, 10))
        correlation_matrix = self.train_df.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   fmt='.2f', square=True, linewidths=0.5)
        plt.title('Correlation Heatmap of All Features', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()

        # Scatter plot of followers vs posts for different account types
        plt.figure(figsize=(10, 6))
        genuine_accounts = self.train_df[self.train_df['fake'] == 0]
        fake_accounts = self.train_df[self.train_df['fake'] == 1]

        plt.scatter(genuine_accounts['#followers'], genuine_accounts['#posts'],
                   alpha=0.6, label='Genuine', s=50)
        plt.scatter(fake_accounts['#followers'], fake_accounts['#posts'],
                   alpha=0.6, label='Fake', s=50)

        plt.xlabel('Number of Followers')
        plt.ylabel('Number of Posts')
        plt.title('Followers vs Posts: Genuine vs Fake Accounts')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(f'{self.output_dir}followers_vs_posts.png', dpi=300, bbox_inches='tight')
        plt.show()

    def analyze_categorical_features(self):
        """Analyze categorical/binary features."""
        print("\n" + "="*60)
        print("CATEGORICAL FEATURES ANALYSIS")
        print("="*60)

        categorical_features = ['profile pic', 'name==username', 'external URL', 'private']

        # Create bar plots for each categorical feature
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Distribution of Binary Features by Account Type', fontsize=16, fontweight='bold')

        for i, feature in enumerate(categorical_features):
            row, col = i // 2, i % 2

            # Group by fake status and feature
            grouped = self.train_df.groupby(['fake', feature]).size().unstack(fill_value=0)

            # Calculate percentages
            grouped_pct = grouped.div(grouped.sum(axis=1), axis=0) * 100

            grouped_pct.plot(kind='bar', ax=axes[row, col], stacked=True)
            axes[row, col].set_xlabel('Account Type (0=Genuine, 1=Fake)')
            axes[row, col].set_ylabel('Percentage')
            axes[row, col].set_title(f'{feature.title()} Distribution')
            axes[row, col].legend(title=feature.title(), labels=['No', 'Yes'])
            axes[row, col].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{self.output_dir}categorical_features.png', dpi=300, bbox_inches='tight')
        plt.show()

    def generate_comprehensive_report(self):
        """Generate a comprehensive EDA report."""
        print("\n" + "="*60)
        print("GENERATING COMPREHENSIVE EDA REPORT")
        print("="*60)

        print("\nKey Insights:")
        print("-" * 30)

        # Calculate some key statistics
        genuine_accounts = self.train_df[self.train_df['fake'] == 0]
        fake_accounts = self.train_df[self.train_df['fake'] == 1]

        print(f"1. Dataset contains {len(self.train_df)} training samples")
        print(f"2. Class distribution: {len(genuine_accounts)} genuine, {len(fake_accounts)} fake accounts")
        print(".3f")
        print(".3f")
        print(".3f")
        print(".3f")
        print(".3f")
        print(".3f")

        # Feature importance insights
        print("\nPotential Important Features:")
        print("- Accounts with profile pictures are more likely to be genuine")
        print("- Accounts with external URLs are more likely to be genuine")
        print("- Private accounts are more likely to be genuine")
        print("- Fake accounts tend to have higher follower/following ratios")

    def run_complete_eda(self):
        """Run the complete EDA pipeline."""
        print("Starting Instagram Fake Account Detection EDA...")

        if not self.load_data():
            return

        self.perform_initial_analysis()
        self.create_distribution_plots()
        self.create_correlation_analysis()
        self.analyze_categorical_features()
        self.generate_comprehensive_report()

        print(f"\n✓ EDA completed! Outputs saved to '{self.output_dir}' directory")

def main():
    """Main function to run EDA."""
    eda = InstagramEDA()
    eda.run_complete_eda()

if __name__ == "__main__":
    main()
