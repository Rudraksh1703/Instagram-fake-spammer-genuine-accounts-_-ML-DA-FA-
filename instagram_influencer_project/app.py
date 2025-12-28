"""
Instagram Fake Account Detection - Streamlit Web Application
This application provides an interactive interface for users to input Instagram
account features and get predictions about whether an account is fake or genuine.
"""

import streamlit as st
import pandas as pd
import joblib
import os
import plotly.graph_objects as go
import numpy as np

class InstagramDetectorApp:
    def __init__(self):
        """Initialize the Streamlit app."""
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.model_path = 'saved_model/best_fake_account_detector.joblib'
        self.scaler_path = 'saved_model/scaler.joblib'
        self.features_path = 'saved_model/feature_names.joblib'

    def load_model(self):
        """Load the trained model and supporting files."""
        try:
            if os.path.exists(self.model_path):
                self.model = joblib.load(self.model_path)
                st.success("✅ Model loaded successfully!")
            else:
                st.error(f"❌ Model file not found at {self.model_path}")
                st.info("💡 Please run the training pipeline first using main.py")
                return False

            if os.path.exists(self.scaler_path):
                self.scaler = joblib.load(self.scaler_path)
            else:
                st.warning("⚠️ Scaler not found. Predictions may be less accurate.")

            if os.path.exists(self.features_path):
                self.feature_names = joblib.load(self.features_path)
            else:
                st.warning("⚠️ Feature names not found.")

            return True

        except Exception as e:
            st.error(f"❌ Error loading model: {e}")
            return False

    def create_input_form(self):
        """Create the input form for user data."""
        st.header("📊 Enter Instagram Account Features")

        col1, col2 = st.columns(2)

        with col1:
            profile_pic = st.selectbox(
                "Profile Picture",
                options=["No", "Yes"],
                help="Does the account have a profile picture?"
            )

            username_nums_ratio = st.slider(
                "Username Numbers Ratio",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.01,
                help="Ratio of numbers to total characters in username"
            )

            fullname_words = st.slider(
                "Full Name Words",
                min_value=0,
                max_value=10,
                value=2,
                help="Number of words in the account's full name"
            )

            fullname_nums_ratio = st.slider(
                "Full Name Numbers Ratio",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.01,
                help="Ratio of numbers to total characters in full name"
            )

            name_equals_username = st.selectbox(
                "Name = Username",
                options=["No", "Yes"],
                help="Is the full name the same as the username?"
            )

        with col2:
            description_length = st.slider(
                "Description Length",
                min_value=0,
                max_value=200,
                value=50,
                help="Length of the account's bio/description"
            )

            external_url = st.selectbox(
                "External URL",
                options=["No", "Yes"],
                help="Does the account have a link in bio?"
            )

            private_account = st.selectbox(
                "Private Account",
                options=["No", "Yes"],
                help="Is the account private?"
            )

            num_posts = st.slider(
                "Number of Posts",
                min_value=0,
                max_value=1000,
                value=100,
                help="Total number of posts"
            )

            num_followers = st.slider(
                "Number of Followers",
                min_value=0,
                max_value=10000,
                value=1000,
                help="Number of followers"
            )

            num_follows = st.slider(
                "Number Following",
                min_value=0,
                max_value=2000,
                value=200,
                help="Number of accounts this account follows"
            )

        # Convert categorical inputs to numerical
        profile_pic_num = 1 if profile_pic == "Yes" else 0
        name_equals_username_num = 1 if name_equals_username == "Yes" else 0
        external_url_num = 1 if external_url == "Yes" else 0
        private_account_num = 1 if private_account == "Yes" else 0

        # Create engineered features
        follower_following_ratio = num_followers / (num_follows + 1)
        posts_per_follower = num_posts / (num_followers + 1)

        return {
            'profile pic': profile_pic_num,
            'nums/length username': username_nums_ratio,
            'fullname words': fullname_words,
            'nums/length fullname': fullname_nums_ratio,
            'name==username': name_equals_username_num,
            'description length': description_length,
            'external URL': external_url_num,
            'private': private_account_num,
            '#posts': num_posts,
            '#followers': num_followers,
            '#follows': num_follows,
            'follower_following_ratio': follower_following_ratio,
            'posts_per_follower': posts_per_follower
        }

    def make_prediction(self, user_input):
        """Make prediction using the loaded model."""
        try:
            # Create DataFrame with proper feature order
            input_df = pd.DataFrame([user_input])

            # Scale numerical features if scaler is available
            if self.scaler:
                numerical_columns = [
                    'nums/length username', 'fullname words', 'nums/length fullname',
                    'description length', '#posts', '#followers', '#follows',
                    'follower_following_ratio', 'posts_per_follower'
                ]
                input_df[numerical_columns] = self.scaler.transform(input_df[numerical_columns])

            # Make prediction
            prediction = self.model.predict(input_df)[0]
            probability = self.model.predict_proba(input_df)[0]

            return prediction, probability

        except Exception as e:
            st.error(f"❌ Error making prediction: {e}")
            return None, None

    def display_results(self, prediction, probability, user_input):
        """Display prediction results with visualizations."""
        st.header("🔍 Prediction Results")

        # Main prediction
        if prediction == 1:
            st.error("🚨 PREDICTION: FAKE ACCOUNT")
            st.write("This account shows characteristics commonly associated with fake or spam accounts.")
        else:
            st.success("✅ PREDICTION: GENUINE ACCOUNT")
            st.write("This account appears to be genuine based on the provided features.")

        # Confidence scores
        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Fake Account Probability",
                f"{probability[1]*100:.1f}%"
            )

        with col2:
            st.metric(
                "Genuine Account Probability",
                f"{probability[0]*100:.1f}%"
            )

        # Feature importance visualization (if available)
        if hasattr(self.model, 'feature_importances_'):
            self.display_feature_importance(user_input)

        # Recommendations
        self.display_recommendations(prediction, user_input)

    def display_feature_importance(self, user_input):
        """Display feature importance for the prediction."""
        st.subheader("📈 Feature Contributions")

        try:
            importances = self.model.feature_importances_
            feature_names = list(user_input.keys())

            # Create a bar chart
            fig = go.Figure(data=[
                go.Bar(
                    x=feature_names,
                    y=importances,
                    marker_color='lightblue'
                )
            ])

            fig.update_layout(
                title="Feature Importance in Prediction",
                xaxis_title="Features",
                yaxis_title="Importance",
                xaxis_tickangle=-45
            )

            st.plotly_chart(fig)

        except Exception as e:
            st.warning(f"Could not display feature importance: {e}")

    def display_recommendations(self, prediction, user_input):
        """Display recommendations based on the prediction."""
        st.subheader("💡 Recommendations")

        if prediction == 1:
            st.warning("⚠️ **High Risk Indicators Detected:**")
            risky_features = []

            if user_input['profile pic'] == 0:
                risky_features.append("• No profile picture")
            if user_input['external URL'] == 0:
                risky_features.append("• No external URL/link in bio")
            if user_input['private'] == 0:
                risky_features.append("• Public account")
            if user_input['follower_following_ratio'] > 10:
                risky_features.append("• Very high follower-to-following ratio")

            if risky_features:
                for feature in risky_features:
                    st.write(feature)
            else:
                st.write("• Multiple suspicious characteristics detected")

        else:
            st.info("✅ **Genuine Account Characteristics:**")
            genuine_features = []

            if user_input['profile pic'] == 1:
                genuine_features.append("• Has profile picture")
            if user_input['external URL'] == 1:
                genuine_features.append("• Has external URL/link in bio")
            if user_input['description length'] > 20:
                genuine_features.append("• Detailed bio description")

            if genuine_features:
                for feature in genuine_features:
                    st.write(feature)
            else:
                st.write("• Account appears authentic")

    def run_app(self):
        """Run the Streamlit application."""
        st.set_page_config(
            page_title="Instagram Fake Account Detector",
            page_icon="📱",
            layout="wide"
        )

        st.title("📱 Instagram Fake Account Detection")
        st.markdown("---")

        # Sidebar
        st.sidebar.title("About")
        st.sidebar.info(
            """
            This application uses machine learning to detect fake Instagram accounts
            based on various account characteristics and behavior patterns.

            **Features used for prediction:**
            - Profile information
            - Username and bio characteristics
            - Follower/following patterns
            - Account behavior metrics
            """
        )

        st.sidebar.markdown("---")
        st.sidebar.title("How to Use")
        st.sidebar.info(
            """
            1. Fill in the account features in the form
            2. Click "Analyze Account" to get prediction
            3. Review the results and recommendations
            """
        )

        # Load model
        if not self.load_model():
            return

        # Create input form
        user_input = self.create_input_form()

        # Prediction button
        if st.button("🔍 Analyze Account", type="primary", use_container_width=True):
            with st.spinner("Analyzing account features..."):
                prediction, probability = self.make_prediction(user_input)

                if prediction is not None and probability is not None:
                    self.display_results(prediction, probability, user_input)

        # Footer
        st.markdown("---")
        st.markdown(
            """
            <div style='text-align: center; color: #666;'>
                <p>Built with ❤️ using Streamlit and Machine Learning</p>
                <p>Trained on Instagram account dataset for educational purposes</p>
            </div>
            """,
            unsafe_allow_html=True
        )

def main():
    """Main function to run the app."""
    app = InstagramDetectorApp()
    app.run_app()

if __name__ == "__main__":
    main()
