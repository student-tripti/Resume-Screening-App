import pandas as pd
import re
import pickle
import os
import sys
import numpy as np
from datetime import datetime
import warnings
import joblib
from pathlib import Path
import json

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings('ignore')

def display_menu():
    """Display interactive menu"""
    print("\n" + "="*60)
    print("        RESUME SCREENING MODEL TRAINER")
    print("="*60)
    print("1. Train New Model")
    print("2. Test Existing Model")
    print("3. View Model Performance")
    print("4. Create Sample Dataset")
    print("5. Add New Training Data")
    print("6. Batch Prediction")
    print("7. Exit")
    print("="*60)
    
def get_user_choice():
    """Get user menu choice"""
    while True:
        try:
            choice = int(input("\nEnter your choice (1-7): "))
            if 1 <= choice <= 7:
                return choice
            else:
                print("Please enter a number between 1 and 7.")
        except ValueError:
            print("Please enter a valid number.")

def get_user_input(prompt, required=True):
    """Get user input with validation"""
    while True:
        user_input = input(prompt).strip()
        if user_input or not required:
            return user_input
        print("This field is required. Please enter a value.")

def confirm_action(message):
    """Get user confirmation"""
    while True:
        response = input(f"{message} (y/n): ").lower().strip()
        if response in ['y', 'yes']:
            return True
        elif response in ['n', 'no']:
            return False
        print("Please enter 'y' for yes or 'n' for no.")

def create_directories():
    """Create required directories if they don't exist"""
    os.makedirs("data", exist_ok=True)
    os.makedirs("model", exist_ok=True)
    print("Directories created/verified")

def create_sample_data():
    """Create sample data if no data file exists"""
    sample_data = {
        'resume_text': [
            'Python developer with 3 years experience in machine learning and data science',
            'Java software engineer with Spring Boot and microservices experience',
            'Frontend developer skilled in React, JavaScript, and CSS',
            'Data analyst with SQL, Excel, and Tableau expertise',
            'DevOps engineer with AWS, Docker, and Kubernetes knowledge',
            'Mobile app developer with Flutter and React Native experience',
            'Backend developer with Node.js and MongoDB skills',
            'Full stack developer with MEAN stack experience',
            'UI/UX designer with Figma and Adobe Creative Suite skills',
            'Quality assurance engineer with automation testing experience'
        ],
        'job_description': [
            'Looking for Python developer with ML experience for data science role',
            'Need Java developer for enterprise application development',
            'Seeking React developer for frontend web application',
            'Data analyst position requiring SQL and visualization skills',
            'DevOps role requiring cloud and containerization expertise',
            'Mobile developer needed for cross-platform app development',
            'Backend position for API development and database management',
            'Full stack role for complete web application development',
            'Designer position for user interface and experience design',
            'QA engineer role for automated testing and quality assurance'
        ],
        'label': [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    }
    
    df = pd.DataFrame(sample_data)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/resume_data.csv", index=False)
    print("Sample data created: data/resume_data.csv")
    return df

def load_data(file_path):
    """Load and validate data with fallback to sample data"""
    try:
        if not os.path.exists(file_path):
            print(f"Data file not found: {file_path}")
            print("Creating sample data for demonstration...")
            return create_sample_data()
        
        df = pd.read_csv(file_path)
        print(f"Data loaded: {len(df)} records")
        
        # Validate required columns
        required_cols = ['resume_text', 'job_description', 'label']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        
        # Check for missing values
        if df[required_cols].isnull().any().any():
            print("Warning: Found missing values, dropping rows...")
            df = df.dropna(subset=required_cols)
        
        # Data quality checks
        if len(df) == 0:
            raise ValueError("No valid data found after cleaning")
        
        print(f"Data validation passed: {len(df)} valid records")
        return df
    
    except Exception as e:
        print(f"Error loading data: {e}")
        raise

def clean_text(text):
    """Enhanced text cleaning function"""
    if pd.isna(text):
        return ""
    
    text = str(text).lower()
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    # Remove phone numbers
    text = re.sub(r'\b\d{10,}\b', '', text)
    # Remove special characters but keep spaces
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    # Remove extra whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove very short words
    text = ' '.join([word for word in text.split() if len(word) > 2])
    return text

def preprocess_data(df):
    """Preprocess the data"""
    print("Preprocessing data...")
    
    # Clean text
    df["resume_text"] = df["resume_text"].apply(clean_text)
    df["job_description"] = df["job_description"].apply(clean_text)
    
    # Combine resume + JD
    df["combined_text"] = df["resume_text"] + " " + df["job_description"]
    
    # Remove empty combined text
    df = df[df["combined_text"].str.strip() != ""]
    
    print(f"Preprocessing completed: {len(df)} records ready")
    return df

def train_model(X, y):
    """Train and evaluate multiple models with hyperparameter tuning"""
    print("Training models with hyperparameter tuning...")
    
    # Encode labels if they are strings
    le = LabelEncoder()
    if y.dtype == 'object':
        y_encoded = le.fit_transform(y)
    else:
        y_encoded = y
        le = None
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Define pipeline with TF-IDF and model
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=10000,
            min_df=1,
            max_df=0.9,
            ngram_range=(1, 3),
            stop_words='english',
            sublinear_tf=True
        )),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])
    
    # Hyperparameter tuning
    param_grid = {
        'tfidf__max_features': [5000, 10000],
        'tfidf__ngram_range': [(1, 2), (1, 3)],
        'classifier__C': [0.1, 1, 10],
        'classifier__class_weight': ['balanced', None]
    }
    
    print("Performing grid search...")
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=3, scoring='f1_weighted', n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    print(f"Best parameters: {grid_search.best_params_}")
    
    # Evaluation
    y_pred = best_model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"\nModel Performance:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Cross-validation on full dataset
    cv_scores = cross_val_score(best_model, X, y_encoded, cv=5, scoring='f1_weighted')
    print(f"\nCross-validation F1 scores: {cv_scores}")
    print(f"Mean CV F1: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return best_model, le, {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1}

def save_model(model, label_encoder, metrics):
    """Save model with enhanced metadata and multiple formats"""
    try:
        # Save using both pickle and joblib for compatibility
        joblib.dump(model, "model/resume_model.joblib")
        pickle.dump(model, open("model/resume_model.pkl", "wb"))
        
        # Save label encoder if exists
        if label_encoder:
            pickle.dump(label_encoder, open("model/label_encoder.pkl", "wb"))
        
        # Enhanced metadata
        metadata = {
            'accuracy': metrics['accuracy'],
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1_score': metrics['f1'],
            'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_type': type(model.named_steps['classifier']).__name__,
            'vectorizer_type': type(model.named_steps['tfidf']).__name__,
            'best_params': str(model.get_params()),
            'python_version': f"{sys.version_info.major}.{sys.version_info.minor}",
            'sklearn_version': __import__('sklearn').__version__
        }
        
        # Save as JSON for better readability
        with open("model/model_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        # Also save as text for backward compatibility
        with open("model/model_metadata.txt", "w") as f:
            for key, value in metadata.items():
                f.write(f"{key}: {value}\n")
        
        print(f"\nModel saved successfully!")
        print(f"Files saved in 'model/' directory")
        print(f"Final metrics - Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
    except Exception as e:
        print(f"Error saving model: {e}")
        raise

def predict_resume_match(resume_text, job_description, model_path="model/resume_model.joblib"):
    """Predict if resume matches job description"""
    try:
        # Load model
        model = joblib.load(model_path)
        
        # Load label encoder if exists
        le_path = "model/label_encoder.pkl"
        if os.path.exists(le_path):
            label_encoder = pickle.load(open(le_path, "rb"))
        else:
            label_encoder = None
        
        # Clean and combine text
        clean_resume = clean_text(resume_text)
        clean_jd = clean_text(job_description)
        combined_text = clean_resume + " " + clean_jd
        
        # Predict
        prediction = model.predict([combined_text])[0]
        probability = model.predict_proba([combined_text])[0]
        
        # Decode prediction if label encoder exists
        if label_encoder:
            prediction = label_encoder.inverse_transform([prediction])[0]
        
        return {
            'prediction': prediction,
            'probability': max(probability),
            'confidence': f"{max(probability)*100:.2f}%"
        }
    
    except Exception as e:
        print(f"Error in prediction: {e}")
        return None

def main():
    """Main training pipeline"""
    print("Starting Resume Screening Model Training...\n")
    
    try:
        # Create directories
        create_directories()
        
        # Load data
        df = load_data("data/resume_data.csv")
        
        # Preprocess data
        df = preprocess_data(df)
        
        if len(df) < 10:
            raise ValueError("Not enough data for training (minimum 10 records required)")
        
        # Prepare features and labels
        X = df["combined_text"]
        y = df["label"]
        
        print(f"Class distribution:")
        print(y.value_counts())
        print()
        
        # Train model
        model, label_encoder, metrics = train_model(X, y)
        
        # Save model
        save_model(model, label_encoder, metrics)
        
    except Exception as e:
        print(f"Training failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\nTraining completed successfully!")
    else:
        print("\nTraining failed!")