#!/usr/bin/env python3
"""
Bacterial Classification using Machine Learning
Uses morphology data from bacterial_classification_results.json and labels from CULTUROGEN-X.csv
Implements stratified 5-fold cross-validation for evaluation
"""

import os
import json
import pandas as pd
import numpy as np
import re
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False
    print("Seaborn not available, falling back to Matplotlib for visualizations.")

# Function to load and preprocess the bacterial morphology data
def load_morphology_data(json_path):
    """Load and process bacterial morphology data from the classification results JSON."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Extract patient IDs and create feature vectors
    features = []
    patient_ids = []
    
    for patient, details in data.items():
        # Extract patient ID
        match = re.search(r'Patient (\d+)', patient)
        if match:
            patient_id = match.group(1)
            patient_ids.append(patient_id)
            
            # Create feature vector
            feature_vector = []
            
            # Add counts for each classification category
            for category_id in ['F0', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10']:
                count = details['classifications'].get(category_id, {}).get('count', 0)
                feature_vector.append(count)
            
            # Add unclassified count
            feature_vector.append(details['unclassified_particles'])
            
            # Add total particles
            feature_vector.append(details['total_particles'])
            
            # Add percentages for each category
            for category_id in ['F0', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10']:
                percentage = details['classifications'].get(category_id, {}).get('percentage', 0)
                feature_vector.append(percentage)
            
            features.append(feature_vector)
    
    # Create DataFrame
    columns = (
        [f'{cat}_count' for cat in ['F0', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10']] + 
        ['unclassified_count', 'total_count'] + 
        [f'{cat}_percentage' for cat in ['F0', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10']]
    )
    
    df = pd.DataFrame(features, columns=columns)
    df['patient_id'] = patient_ids
    
    return df

# Function to load and preprocess the CULTUROGEN-X.csv data
def load_labels(csv_path):
    """Load and preprocess labels from CULTUROGEN-X.csv."""
    df = pd.read_csv(csv_path)
    
    # Extract patient ID and label
    df['patient_id'] = df['Echantillon_ID'].str.extract(r'UG(\d+)').astype(str)
    
    # Preprocess the label
    # 1. Remove 'aucun germe' (no germ)
    # 2. Combine 'intermédiaire' and 'vaginose' into 'abnormal'
    # 3. Keep 'normal' as is
    df['processed_label'] = df['Résultat_Nugent'].map(
        lambda x: np.nan if x == 'aucun germe' else ('abnormal' if x in ['intermédiaire', 'vaginose'] else 'normal')
    )
    
    # Drop rows with NaN labels
    df = df.dropna(subset=['processed_label'])
    
    return df[['patient_id', 'processed_label']]

# Function to merge morphology data with labels
def merge_data(morphology_df, labels_df):
    """Merge morphology data with labels."""
    # Merge on patient_id
    merged_df = pd.merge(morphology_df, labels_df, on='patient_id', how='inner')
    
    print(f"Found {len(merged_df)} patients with both morphology data and valid labels")
    
    return merged_df

# Function to evaluate model using stratified 5-fold cross-validation
def evaluate_model(X, y, groups, n_splits=5):
    """Evaluate model using stratified 5-fold cross-validation."""
    # Initialize stratified k-fold cross-validation
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Initialize metrics
    accuracy_scores = []
    reports = []
    conf_matrices = []
    
    # Build a pipeline with scaling and RandomForest
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    
    # Perform cross-validation
    fold = 1
    for train_index, test_index in skf.split(X, y, groups):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        
        # Fit model
        pipeline.fit(X_train, y_train)
        
        # Predict
        y_pred = pipeline.predict(X_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        accuracy_scores.append(acc)
        reports.append(report)
        conf_matrices.append(conf_matrix)
        
        print(f"Fold {fold}: Accuracy = {acc:.4f}")
        print(f"Classification Report:\n{classification_report(y_test, y_pred)}")
        print("----------------------------")
        
        fold += 1
    
    # Calculate average metrics
    avg_accuracy = np.mean(accuracy_scores)
    avg_report = {}
    for key in reports[0].keys():
        if key != 'accuracy':
            avg_report[key] = {}
            for metric in reports[0][key].keys():
                avg_report[key][metric] = np.mean([report[key][metric] for report in reports])
    
    # Calculate aggregate confusion matrix
    aggregate_conf_matrix = np.sum(conf_matrices, axis=0)
    
    print(f"Average accuracy across {n_splits} folds: {avg_accuracy:.4f}")
    print("Average Classification Report:")
    for label, metrics in avg_report.items():
        print(f"  {label}:")
        for metric, value in metrics.items():
            print(f"    {metric}: {value:.4f}")
    
    return {
        'accuracy': avg_accuracy,
        'reports': reports,
        'avg_report': avg_report,
        'conf_matrices': conf_matrices,
        'aggregate_conf_matrix': aggregate_conf_matrix,
        'pipeline': pipeline
    }

# Function to visualize results
def visualize_results(results):
    """Visualize the evaluation results."""
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    
    if SEABORN_AVAILABLE:
        sns.heatmap(results['aggregate_conf_matrix'], annot=True, fmt='d', cmap='Blues',
                   xticklabels=['normal', 'abnormal'], yticklabels=['normal', 'abnormal'])
    else:
        conf_matrix = results['aggregate_conf_matrix']
        plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
        plt.colorbar()
        
        # Add text annotations
        thresh = conf_matrix.max() / 2
        for i in range(conf_matrix.shape[0]):
            for j in range(conf_matrix.shape[1]):
                plt.text(j, i, format(conf_matrix[i, j], 'd'),
                         ha="center", va="center",
                         color="white" if conf_matrix[i, j] > thresh else "black")
        
        # Set labels
        tick_marks = [0, 1]
        plt.xticks(tick_marks, ['normal', 'abnormal'])
        plt.yticks(tick_marks, ['normal', 'abnormal'])
    
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Aggregate Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    
    # Plot feature importances
    features = (
        [f'{cat}_count' for cat in ['F0', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10']] + 
        ['unclassified_count', 'total_count'] + 
        [f'{cat}_percentage' for cat in ['F0', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10']]
    )
    
    importances = results['pipeline'].named_steps['classifier'].feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(12, 8))
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), [features[i] for i in indices], rotation=90)
    plt.xlabel('Features')
    plt.ylabel('Importance')
    plt.title('Feature Importance')
    plt.tight_layout()
    plt.savefig('feature_importance.png')

def main():
    """Main function to run the analysis."""
    # Load morphology data
    morphology_data = load_morphology_data('bacterial_classification_results.json')
    print(f"Loaded morphology data for {len(morphology_data)} patients")
    
    # Load labels
    labels = load_labels('CULTUROGEN-X.csv')
    print(f"Loaded labels for {len(labels)} patients")
    
    # Merge data
    merged_data = merge_data(morphology_data, labels)
    
    if len(merged_data) < 10:
        print("Warning: Not enough data for reliable cross-validation. Need more matched patients.")
        return
    
    # Prepare data for modeling
    X = merged_data.drop(['patient_id', 'processed_label'], axis=1)
    y = merged_data['processed_label']
    groups = merged_data['patient_id']  # Use patient_id as group to ensure patients don't span train/test sets
    
    # Evaluate model
    results = evaluate_model(X, y, groups)
    
    # Visualize results
    visualize_results(results)
    
    # Save detailed results to file
    with open('classification_results.json', 'w') as f:
        # Convert numpy values to Python native types for JSON serialization
        json_results = {
            'accuracy': float(results['accuracy']),
            'avg_report': {
                k: {
                    metric: float(value) if isinstance(value, (np.float32, np.float64)) else value
                    for metric, value in v.items()
                } for k, v in results['avg_report'].items()
            }
        }
        json.dump(json_results, f, indent=2)
    
    print("Analysis complete. Results saved to classification_results.json")
    print("Visualizations saved as confusion_matrix.png and feature_importance.png")

if __name__ == "__main__":
    main()