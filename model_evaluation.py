#!/usr/bin/env python3
"""
Integrated Model Evaluation Pipeline
Evaluates all models on hosp and disease classification using pre-defined 5-fold CV splits
"""

import os
import warnings
import pandas as pd
import numpy as np
import argparse
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
import logging
from datetime import datetime
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Filter warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', message='.*torch.load.*')

class SimpleMLP(nn.Module):
    """Simple MLP for classification tasks"""
    def __init__(self, input_dim, num_classes, hidden_dim=512):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, x):
        return self.classifier(x)

class IntegratedModelEvaluator:
    """Integrated model evaluation with pre-defined CV splits"""
    
    def __init__(self, cv_splits_dir, features_dir, output_dir, original_patches_csv=None, models=None, device='auto'):
        self.cv_splits_dir = cv_splits_dir
        self.features_dir = features_dir
        self.output_dir = output_dir
        self.original_patches_csv = original_patches_csv
        self.models = models or [
            'UNI', 'UNI2-H', 'MUSK', 'TITAN', 'RESNET50', 'CONCH', 
            'GIGA_PATH', 'H_OPTIMUS', 'PHIKON', 'PHIKON-V2', 'VIRCHOW'
        ]
        
        # Setup device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Training parameters
        self.num_epochs = 30
        self.learning_rate = 1e-3
        self.batch_size = 64
        self.hidden_dim = 512
        
        # Cache for feature-to-patch mapping
        self._feature_mapping_cache = {}
        
        # Create output directories
        self.disease_output_dir = os.path.join(output_dir, "disease_classification")
        self.hosp_output_dir = os.path.join(output_dir, "hosp_classification")
        self.comparison_output_dir = os.path.join(output_dir, "model_comparison")
        
        os.makedirs(self.disease_output_dir, exist_ok=True)
        os.makedirs(self.hosp_output_dir, exist_ok=True)
        os.makedirs(self.comparison_output_dir, exist_ok=True)
        
        # Setup logging
        self.logger = self.setup_logging()
        
        # Results storage
        self.disease_results = {}
        self.hosp_results = {}
        
    def setup_logging(self):
        """Setup logging configuration"""
        logs_dir = os.path.join(self.output_dir, "logs")
        os.makedirs(logs_dir, exist_ok=True)
        
        log_file = os.path.join(logs_dir, "integrated_evaluation.log")
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        
        logger = logging.getLogger(__name__)
        logger.info("=" * 60)
        logger.info("Integrated Model Evaluation Pipeline (MLP)")
        logger.info("=" * 60)
        logger.info(f"Device: {self.device}")
        logger.info(f"Training parameters: epochs={self.num_epochs}, lr={self.learning_rate}, batch_size={self.batch_size}")
        
        return logger
    
    def _get_patch_index_mapping(self, wsi_id):
        """Get mapping from (patch_x, patch_y) to feature index for a WSI"""
        if wsi_id in self._feature_mapping_cache:
            return self._feature_mapping_cache[wsi_id]
        
        # Load original patches CSV to get feature extraction order
        if self.original_patches_csv and os.path.exists(self.original_patches_csv):
            original_df = pd.read_csv(self.original_patches_csv)
            wsi_patches_original = original_df[original_df['wsi_id'] == wsi_id]
            
            # Create mapping: (patch_x, patch_y) -> index in feature array
            mapping = {}
            for idx, (_, row) in enumerate(wsi_patches_original.iterrows()):
                patch_key = (row['patch_x'], row['patch_y'])
                mapping[patch_key] = idx
            
            self._feature_mapping_cache[wsi_id] = mapping
            return mapping
        
        # Fallback: return None to use sequential matching
        return None
    
    def _load_features_from_wsi_groups(self, wsi_groups, model_name, target):
        """Helper method to load features from WSI groups"""
        features = []
        labels = []
        
        for wsi_id, wsi_patches in wsi_groups:
            feature_file = os.path.join(self.features_dir, f"features_{model_name}", f"{wsi_id}_features.pt")
            if os.path.exists(feature_file):
                # Try to load with weights_only=True first, fallback to False if needed
                try:
                    wsi_features = torch.load(feature_file, weights_only=True, map_location='cpu')
                except (TypeError, RuntimeError):
                    # Fallback if weights_only fails (e.g., file contains non-weight objects)
                    wsi_features = torch.load(feature_file, weights_only=False, map_location='cpu')
                
                if isinstance(wsi_features, torch.Tensor):
                    wsi_features = wsi_features.numpy()
                
                # Get patch index mapping if original CSV is available
                patch_mapping = self._get_patch_index_mapping(wsi_id)
                
                # Extract features for specific patches in this WSI
                num_patches_in_wsi = wsi_features.shape[0]
                
                if patch_mapping is not None:
                    # Match by patch_x and patch_y
                    for _, patch_row in wsi_patches.iterrows():
                        patch_key = (patch_row['patch_x'], patch_row['patch_y'])
                        if patch_key in patch_mapping:
                            feature_idx = patch_mapping[patch_key]
                            if feature_idx < num_patches_in_wsi:
                                label = patch_row['label'] if target == 'disease' else patch_row['hosp']
                                features.append(wsi_features[feature_idx])
                                labels.append(label)
                else:
                    # Fallback: use sequential matching (assumes same order)
                    # Use the first N patches from the WSI, where N is the number of patches in CV split
                    for i, (_, patch_row) in enumerate(wsi_patches.iterrows()):
                        if i < num_patches_in_wsi:
                            label = patch_row['label'] if target == 'disease' else patch_row['hosp']
                            features.append(wsi_features[i])
                            labels.append(label)
                        else:
                            break
            else:
                self.logger.warning(f"Feature file not found: {feature_file}")
        
        return np.array(features), np.array(labels)
    
    def load_features_and_labels(self, model_name, fold_idx, target='disease'):
        """Load features and labels for a specific model and fold"""
        # Load train and test splits
        train_file = os.path.join(self.cv_splits_dir, f"fold_{fold_idx}_train.csv")
        test_file = os.path.join(self.cv_splits_dir, f"fold_{fold_idx}_test.csv")
        
        train_df = pd.read_csv(train_file)
        test_df = pd.read_csv(test_file)
        
        self.logger.info(f"Model {model_name}, Fold {fold_idx}: Train samples: {len(train_df)}, Test samples: {len(test_df)}")
        
        # Load features using helper method
        train_features, train_labels = self._load_features_from_wsi_groups(
            train_df.groupby('wsi_id'), model_name, target
        )
        test_features, test_labels = self._load_features_from_wsi_groups(
            test_df.groupby('wsi_id'), model_name, target
        )
        
        self.logger.info(f"Model {model_name}, Fold {fold_idx}: Train features shape: {train_features.shape}, Test features shape: {test_features.shape}")
        
        return train_features, train_labels, test_features, test_labels
    
    def train_and_evaluate(self, train_features, train_labels, test_features, test_labels, fold_idx, target='disease'):
        """Train and evaluate model for a specific fold"""
        # Standardize features
        scaler = StandardScaler()
        train_features_scaled = scaler.fit_transform(train_features)
        test_features_scaled = scaler.transform(test_features)
        
        # Encode labels
        label_encoder = LabelEncoder()
        train_labels_encoded = label_encoder.fit_transform(train_labels)
        test_labels_encoded = label_encoder.transform(test_labels)
        
        # Convert to PyTorch tensors
        train_features_tensor = torch.tensor(train_features_scaled, dtype=torch.float32).to(self.device)
        train_labels_tensor = torch.tensor(train_labels_encoded, dtype=torch.long).to(self.device)
        test_features_tensor = torch.tensor(test_features_scaled, dtype=torch.float32).to(self.device)
        test_labels_tensor = torch.tensor(test_labels_encoded, dtype=torch.long).to(self.device)
        
        # Create DataLoaders
        train_dataset = TensorDataset(train_features_tensor, train_labels_tensor)
        test_dataset = TensorDataset(test_features_tensor, test_labels_tensor)
        
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)
        
        # Define model, loss, and optimizer
        input_dim = train_features_scaled.shape[1]
        num_classes = len(label_encoder.classes_)
        
        model = SimpleMLP(input_dim, num_classes, hidden_dim=self.hidden_dim).to(self.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = Adam(model.parameters(), lr=self.learning_rate)
        
        # Training loop
        best_val_acc = 0
        best_model_state = None
        
        for epoch in range(self.num_epochs):
            model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            for data, labels in train_loader:
                optimizer.zero_grad()
                outputs = model(data)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
            
            # Calculate training accuracy
            train_accuracy = train_correct / train_total
            
            # Simple validation on training data (for early stopping)
            model.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for data, labels in train_loader:
                    outputs = model(data)
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            
            val_accuracy = val_correct / val_total
            
            if val_accuracy > best_val_acc:
                best_val_acc = val_accuracy
                best_model_state = model.state_dict().copy()
            
            if (epoch + 1) % 10 == 0:
                self.logger.info(f"Epoch {epoch+1}/{self.num_epochs} - Train Loss: {train_loss/len(train_loader):.4f}, "
                               f"Train Acc: {train_accuracy:.4f}, Val Acc: {val_accuracy:.4f}")
        
        # Load best model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        
        # Evaluation
        model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for data, labels in test_loader:
                outputs = model(data)
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Calculate metrics
        test_accuracy = accuracy_score(all_labels, all_preds)
        
        # Calculate AUC (handle binary and multiclass cases)
        all_probs = np.array(all_probs)
        if num_classes == 2:
            # Binary classification
            test_auc = roc_auc_score(all_labels, all_probs[:, 1])
        else:
            # Multiclass classification
            test_auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
        
        test_f1 = f1_score(all_labels, all_preds, average='macro')
        
        # Generate classification report
        class_report = classification_report(all_labels, all_preds, 
                                           target_names=label_encoder.classes_, 
                                           output_dict=True)
        
        # Store results
        fold_result = {
            'fold': fold_idx,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'test_auc': test_auc,
            'test_f1': test_f1,
            'classification_report': class_report,
            'label_encoder': label_encoder,
            'model': model,
            'scaler': scaler
        }
        
        self.logger.info(f"Fold {fold_idx} - Test Accuracy: {test_accuracy:.4f}, AUC: {test_auc:.4f}, F1: {test_f1:.4f}")
        
        return fold_result
    
    def run_cross_validation(self, model_name, target='disease'):
        """Run cross-validation for a specific model and target"""
        self.logger.info(f"Starting cross-validation for {model_name} - {target} classification")
        self.logger.info(f"Training independent MLP model for {target} classification task")
        
        # Determine number of folds by checking available files
        fold_files = [f for f in os.listdir(self.cv_splits_dir) if f.startswith('fold_') and f.endswith('_train.csv')]
        num_folds = len(fold_files)
        
        if num_folds == 0:
            raise ValueError(f"No fold files found in {self.cv_splits_dir}")
        
        self.logger.info(f"Found {num_folds} folds")
        
        all_fold_results = []
        
        for fold_idx in range(1, num_folds + 1):  # 1-indexed fold files
            try:
                self.logger.info(f"Processing fold {fold_idx}...")
                
                # Load data for this fold
                train_features, train_labels, test_features, test_labels = self.load_features_and_labels(
                    model_name, fold_idx, target
                )
                
                # Train and evaluate
                fold_result = self.train_and_evaluate(
                    train_features, train_labels, test_features, test_labels, fold_idx, target
                )
                all_fold_results.append(fold_result)
                
            except Exception as e:
                self.logger.error(f"Error processing fold {fold_idx}: {e}")
                continue
        
        if not all_fold_results:
            raise ValueError("No successful fold results")
        
        # Calculate overall statistics
        overall_stats = self.calculate_overall_statistics(all_fold_results)
        
        # Save results
        self.save_results(all_fold_results, model_name, target, overall_stats)
        
        return overall_stats
    
    def calculate_overall_statistics(self, all_fold_results):
        """Calculate overall statistics across all folds with 95% confidence intervals"""
        accuracies = [result['test_accuracy'] for result in all_fold_results]
        aucs = [result['test_auc'] for result in all_fold_results]
        f1s = [result['test_f1'] for result in all_fold_results]
        
        # Calculate means and standard deviations
        accuracy_mean = np.mean(accuracies)
        accuracy_std = np.std(accuracies, ddof=1)  # Use sample standard deviation
        auc_mean = np.mean(aucs)
        auc_std = np.std(aucs, ddof=1)
        f1_mean = np.mean(f1s)
        f1_std = np.std(f1s, ddof=1)
        
        # Calculate 95% confidence intervals
        n = len(all_fold_results)
        if n > 1:
            # t-distribution critical value for 95% CI (approximate for n > 30, use 1.96)
            t_critical = 1.96 if n > 30 else 2.776 if n == 5 else 2.571 if n == 6 else 2.447 if n == 7 else 2.365 if n == 8 else 2.306 if n == 9 else 2.262
            
            accuracy_ci = t_critical * accuracy_std / np.sqrt(n)
            auc_ci = t_critical * auc_std / np.sqrt(n)
            f1_ci = t_critical * f1_std / np.sqrt(n)
        else:
            accuracy_ci = 0.0
            auc_ci = 0.0
            f1_ci = 0.0
        
        overall_stats = {
            'accuracy_mean': accuracy_mean,
            'accuracy_std': accuracy_std,
            'accuracy_ci': accuracy_ci,
            'auc_mean': auc_mean,
            'auc_std': auc_std,
            'auc_ci': auc_ci,
            'f1_mean': f1_mean,
            'f1_std': f1_std,
            'f1_ci': f1_ci,
            'num_folds': n
        }
        
        self.logger.info(f"Overall Results - Accuracy: {accuracy_mean:.4f} ± {accuracy_std:.4f} (95% CI: {accuracy_mean-accuracy_ci:.4f}-{accuracy_mean+accuracy_ci:.4f})")
        self.logger.info(f"Overall Results - AUC: {auc_mean:.4f} ± {auc_std:.4f} (95% CI: {auc_mean-auc_ci:.4f}-{auc_mean+auc_ci:.4f})")
        self.logger.info(f"Overall Results - F1: {f1_mean:.4f} ± {f1_std:.4f} (95% CI: {f1_mean-f1_ci:.4f}-{f1_mean+f1_ci:.4f})")
        
        return overall_stats
    
    def save_results(self, all_fold_results, model_name, target, overall_stats=None):
        """Save cross-validation results"""
        # Calculate overall statistics if not provided
        if overall_stats is None:
            overall_stats = self.calculate_overall_statistics(all_fold_results)
        
        # Set output directory based on target
        if target == 'disease':
            output_dir = self.disease_output_dir
        else:
            output_dir = self.hosp_output_dir
        
        # Save summary to file
        summary_file = os.path.join(output_dir, f"{model_name}_{target}_summary.txt")
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write(f"Cross-Validation Summary for {model_name} - {target.upper()} Classification\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"Model: {model_name}\n")
            f.write(f"Target: {target.upper()}\n")
            f.write(f"Number of folds: {overall_stats['num_folds']}\n")
            f.write(f"Features directory: {self.features_dir}\n")
            f.write(f"CV splits directory: {self.cv_splits_dir}\n\n")
            
            f.write("Overall Performance Metrics:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Accuracy: {overall_stats['accuracy_mean']:.4f} ± {overall_stats['accuracy_std']:.4f} (95% CI: {overall_stats['accuracy_mean']-overall_stats['accuracy_ci']:.4f}-{overall_stats['accuracy_mean']+overall_stats['accuracy_ci']:.4f})\n")
            f.write(f"AUC: {overall_stats['auc_mean']:.4f} ± {overall_stats['auc_std']:.4f} (95% CI: {overall_stats['auc_mean']-overall_stats['auc_ci']:.4f}-{overall_stats['auc_mean']+overall_stats['auc_ci']:.4f})\n")
            f.write(f"F1 Score: {overall_stats['f1_mean']:.4f} ± {overall_stats['f1_std']:.4f} (95% CI: {overall_stats['f1_mean']-overall_stats['f1_ci']:.4f}-{overall_stats['f1_mean']+overall_stats['f1_ci']:.4f})\n\n")
            
            f.write("Per-fold Results:\n")
            f.write("-" * 20 + "\n")
            for result in all_fold_results:
                f.write(f"Fold {result['fold']}: ")
                f.write(f"Accuracy={result['test_accuracy']:.4f}, ")
                f.write(f"AUC={result['test_auc']:.4f}, ")
                f.write(f"F1={result['test_f1']:.4f}\n")
        
        self.logger.info(f"Results saved to: {summary_file}")
        
        return summary_file
    
    def evaluate_all_models(self):
        """Evaluate all models on both disease and hosp classification"""
        print(f"\n{'='*80}")
        print("EVALUATING ALL MODELS")
        print(f"{'='*80}")
        
        # Check available models
        available_models = []
        for model in self.models:
            model_features_dir = os.path.join(self.features_dir, f"features_{model}")
            if os.path.exists(model_features_dir):
                available_models.append(model)
                print(f"Found model: {model}")
            else:
                print(f"Missing model: {model}")
        
        if not available_models:
            raise ValueError("No available models found")
        
        print(f"\nEvaluating {len(available_models)} models...")
        
        # Evaluate disease classification
        print(f"\n{'='*60}")
        print("DISEASE CLASSIFICATION EVALUATION")
        print(f"{'='*60}")
        
        for model in available_models:
            try:
                print(f"\nEvaluating {model} for disease classification...")
                results = self.run_cross_validation(model, 'disease')
                self.disease_results[model] = results
                print(f"Completed {model} disease evaluation")
            except Exception as e:
                print(f"Error evaluating {model} for disease: {e}")
                continue
        
        # Evaluate hosp classification
        print(f"\n{'='*60}")
        print("HOSPITAL CLASSIFICATION EVALUATION")
        print(f"{'='*60}")
        
        for model in available_models:
            try:
                print(f"\nEvaluating {model} for hospital classification...")
                results = self.run_cross_validation(model, 'hosp')
                self.hosp_results[model] = results
                print(f"Completed {model} hospital evaluation")
            except Exception as e:
                print(f"Error evaluating {model} for hospital: {e}")
                continue
    
    def generate_comparison_report(self):
        """Generate comprehensive comparison report"""
        print(f"\n{'='*80}")
        print("GENERATING COMPARISON REPORT")
        print(f"{'='*80}")
        
        # Generate comparison report
        comparison_file = os.path.join(self.comparison_output_dir, "model_comparison_report.txt")
        
        with open(comparison_file, 'w', encoding='utf-8') as f:
            f.write("COMPREHENSIVE MODEL COMPARISON REPORT (MLP-BASED)\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("Note: Each task (disease and hospital classification) uses independent MLP models\n\n")
            
            # Disease classification table
            f.write("DISEASE CLASSIFICATION PERFORMANCE\n")
            f.write("-" * 120 + "\n")
            f.write(f"{'Model':<15} {'Accuracy':<25} {'AUC':<25} {'F1':<25}\n")
            f.write("-" * 120 + "\n")
            
            all_models = set(list(self.disease_results.keys()) + list(self.hosp_results.keys()))
            
            for model in sorted(all_models):
                if model in self.disease_results:
                    disease_metrics = self.disease_results[model]
                    acc_ci = f"({disease_metrics['accuracy_mean']-disease_metrics['accuracy_ci']:.4f}-{disease_metrics['accuracy_mean']+disease_metrics['accuracy_ci']:.4f})"
                    auc_ci = f"({disease_metrics['auc_mean']-disease_metrics['auc_ci']:.4f}-{disease_metrics['auc_mean']+disease_metrics['auc_ci']:.4f})"
                    f1_ci = f"({disease_metrics['f1_mean']-disease_metrics['f1_ci']:.4f}-{disease_metrics['f1_mean']+disease_metrics['f1_ci']:.4f})"
                    
                    f.write(f"{model:<15} {disease_metrics['accuracy_mean']:.4f}±{disease_metrics['accuracy_std']:.4f} {acc_ci:<15} {disease_metrics['auc_mean']:.4f}±{disease_metrics['auc_std']:.4f} {auc_ci:<15} {disease_metrics['f1_mean']:.4f}±{disease_metrics['f1_std']:.4f} {f1_ci:<15}\n")
            
            f.write("\n" + "=" * 120 + "\n\n")
            
            # Hospital classification table
            f.write("HOSPITAL CLASSIFICATION PERFORMANCE\n")
            f.write("-" * 120 + "\n")
            f.write(f"{'Model':<15} {'Accuracy':<25} {'AUC':<25} {'F1':<25}\n")
            f.write("-" * 120 + "\n")
            
            for model in sorted(all_models):
                if model in self.hosp_results:
                    hosp_metrics = self.hosp_results[model]
                    acc_ci = f"({hosp_metrics['accuracy_mean']-hosp_metrics['accuracy_ci']:.4f}-{hosp_metrics['accuracy_mean']+hosp_metrics['accuracy_ci']:.4f})"
                    auc_ci = f"({hosp_metrics['auc_mean']-hosp_metrics['auc_ci']:.4f}-{hosp_metrics['auc_mean']+hosp_metrics['auc_ci']:.4f})"
                    f1_ci = f"({hosp_metrics['f1_mean']-hosp_metrics['f1_ci']:.4f}-{hosp_metrics['f1_mean']+hosp_metrics['f1_ci']:.4f})"
                    
                    f.write(f"{model:<15} {hosp_metrics['accuracy_mean']:.4f}±{hosp_metrics['accuracy_std']:.4f} {acc_ci:<15} {hosp_metrics['auc_mean']:.4f}±{hosp_metrics['auc_std']:.4f} {auc_ci:<15} {hosp_metrics['f1_mean']:.4f}±{hosp_metrics['f1_std']:.4f} {f1_ci:<15}\n")
            
            f.write("\n" + "=" * 80 + "\n\n")
            
            # Model rankings
            f.write("MODEL RANKINGS\n")
            f.write("=" * 30 + "\n\n")
            
            # Disease classification ranking
            disease_ranking = sorted(
                [(model, self.disease_results[model]['accuracy_mean']) for model in self.disease_results.keys()],
                key=lambda x: x[1], reverse=True
            )
            
            f.write("Disease Classification Ranking (by Accuracy):\n")
            f.write("-" * 40 + "\n")
            for i, (model, acc) in enumerate(disease_ranking, 1):
                f.write(f"{i:2d}. {model:<15} {acc:.4f}\n")
            
            f.write("\n")
            
            # Hospital classification ranking
            hosp_ranking = sorted(
                [(model, self.hosp_results[model]['accuracy_mean']) for model in self.hosp_results.keys()],
                key=lambda x: x[1], reverse=True
            )
            
            f.write("Hospital Classification Ranking (by Accuracy):\n")
            f.write("-" * 40 + "\n")
            for i, (model, acc) in enumerate(hosp_ranking, 1):
                f.write(f"{i:2d}. {model:<15} {acc:.4f}\n")
            
            f.write("\n" + "=" * 80 + "\n\n")
            
            # Detailed analysis
            f.write("DETAILED ANALYSIS\n")
            f.write("=" * 20 + "\n\n")
            
            for model in sorted(all_models):
                f.write(f"Model: {model}\n")
                f.write("-" * 30 + "\n")
                
                # Disease prediction results
                if model in self.disease_results:
                    disease_metrics = self.disease_results[model]
                    f.write("Disease Prediction:\n")
                    f.write(f"  Accuracy: {disease_metrics['accuracy_mean']:.4f} ± {disease_metrics['accuracy_std']:.4f} (95% CI: {disease_metrics['accuracy_mean']-disease_metrics['accuracy_ci']:.4f}-{disease_metrics['accuracy_mean']+disease_metrics['accuracy_ci']:.4f})\n")
                    f.write(f"  AUC: {disease_metrics['auc_mean']:.4f} ± {disease_metrics['auc_std']:.4f} (95% CI: {disease_metrics['auc_mean']-disease_metrics['auc_ci']:.4f}-{disease_metrics['auc_mean']+disease_metrics['auc_ci']:.4f})\n")
                    f.write(f"  F1: {disease_metrics['f1_mean']:.4f} ± {disease_metrics['f1_std']:.4f} (95% CI: {disease_metrics['f1_mean']-disease_metrics['f1_ci']:.4f}-{disease_metrics['f1_mean']+disease_metrics['f1_ci']:.4f})\n\n")
                
                # Hospital prediction results
                if model in self.hosp_results:
                    hosp_metrics = self.hosp_results[model]
                    f.write("Hospital Prediction:\n")
                    f.write(f"  Accuracy: {hosp_metrics['accuracy_mean']:.4f} ± {hosp_metrics['accuracy_std']:.4f} (95% CI: {hosp_metrics['accuracy_mean']-hosp_metrics['accuracy_ci']:.4f}-{hosp_metrics['accuracy_mean']+hosp_metrics['accuracy_ci']:.4f})\n")
                    f.write(f"  AUC: {hosp_metrics['auc_mean']:.4f} ± {hosp_metrics['auc_std']:.4f} (95% CI: {hosp_metrics['auc_mean']-hosp_metrics['auc_ci']:.4f}-{hosp_metrics['auc_mean']+hosp_metrics['auc_ci']:.4f})\n")
                    f.write(f"  F1: {hosp_metrics['f1_mean']:.4f} ± {hosp_metrics['f1_std']:.4f} (95% CI: {hosp_metrics['f1_mean']-hosp_metrics['f1_ci']:.4f}-{hosp_metrics['f1_mean']+hosp_metrics['f1_ci']:.4f})\n\n")
                
                f.write("\n" + "=" * 50 + "\n\n")
        
        print(f"Comparison report saved: {comparison_file}")
        
        # Also generate CSV version
        csv_file = os.path.join(self.comparison_output_dir, "model_comparison_results.csv")
        
        def create_csv_row(model, target, metrics):
            """Helper function to create CSV row"""
            return {
                'model': model,
                'target': target,
                'accuracy_mean': metrics['accuracy_mean'],
                'accuracy_std': metrics['accuracy_std'],
                'accuracy_ci': metrics['accuracy_ci'],
                'accuracy_ci_lower': metrics['accuracy_mean'] - metrics['accuracy_ci'],
                'accuracy_ci_upper': metrics['accuracy_mean'] + metrics['accuracy_ci'],
                'auc_mean': metrics['auc_mean'],
                'auc_std': metrics['auc_std'],
                'auc_ci': metrics['auc_ci'],
                'auc_ci_lower': metrics['auc_mean'] - metrics['auc_ci'],
                'auc_ci_upper': metrics['auc_mean'] + metrics['auc_ci'],
                'f1_mean': metrics['f1_mean'],
                'f1_std': metrics['f1_std'],
                'f1_ci': metrics['f1_ci'],
                'f1_ci_lower': metrics['f1_mean'] - metrics['f1_ci'],
                'f1_ci_upper': metrics['f1_mean'] + metrics['f1_ci']
            }
        
        csv_data = []
        for model in sorted(all_models):
            if model in self.disease_results:
                csv_data.append(create_csv_row(model, 'disease', self.disease_results[model]))
            if model in self.hosp_results:
                csv_data.append(create_csv_row(model, 'hosp', self.hosp_results[model]))
        
        if csv_data:
            df = pd.DataFrame(csv_data)
            
            # Round all numeric columns to 4 decimal places
            numeric_columns = df.select_dtypes(include=[np.number]).columns
            for col in numeric_columns:
                df[col] = df[col].round(4)
            
            df.to_csv(csv_file, index=False, float_format='%.4f')
            print(f"CSV comparison saved to: {csv_file}")
        
        return comparison_file, csv_file
    
    def create_visualizations(self):
        """Create visualization plots"""
        print(f"\n{'='*80}")
        print("CREATING VISUALIZATIONS")
        print(f"{'='*80}")
        
        viz_dir = os.path.join(self.comparison_output_dir, "visualizations")
        os.makedirs(viz_dir, exist_ok=True)
        
        # 1. Model comparison heatmap
        models = sorted(list(set(list(self.disease_results.keys()) + list(self.hosp_results.keys()))))
        metrics = ['accuracy', 'auc', 'f1']
        targets = ['disease', 'hosp']
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for i, metric in enumerate(metrics):
            data_matrix = np.zeros((len(models), len(targets)))
            
            for j, model in enumerate(models):
                for k, target in enumerate(targets):
                    if target == 'disease' and model in self.disease_results:
                        data_matrix[j, k] = self.disease_results[model][f'{metric}_mean']
                    elif target == 'hosp' and model in self.hosp_results:
                        data_matrix[j, k] = self.hosp_results[model][f'{metric}_mean']
                    else:
                        data_matrix[j, k] = np.nan
            
            sns.heatmap(data_matrix, 
                       xticklabels=targets, 
                       yticklabels=models,
                       annot=True, 
                       fmt='.4f', 
                       cmap='RdYlBu_r',
                       ax=axes[i],
                       cbar_kws={'label': f'{metric.upper()} Score'})
            axes[i].set_title(f'{metric.upper()} Comparison')
        
        plt.tight_layout()
        heatmap_file = os.path.join(viz_dir, "model_comparison_heatmap.png")
        plt.savefig(heatmap_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Heatmap saved: {heatmap_file}")
        
        # 2. Model ranking bar plots
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        def create_ranking_plot(ax, results, title, color):
            """Helper function to create ranking plot"""
            ranking = sorted(
                [(model, results[model]['accuracy_mean']) for model in results.keys()],
                key=lambda x: x[1], reverse=True
            )
            
            models = [item[0] for item in ranking]
            accuracies = [item[1] for item in ranking]
            
            bars = ax.bar(range(len(models)), accuracies, color=color, alpha=0.8)
            ax.set_title(title)
            ax.set_xlabel('Model')
            ax.set_ylabel('Accuracy')
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(models, rotation=45, ha='right')
            ax.grid(True, alpha=0.3)
            
            for bar, acc in zip(bars, accuracies):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{acc:.4f}', ha='center', va='bottom', fontsize=10)
        
        # Create ranking plots
        create_ranking_plot(axes[0], self.disease_results, 'Disease Classification Ranking', 'skyblue')
        create_ranking_plot(axes[1], self.hosp_results, 'Hospital Classification Ranking', 'lightcoral')
        
        plt.tight_layout()
        ranking_file = os.path.join(viz_dir, "model_ranking_plots.png")
        plt.savefig(ranking_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Ranking plots saved: {ranking_file}")
        
        print(f"All visualizations completed")
    
    def run_complete_evaluation(self):
        """Run complete evaluation pipeline"""
        print(f"{'='*80}")
        print("INTEGRATED MODEL EVALUATION PIPELINE")
        print(f"{'='*80}")
        print(f"CV Splits Directory: {self.cv_splits_dir}")
        print(f"Features Directory: {self.features_dir}")
        print(f"Output Directory: {self.output_dir}")
        print(f"Models to evaluate: {self.models}")
        
        # Step 1: Evaluate all models
        self.evaluate_all_models()
        
        # Step 2: Generate comparison report
        comparison_file, csv_file = self.generate_comparison_report()
        
        # Step 3: Create visualizations
        self.create_visualizations()
        
        # Final summary
        print(f"\n{'='*80}")
        print("EVALUATION COMPLETED SUCCESSFULLY")
        print(f"{'='*80}")
        print(f"Disease classification results: {self.disease_output_dir}")
        print(f"Hospital classification results: {self.hosp_output_dir}")
        print(f"Comparison results: {self.comparison_output_dir}")
        print(f"\nKey files generated:")
        print(f"  - Comparison report: {comparison_file}")
        print(f"  - Comparison data: {csv_file}")
        print(f"  - Visualizations: {self.comparison_output_dir}/visualizations/")
        
        return {
            'disease_results': self.disease_results,
            'hosp_results': self.hosp_results,
            'comparison_file': comparison_file,
            'csv_file': csv_file
        }

def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description='Integrated Model Evaluation Pipeline (MLP-based)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run complete evaluation with default paths
  python 06_model_evaluation.py --cv_splits_dir results/wsi_patch_filter_20251030_220737/cv_splits --features_dir results/wsi_patch_filter_20251030_220737 --original_patches_csv results/wsi_patch_filter_20251030_220737/conch_filtered_patches.csv
  
  # Run evaluation with custom output directory
  python 06_model_evaluation.py --cv_splits_dir path/to/cv_splits --features_dir path/to/features --output_dir results/my_evaluation --original_patches_csv path/to/conch_filtered_patches.csv
  
  # Run with custom MLP training parameters
  python 06_model_evaluation.py --cv_splits_dir path/to/cv_splits --features_dir path/to/features --original_patches_csv path/to/conch_filtered_patches.csv --num_epochs 50 --learning_rate 5e-4 --batch_size 32
        """
    )
    
    parser.add_argument('--cv_splits_dir', required=True,
                        help='Directory containing cross-validation splits')
    
    parser.add_argument('--features_dir', required=True,
                        help='Base directory containing extracted features')
    
    parser.add_argument('--original_patches_csv',
                        help='Path to original conch_filtered_patches.csv file (for accurate feature matching)')
    
    parser.add_argument('--output_dir', 
                        help='Output directory for results (default: same as features_dir)')
    
    parser.add_argument('--models', nargs='+',
                        help='Specific models to evaluate (default: all predefined models)')
    
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use (auto, cpu, cuda)')
    
    parser.add_argument('--num_epochs', type=int, default=30,
                        help='Number of training epochs for MLP')
    
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='Learning rate for MLP training')
    
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for MLP training')
    
    args = parser.parse_args()
    
    # Set default output directory to features_dir if not specified
    if args.output_dir is None:
        args.output_dir = args.features_dir
    
    # Try to find original patches CSV if not provided
    if args.original_patches_csv is None:
        # Look for conch_filtered_patches.csv in features_dir
        potential_csv = os.path.join(args.features_dir, "conch_filtered_patches.csv")
        if os.path.exists(potential_csv):
            args.original_patches_csv = potential_csv
            print(f"Found original patches CSV: {args.original_patches_csv}")
        else:
            print(f"Warning: original_patches_csv not provided and not found in {args.features_dir}")
            print("Feature matching will use sequential order (may be less accurate)")
    
    # Initialize and run pipeline
    evaluator = IntegratedModelEvaluator(
        cv_splits_dir=args.cv_splits_dir,
        features_dir=args.features_dir,
        output_dir=args.output_dir,
        original_patches_csv=args.original_patches_csv,
        models=args.models,
        device=args.device
    )
    
    # Update training parameters if provided
    if args.num_epochs != 30:
        evaluator.num_epochs = args.num_epochs
    if args.learning_rate != 1e-3:
        evaluator.learning_rate = args.learning_rate
    if args.batch_size != 64:
        evaluator.batch_size = args.batch_size
    
    # Run complete evaluation
    results = evaluator.run_complete_evaluation()
    
    print(f"\nEvaluation completed successfully!")
    print(f"Results saved in: {args.output_dir}")

if __name__ == "__main__":
    main() 