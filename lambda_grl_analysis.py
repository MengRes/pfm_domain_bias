import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import os
import glob
import logging
import sys
import argparse
import warnings
import json
from datetime import datetime
import time

warnings.filterwarnings('ignore')

# ============================================================================
# Argument Parser Setup
# ============================================================================

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Lambda GRL Analysis for Adversarial Training')
    
    # Dataset arguments
    parser.add_argument('--meta_path', type=str, 
                       default="results/wsi_patch_filter_20251030_220737/conch_filtered_patches.csv",
                       help='Path to metadata CSV file')
    parser.add_argument('--base_dir', type=str, 
                       default="results/wsi_patch_filter_20251030_220737",
                       help='Base directory containing feature folders')
    parser.add_argument('--model_name', type=str, default="CONCH",
                       help='Model name to analyze')
    parser.add_argument('--original_patches_csv', type=str, default=None,
                       help='Path to original conch_filtered_patches.csv file (for accurate feature matching)')
    parser.add_argument('--cv_splits_dir', type=str, default=None,
                       help='Directory containing cross-validation splits (optional, for using pre-defined splits)')
    
    # Lambda GRL analysis
    parser.add_argument('--lambda_range', nargs='+', type=float,
                       default=[0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
                       help='Range of lambda_grl values to test')
    
    # Training arguments
    parser.add_argument('--num_epochs', type=int, default=30,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size')
    parser.add_argument('--hidden_dim', type=int, default=512,
                       help='Hidden layer dimension')
    parser.add_argument('--n_splits', type=int, default=5,
                       help='Number of cross-validation folds')
    parser.add_argument('--random_state', type=int, default=42,
                       help='Random seed for reproducibility')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default="lambda_grl_analysis",
                       help='Output directory for results')
    parser.add_argument('--log_file', type=str, default="lambda_grl_analysis.log",
                       help='Log file name')
    
    # Optional arguments
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.num_epochs <= 0:
        raise ValueError("num_epochs must be positive")
    if args.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if args.hidden_dim <= 0:
        raise ValueError("hidden_dim must be positive")
    if args.n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    
    return args

# ============================================================================
# Model Classes
# ============================================================================

class GradientReversalFunction(Function):
    """Gradient reversal layer for adversarial training"""
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None

class GRL(nn.Module):
    """Gradient Reversal Layer wrapper"""
    def __init__(self, lambda_=1.0):
        super().__init__()
        self.lambda_ = lambda_
    
    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)

class DomainInvariantModel(nn.Module):
    """Domain invariant model with adversarial training"""
    def __init__(self, input_dim, num_classes, num_domains, lambda_grl=1.0, hidden_dim=512):
        super().__init__()
        
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, hidden_dim // 4)
        )
        
        self.disease_classifier = nn.Linear(hidden_dim // 4, num_classes)
        self.domain_classifier = nn.Sequential(
            GRL(lambda_=lambda_grl),
            nn.Linear(hidden_dim // 4, hidden_dim // 8),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 8, num_domains)
        )
    
    def forward(self, x):
        z_proj = self.projection(x)
        disease_logits = self.disease_classifier(z_proj)
        domain_logits = self.domain_classifier(z_proj)
        return disease_logits, domain_logits, z_proj

# ============================================================================
# Utility Functions
# ============================================================================

def compute_metrics(y_true, y_pred, y_prob=None):
    """Compute accuracy, AUC, and F1 score"""
    acc = accuracy_score(y_true, y_pred)
    
    if y_prob is not None and len(np.unique(y_true)) > 1:
        # For multi-class, use one-vs-rest AUC
        if len(np.unique(y_true)) > 2:
            try:
                auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
            except ValueError:
                auc = 0.5
        else:
            try:
                auc = roc_auc_score(y_true, y_prob[:, 1] if y_prob.shape[1] == 2 else y_prob)
            except ValueError:
                auc = 0.5
    else:
        auc = 0.0
    
    f1 = f1_score(y_true, y_pred, average='macro')
    return acc, auc, f1

def train_adversarial_model(model, train_loader, val_loader, device, args, lambda_grl):
    """Train domain invariant model with adversarial training"""
    criterion_disease = nn.CrossEntropyLoss()
    criterion_domain = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    best_val_acc = 0
    best_model_state = None
    logger = logging.getLogger(__name__)
    
    for epoch in range(args.num_epochs):
        # Training
        model.train()
        train_loss = 0
        
        for batch_x, batch_y_disease, batch_y_domain in train_loader:
            batch_x = batch_x.to(device)
            batch_y_disease = batch_y_disease.to(device)
            batch_y_domain = batch_y_domain.to(device)
            
            optimizer.zero_grad()
            disease_logits, domain_logits, _ = model(batch_x)
            
            loss_disease = criterion_disease(disease_logits, batch_y_disease)
            loss_domain = criterion_domain(domain_logits, batch_y_domain)
            total_loss = loss_disease + lambda_grl * loss_domain
            
            total_loss.backward()
            optimizer.step()
            
            train_loss += total_loss.item()
        
        # Validation
        model.eval()
        val_loss = 0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch_x, batch_y_disease, batch_y_domain in val_loader:
                batch_x = batch_x.to(device)
                batch_y_disease = batch_y_disease.to(device)
                
                disease_logits, domain_logits, _ = model(batch_x)
                loss_disease = criterion_disease(disease_logits, batch_y_disease)
                val_loss += loss_disease.item()
                
                probs = torch.softmax(disease_logits, dim=1)
                preds = torch.argmax(disease_logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch_y_disease.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        val_acc, val_auc, val_f1 = compute_metrics(all_labels, all_preds, np.array(all_probs))
        scheduler.step(val_loss)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
        
        if args.verbose and (epoch + 1) % 10 == 0:
            logger.info(f"Epoch {epoch+1}/{args.num_epochs} (λ={lambda_grl}): "
                       f"Train Loss={train_loss/len(train_loader):.4f}, "
                       f"Val Loss={val_loss/len(val_loader):.4f}, "
                       f"Val Acc={val_acc:.4f}, Val AUC={val_auc:.4f}, Val F1={val_f1:.4f}")
    
    return best_model_state, best_val_acc

def evaluate_model(model, test_loader, device, task='disease'):
    """Evaluate model performance"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in test_loader:
            if task == 'disease':
                batch_x, batch_y_disease, batch_y_domain = batch
                batch_y = batch_y_disease
            else:  # domain
                batch_x, batch_y_disease, batch_y_domain = batch
                batch_y = batch_y_domain
            
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            if task == 'disease':
                outputs, _, _ = model(batch_x)
            else:
                _, outputs, _ = model(batch_x)
            
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    acc, auc, f1 = compute_metrics(all_labels, all_preds, np.array(all_probs))
    return acc, auc, f1, all_preds, all_labels, all_probs

def load_data_and_features(meta_path, feature_dir, original_patches_csv=None):
    """Load data and features for a specific model with accurate patch matching"""
    logger = logging.getLogger(__name__)
    logger.info(f"Loading data and features from: {feature_dir}")
    
    # Load metadata
    meta = pd.read_csv(meta_path)
    
    # Load original patches CSV for accurate matching if provided
    patch_mapping_cache = {}
    if original_patches_csv and os.path.exists(original_patches_csv):
        logger.info(f"Loading original patches CSV for accurate feature matching: {original_patches_csv}")
        original_df = pd.read_csv(original_patches_csv)
        # Create mapping for each WSI: (patch_x, patch_y) -> index
        for wsi_id in original_df['wsi_id'].unique():
            wsi_patches = original_df[original_df['wsi_id'] == wsi_id]
            mapping = {}
            for idx, (_, row) in enumerate(wsi_patches.iterrows()):
                patch_key = (row['patch_x'], row['patch_y'])
                mapping[patch_key] = idx
            patch_mapping_cache[wsi_id] = mapping
    else:
        logger.warning("Original patches CSV not provided, using sequential matching (may be less accurate)")
    
    # Load features
    feature_files = sorted(glob.glob(f"{feature_dir}/*_features.pt"))
    
    if not feature_files:
        raise ValueError(f"No feature files found in {feature_dir}")
    
    all_features = []
    all_wsi_ids = []
    all_disease_labels = []
    all_hospital_labels = []
    
    for f in feature_files:
        wsi_id = f.split("/")[-1].replace("_features.pt", "")
        
        # Load features with error handling
        try:
            feats = torch.load(f, weights_only=True, map_location="cpu")
        except (TypeError, RuntimeError):
            feats = torch.load(f, weights_only=False, map_location="cpu")
        
        if isinstance(feats, torch.Tensor):
            feats = feats.numpy()
        
        # Filter patches for this WSI
        mask = meta['wsi_id'] == wsi_id
        if mask.sum() == 0:
            continue
        
        wsi_meta = meta[mask]
        
        # Use patch coordinate matching if available
        if wsi_id in patch_mapping_cache:
            patch_mapping = patch_mapping_cache[wsi_id]
            wsi_features_list = []
            wsi_labels = []
            wsi_hosps = []
            
            for _, row in wsi_meta.iterrows():
                patch_key = (row['patch_x'], row['patch_y'])
                if patch_key in patch_mapping:
                    feature_idx = patch_mapping[patch_key]
                    if feature_idx < len(feats):
                        wsi_features_list.append(feats[feature_idx])
                        # Use 'label' instead of 'patch_label' for disease classification
                        wsi_labels.append(row.get('label', row.get('patch_label', 'Unknown')))
                        wsi_hosps.append(row['hosp'])
            
            if wsi_features_list:
                all_features.append(np.array(wsi_features_list))
                all_wsi_ids.extend([wsi_id] * len(wsi_features_list))
                all_disease_labels.extend(wsi_labels)
                all_hospital_labels.extend(wsi_hosps)
        else:
            # Fallback: sequential matching
            n_patches = len(wsi_meta)
            if feats.shape[0] < n_patches:
                logger.warning(f"{wsi_id} has {feats.shape[0]} features but {n_patches} patches")
                continue
            
            feats = feats[:n_patches]
            all_features.append(feats)
            all_wsi_ids.extend([wsi_id] * n_patches)
            # Use 'label' instead of 'patch_label' for disease classification
            all_disease_labels.extend(wsi_meta.get('label', wsi_meta.get('patch_label', 'Unknown')).tolist())
            all_hospital_labels.extend(wsi_meta['hosp'].tolist())
    
    if not all_features:
        raise ValueError(f"No valid features found in {feature_dir}")
    
    features = np.vstack(all_features)
    wsi_ids = np.array(all_wsi_ids)
    disease_labels = np.array(all_disease_labels)
    hospital_labels = np.array(all_hospital_labels)
    
    logger.info(f"Loaded {len(features)} patches from {len(np.unique(wsi_ids))} WSIs")
    logger.info(f"Feature dimension: {features.shape[1]}")
    logger.info(f"Disease classes: {np.unique(disease_labels)}")
    logger.info(f"Hospital classes: {np.unique(hospital_labels)}")
    
    return features, wsi_ids, disease_labels, hospital_labels

def load_features_from_cv_split(fold_idx, cv_splits_dir, feature_dir, model_name, original_patches_csv=None, logger=None):
    """Load features and labels for a specific fold from pre-defined CV splits"""
    if logger is None:
        logger = logging.getLogger(__name__)
    
    # Load train and test splits
    train_file = os.path.join(cv_splits_dir, f"fold_{fold_idx}_train.csv")
    test_file = os.path.join(cv_splits_dir, f"fold_{fold_idx}_test.csv")
    
    if not os.path.exists(train_file) or not os.path.exists(test_file):
        raise FileNotFoundError(f"CV split files not found for fold {fold_idx}: {train_file}, {test_file}")
    
    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)
    
    logger.info(f"Fold {fold_idx}: Train samples: {len(train_df)}, Test samples: {len(test_df)}")
    
    # Load original patches CSV for accurate matching if provided
    patch_mapping_cache = {}
    if original_patches_csv and os.path.exists(original_patches_csv):
        original_df = pd.read_csv(original_patches_csv)
        # Create mapping for each WSI: (patch_x, patch_y) -> index
        for wsi_id in original_df['wsi_id'].unique():
            wsi_patches = original_df[original_df['wsi_id'] == wsi_id]
            mapping = {}
            for idx, (_, row) in enumerate(wsi_patches.iterrows()):
                patch_key = (row['patch_x'], row['patch_y'])
                mapping[patch_key] = idx
            patch_mapping_cache[wsi_id] = mapping
    
    def _load_features_from_df(df):
        """Helper function to load features from a DataFrame"""
        features = []
        labels = []
        hospitals = []
        
        for wsi_id, wsi_patches in df.groupby('wsi_id'):
            feature_file = os.path.join(feature_dir, f"{wsi_id}_features.pt")
            if not os.path.exists(feature_file):
                logger.warning(f"Feature file not found: {feature_file}")
                continue
            
            # Load features with error handling
            try:
                wsi_features = torch.load(feature_file, weights_only=True, map_location='cpu')
            except (TypeError, RuntimeError):
                wsi_features = torch.load(feature_file, weights_only=False, map_location='cpu')
            
            if isinstance(wsi_features, torch.Tensor):
                wsi_features = wsi_features.numpy()
            
            # Get patch index mapping if original CSV is available
            patch_mapping = patch_mapping_cache.get(wsi_id)
            
            # Extract features for specific patches in this WSI
            num_patches_in_wsi = wsi_features.shape[0]
            
            if patch_mapping is not None:
                # Match by patch_x and patch_y
                for _, patch_row in wsi_patches.iterrows():
                    patch_key = (patch_row['patch_x'], patch_row['patch_y'])
                    if patch_key in patch_mapping:
                        feature_idx = patch_mapping[patch_key]
                        if feature_idx < num_patches_in_wsi:
                            features.append(wsi_features[feature_idx])
                            labels.append(patch_row['label'])
                            hospitals.append(patch_row['hosp'])
            else:
                # Fallback: use sequential matching
                for i, (_, patch_row) in enumerate(wsi_patches.iterrows()):
                    if i < num_patches_in_wsi:
                        features.append(wsi_features[i])
                        labels.append(patch_row['label'])
                        hospitals.append(patch_row['hosp'])
                    else:
                        break
        
        return np.array(features), np.array(labels), np.array(hospitals)
    
    # Load train and test features
    train_features, train_labels, train_hospitals = _load_features_from_df(train_df)
    test_features, test_labels, test_hospitals = _load_features_from_df(test_df)
    
    logger.info(f"Fold {fold_idx}: Train features shape: {train_features.shape}, Test features shape: {test_features.shape}")
    
    return train_features, train_labels, train_hospitals, test_features, test_labels, test_hospitals

def analyze_lambda_grl_effect(args, device, logger):
    """Analyze the effect of different lambda_grl values"""
    logger.info("="*60)
    logger.info(f"Lambda GRL Analysis for {args.model_name}")
    logger.info("="*60)
    
    # Build paths
    feature_dir = f"{args.base_dir}/features_{args.model_name}"
    
    # Try to find original patches CSV if not provided
    original_patches_csv = args.original_patches_csv
    if original_patches_csv is None:
        potential_csv = os.path.join(args.base_dir, "conch_filtered_patches.csv")
        if os.path.exists(potential_csv):
            original_patches_csv = potential_csv
            logger.info(f"Found original patches CSV: {original_patches_csv}")
    
    # Try to find CV splits directory if not provided
    cv_splits_dir = args.cv_splits_dir
    if cv_splits_dir is None:
        potential_cv_dir = os.path.join(args.base_dir, "cv_splits")
        if os.path.exists(potential_cv_dir):
            cv_splits_dir = potential_cv_dir
            logger.info(f"Found CV splits directory: {cv_splits_dir}")
    
    # Determine number of folds
    if cv_splits_dir and os.path.exists(cv_splits_dir):
        # Count available folds
        fold_files = glob.glob(os.path.join(cv_splits_dir, "fold_*_train.csv"))
        n_splits = len(fold_files)
        if n_splits == 0:
            logger.warning(f"No CV split files found in {cv_splits_dir}, falling back to StratifiedKFold")
            cv_splits_dir = None
            n_splits = args.n_splits
        else:
            logger.info(f"Using pre-defined CV splits with {n_splits} folds from {cv_splits_dir}")
    else:
        logger.info(f"CV splits directory not provided or not found, using StratifiedKFold with {args.n_splits} folds")
        n_splits = args.n_splits
    
    # Encode labels (needed for both approaches)
    le_disease = LabelEncoder()
    le_hospital = LabelEncoder()
    
    if cv_splits_dir:
        # Use pre-defined CV splits
        # Load first fold to get feature dimension (folds are 1-indexed)
        train_features, _, _, _, _, _ = load_features_from_cv_split(
            1, cv_splits_dir, feature_dir, args.model_name, 
            original_patches_csv=original_patches_csv, logger=logger
        )
        feature_dim = train_features.shape[1]
        
        # Collect all unique labels from all folds to ensure complete class space
        # Note: CV splits use 1-indexed fold numbers (fold_1, fold_2, etc.)
        all_disease_labels = []
        all_hospital_labels = []
        for fold in range(1, n_splits + 1):
            train_features_fold, train_labels_fold, train_hospitals_fold, _, _, _ = load_features_from_cv_split(
                fold, cv_splits_dir, feature_dir, args.model_name,
                original_patches_csv=original_patches_csv, logger=logger
            )
            all_disease_labels.extend(train_labels_fold)
            all_hospital_labels.extend(train_hospitals_fold)
        
        # Encode labels using all collected labels to ensure complete class space
        le_disease.fit(all_disease_labels)
        le_hospital.fit(all_hospital_labels)
        
        num_classes = len(le_disease.classes_)
        num_domains = len(le_hospital.classes_)
        
        logger.info(f"Number of disease classes: {num_classes} (from all folds)")
        logger.info(f"Number of hospital domains: {num_domains} (from all folds)")
    else:
        # Use StratifiedKFold (original approach)
        features, wsi_ids, disease_labels, hospital_labels = load_data_and_features(
            args.meta_path, feature_dir, original_patches_csv=original_patches_csv
        )
        
        disease_encoded = le_disease.fit_transform(disease_labels)
        hospital_encoded = le_hospital.fit_transform(hospital_labels)
        
        num_classes = len(le_disease.classes_)
        num_domains = len(le_hospital.classes_)
        feature_dim = features.shape[1]
        
        logger.info(f"Number of disease classes: {num_classes}")
        logger.info(f"Number of hospital domains: {num_domains}")
        
        # Setup StratifiedKFold
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.random_state)
        unique_wsis = np.unique(wsi_ids)
        wsi_to_disease = {}
        for wsi, label in zip(wsi_ids, disease_labels):
            if wsi not in wsi_to_disease:
                wsi_to_disease[wsi] = label
        wsi_disease_labels = [wsi_to_disease[wsi] for wsi in unique_wsis]
        wsi_disease_encoded = le_disease.transform(wsi_disease_labels)
    
    # Results storage
    results = {
        'lambda_grl': [],
        'disease_acc': [], 'disease_auc': [], 'disease_f1': [],
        'hospital_acc': [], 'hospital_auc': [], 'hospital_f1': [],
        'disease_acc_std': [], 'disease_auc_std': [], 'disease_f1_std': [],
        'hospital_acc_std': [], 'hospital_auc_std': [], 'hospital_f1_std': []
    }
    
    # Test each lambda value
    for lambda_grl in args.lambda_range:
        logger.info(f"\nTesting lambda_grl = {lambda_grl}")
        logger.info("-" * 40)
        
        # Store fold results for this lambda
        fold_disease_acc = []
        fold_disease_auc = []
        fold_disease_f1 = []
        fold_hospital_acc = []
        fold_hospital_auc = []
        fold_hospital_f1 = []
        
        # Cross-validation
        # Note: CV splits use 1-indexed fold numbers (fold_1, fold_2, etc.)
        for fold_idx in range(1, n_splits + 1):
            if args.verbose:
                logger.info(f"Fold {fold_idx}/{n_splits}")
            
            if cv_splits_dir:
                # Load features from pre-defined CV splits
                train_features, train_labels, train_hospitals, test_features, test_labels, test_hospitals = load_features_from_cv_split(
                    fold_idx, cv_splits_dir, feature_dir, args.model_name,
                    original_patches_csv=original_patches_csv, logger=logger
                )
                
                # Encode labels
                train_disease_encoded = le_disease.transform(train_labels)
                test_disease_encoded = le_disease.transform(test_labels)
                train_hospital_encoded = le_hospital.transform(train_hospitals)
                test_hospital_encoded = le_hospital.transform(test_hospitals)
                
                # Further split train into train/val
                train_val_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                train_idx, val_idx = next(train_val_skf.split(train_features, train_disease_encoded))
                
                X_train_final = train_features[train_idx]
                X_val = train_features[val_idx]
                y_train_disease_final = train_disease_encoded[train_idx]
                y_val_disease = train_disease_encoded[val_idx]
                y_train_hospital_final = train_hospital_encoded[train_idx]
                y_val_hospital = train_hospital_encoded[val_idx]
                
                X_test = test_features
                y_test_disease = test_disease_encoded
                y_test_hospital = test_hospital_encoded
            else:
                # Use StratifiedKFold (original approach)
                # Get train/test WSI IDs
                train_wsi_idx = None
                test_wsi_idx = None
                for i, (train_idx, test_idx) in enumerate(skf.split(unique_wsis, wsi_disease_encoded)):
                    if i == fold:
                        train_wsi_idx = train_idx
                        test_wsi_idx = test_idx
                        break
                
                train_wsis = unique_wsis[train_wsi_idx]
                test_wsis = unique_wsis[test_wsi_idx]
                
                # Create train/test masks
                train_mask = np.isin(wsi_ids, train_wsis)
                test_mask = np.isin(wsi_ids, test_wsis)
                
                # Split data
                X_train, X_test = features[train_mask], features[test_mask]
                y_train_disease, y_test_disease = disease_encoded[train_mask], disease_encoded[test_mask]
                y_train_hospital, y_test_hospital = hospital_encoded[train_mask], hospital_encoded[test_mask]
                
                # Further split train into train/val
                train_val_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                train_idx, val_idx = next(train_val_skf.split(X_train, y_train_disease))
                
                X_train_final = X_train[train_idx]
                X_val = X_train[val_idx]
                y_train_disease_final = y_train_disease[train_idx]
                y_val_disease = y_train_disease[val_idx]
                y_train_hospital_final = y_train_hospital[train_idx]
                y_val_hospital = y_train_hospital[val_idx]
            
            # Create data loaders
            train_dataset = TensorDataset(
                torch.tensor(X_train_final, dtype=torch.float32),
                torch.tensor(y_train_disease_final, dtype=torch.long),
                torch.tensor(y_train_hospital_final, dtype=torch.long)
            )
            val_dataset = TensorDataset(
                torch.tensor(X_val, dtype=torch.float32),
                torch.tensor(y_val_disease, dtype=torch.long),
                torch.tensor(y_val_hospital, dtype=torch.long)
            )
            test_dataset = TensorDataset(
                torch.tensor(X_test, dtype=torch.float32),
                torch.tensor(y_test_disease, dtype=torch.long),
                torch.tensor(y_test_hospital, dtype=torch.long)
            )
            
            train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
            test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
            
            # Train adversarial model
            model = DomainInvariantModel(feature_dim, num_classes, num_domains, lambda_grl=lambda_grl, hidden_dim=args.hidden_dim).to(device)
            best_state, _ = train_adversarial_model(model, train_loader, val_loader, device, args, lambda_grl)
            model.load_state_dict(best_state)
            
            # Evaluate disease classification
            disease_acc, disease_auc, disease_f1, _, _, _ = evaluate_model(model, test_loader, device, 'disease')
            fold_disease_acc.append(disease_acc)
            fold_disease_auc.append(disease_auc)
            fold_disease_f1.append(disease_f1)
            
            # Evaluate hospital classification
            hospital_acc, hospital_auc, hospital_f1, _, _, _ = evaluate_model(model, test_loader, device, 'hospital')
            fold_hospital_acc.append(hospital_acc)
            fold_hospital_auc.append(hospital_auc)
            fold_hospital_f1.append(hospital_f1)
            
            if args.verbose:
                logger.info(f"  Disease - Acc: {disease_acc:.4f}, AUC: {disease_auc:.4f}, F1: {disease_f1:.4f}")
                logger.info(f"  Hospital - Acc: {hospital_acc:.4f}, AUC: {hospital_auc:.4f}, F1: {hospital_f1:.4f}")
        
        # Calculate mean and std for this lambda
        results['lambda_grl'].append(lambda_grl)
        
        # Disease classification results
        results['disease_acc'].append(np.mean(fold_disease_acc))
        results['disease_auc'].append(np.mean(fold_disease_auc))
        results['disease_f1'].append(np.mean(fold_disease_f1))
        results['disease_acc_std'].append(np.std(fold_disease_acc))
        results['disease_auc_std'].append(np.std(fold_disease_auc))
        results['disease_f1_std'].append(np.std(fold_disease_f1))
        
        # Hospital classification results
        results['hospital_acc'].append(np.mean(fold_hospital_acc))
        results['hospital_auc'].append(np.mean(fold_hospital_auc))
        results['hospital_f1'].append(np.mean(fold_hospital_f1))
        results['hospital_acc_std'].append(np.std(fold_hospital_acc))
        results['hospital_auc_std'].append(np.std(fold_hospital_auc))
        results['hospital_f1_std'].append(np.std(fold_hospital_f1))
        
        logger.info(f"Lambda {lambda_grl} Results:")
        logger.info(f"  Disease - Acc: {results['disease_acc'][-1]:.4f}±{results['disease_acc_std'][-1]:.4f}")
        logger.info(f"  Hospital - Acc: {results['hospital_acc'][-1]:.4f}±{results['hospital_acc_std'][-1]:.4f}")
    
    return results

def create_visualizations(results, args, logger):
    """Create visualization plots"""
    logger.info("Creating visualization plots...")
    
    # Set style and font sizes
    plt.style.use('seaborn-v0_8')
    plt.rcParams.update({
        'font.size': 18,
        'axes.titlesize': 22,
        'axes.labelsize': 20,
        'xtick.labelsize': 16,
        'ytick.labelsize': 16,
        'legend.fontsize': 16,
        'figure.titlesize': 24
    })
    
    fig, axes = plt.subplots(2, 3, figsize=(24, 18))
    fig.suptitle(f'Lambda GRL Analysis for {args.model_name}', fontsize=28, fontweight='bold', y=0.95)
    
    lambda_values = results['lambda_grl']
    
    # Disease Classification Plots
    axes[0, 0].errorbar(lambda_values, results['disease_acc'], yerr=results['disease_acc_std'], 
                       marker='o', linewidth=3, markersize=10, capsize=6, capthick=2)
    axes[0, 0].set_title('Disease Classification - Accuracy', fontsize=24, fontweight='bold', pad=25)
    axes[0, 0].set_xlabel('Lambda GRL', fontsize=22)
    axes[0, 0].set_ylabel('Accuracy', fontsize=22)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim(0, 1)
    
    axes[0, 1].errorbar(lambda_values, results['disease_auc'], yerr=results['disease_auc_std'], 
                       marker='s', linewidth=3, markersize=10, capsize=6, capthick=2, color='orange')
    axes[0, 1].set_title('Disease Classification - AUC', fontsize=24, fontweight='bold', pad=25)
    axes[0, 1].set_xlabel('Lambda GRL', fontsize=22)
    axes[0, 1].set_ylabel('AUC', fontsize=22)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim(0, 1)
    
    axes[0, 2].errorbar(lambda_values, results['disease_f1'], yerr=results['disease_f1_std'], 
                       marker='^', linewidth=3, markersize=10, capsize=6, capthick=2, color='green')
    axes[0, 2].set_title('Disease Classification - F1 Score', fontsize=24, fontweight='bold', pad=25)
    axes[0, 2].set_xlabel('Lambda GRL', fontsize=22)
    axes[0, 2].set_ylabel('F1 Score', fontsize=22)
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].set_ylim(0, 1)
    
    # Hospital Classification Plots
    axes[1, 0].errorbar(lambda_values, results['hospital_acc'], yerr=results['hospital_acc_std'], 
                       marker='o', linewidth=3, markersize=10, capsize=6, capthick=2, color='red')
    axes[1, 0].set_title('Hospital Classification - Accuracy', fontsize=24, fontweight='bold', pad=25)
    axes[1, 0].set_xlabel('Lambda GRL', fontsize=22)
    axes[1, 0].set_ylabel('Accuracy', fontsize=22)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim(0, 1)
    
    axes[1, 1].errorbar(lambda_values, results['hospital_auc'], yerr=results['hospital_auc_std'], 
                       marker='s', linewidth=3, markersize=10, capsize=6, capthick=2, color='purple')
    axes[1, 1].set_title('Hospital Classification - AUC', fontsize=24, fontweight='bold', pad=25)
    axes[1, 1].set_xlabel('Lambda GRL', fontsize=22)
    axes[1, 1].set_ylabel('AUC', fontsize=22)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_ylim(0, 1)
    
    axes[1, 2].errorbar(lambda_values, results['hospital_f1'], yerr=results['hospital_f1_std'], 
                       marker='^', linewidth=3, markersize=10, capsize=6, capthick=2, color='brown')
    axes[1, 2].set_title('Hospital Classification - F1 Score', fontsize=24, fontweight='bold', pad=25)
    axes[1, 2].set_xlabel('Lambda GRL', fontsize=22)
    axes[1, 2].set_ylabel('F1 Score', fontsize=22)
    axes[1, 2].grid(True, alpha=0.3)
    axes[1, 2].set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(f"{args.output_dir}/lambda_grl_analysis_{args.model_name}.png", 
               dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create combined plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 10))
    
    # Combined accuracy plot
    ax1.errorbar(lambda_values, results['disease_acc'], yerr=results['disease_acc_std'], 
                marker='o', linewidth=3, markersize=10, capsize=6, capthick=2, 
                label='Disease Classification', color='blue')
    ax1.errorbar(lambda_values, results['hospital_acc'], yerr=results['hospital_acc_std'], 
                marker='s', linewidth=3, markersize=10, capsize=6, capthick=2, 
                label='Hospital Classification', color='red')
    ax1.set_title('Accuracy vs Lambda GRL', fontsize=24, fontweight='bold', pad=25)
    ax1.set_xlabel('Lambda GRL', fontsize=22)
    ax1.set_ylabel('Accuracy', fontsize=22)
    ax1.legend(fontsize=18)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)
    
    # Combined AUC plot
    ax2.errorbar(lambda_values, results['disease_auc'], yerr=results['disease_auc_std'], 
                marker='o', linewidth=3, markersize=10, capsize=6, capthick=2, 
                label='Disease Classification', color='blue')
    ax2.errorbar(lambda_values, results['hospital_auc'], yerr=results['hospital_auc_std'], 
                marker='s', linewidth=3, markersize=10, capsize=6, capthick=2, 
                label='Hospital Classification', color='red')
    ax2.set_title('AUC vs Lambda GRL', fontsize=24, fontweight='bold', pad=25)
    ax2.set_xlabel('Lambda GRL', fontsize=22)
    ax2.set_ylabel('AUC', fontsize=22)
    ax2.legend(fontsize=18)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(f"{args.output_dir}/lambda_grl_combined_{args.model_name}.png", 
               dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("✓ Visualization plots created")

def save_results(results, args, logger):
    """Save results to files"""
    logger.info("Saving results...")
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Save CSV
    df.to_csv(f"{args.output_dir}/lambda_grl_results_{args.model_name}.csv", index=False)
    
    # Save JSON
    with open(f"{args.output_dir}/lambda_grl_results_{args.model_name}.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    # Create summary markdown
    with open(f"{args.output_dir}/lambda_grl_summary_{args.model_name}.md", 'w') as f:
        f.write(f"# Lambda GRL Analysis for {args.model_name}\n\n")
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## Analysis Parameters\n")
        f.write(f"- Model: {args.model_name}\n")
        f.write(f"- Lambda GRL range: {args.lambda_range}\n")
        f.write(f"- Training epochs: {args.num_epochs}\n")
        f.write(f"- Learning rate: {args.learning_rate}\n")
        f.write(f"- Batch size: {args.batch_size}\n")
        f.write(f"- Hidden dimension: {args.hidden_dim}\n")
        f.write(f"- Cross-validation folds: {args.n_splits}\n\n")
        
        f.write("## Results Summary\n\n")
        
        # Find optimal lambda for disease classification
        best_disease_idx = np.argmax(results['disease_acc'])
        best_disease_lambda = results['lambda_grl'][best_disease_idx]
        best_disease_acc = results['disease_acc'][best_disease_idx]
        
        # Find optimal lambda for hospital classification (should be low)
        best_hospital_idx = np.argmin(results['hospital_acc'])
        best_hospital_lambda = results['lambda_grl'][best_hospital_idx]
        best_hospital_acc = results['hospital_acc'][best_hospital_idx]
        
        f.write("### Optimal Lambda Values\n\n")
        f.write(f"- **Best for Disease Classification**: λ = {best_disease_lambda} (Accuracy: {best_disease_acc:.4f})\n")
        f.write(f"- **Best for Domain Invariance**: λ = {best_hospital_lambda} (Hospital Acc: {best_hospital_acc:.4f})\n\n")
        
        f.write("### Detailed Results\n\n")
        f.write("| Lambda GRL | Disease Acc | Disease AUC | Disease F1 | Hospital Acc | Hospital AUC | Hospital F1 |\n")
        f.write("|------------|-------------|-------------|------------|--------------|--------------|-------------|\n")
        
        for i, lambda_grl in enumerate(results['lambda_grl']):
            f.write(f"| {lambda_grl:.1f} | "
                   f"{results['disease_acc'][i]:.4f}±{results['disease_acc_std'][i]:.4f} | "
                   f"{results['disease_auc'][i]:.4f}±{results['disease_auc_std'][i]:.4f} | "
                   f"{results['disease_f1'][i]:.4f}±{results['disease_f1_std'][i]:.4f} | "
                   f"{results['hospital_acc'][i]:.4f}±{results['hospital_acc_std'][i]:.4f} | "
                   f"{results['hospital_auc'][i]:.4f}±{results['hospital_auc_std'][i]:.4f} | "
                   f"{results['hospital_f1'][i]:.4f}±{results['hospital_f1_std'][i]:.4f} |\n")
        
        f.write("\n### Key Insights\n\n")
        f.write("1. **Disease Classification**: Higher lambda values may improve domain invariance but could hurt disease classification performance\n")
        f.write("2. **Hospital Classification**: Lower hospital classification accuracy indicates better domain invariance\n")
        f.write("3. **Trade-off**: There's a trade-off between disease classification performance and domain invariance\n")
        f.write("4. **Optimal Lambda**: Choose lambda based on the specific requirements of your application\n")
    
    logger.info("✓ Results saved")

def main(args):
    """Main function"""
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Setup logging
    log_file = os.path.join(args.output_dir, args.log_file)
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, mode='w'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info("="*60)
    logger.info("Lambda GRL Analysis for Adversarial Training")
    logger.info("="*60)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Print configuration
    logger.info("Configuration:")
    logger.info(f"  Model: {args.model_name}")
    logger.info(f"  Lambda GRL range: {args.lambda_range}")
    logger.info(f"  Base directory: {args.base_dir}")
    logger.info(f"  Meta path: {args.meta_path}")
    logger.info(f"  Training parameters:")
    logger.info(f"    Epochs: {args.num_epochs}")
    logger.info(f"    Learning rate: {args.learning_rate}")
    logger.info(f"    Batch size: {args.batch_size}")
    logger.info(f"    Hidden dim: {args.hidden_dim}")
    logger.info(f"    CV folds: {args.n_splits}")
    logger.info(f"    Random seed: {args.random_state}")
    
    # Run analysis
    start_time = time.time()
    results = analyze_lambda_grl_effect(args, device, logger)
    
    # Create visualizations
    create_visualizations(results, args, logger)
    
    # Save results
    save_results(results, args, logger)
    
    elapsed_time = time.time() - start_time
    logger.info(f"\nAnalysis completed in {elapsed_time:.2f} seconds")
    logger.info(f"Results saved to: {args.output_dir}")

if __name__ == "__main__":
    # Parse arguments and run main function
    args = parse_arguments()
    
    # Set device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    # Set random seeds
    torch.manual_seed(args.random_state)
    np.random.seed(args.random_state)
    
    # Run main function
    main(args) 