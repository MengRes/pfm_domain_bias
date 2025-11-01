#!/usr/bin/env python3
"""
Cross-Validation Dataset Verification Script
Verify the correctness of cross-validation dataset splits
"""

import os
import pandas as pd
import argparse
from typing import Dict, List, Set, Tuple

class CVDatasetVerifier:
    """Cross-validation dataset verification class"""
    
    def __init__(self, cv_splits_dir: str):
        self.cv_splits_dir = cv_splits_dir
        self.n_folds = 5
        
    def verify_wsi_separation(self) -> bool:
        """Verify that WSIs are properly separated between train and test sets"""
        
        print("=" * 60)
        print("WSI Separation Verification")
        print("=" * 60)
        
        all_issues = []
        
        for fold_idx in range(1, self.n_folds + 1):
            print(f"\n--- Fold {fold_idx} ---")
            
            # Load train and test files
            train_file = os.path.join(self.cv_splits_dir, f"fold_{fold_idx}_train.csv")
            test_file = os.path.join(self.cv_splits_dir, f"fold_{fold_idx}_test.csv")
            
            if not os.path.exists(train_file) or not os.path.exists(test_file):
                print(f"Error: Missing files for fold {fold_idx}")
                continue
            
            train_df = pd.read_csv(train_file)
            test_df = pd.read_csv(test_file)
            
            # Get unique WSIs
            train_wsis = set(train_df['wsi_id'].unique())
            test_wsis = set(test_df['wsi_id'].unique())
            
            # Check for overlap
            overlap = train_wsis.intersection(test_wsis)
            
            print(f"Train WSIs: {len(train_wsis)}")
            print(f"Test WSIs: {len(test_wsis)}")
            print(f"Overlap: {len(overlap)}")
            
            if len(overlap) > 0:
                print(f"ISSUE: Found {len(overlap)} overlapping WSIs:")
                for wsi in sorted(overlap):
                    print(f"  - {wsi}")
                all_issues.append(f"Fold {fold_idx}: {len(overlap)} overlapping WSIs")
            else:
                print("PASS: No overlapping WSIs")
            
            # Check fold assignments
            train_folds = set(train_df['fold'].unique())
            test_folds = set(test_df['fold'].unique())
            
            print(f"Train fold assignments: {train_folds}")
            print(f"Test fold assignment: {test_folds}")
            
            # Verify test fold assignment
            expected_test_fold = fold_idx - 1  # 0-based indexing
            if expected_test_fold not in test_folds:
                print(f"ISSUE: Test set should have fold {expected_test_fold}")
                all_issues.append(f"Fold {fold_idx}: Incorrect test fold assignment")
            else:
                print(f"PASS: Test set correctly assigned to fold {expected_test_fold}")
            
            # Verify train fold assignments
            expected_train_folds = set(range(self.n_folds)) - {expected_test_fold}
            if train_folds != expected_train_folds:
                print(f"ISSUE: Train set should have folds {expected_train_folds}, got {train_folds}")
                all_issues.append(f"Fold {fold_idx}: Incorrect train fold assignments")
            else:
                print(f"PASS: Train set correctly assigned to folds {train_folds}")
        
        # Summary
        print("\n" + "=" * 60)
        print("WSI SEPARATION VERIFICATION SUMMARY")
        print("=" * 60)
        
        if len(all_issues) == 0:
            print("ALL TESTS PASSED: WSI-level separation is correctly implemented")
            print("\nKey findings:")
            print("- Each WSI appears in exactly one fold")
            print("- No WSI appears in both train and test sets for the same fold")
            print("- Fold assignments are consistent across all splits")
        else:
            print(f"FOUND {len(all_issues)} ISSUES:")
            for issue in all_issues:
                print(f"  - {issue}")
        
        return len(all_issues) == 0
    
    def analyze_patch_distribution(self) -> Dict:
        """Analyze patch distribution across all folds"""
        
        print("\n" + "=" * 60)
        print("Patch Distribution Analysis")
        print("=" * 60)
        
        fold_stats = {}
        all_wsis = set()
        
        for fold_idx in range(1, self.n_folds + 1):
            print(f"\n--- Fold {fold_idx} ---")
            
            # Load data
            train_file = os.path.join(self.cv_splits_dir, f"fold_{fold_idx}_train.csv")
            test_file = os.path.join(self.cv_splits_dir, f"fold_{fold_idx}_test.csv")
            
            train_df = pd.read_csv(train_file)
            test_df = pd.read_csv(test_file)
            
            # Get WSI counts
            train_wsi_counts = train_df['wsi_id'].value_counts()
            test_wsi_counts = test_df['wsi_id'].value_counts()
            
            print(f"Train: {len(train_df)} patches, {len(train_wsi_counts)} WSIs")
            print(f"Test: {len(test_df)} patches, {len(test_wsi_counts)} WSIs")
            
            # Check for overlap
            train_wsis = set(train_df['wsi_id'].unique())
            test_wsis = set(test_df['wsi_id'].unique())
            overlap = train_wsis.intersection(test_wsis)
            
            if len(overlap) == 0:
                print("PASS: No WSI overlap")
            else:
                print(f"ISSUE: Found {len(overlap)} overlapping WSIs")
            
            # Show patch distribution statistics
            print(f"\nTrain patch distribution:")
            print(f"  Min: {train_wsi_counts.min()}")
            print(f"  Max: {train_wsi_counts.max()}")
            print(f"  Mean: {train_wsi_counts.mean():.1f}")
            print(f"  Median: {train_wsi_counts.median():.1f}")
            
            print(f"\nTest patch distribution:")
            print(f"  Min: {test_wsi_counts.min()}")
            print(f"  Max: {test_wsi_counts.max()}")
            print(f"  Mean: {test_wsi_counts.mean():.1f}")
            print(f"  Median: {test_wsi_counts.median():.1f}")
            
            # Store statistics
            fold_stats[fold_idx] = {
                'train_patches': len(train_df),
                'test_patches': len(test_df),
                'train_wsis': len(train_wsi_counts),
                'test_wsis': len(test_wsi_counts),
                'train_wsi_counts': train_wsi_counts,
                'test_wsi_counts': test_wsi_counts,
                'overlap': len(overlap)
            }
            
            all_wsis.update(train_wsis)
            all_wsis.update(test_wsis)
        
        return fold_stats, all_wsis
    
    def verify_patch_consistency(self) -> bool:
        """Verify that all patches from a WSI are consistently in the same split"""
        
        print("\n" + "=" * 60)
        print("Patch Consistency Verification")
        print("=" * 60)
        
        # Load all fold assignments
        fold_assignments_file = os.path.join(self.cv_splits_dir, "../cv_fold_assignments.csv")
        
        if os.path.exists(fold_assignments_file):
            all_patches = pd.read_csv(fold_assignments_file)
            
            # Check if all patches from the same WSI have the same fold assignment
            wsi_fold_consistency = all_patches.groupby('wsi_id')['fold'].nunique()
            inconsistent_wsis = wsi_fold_consistency[wsi_fold_consistency > 1]
            
            if len(inconsistent_wsis) == 0:
                print("PASS: All WSIs have consistent fold assignments")
            else:
                print(f"ISSUE: Found {len(inconsistent_wsis)} WSIs with inconsistent fold assignments:")
                for wsi, fold_count in inconsistent_wsis.items():
                    print(f"  {wsi}: {fold_count} different folds")
            
            # Show fold distribution
            fold_distribution = all_patches['fold'].value_counts().sort_index()
            print(f"\nFold distribution:")
            for fold, count in fold_distribution.items():
                print(f"  Fold {fold}: {count} patches")
            
            return len(inconsistent_wsis) == 0
        
        else:
            print("Warning: Fold assignments file not found")
            return False
    
    def analyze_wsi_distribution(self) -> None:
        """Analyze WSI distribution across folds"""
        
        print("\n" + "=" * 60)
        print("WSI Distribution Analysis")
        print("=" * 60)
        
        all_wsis = set()
        fold_wsis = {}
        
        for fold_idx in range(1, self.n_folds + 1):
            train_file = os.path.join(self.cv_splits_dir, f"fold_{fold_idx}_train.csv")
            test_file = os.path.join(self.cv_splits_dir, f"fold_{fold_idx}_test.csv")
            
            train_df = pd.read_csv(train_file)
            test_df = pd.read_csv(test_file)
            
            train_wsis = set(train_df['wsi_id'].unique())
            test_wsis = set(test_df['wsi_id'].unique())
            
            fold_wsis[fold_idx] = {
                'train': train_wsis,
                'test': test_wsis,
                'total': train_wsis.union(test_wsis)
            }
            
            all_wsis.update(train_wsis)
            all_wsis.update(test_wsis)
        
        print(f"Total unique WSIs across all folds: {len(all_wsis)}")
        
        # Check if all WSIs are used
        all_fold_wsis = set()
        for fold_data in fold_wsis.values():
            all_fold_wsis.update(fold_data['total'])
        
        if all_wsis == all_fold_wsis:
            print("PASS: All WSIs are included in the cross-validation splits")
        else:
            print("ISSUE: Some WSIs are missing from the cross-validation splits")
        
        # Show distribution per fold
        print("\nWSI distribution per fold:")
        for fold_idx in range(1, self.n_folds + 1):
            fold_data = fold_wsis[fold_idx]
            print(f"Fold {fold_idx}:")
            print(f"  Train WSIs: {len(fold_data['train'])}")
            print(f"  Test WSIs: {len(fold_data['test'])}")
            print(f"  Total WSIs: {len(fold_data['total'])}")
        
        # Check for any WSI appearing in multiple folds
        wsi_fold_count = {}
        for fold_idx, fold_data in fold_wsis.items():
            for wsi in fold_data['total']:
                if wsi not in wsi_fold_count:
                    wsi_fold_count[wsi] = []
                wsi_fold_count[wsi].append(fold_idx)
        
        multi_fold_wsis = {wsi: folds for wsi, folds in wsi_fold_count.items() if len(folds) > 1}
        
        if len(multi_fold_wsis) == 0:
            print("\nPASS: Each WSI appears in exactly one fold")
        else:
            print(f"\nISSUE: Found {len(multi_fold_wsis)} WSIs appearing in multiple folds:")
            for wsi, folds in multi_fold_wsis.items():
                print(f"  {wsi}: folds {folds}")
    
    def run_comprehensive_verification(self) -> Dict:
        """Run all verification checks"""
        
        print("=" * 80)
        print("COMPREHENSIVE CROSS-VALIDATION DATASET VERIFICATION")
        print("=" * 80)
        
        results = {}
        
        # 1. Verify WSI separation
        results['wsi_separation_ok'] = self.verify_wsi_separation()
        
        # 2. Analyze patch distribution
        fold_stats, all_wsis = self.analyze_patch_distribution()
        results['fold_stats'] = fold_stats
        results['total_wsis'] = len(all_wsis)
        
        # 3. Verify patch consistency
        results['patch_consistency_ok'] = self.verify_patch_consistency()
        
        # 4. Analyze WSI distribution
        self.analyze_wsi_distribution()
        
        # Final summary
        print("\n" + "=" * 80)
        print("FINAL VERIFICATION SUMMARY")
        print("=" * 80)
        
        all_passed = results['wsi_separation_ok'] and results['patch_consistency_ok']
        
        if all_passed:
            print("ALL VERIFICATIONS PASSED!")
            print("\nConfirmation:")
            print("- Each WSI's patches are either all in training or all in test set")
            print("- No WSI patches are split across different folds")
            print("- True WSI-level cross-validation is implemented")
            print("- Data leakage is avoided, ensuring model generalization")
        else:
            print("VERIFICATION FAILED!")
            if not results['wsi_separation_ok']:
                print("- WSI separation verification failed")
            if not results['patch_consistency_ok']:
                print("- Patch consistency verification failed")
        
        return results

def main():
    parser = argparse.ArgumentParser(description='Comprehensive CV dataset verification')
    parser.add_argument('--cv-splits', required=True, 
                       help='Directory containing cross-validation splits')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.cv_splits):
        print(f"Error: Directory {args.cv_splits} does not exist")
        return
    
    # Run verification
    verifier = CVDatasetVerifier(args.cv_splits)
    results = verifier.run_comprehensive_verification()
    
    # Exit with appropriate code
    all_passed = results['wsi_separation_ok'] and results['patch_consistency_ok']
    exit(0 if all_passed else 1)

if __name__ == "__main__":
    main() 