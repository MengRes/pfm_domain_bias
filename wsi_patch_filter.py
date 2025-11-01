import os
import numpy as np
import pandas as pd
import h5py
import openslide
from tqdm import tqdm
import torch
from CONCH.conch.open_clip_custom import create_model_from_pretrained, tokenize, get_tokenizer
from datetime import datetime
import logging
import yaml
import argparse
from sklearn.model_selection import StratifiedKFold

class Config:
    """Configuration class for WSI patch filtering"""
    
    # Dataset parameters
    dataset_name = None  # must be provided via YAML/CLI
    
    # WSI filtering parameters
    accept_label = ["IDC", "ILC"]
    accept_hosp_list = ["AR", "A2", "D8", "BH"]
    n_per_hosp = 10
    num_sampled_patches = 200
    patch_size = 256
    
    # Additional filtering conditions
    accept_age_groups = ["60-69", "70-79"]
    accept_gender = ["female"]
    accept_race = ["white"]
    
    # Path configuration (must be provided via YAML/CLI)
    coord_dir = None
    wsi_dir = None
    label_file = None
    
    # CONCH model parameters
    checkpoint_path = './checkpoints/conch/pytorch_model.bin'
    model_cfg = 'conch_ViT-B-16'
    probability_threshold = 0.8
    
    # Zero-shot classification parameters
    classes = ['invasive ductal carcinoma', 'invasive lobular carcinoma']
    prompts = ['an H&E image of invasive ductal carcinoma', 'an H&E image of invasive lobular carcinoma']
    
    # Label mapping
    label_map = {
        'invasive ductal carcinoma': 'IDC',
        'invasive lobular carcinoma': 'ILC'
    }
    
    @classmethod
    def from_yaml(cls, yaml_file):
        """Load configuration from YAML file"""
        config = cls()
        
        if not os.path.exists(yaml_file):
            print(f"Warning: Config file {yaml_file} not found. Using default configuration.")
            return config
        
        try:
            with open(yaml_file, 'r', encoding='utf-8') as f:
                yaml_config = yaml.safe_load(f)
            
            for key, value in yaml_config.items():
                if hasattr(config, key):
                    setattr(config, key, value)
                    print(f"Config updated: {key} = {value}")
                else:
                    print(f"Warning: Unknown config parameter '{key}' ignored")
                    
        except Exception as e:
            print(f"Error loading config file {yaml_file}: {e}")
            print("Using default configuration.")
        
        return config
    
    def save_yaml(self, yaml_file):
        """Save current configuration to YAML file"""
        config_dict = {}
        for attr in dir(self):
            if not attr.startswith('_') and not callable(getattr(self, attr)):
                config_dict[attr] = getattr(self, attr)
        
        try:
            with open(yaml_file, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
            print(f"Configuration saved to {yaml_file}")
        except Exception as e:
            print(f"Error saving config file {yaml_file}: {e}")
    
    def print_config(self):
        """Print current configuration"""
        print("\n" + "="*60)
        print("Current Configuration:")
        print("="*60)
        for attr in dir(self):
            if not attr.startswith('_') and not callable(getattr(self, attr)):
                value = getattr(self, attr)
                print(f"  {attr}: {value}")
        print("="*60)

def age_group(age):
    """Convert age to age group"""
    try:
        age = int(age)
        return f"{(age // 10) * 10}-{(age // 10) * 10 + 9}"
    except:
        return "unknown"

def setup_logging(output_dir):
    """Setup logging configuration"""
    # Create logs directory if it doesn\'t exist
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    
    log_file = os.path.join(logs_dir, "wsi_patch_filter.log")
    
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
    logger.info("WSI and Patch Filtering Log Started")
    logger.info("=" * 60)
    
    return logger

def select_wsis(config, output_dir, logger=None):
    """Step 1: WSI selection based on hospital, label and other conditions"""
    print("\n" + "="*60)
    print("Step 1: WSI Selection")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    if logger:
        logger.info("Step 1: WSI Selection")
        logger.info("="*60)
    
    # Load label data
    if logger:
        logger.info("Loading label data...")
    df_label = pd.read_csv(config.label_file)
    df_label["source"] = df_label["filename"].str.extract(r"TCGA-([A-Z0-9]{2})-")
    df_label["age_group"] = df_label["age"].apply(age_group)
    
    print(f"Loaded {len(df_label)} label records")
    if logger:
        logger.info(f"Loaded {len(df_label)} label records")
    
    # Apply filters
    df_filtered = df_label[df_label["label"].isin(config.accept_label)].copy()
    print(f"After label filtering: {len(df_filtered)} records")
    
    df_filtered = df_filtered[df_filtered["source"].isin(config.accept_hosp_list)].copy()
    print(f"After hospital filtering: {len(df_filtered)} records")
    
    if config.accept_age_groups:
        df_filtered = df_filtered[df_filtered["age_group"].isin(config.accept_age_groups)].copy()
        print(f"After age group filtering: {len(df_filtered)} records")
    
    if config.accept_gender:
        df_filtered = df_filtered[df_filtered["gender"].isin(config.accept_gender)].copy()
        print(f"After gender filtering: {len(df_filtered)} records")
    
    if config.accept_race:
        df_filtered = df_filtered[df_filtered["race"].isin(config.accept_race)].copy()
        print(f"After race filtering: {len(df_filtered)} records")
    
    # Balance by hospital
    selected_wsis = []
    for hosp in config.accept_hosp_list:
        hosp_wsis = df_filtered[df_filtered["source"] == hosp]
        if len(hosp_wsis) > 0:
            n_select = min(config.n_per_hosp, len(hosp_wsis))
            selected = hosp_wsis.sample(n=n_select, random_state=42)
            selected_wsis.append(selected)
            print(f"Selected {len(selected)} WSIs from hospital {hosp}")
            if logger:
                logger.info(f"Selected {len(selected)} WSIs from hospital {hosp}")
    
    if not selected_wsis:
        raise ValueError("No WSIs selected after filtering")
    
    df_selected = pd.concat(selected_wsis, ignore_index=True)
    print(f"Total selected WSIs: {len(df_selected)}")
    if logger:
        logger.info(f"Total selected WSIs: {len(df_selected)}")
    
    return df_selected

def extract_patches(config, df_selected, output_dir, logger=None):
    """Step 2: Extract patches from selected WSIs"""
    print("\n" + "="*60)
    print("Step 2: Patch Extraction")
    print("="*60)
    
    if logger:
        logger.info("Step 2: Patch Extraction")
        logger.info("="*60)
    
    all_patches = []
    
    for idx, row in tqdm(df_selected.iterrows(), total=len(df_selected), desc="Extracting patches"):
        wsi_id = row["filename"]
        label = row["label"]
        hosp = row["source"]
        
        # Load patch coordinates
        coord_file = os.path.join(config.coord_dir, f"{wsi_id}.h5")
        if not os.path.exists(coord_file):
            if logger:
                logger.warning(f"Coordinate file not found: {coord_file}")
            continue
        
        try:
            with h5py.File(coord_file, 'r') as f:
                coords = f['coords'][:]
            
            # Randomly sample patches
            if len(coords) > config.num_sampled_patches:
                indices = np.random.choice(len(coords), config.num_sampled_patches, replace=False)
                coords = coords[indices]
            
            # Create patch records
            for coord in coords:
                patch_record = {
                    'wsi_id': wsi_id,
                    'label': label,
                    'hosp': hosp,
                    'patch_x': int(coord[0]),
                    'patch_y': int(coord[1]),
                    'patch_size': config.patch_size
                }
                all_patches.append(patch_record)
                
        except Exception as e:
            if logger:
                logger.error(f"Error processing {wsi_id}: {e}")
            continue
    
    # Create DataFrame
    patch_df = pd.DataFrame(all_patches)
    
    print(f"Total patches extracted: {len(patch_df)}")
    if not patch_df.empty:
        print(f"Patches per label: {dict(patch_df['label'].value_counts())}")
        print(f"Patches per hospital: {dict(patch_df['hosp'].value_counts())}")
    
    if logger:
        logger.info(f"Total patches extracted: {len(patch_df)}")
        if not patch_df.empty:
            logger.info(f"Patches per label: {dict(patch_df['label'].value_counts())}")
            logger.info(f"Patches per hospital: {dict(patch_df['hosp'].value_counts())}")
    
    # Save patch information
    patch_file = os.path.join(output_dir, "extracted_patches.csv")
    patch_df.to_csv(patch_file, index=False)
    print(f"Patch information saved: {patch_file}")
    
    return patch_df

def initialize_conch_model(config, device, logger=None):
    """Initialize CONCH model"""
    if logger:
        logger.info("Initializing CONCH model...")
    
    print("Initializing CONCH model...")
    model, preprocess = create_model_from_pretrained(config.model_cfg, config.checkpoint_path, device=device)
    model.eval()
    
    print("CONCH model initialized successfully")
    if logger:
        logger.info("CONCH model initialized successfully")
    
    return model, preprocess

def zero_shot_classification_conch(model, preprocess, image, device, config):
    """Perform zero-shot classification using CONCH model"""
    tokenizer = get_tokenizer()
    tokenized_prompts = tokenize(texts=config.prompts, tokenizer=tokenizer).to(device)
    
    image_tensor = preprocess(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        image_features = model.encode_image(image_tensor)
        text_features = model.encode_text(tokenized_prompts)
        sim_scores = (image_features @ text_features.T * model.logit_scale.exp()).softmax(dim=-1)
    
    pred_idx = torch.argmax(sim_scores, dim=-1).item()
    pred_label = config.classes[pred_idx]
    pred_prob = sim_scores[0][pred_idx].item()
    
    return config.label_map.get(pred_label, pred_label), pred_prob

def filter_patches_with_conch(config, patch_df, output_dir, logger=None):
    """Step 3: Filter patches using CONCH zero-shot classification with label consistency check"""
    print("\n" + "="*60)
    print("Step 3: CONCH Zero-shot Patch Filtering")
    print("="*60)
    
    if logger:
        logger.info("Step 3: CONCH Zero-shot Patch Filtering")
        logger.info("="*60)
    
    # Initialize model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = initialize_conch_model(config, device, logger)
    
    # Process patches
    results = []
    total_processed = 0
    high_confidence_patches = 0
    label_consistent_patches = 0
    
    for idx, row in tqdm(patch_df.iterrows(), total=len(patch_df), desc="CONCH filtering"):
        wsi_id = row["wsi_id"]
        patch_x = row["patch_x"]
        patch_y = row["patch_y"]
        patch_size = row["patch_size"]
        
        # Load WSI
        wsi_file = os.path.join(config.wsi_dir, f"{wsi_id}.svs")
        if not os.path.exists(wsi_file):
            if logger:
                logger.warning(f"WSI file not found: {wsi_file}")
            continue
        
        try:
            # Open WSI and extract patch
            slide = openslide.OpenSlide(wsi_file)
            patch = slide.read_region((patch_x, patch_y), 0, (patch_size, patch_size))
            patch = patch.convert('RGB')
            slide.close()
            
            # Perform zero-shot classification
            pred_label, pred_prob = zero_shot_classification_conch(
                model, preprocess, patch, device, config
            )
            
            total_processed += 1
            
            # Check if patch meets probability threshold
            if pred_prob >= config.probability_threshold:
                high_confidence_patches += 1
                
                # Check if patch label matches WSI label (consistency check)
                if pred_label == row["label"]:
                    label_consistent_patches += 1
                    result = {
                        'wsi_id': wsi_id,
                        'label': row["label"],
                        'hosp': row["hosp"],
                        'patch_x': patch_x,
                        'patch_y': patch_y,
                        'patch_size': patch_size,
                        'patch_label': pred_label,
                        'patch_probability': pred_prob
                    }
                    results.append(result)
                
        except Exception as e:
            if logger:
                logger.error(f"Error processing patch {wsi_id}_{patch_x}_{patch_y}: {e}")
            continue
    
    # Create filtered DataFrame
    filtered_patches_df = pd.DataFrame(results)
    
    # Print filtering statistics
    stats_msg = f"""
=== CONCH Filtering Statistics ===
Total patches processed: {total_processed}
High confidence patches (prob >= {config.probability_threshold}): {high_confidence_patches}
Label consistent patches (patch_label == wsi_label): {label_consistent_patches}
Final filtered patches: {len(filtered_patches_df)}
Filtering rate: {len(filtered_patches_df)/total_processed*100:.1f}%
Label consistency rate: {label_consistent_patches/high_confidence_patches*100:.1f}%""" if high_confidence_patches > 0 else "Label consistency rate: N/A"
    
    stats_msg += f"""
Filtered patches per label: {dict(filtered_patches_df['patch_label'].value_counts())}
Filtered patches per hospital: {dict(filtered_patches_df['hosp'].value_counts())}"""
    
    print(stats_msg)
    if logger:
        logger.info(stats_msg)
    
    # Save filtered patch information
    filtered_patch_file = os.path.join(output_dir, "conch_filtered_patches.csv")
    filtered_patches_df.to_csv(filtered_patch_file, index=False)
    print(f"Filtered patch information saved: {filtered_patch_file}")
    
    if logger:
        logger.info(f"Filtered patch information saved: {filtered_patch_file}")
    
    return filtered_patches_df

def split_dataset_cv(filtered_patches_df, output_dir, n_folds=5, random_state=42, logger=None):
    """Step 4: Split dataset into 5-fold cross-validation sets ensuring WSI-level consistency"""
    print("\n" + "="*60)
    print("Step 4: 5-Fold Cross-Validation Dataset Splitting")
    print("="*60)
    
    if logger:
        logger.info("Step 4: 5-Fold Cross-Validation Dataset Splitting")
        logger.info("="*60)
    
    # Get unique WSIs
    unique_wsis = filtered_patches_df['wsi_id'].unique()
    n_wsis = len(unique_wsis)
    
    print(f"Total unique WSIs: {n_wsis}")
    print(f"Total patches: {len(filtered_patches_df)}")
    
    if logger:
        logger.info(f"Total unique WSIs: {n_wsis}")
        logger.info(f"Total patches: {len(filtered_patches_df)}")
    
    # Create WSI-level DataFrame for splitting
    wsi_info = []
    for wsi_id in unique_wsis:
        wsi_patches = filtered_patches_df[filtered_patches_df['wsi_id'] == wsi_id]
        wsi_info.append({
            'wsi_id': wsi_id,
            'label': wsi_patches['label'].iloc[0],
            'hosp': wsi_patches['hosp'].iloc[0],
            'n_patches': len(wsi_patches)
        })
    
    wsi_df = pd.DataFrame(wsi_info)
    
    # Stratified split by label to ensure balanced distribution
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    
    # Split WSIs into folds
    wsi_folds = list(skf.split(wsi_df, wsi_df['label']))
    
    # Create fold assignments for each WSI
    wsi_df['fold'] = -1
    for fold_idx, (train_idx, test_idx) in enumerate(wsi_folds):
        wsi_df.iloc[test_idx, wsi_df.columns.get_loc('fold')] = fold_idx
    
    # Assign fold to patches based on WSI fold assignment
    filtered_patches_df['fold'] = filtered_patches_df['wsi_id'].map(
        dict(zip(wsi_df['wsi_id'], wsi_df['fold']))
    )
    
    # Create fold statistics
    fold_stats = {}
    for fold_idx in range(n_folds):
        # Get patches for this fold
        fold_patches = filtered_patches_df[filtered_patches_df['fold'] == fold_idx]
        fold_wsis = wsi_df[wsi_df['fold'] == fold_idx]
        
        fold_stats[fold_idx] = {
            'n_wsis': len(fold_wsis),
            'n_patches': len(fold_patches),
            'label_distribution': dict(fold_patches['label'].value_counts()),
            'hosp_distribution': dict(fold_patches['hosp'].value_counts()),
            'wsi_ids': list(fold_wsis['wsi_id'])
        }
    
    # Print fold statistics
    print(f"\n=== 5-Fold Cross-Validation Statistics ===")
    for fold_idx in range(n_folds):
        stats = fold_stats[fold_idx]
        print(f"\nFold {fold_idx + 1}:")
        print(f"  WSIs: {stats['n_wsis']}")
        print(f"  Patches: {stats['n_patches']}")
        print(f"  Label distribution: {stats['label_distribution']}")
        print(f"  Hospital distribution: {stats['hosp_distribution']}")
    
    if logger:
        logger.info("=== 5-Fold Cross-Validation Statistics ===")
        for fold_idx in range(n_folds):
            stats = fold_stats[fold_idx]
            logger.info(f"Fold {fold_idx + 1}: {stats['n_wsis']} WSIs, {stats['n_patches']} patches")
            logger.info(f"  Label distribution: {stats['label_distribution']}")
            logger.info(f"  Hospital distribution: {stats['hosp_distribution']}")
    
    # Save fold assignments
    fold_assignments_file = os.path.join(output_dir, "cv_fold_assignments.csv")
    filtered_patches_df.to_csv(fold_assignments_file, index=False)
    print(f"\nFold assignments saved: {fold_assignments_file}")
    
    # Note: WSI-level fold information can be derived from cv_fold_assignments.csv
    # using the utility function in utils/cv_utils.py
    print(f"WSI-level fold information can be derived from cv_fold_assignments.csv using utils/cv_utils.py")
    
    # Create train/test splits for each fold
    splits_dir = os.path.join(output_dir, "cv_splits")
    os.makedirs(splits_dir, exist_ok=True)
    
    for fold_idx in range(n_folds):
        # Test set: current fold
        test_patches = filtered_patches_df[filtered_patches_df['fold'] == fold_idx]
        
        # Training set: all other folds
        train_patches = filtered_patches_df[filtered_patches_df['fold'] != fold_idx]
        
        # Save train/test splits
        train_file = os.path.join(splits_dir, f"fold_{fold_idx + 1}_train.csv")
        test_file = os.path.join(splits_dir, f"fold_{fold_idx + 1}_test.csv")
        
        train_patches.to_csv(train_file, index=False)
        test_patches.to_csv(test_file, index=False)
        
        print(f"Fold {fold_idx + 1}: Train={len(train_patches)} patches, Test={len(test_patches)} patches")
    
    # Create summary file
    summary_file = os.path.join(output_dir, "cv_summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("5-Fold Cross-Validation Dataset Splitting Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total WSIs: {n_wsis}\n")
        f.write(f"Total patches: {len(filtered_patches_df)}\n")
        f.write(f"Number of folds: {n_folds}\n\n")
        
        f.write("Fold Statistics:\n")
        f.write("-" * 20 + "\n")
        for fold_idx in range(n_folds):
            stats = fold_stats[fold_idx]
            f.write(f"\nFold {fold_idx + 1}:\n")
            f.write(f"  WSIs: {stats['n_wsis']}\n")
            f.write(f"  Patches: {stats['n_patches']}\n")
            f.write(f"  Label distribution: {stats['label_distribution']}\n")
            f.write(f"  Hospital distribution: {stats['hosp_distribution']}\n")
        
        f.write(f"\nFiles created:\n")
        f.write(f"- cv_fold_assignments.csv: All patches with fold assignments (includes WSI-level info)\n")
        f.write(f"- cv_splits/: Directory containing train/test splits for each fold\n")
        f.write(f"  - fold_1_train.csv, fold_1_test.csv\n")
        f.write(f"  - fold_2_train.csv, fold_2_test.csv\n")
        f.write(f"  - ...\n")
        f.write(f"  - fold_5_train.csv, fold_5_test.csv\n")
    
    print(f"\nCross-validation summary saved: {summary_file}")
    
    if logger:
        logger.info(f"Cross-validation summary saved: {summary_file}")
        logger.info(f"All fold assignments and splits saved in: {output_dir}")
    
    return {
        'fold_stats': fold_stats,
        'wsi_df': wsi_df,
        'filtered_patches_df': filtered_patches_df
    }

def create_default_config_file(config_file):
    """Create a default configuration file"""
    default_config = Config()
    default_config.save_yaml(config_file)
    
    # Add comments to the YAML file
    with open(config_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Add header comments
    commented_content = """# WSI Patch Filter Configuration File
# This file contains all configurable parameters for the WSI patch filtering pipeline

# Dataset parameters
""" + content
    
    with open(config_file, 'w', encoding='utf-8') as f:
        f.write(commented_content)
    
    print(f"Default configuration file created: {config_file}")

def main(config_file=None):
    """Main pipeline function"""
    print("WSI and Patch Filtering Pipeline Starting")
    print("="*60)
    
    # Load configuration (YAML is preferred; otherwise start with empty config)
    if config_file:
        print(f"Loading configuration from: {config_file}")
        config = Config.from_yaml(config_file)
    else:
        print("No YAML config provided, initializing empty configuration (will rely on CLI overrides)")
        config = Config()
    
    # Print configuration
    config.print_config()
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"results/wsi_patch_filter_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Save used configuration to output directory
    config_backup_file = os.path.join(output_dir, "config_used.yaml")
    config.save_yaml(config_backup_file)
    
    # Setup logging
    logger = setup_logging(output_dir)
    
    try:
        # Step 1: WSI Selection
        df_selected = select_wsis(config, output_dir, logger)
        
        # Step 2: Patch Extraction
        patch_df = extract_patches(config, df_selected, output_dir, logger)
        
        # Step 3: CONCH Filtering
        filtered_patches_df = filter_patches_with_conch(config, patch_df, output_dir, logger)
        
        # Step 4: 5-Fold Cross-Validation Dataset Splitting
        cv_results = split_dataset_cv(filtered_patches_df, output_dir, n_folds=5, random_state=42, logger=logger)
        
        # Print completion summary
        completion_msg = f"""
{'='*60}
Pipeline completed successfully
Total WSIs selected: {len(df_selected)}
Total patches extracted: {len(patch_df)}
Total patches after CONCH filtering: {len(filtered_patches_df)}
5-fold cross-validation splits created
Results saved in: {output_dir}
Configuration backup saved in: {config_backup_file}
{'='*60}"""
        
        print(completion_msg)
        if logger:
            logger.info(completion_msg)
        
    except Exception as e:
        error_msg = f"Pipeline error: {e}"
        print(f"\n{error_msg}")
        if logger:
            logger.error(error_msg)
        import traceback
        traceback.print_exc()
        if logger:
            logger.error("Full traceback:", exc_info=True)

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='WSI and Patch Filtering Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default configuration
  python wsi_patch_filter.py
  
  # Run with custom configuration file
  python wsi_patch_filter.py --config config.yaml
  
  # Create a default configuration file
  python wsi_patch_filter.py --create-config config.yaml
        """
    )
    
    parser.add_argument('--config', '-c', 
                       type=str, 
                       help='Path to YAML configuration file')
    
    parser.add_argument('--create-config', 
                       type=str, 
                       help='Create a default configuration file at specified path')
    
    # CLI overrides for required fields (when not using YAML)
    parser.add_argument('--dataset-name', type=str, help='Dataset name identifier')
    parser.add_argument('--wsi-dir', type=str, help='Directory of WSI .svs files')
    parser.add_argument('--coord-dir', type=str, help='Directory of patch coordinate .h5 files')
    parser.add_argument('--label-file', type=str, help='CSV file with labels and metadata')
    
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    
    if args.create_config:
        create_default_config_file(args.create_config)
    else:
        # Load base config from YAML (if provided)
        base_config = Config.from_yaml(args.config) if args.config else Config()
        
        # Apply CLI overrides
        if args.dataset_name:
            base_config.dataset_name = args.dataset_name
        if args.wsi_dir:
            base_config.wsi_dir = args.wsi_dir
        if args.coord_dir:
            base_config.coord_dir = args.coord_dir
        if args.label_file:
            base_config.label_file = args.label_file
        
        # Validate required parameters to avoid hidden hard-coding
        missing = []
        if not base_config.wsi_dir:
            missing.append('--wsi-dir or config.wsi_dir')
        if not base_config.coord_dir:
            missing.append('--coord-dir or config.coord_dir')
        if not base_config.label_file:
            missing.append('--label-file or config.label_file')
        if missing:
            print("Missing required parameters: " + ", ".join(missing))
            print("Please provide them via YAML (--config) or CLI overrides.")
            raise SystemExit(1)
        
        # Hand off to main with a temporary YAML-less path
        # We will pass through by monkey-patching: simplest is to call main with None
        # because all values are already in base_config. To avoid restructuring, we
        # temporarily assign into a module-level variable and reuse existing main logic.
        # For minimal edits, we replicate main's behavior with provided base_config.
        
        print("WSI and Patch Filtering Pipeline Starting")
        print("="*60)
        config = base_config
        config.print_config()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"results/wsi_patch_filter_{timestamp}"
        os.makedirs(output_dir, exist_ok=True)
        print(f"Output directory: {output_dir}")
        config_backup_file = os.path.join(output_dir, "config_used.yaml")
        config.save_yaml(config_backup_file)
        logger = setup_logging(output_dir)
        try:
            df_selected = select_wsis(config, output_dir, logger)
            patch_df = extract_patches(config, df_selected, output_dir, logger)
            filtered_patches_df = filter_patches_with_conch(config, patch_df, output_dir, logger)
            cv_results = split_dataset_cv(filtered_patches_df, output_dir, n_folds=5, random_state=42, logger=logger)
            completion_msg = f"""
{'='*60}
Pipeline completed successfully
Total WSIs selected: {len(df_selected)}
Total patches extracted: {len(patch_df)}
Total patches after CONCH filtering: {len(filtered_patches_df)}
5-fold cross-validation splits created
Results saved in: {output_dir}
Configuration backup saved in: {config_backup_file}
{'='*60}"""
            print(completion_msg)
            if logger:
                logger.info(completion_msg)
        except Exception as e:
            error_msg = f"Pipeline error: {e}"
            print(f"\n{error_msg}")
            if logger:
                logger.error(error_msg)
            import traceback
            traceback.print_exc()
            if logger:
                logger.error("Full traceback:", exc_info=True)