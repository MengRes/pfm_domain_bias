#!/usr/bin/env python3
import os
import sys
import argparse
import glob
import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import matplotlib
from tqdm import tqdm
from PIL import Image
import openslide
from sklearn.manifold import TSNE

# Model-specific imports
sys.path.append('./UNI')
try:
    from uni import get_encoder
    UNI_AVAILABLE = True
except ImportError:
    UNI_AVAILABLE = False

try:
    import timm
    from timm.data.config import resolve_data_config
    from timm.data.transforms_factory import create_transform
    from timm.data.constants import IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False

try:
    sys.path.append('./MUSK')
    from musk import utils, modeling
    MUSK_AVAILABLE = True
except ImportError:
    MUSK_AVAILABLE = False

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'TITAN'))
try:
    from transformers import AutoModel
    TITAN_AVAILABLE = True
except ImportError:
    TITAN_AVAILABLE = False

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'CONCH'))
try:
    from conch.open_clip_custom import create_model_from_pretrained
    CONCH_AVAILABLE = True
except ImportError:
    CONCH_AVAILABLE = False

try:
    from transformers import AutoImageProcessor, AutoModel as AutoModelPhikon
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'VIRCHOW'))
try:
    from timm.layers import SwiGLUPacked
    VIRCHOW_AVAILABLE = True
except ImportError:
    VIRCHOW_AVAILABLE = False

class Config:
    """Configuration class"""
    uni_checkpoint_path = "./UNI/assets/ckpts/"
    conch_checkpoint_path = './checkpoints/conch/pytorch_model.bin'
    conch_model_cfg = 'conch_ViT-B-16'
    giga_path_model_name = "hf_hub:prov-gigapath/prov-gigapath"
    h_optimus_model_name = "hf-hub:bioptimus/H-optimus-0"
    h_optimus_init_values = 1e-5
    h_optimus_dynamic_img_size = False
    image_size = 224
    tsne_perplexity = 30
    tsne_max_iter = 1000
    max_tsne_points = 10000

def extract_hosp_from_filename(filename):
    """Extract hospital code from filename"""
    parts = filename.split('-')
    return parts[1] if len(parts) >= 3 else "Unknown"

def setup_logging(output_dir, model_name):
    """Setup logging configuration"""
    # Create logs directory if it doesn't exist
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    
    log_file = os.path.join(logs_dir, f"{model_name.lower()}_feature_tsne.log")
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(log_file, encoding='utf-8'), logging.StreamHandler()]
    )
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info(f"{model_name} Feature Extraction and t-SNE Visualization Started")
    logger.info("=" * 60)
    return logger

# Model Initialization Functions
def initialize_uni_model(model_name, config, device, logger=None):
    """Initialize UNI model"""
    if not UNI_AVAILABLE and not TIMM_AVAILABLE:
        raise ImportError("UNI dependencies not available")
    
    if logger:
        logger.info(f"Initializing UNI model: {model_name}")
    
    try:
        # First, try official UNI package; if it requires interactive login or fails, fallback to timm
        if UNI_AVAILABLE:
            try:
                model, transform = get_encoder(enc_name=model_name, device=device, assets_dir=config.uni_checkpoint_path)
                if model is None:
                    raise ValueError(f"Failed to initialize UNI model: {model_name}")
                model.eval()
            except Exception as inner_e:
                if logger:
                    logger.warning(f"UNI package initialization failed ({inner_e}). Falling back to timm loader.")
                # Fallback to timm hub models without interactive login
                if not TIMM_AVAILABLE:
                    raise
                if model_name.lower() == "uni":
                    model = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)
                    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
                elif model_name.lower() == "uni2-h":
                    timm_kwargs = {
                        'img_size': 224, 'patch_size': 14, 'depth': 24, 'num_heads': 24,
                        'init_values': 1e-5, 'embed_dim': 1536, 'mlp_ratio': 2.66667*2,
                        'num_classes': 0, 'no_embed_class': True, 'mlp_layer': timm.layers.SwiGLUPacked,
                        'act_layer': torch.nn.SiLU, 'reg_tokens': 8, 'dynamic_img_size': True
                    }
                    model = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **timm_kwargs)
                    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
                else:
                    raise ValueError(f"Unsupported UNI model: {model_name}")
                model.eval()
                model.to(device)
        else:
            # No UNI package; use timm hub
            if model_name.lower() == "uni":
                model = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)
                transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
            elif model_name.lower() == "uni2-h":
                timm_kwargs = {
                    'img_size': 224, 'patch_size': 14, 'depth': 24, 'num_heads': 24,
                    'init_values': 1e-5, 'embed_dim': 1536, 'mlp_ratio': 2.66667*2,
                    'num_classes': 0, 'no_embed_class': True, 'mlp_layer': timm.layers.SwiGLUPacked,
                    'act_layer': torch.nn.SiLU, 'reg_tokens': 8, 'dynamic_img_size': True
                }
                model = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **timm_kwargs)
                transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
            else:
                raise ValueError(f"Unsupported UNI model: {model_name}")
            model.eval()
            model.to(device)
        
        # Get feature dimension
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224).to(device)
            features = model(dummy_input)
            if len(features.shape) > 2:
                features = features.view(features.size(0), -1)
            feature_dim = features.shape[1]
        
        return model, transform, feature_dim
    except Exception as e:
        raise Exception(f"Failed to initialize UNI model: {e}")

def initialize_musk_model(device, logger=None):
    """Initialize MUSK model"""
    if not MUSK_AVAILABLE:
        raise ImportError("MUSK dependencies not available")
    
    try:
        model = modeling.musk_large_patch16_384(pretrained=False)
        utils.load_model_and_may_interpolate("hf_hub:xiangjx/musk", model, 'model|module', '')
        
        if device.type == 'cuda':
            model.to(device=device, dtype=torch.float16)
        else:
            model.to(device=device, dtype=torch.float32)
        model.eval()
        
        dummy_input = torch.randn(1, 3, 384, 384, dtype=torch.float16 if device.type == "cuda" else torch.float32).to(device)
        autocast_ctx = torch.autocast(device_type='cuda', dtype=torch.float16) if device.type == 'cuda' else torch.no_grad()
        
        with autocast_ctx:
            with torch.inference_mode():
                dummy_output = model(image=dummy_input, with_head=False, out_norm=False, ms_aug=False, return_global=True)[0]
                feature_dim = dummy_output.shape[-1]
        
        transform = transforms.Compose([
            transforms.Resize(384, interpolation=3, antialias=True),
            transforms.CenterCrop((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_INCEPTION_MEAN, std=IMAGENET_INCEPTION_STD)
        ])
        
        return model, transform, feature_dim
    except Exception as e:
        raise Exception(f"Failed to initialize MUSK model: {e}")

def initialize_titan_model(config, device, logger=None):
    """Initialize TITAN model"""
    if not TITAN_AVAILABLE:
        raise ImportError("TITAN dependencies not available")
    
    try:
        model = AutoModel.from_pretrained('MahmoodLab/TITAN', trust_remote_code=True)
        model = model.to(device)
        feature_extractor, eval_transform = model.return_conch()
        feature_extractor = feature_extractor.to(device)
        model.eval()
        feature_extractor.eval()
        return model, feature_extractor, eval_transform
    except Exception as e:
        raise Exception(f"Failed to initialize TITAN model: {e}")

def initialize_resnet50_model(device, logger=None):
    """Initialize ResNet50 model"""
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model = nn.Sequential(*list(model.children())[:-1])
    model.eval()
    model.to(device)
    
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return model, transform, 2048

def initialize_conch_model(config, device, logger=None):
    """Initialize CONCH model"""
    if not CONCH_AVAILABLE:
        raise ImportError("CONCH dependencies not available")
    
    try:
        model, preprocess = create_model_from_pretrained(config.conch_model_cfg, config.conch_checkpoint_path)
        model = model.to(device)
        model.eval()
        return model, preprocess
    except Exception as e:
        raise Exception(f"Failed to initialize CONCH model: {e}")

def initialize_giga_path_model(config, device, logger=None):
    """Initialize Giga-Path model"""
    if not TIMM_AVAILABLE:
        raise ImportError("timm required for Giga-Path")
    
    try:
        model = timm.create_model(config.giga_path_model_name, pretrained=True, num_classes=0)
        model = model.to(device)
        model.eval()
        config_timm = resolve_data_config(model.pretrained_cfg, model=model)
        preprocess_transforms = create_transform(**config_timm, is_training=False)
        
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, config.image_size, config.image_size).to(device)
            features = model(dummy_input)
            feature_dim = features.shape[1]
        
        return model, preprocess_transforms, feature_dim
    except Exception as e:
        raise Exception(f"Failed to initialize Giga-Path model: {e}")

def initialize_h_optimus_model(config, device, logger=None):
    """Initialize H-optimus model"""
    if not TIMM_AVAILABLE:
        raise ImportError("timm required for H-optimus")
    
    try:
        model = timm.create_model(
            config.h_optimus_model_name, pretrained=True, num_classes=0,
            init_values=config.h_optimus_init_values, dynamic_img_size=config.h_optimus_dynamic_img_size
        )
        model = model.to(device)
        model.eval()
        config_timm = resolve_data_config(model.pretrained_cfg, model=model)
        preprocess_transforms = create_transform(**config_timm, is_training=False)
        
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, config.image_size, config.image_size).to(device)
            features = model(dummy_input)
            feature_dim = features.shape[1]
        
        return model, preprocess_transforms, feature_dim
    except Exception as e:
        raise Exception(f"Failed to initialize H-optimus model: {e}")

def initialize_phikon_model(model_name, config, device, logger=None):
    """Initialize Phikon model"""
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers required for Phikon")
    
    try:
        if model_name.lower() == "phikon":
            model_path = "owkin/phikon"
        elif model_name.lower() == "phikon-v2":
            model_path = "owkin/phikon-v2"
        else:
            raise ValueError(f"Unsupported Phikon model: {model_name}")
        
        processor = AutoImageProcessor.from_pretrained(model_path)
        model = AutoModelPhikon.from_pretrained(model_path)
        model = model.to(device)
        model.eval()
        
        with torch.no_grad():
            dummy_image = Image.new('RGB', (config.image_size, config.image_size), color='white')
            inputs = processor(dummy_image, return_tensors="pt").to(device)
            outputs = model(**inputs)
            if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                features = outputs.pooler_output
            elif hasattr(outputs, 'last_hidden_state'):
                features = outputs.last_hidden_state[:, 0, :]
            else:
                features = outputs[0][:, 0, :] if len(outputs[0].shape) > 2 else outputs[0]
            feature_dim = features.shape[1]
        
        return model, processor, feature_dim
    except Exception as e:
        raise Exception(f"Failed to initialize Phikon model: {e}")

def initialize_virchow_model(device, logger=None):
    """Initialize VIRCHOW model"""
    if not VIRCHOW_AVAILABLE or not TIMM_AVAILABLE:
        raise ImportError("VIRCHOW dependencies not available")
    
    try:
        model = timm.create_model("hf-hub:paige-ai/Virchow", pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
        model = model.to(device)
        model.eval()
        config_timm = resolve_data_config(model.pretrained_cfg, model=model)
        eval_transform = create_transform(**config_timm)
        return model, eval_transform
    except Exception as e:
        raise Exception(f"Failed to initialize VIRCHOW model: {e}")

# Feature Extraction Functions
def extract_features_with_uni(model, transform, image, device):
    """Extract features using UNI model"""
    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model(image_tensor)
        if len(features.shape) > 2:
            features = features.view(features.size(0), -1)
    return features

def extract_features_with_musk(model, transform, image, device):
    """Extract features using MUSK model"""
    image_tensor = transform(image).unsqueeze(0).to(device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    autocast_ctx = torch.autocast(device_type='cuda', dtype=torch.float16) if device.type == 'cuda' else torch.no_grad()
    
    with autocast_ctx:
        with torch.inference_mode():
            features = model(image=image_tensor, with_head=False, out_norm=False, ms_aug=False, return_global=True)[0]
            if len(features.shape) > 2:
                features = features.view(features.size(0), -1)
            features = features.float()
    return features

def extract_patch_features_with_titan(feature_extractor, eval_transform, patches, device):
    """Extract patch features using TITAN"""
    features_list = []
    for patch in patches:
        patch_tensor = eval_transform(patch).unsqueeze(0).to(device)
        with torch.no_grad():
            features = feature_extractor(patch_tensor)
            features_list.append(features)
    return torch.cat(features_list, dim=0)

def extract_features_with_resnet50(model, transform, image, device):
    """Extract features using ResNet50"""
    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model(image_tensor)
        features = features.view(features.size(0), -1)
    return features

def extract_features_with_conch(model, preprocess, image, device):
    """Extract features using CONCH"""
    image_tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model.encode_image(image_tensor)
    return features

def extract_features_with_giga_path(model, preprocess, image, device):
    """Extract features using Giga-Path"""
    image_tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model(image_tensor)
        if len(features.shape) > 2:
            features = features.view(features.size(0), -1)
    return features

def extract_features_with_h_optimus(model, preprocess, image, device):
    """Extract features using H-optimus"""
    return extract_features_with_giga_path(model, preprocess, image, device)

def extract_features_with_phikon(model, processor, image, device):
    """Extract features using Phikon"""
    inputs = processor(image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            features = outputs.pooler_output
        elif hasattr(outputs, 'last_hidden_state'):
            features = outputs.last_hidden_state[:, 0, :]
        else:
            features = outputs[0][:, 0, :] if len(outputs[0].shape) > 2 else outputs[0]
    return features

def extract_patch_features_with_virchow(model, eval_transform, patches, device):
    """Extract patch features using VIRCHOW"""
    features_list = []
    for patch in patches:
        image = eval_transform(patch).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(image)
            class_token = output[:, 0]
            patch_tokens = output[:, 1:]
            embedding = torch.cat([class_token, patch_tokens.mean(1)], dim=-1)
            features_list.append(embedding.cpu())
    return torch.cat(features_list, dim=0)

def extract_features_from_patches(config, filtered_patches_df, output_dir, model_name, logger=None):
    """Extract features from filtered patches"""
    print(f"Feature Extraction with {model_name} Model")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize model based on model_name
    if model_name.upper() == "UNI":
        model, transform, feature_dim = initialize_uni_model("uni", config, device, logger)
        extract_func = extract_features_with_uni
    elif model_name.upper() == "UNI2-H":
        model, transform, feature_dim = initialize_uni_model("uni2-h", config, device, logger)
        extract_func = extract_features_with_uni
    elif model_name.upper() == "MUSK":
        model, transform, feature_dim = initialize_musk_model(device, logger)
        extract_func = extract_features_with_musk
    elif model_name.upper() == "TITAN":
        model, feature_extractor, eval_transform = initialize_titan_model(config, device, logger)
        extract_func = lambda model, transform, image, device: extract_patch_features_with_titan(feature_extractor, eval_transform, [image], device)
        transform = eval_transform
    elif model_name.upper() == "RESNET50":
        model, transform, feature_dim = initialize_resnet50_model(device, logger)
        extract_func = extract_features_with_resnet50
    elif model_name.upper() == "CONCH":
        model, transform = initialize_conch_model(config, device, logger)
        extract_func = extract_features_with_conch
    elif model_name.upper() == "GIGA_PATH":
        model, transform, feature_dim = initialize_giga_path_model(config, device, logger)
        extract_func = extract_features_with_giga_path
    elif model_name.upper() == "H_OPTIMUS":
        model, transform, feature_dim = initialize_h_optimus_model(config, device, logger)
        extract_func = extract_features_with_h_optimus
    elif model_name.upper() == "PHIKON":
        model, transform, feature_dim = initialize_phikon_model("phikon", config, device, logger)
        extract_func = extract_features_with_phikon
    elif model_name.upper() == "PHIKON-V2":
        model, transform, feature_dim = initialize_phikon_model("phikon-v2", config, device, logger)
        extract_func = extract_features_with_phikon
    elif model_name.upper() == "VIRCHOW":
        model, eval_transform = initialize_virchow_model(device, logger)
        extract_func = lambda model, transform, image, device: extract_patch_features_with_virchow(model, eval_transform, [image], device)
        transform = eval_transform
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    
    features_dir = os.path.join(output_dir, f"features_{model_name.upper()}")
    os.makedirs(features_dir, exist_ok=True)
    
    wsi_groups = filtered_patches_df.groupby('wsi_id')
    
    for wsi_id, wsi_patches in tqdm(wsi_groups, desc=f"Extracting {model_name} features"):
        features_list = []
        
        for idx, row in wsi_patches.iterrows():
            patch_x = row["patch_x"]
            patch_y = row["patch_y"]
            patch_size = row["patch_size"]
            
            wsi_file = os.path.join(config.wsi_dir, f"{wsi_id}.svs")
            if not os.path.exists(wsi_file):
                continue
            
            try:
                slide = openslide.OpenSlide(wsi_file)
                patch = slide.read_region((patch_x, patch_y), 0, (patch_size, patch_size))
                patch = patch.convert('RGB')
                slide.close()
                
                features = extract_func(model, transform, patch, device)
                features_list.append(features.cpu().numpy())
                
            except Exception as e:
                if logger:
                    logger.error(f"Error extracting features for patch {wsi_id}_{patch_x}_{patch_y}: {e}")
                continue
        
        if features_list:
            features_array = np.vstack(features_list)
            features_file = os.path.join(features_dir, f"{wsi_id}_features.pt")
            torch.save(torch.from_numpy(features_array), features_file)
            if logger:
                logger.info(f"Features saved for {wsi_id}: {len(features_list)} patches")
    
    if logger:
        logger.info(f"Feature extraction completed. Features saved in: {features_dir}")
    
    return features_dir

def create_tsne_plot(df, group_col, title, filename, color_map, figsize=(12, 10), fontsize=16, logger=None):
    """Helper function to create t-SNE plots"""
    plt.figure(figsize=figsize)
    ax = plt.gca()
    # Thicker axis spines for a more academic look
    for spine in ax.spines.values():
        spine.set_linewidth(1.8)
    for group in sorted(set(df[group_col])):
        mask = df[group_col] == group
        plt.scatter(df[mask]['TSNE1'], df[mask]['TSNE2'], c=[color_map[group]], label=group, alpha=0.7, s=100)
    
    # Increase title distance from plot area
    plt.title(title, fontsize=fontsize, fontweight='bold', pad=24)
    plt.xlabel('TSNE1', fontsize=fontsize-4)
    plt.ylabel('TSNE2', fontsize=fontsize-4)
    leg = plt.legend(loc='upper right', fontsize=fontsize-6)
    if leg is not None:
        leg.get_frame().set_linewidth(1.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    if logger:
        logger.info(f"{group_col}-grouped t-SNE plot saved: {filename}")

def _get_palette(categories):
    """Return a harmonious color map dict for given category list.
    - For <=3 groups: use purple gradient (distinct enough at small N)
    - For >=4 groups: use qualitative palette (tab10) with specific mapping
    Matching the color scheme shown in tsne_UNI_by_hosp_IDC.png:
    A2 -> purple (tab10 index 4), AR -> red (index 3), BH -> pink (index 6), D8 -> cyan (index 9)
    """
    n = len(categories)
    if n <= 3:
        colors = plt.cm.Purples(np.linspace(0.45, 0.95, n))
        return dict(zip(sorted(categories), colors))
    else:
        try:
            # Use new matplotlib API (>= 3.7)
            cmap = matplotlib.colormaps.get_cmap('tab10')
        except AttributeError:
            # Fallback for older matplotlib versions
            cmap = plt.cm.get_cmap('tab10', n)
        
        sorted_cats = sorted(categories)
        color_map = {}
        
        # Special mapping for hospitals to match the reference image
        hospital_indices = {
            'A2': 4,  # purple
            'AR': 3,  # red
            'BH': 6,  # pink
            'D8': 9   # cyan
        }
        
        # Check if all categories are hospitals with known mapping
        if all(cat in hospital_indices for cat in sorted_cats):
            for cat in sorted_cats:
                color_map[cat] = cmap(hospital_indices[cat])
        else:
            # Fallback to original logic for non-hospital categories
            colors = [cmap(i) for i in range(n)]
            colors[0] = (106/255, 81/255, 163/255, 1.0)  # hex #6A51A3
            color_map = dict(zip(sorted_cats, colors))
        
        return color_map

def create_tsne_visualizations(config, output_dir, features_dir, filtered_patches_df, model_name, logger=None):
    """Create t-SNE visualizations"""
    print("t-SNE Visualization")
    
    os.makedirs(output_dir, exist_ok=True)
    
    feature_files = glob.glob(os.path.join(features_dir, "*_features.pt"))
    if logger:
        logger.info(f"Found {len(feature_files)} feature files")
    print(f"Found {len(feature_files)} feature files")
    
    all_features = []
    all_hosps = []
    all_wsi_ids = []
    all_patch_info = []
    
    for pt_file in tqdm(feature_files, desc="Loading features"):
        try:
            features = torch.load(pt_file, weights_only=True)
            wsi_id = os.path.basename(pt_file).replace("_features.pt", "")
            wsi_patches = filtered_patches_df[filtered_patches_df['wsi_id'] == wsi_id]
            if len(wsi_patches) == 0:
                continue
            
            hosp = extract_hosp_from_filename(wsi_id)
            all_features.append(features)
            all_hosps.extend([hosp] * len(features))
            all_wsi_ids.extend([wsi_id] * len(features))
            
            for _, row in wsi_patches.iterrows():
                all_patch_info.append({
                    'wsi_id': wsi_id, 'hosp': hosp, 'patch_x': row['patch_x'],
                    'patch_y': row['patch_y'], 'patch_label': row['patch_label'],
                    'patch_probability': row['patch_probability']
                })
                
        except Exception as e:
            print(f"Error loading file {pt_file}: {e}")
            continue
    
    if not all_features:
        print("No valid feature files found")
        return
    
    all_features = np.vstack(all_features)
    if logger:
        logger.info(f"Total features: {len(all_features)}")
    print(f"Total features: {len(all_features)}")
    
    if len(all_features) > config.max_tsne_points:
        indices = np.random.choice(len(all_features), config.max_tsne_points, replace=False)
        all_features = all_features[indices]
        all_hosps = [all_hosps[i] for i in indices]
        all_wsi_ids = [all_wsi_ids[i] for i in indices]
        all_patch_info = [all_patch_info[i] for i in indices]
        if logger:
            logger.info(f"Sampled features: {len(all_features)}")
        print(f"Sampled features: {len(all_features)}")
    
    viz_dir = os.path.join(output_dir, "visualizations")
    os.makedirs(viz_dir, exist_ok=True)
    
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    print("Starting t-SNE dimensionality reduction...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=config.tsne_perplexity, max_iter=config.tsne_max_iter)
    features_2d = tsne.fit_transform(all_features)
    
    # Visualize by hospital (purple series colormap)
    df_tsne = pd.DataFrame({'TSNE1': features_2d[:, 0], 'TSNE2': features_2d[:, 1], 'Hosp': all_hosps})
    unique_hosps = sorted(set(all_hosps))
    color_map = _get_palette(unique_hosps)
    
    hosp_viz_file = os.path.join(viz_dir, f"tsne_{model_name}_by_hosp.png")
    create_tsne_plot(df_tsne, 'Hosp', f't-SNE Visualization ({model_name}) - Grouped by Hospital', 
                     hosp_viz_file, color_map, figsize=(12, 10), fontsize=16, logger=logger)
    
    # Visualize by patch label (purple series colormap)
    df_tsne['Label'] = [info['patch_label'] for info in all_patch_info]
    unique_labels = sorted(set(df_tsne['Label']))
    color_map = _get_palette(unique_labels)
    
    label_viz_file = os.path.join(viz_dir, f"tsne_{model_name}_by_label.png")
    create_tsne_plot(df_tsne, 'Label', f't-SNE Visualization ({model_name}) - Grouped by Label', 
                     label_viz_file, color_map, figsize=(12, 10), fontsize=22, logger=logger)
    
    # Draw t-SNE for each label separately
    for label in unique_labels:
        mask = [info['patch_label'] == label for info in all_patch_info]
        features_label = all_features[mask]
        info_label = [info for i, info in enumerate(all_patch_info) if mask[i]]
        hosps_label = [info['hosp'] for info in info_label]
        if len(features_label) == 0:
            continue
        
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(config.tsne_perplexity, len(features_label)-1), max_iter=config.tsne_max_iter)
        features_2d = tsne.fit_transform(features_label)
        
        df = pd.DataFrame({'TSNE1': features_2d[:, 0], 'TSNE2': features_2d[:, 1], 'Hosp': hosps_label})
        unique_hosps = sorted(set(hosps_label))
        color_map = _get_palette(unique_hosps)
        
        label_hosp_viz_file = os.path.join(viz_dir, f"tsne_{model_name}_by_hosp_{label}.png")
        create_tsne_plot(df, 'Hosp', f't-SNE ({model_name}, {label}) - Grouped by Hospital', 
                         label_hosp_viz_file, color_map, figsize=(12, 10), fontsize=22, logger=logger)

def main():
    """Main pipeline function"""
    parser = argparse.ArgumentParser(description='Multi-Model Feature Extraction and t-SNE Visualization')
    parser.add_argument('--input_dir', type=str, required=True, help='Input directory containing filtered patches CSV file')
    parser.add_argument('--wsi_dir', type=str, required=True,
                       help='Directory containing WSI files')
    parser.add_argument('--model', type=str, 
                       choices=['uni', 'uni2-h', 'musk', 'titan', 'resnet50', 'conch', 'giga_path', 'h_optimus', 'phikon', 'phikon-v2', 'virchow'],
                       help='Model to use for feature extraction')
    parser.add_argument('--all_models', action='store_true', 
                       help='Extract features using all available models')
    
    args = parser.parse_args()
    
    # Check if either --model or --all_models is provided
    if not args.model and not args.all_models:
        parser.error("Either --model or --all_models must be specified")
    
    # Update config with command line arguments
    Config.wsi_dir = args.wsi_dir
    
    # Define all available models
    all_models = ['uni', 'uni2-h', 'musk', 'titan', 'resnet50', 'conch', 'giga_path', 'h_optimus', 'phikon', 'phikon-v2', 'virchow']
    
    # Determine which models to process
    if args.all_models:
        models_to_process = all_models
        print("Processing ALL available models")
    else:
        models_to_process = [args.model]
        print(f"Processing single model: {args.model.upper()}")
    
    print(f"Input directory: {args.input_dir}")
    print(f"WSI directory: {Config.wsi_dir}")
    print(f"Models to process: {[m.upper() for m in models_to_process]}")
    
    # Check model availability
    model_checks = {
        "UNI": UNI_AVAILABLE or TIMM_AVAILABLE,
        "UNI2-H": UNI_AVAILABLE or TIMM_AVAILABLE,
        "MUSK": MUSK_AVAILABLE,
        "TITAN": TITAN_AVAILABLE,
        "CONCH": CONCH_AVAILABLE,
        "GIGA_PATH": TIMM_AVAILABLE,
        "H_OPTIMUS": TIMM_AVAILABLE,
        "PHIKON": TRANSFORMERS_AVAILABLE,
        "PHIKON-V2": TRANSFORMERS_AVAILABLE,
        "VIRCHOW": VIRCHOW_AVAILABLE and TIMM_AVAILABLE
    }
    
    # Filter out unavailable models
    available_models = []
    for model in models_to_process:
        model_upper = model.upper()
        if model_checks.get(model_upper, True):
            available_models.append(model)
        else:
            print(f"Warning: {model_upper} dependencies are not available, skipping...")
    
    if not available_models:
        print("Error: No models are available for processing.")
        return
    
    print(f"Available models for processing: {[m.upper() for m in available_models]}")
    
    # Process each model
    for model_name in available_models:
        model_upper = model_name.upper()
        print(f"\n{'='*60}")
        print(f"Processing model: {model_upper}")
        print(f"{'='*60}")
        
        logger = setup_logging(args.input_dir, model_upper)
        
        try:
            filtered_patches_file = os.path.join(args.input_dir, "conch_filtered_patches.csv")
            
            if not os.path.exists(filtered_patches_file):
                raise FileNotFoundError(f"conch_filtered_patches.csv not found in {args.input_dir}")
            
            filtered_patches_df = pd.read_csv(filtered_patches_file)
            logger.info(f"Loaded {len(filtered_patches_df)} filtered patches from conch_filtered_patches.csv")
            logger.info(f"Feature Extraction with {model_upper} Model")
            logger.info("=" * 60)
            
            features_dir = extract_features_from_patches(Config, filtered_patches_df, args.input_dir, model_upper, logger)
            create_tsne_visualizations(Config, args.input_dir, features_dir, filtered_patches_df, model_upper, logger)
            
            logger.info("=" * 60)
            logger.info("Pipeline completed successfully")
            logger.info(f"Model used: {model_upper}")
            logger.info(f"Total patches processed: {len(filtered_patches_df)}")
            logger.info(f"Results saved in: {args.input_dir}")
            logger.info("=" * 60)
            
            print(f"✓ {model_upper} processing completed successfully")
            
        except Exception as e:
            error_msg = f"Pipeline error for {model_upper}: {e}"
            print(f"\n✗ {error_msg}")
            if logger:
                logger.error(error_msg)
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n{'='*60}")
    print("ALL MODELS PROCESSING COMPLETED")
    print(f"{'='*60}")
    print(f"Results saved in: {args.input_dir}")
    print(f"Models processed: {[m.upper() for m in available_models]}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main() 