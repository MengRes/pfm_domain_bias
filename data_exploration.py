import os
import numpy as np
import pandas as pd
from collections import Counter
import random
import matplotlib.pyplot as plt
import h5py
import openslide
import argparse

plt.rcParams['font.family'] = 'DejaVu Sans'
random.seed(42)

RESULTS_DIR = 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)

def save_fig(fig, filename, dataset_type=None, show=False, dpi=300):
    """
    Save a matplotlib figure to disk, optionally by dataset type.
    """
    if dataset_type:
        dataset_dir = os.path.join(RESULTS_DIR, dataset_type.lower())
        os.makedirs(dataset_dir, exist_ok=True)
        save_path = os.path.join(dataset_dir, filename)
    else:
        save_path = os.path.join(RESULTS_DIR, filename)
    fig.savefig(save_path, bbox_inches='tight', dpi=300)
    if show:
        plt.show()
    plt.close(fig)
    print(f"Image saved: {save_path}")

class DataExplorer:
    """
    A class for comprehensive exploration and visualization of digital pathology datasets.
    """
    def __init__(self, dataset_type, label_file, wsi_dir, patch_coord_dir):
        # Dataset configuration and CSV loading
        self.dataset_type = dataset_type
        self.label_file = label_file
        self.wsi_dir = wsi_dir
        self.patch_coord_dir = patch_coord_dir
        self.df = pd.read_csv(self.label_file)  # Read sample information table

    def extract_hospital_code(self):
        """
        Extract hospital/source code from filename column and add as a new column.
        """
        hospital_codes = self.df["filename"].str.extract(r"TCGA-([A-Z0-9]{2})-")
        if hospital_codes.isna().all().item():
            hospital_codes = self.df["filename"].str.extract(r"^([A-Z0-9]{2})-")
        if hospital_codes.isna().all().item():
            hospital_codes = self.df["filename"].str[:2]
        self.df["hospital_code"] = hospital_codes
        return self.df["hospital_code"]

    def analyze_distribution(self, column_name, title=None, figsize=(8, 6), show=False):
        """
        Count and plot the distribution for a given column.
        """
        counter = Counter(self.df[column_name])
        sorted_items = sorted(counter.items(), key=lambda x: x[1], reverse=True)
        labels = [item[0] for item in sorted_items]
        counts = [item[1] for item in sorted_items]
        # Plot bar chart
        fig, ax = plt.subplots(figsize=figsize)
        bars = ax.bar(range(len(labels)), counts, color='skyblue', alpha=0.7)
        ax.set_xlabel(column_name)
        ax.set_ylabel('Count')
        ax.set_title(f'{title or column_name} Distribution')
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=60, ha='right', fontsize=8)
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    str(count), ha='center', va='bottom', fontsize=7)
        plt.tight_layout()
        save_fig(fig, f"{self.dataset_type}_{column_name}_distribution.png", dataset_type=self.dataset_type, show=show)
        stats_content = [f"\n{title or column_name}:"]
        for label, count in sorted_items:
            percentage = (count / len(self.df)) * 100
            stats_line = f"  {label}: {count} ({percentage:.1f}%)"
            stats_content.append(stats_line)
        return "\n".join(stats_content)

    def analyze_hospital_distribution(self, show=False):
        """
        Analyze sample distribution by hospital/source.
        """
        self.extract_hospital_code()
        return self.analyze_distribution("hospital_code", "Hospital Source Distribution", show=show)

    def analyze_demographics(self, show=False):
        """
        Analyze sample distribution for demographic attributes: gender, race, ethnicity, and age.
        """
        demographic_cols = ['gender', 'race', 'ethnicity', 'age']
        stats_content = []
        for col in demographic_cols:
            if col in self.df.columns:
                if col == 'age':
                    age_stats = self.analyze_age_distribution(show=show)
                    if age_stats:
                        stats_content.append(age_stats)
                else:
                    col_stats = self.analyze_distribution(col, f"{col.title()} Distribution", show=show)
                    if col_stats:
                        stats_content.append(col_stats)
        return "\n".join(stats_content)

    def analyze_age_distribution(self, show=False):
        """
        Analyze numerical statistics and plot for the age column (histogram and boxplot).
        """
        if 'age' not in self.df.columns:
            return ""
        age_data = pd.to_numeric(self.df['age'], errors='coerce').dropna()
        if len(age_data) == 0:
            return ""
        # Draw histogram and boxplot for age
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].hist(age_data, bins=20, color='lightblue', alpha=0.7, edgecolor='black')
        axes[0].set_xlabel('Age')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Age Distribution Histogram')
        axes[0].grid(True, alpha=0.3)
        axes[1].boxplot(age_data)
        axes[1].set_ylabel('Age')
        axes[1].set_title('Age Distribution Boxplot')
        axes[1].grid(True, alpha=0.3)
        plt.tight_layout()
        save_fig(fig, f"{self.dataset_type}_age_distribution.png", dataset_type=self.dataset_type, show=show)
        age_stats_content = [
            f"\nAge:",
            f"  Valid samples: {len(age_data)}/{len(self.df)} ({len(age_data)/len(self.df)*100:.1f}%)",
            f"  Mean: {age_data.mean():.1f}",
            f"  Median: {age_data.median():.1f}",
            f"  Std: {age_data.std():.1f}",
            f"  Range: {age_data.min()}-{age_data.max()}"
        ]
        # Check invalid (non-numeric) ages
        invalid_ages = self.df[pd.to_numeric(self.df['age'], errors='coerce').isna()]['age'].unique()
        if len(invalid_ages) > 0:
            invalid_age_info = f"  Invalid values: {list(invalid_ages)[:5]}{'...' if len(invalid_ages) > 5 else ''}"
            age_stats_content.append(invalid_age_info)
        return "\n".join(age_stats_content)

    def analyze_label_distribution(self, show=False):
        """
        Analyze and plot sample distribution by pathology label/type.
        """
        if 'label' in self.df.columns:
            return self.analyze_distribution('label', 'Pathology Type Distribution', show=show)
        return ""

    def visualize_random_patches(self, num_patches=16, grid_size=(4, 4), show=False, max_trials=50):
        """
        Randomly select sample(s) and visualize their patch images. Save a grid image with coordinates.
        Skips if required files are missing.
        """
        for _ in range(max_trials):
            row = self.df.sample(n=1, random_state=random.randint(0, 10000)).iloc[0]
            wsi_name = row['filename']
            wsi_path = os.path.join(self.wsi_dir, f"{wsi_name}.svs")
            coord_path = os.path.join(self.patch_coord_dir, f"{wsi_name}.h5")
            if os.path.isfile(wsi_path) and os.path.isfile(coord_path):
                with h5py.File(coord_path, 'r') as f:
                    coords = np.array(f['coords'][:])
                if len(coords) < num_patches:
                    num_patches = len(coords)
                sampled_coords = coords if len(coords) <= num_patches else coords[np.random.choice(len(coords), num_patches, replace=False)]
                slide = openslide.OpenSlide(wsi_path)
                rows, cols = grid_size
                fig, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
                fig.suptitle(f'Random {num_patches} Patches\nFrom: {wsi_name}', fontsize=14)
                for i, coord in enumerate(sampled_coords):
                    x, y = map(int, coord)
                    patch = slide.read_region((x, y), 0, (256, 256)).convert("RGB")
                    row_idx = i // cols
                    col_idx = i % cols
                    ax = axes[row_idx, col_idx] if rows > 1 else axes[col_idx]
                    ax.imshow(patch)
                    ax.axis('off')
                    ax.set_title(f"{x}_{y}", fontsize=8)
                for j in range(num_patches, rows*cols):
                    row_idx = j // cols
                    col_idx = j % cols
                    ax = axes[row_idx, col_idx] if rows > 1 else axes[col_idx]
                    ax.axis('off')
                plt.tight_layout()
                save_fig(fig, f"{self.dataset_type}_random_patches_{wsi_name}.png", dataset_type=self.dataset_type, show=show)
                slide.close()
                break
        # No output if no patch found after max_trials

    def save_statistics_to_file(self, filename, content):
        """
        Save combined statistical results as a text file in corresponding result directory.
        """
        dataset_dir = os.path.join(RESULTS_DIR, self.dataset_type.lower())
        os.makedirs(dataset_dir, exist_ok=True)
        file_path = os.path.join(dataset_dir, filename)
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)

    def comprehensive_analysis(self, show=False):
        """
        Run the complete analysis pipeline and save all results/statistics.
        """
        all_stats = []
        all_stats.append(f"{self.dataset_type.upper()} Dataset Analysis Summary")
        all_stats.append(f"Total samples: {len(self.df)}")
        all_stats.append(f"Columns: {list(self.df.columns)}")
        hospital_stats = self.analyze_hospital_distribution(show=show)
        if hospital_stats:
            all_stats.append(hospital_stats)
        demo_stats = self.analyze_demographics(show=show)
        if demo_stats:
            all_stats.append(demo_stats)
        label_stats = self.analyze_label_distribution(show=show)
        if label_stats:
            all_stats.append(label_stats)
        self.visualize_random_patches(show=show)
        combined_stats = "\n".join(all_stats)
        self.save_statistics_to_file(f"{self.dataset_type}_analysis_summary.txt", combined_stats)

if __name__ == "__main__":
    # Parse command-line arguments for file paths and dataset info
    parser = argparse.ArgumentParser(
        description='Data exploration for digital pathology datasets',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python 01_data_exploration.py --dataset tcga-brca --label-file ./labels.csv --wsi-dir ./wsi/ --patch-dir ./patches/
        """
    )
    parser.add_argument('--dataset', '-d', type=str, required=True, help='Dataset name (required, e.g., tcga-brca)')
    parser.add_argument('--label-file', '-l', type=str, required=True, help='Path to label CSV file (required)')
    parser.add_argument('--wsi-dir', '-w', type=str, required=True, help='Path to WSI directory (required)')
    parser.add_argument('--patch-dir', '-p', type=str, required=True, help='Path to patch coordinates directory (required)')
    args = parser.parse_args()
    dataset_type = args.dataset
    explorer = DataExplorer(
        dataset_type=dataset_type,
        label_file=args.label_file,
        wsi_dir=args.wsi_dir,
        patch_coord_dir=args.patch_dir
    )
    explorer.comprehensive_analysis(show=False) 