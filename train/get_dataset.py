import os
import json
import random
import glob
import hydra
from data.verse import VerseDataset

def get_dataset(cfg):

    root_dir = hydra.utils.to_absolute_path(cfg.dataset.root_dir)
    json_path = os.path.join(root_dir, "splits.json")
    
    spatial_size = (cfg.dataset.spatial_size[0], cfg.dataset.spatial_size[1], cfg.dataset.spatial_size[2])

    splits = {}

    if os.path.exists(json_path):
        print(f"Loading existing splits : {json_path}")
        with open(json_path, 'r') as f:
            splits = json.load(f)
            
    else:
        print(f"No splits found. Creating a new split 80/10/10...")
        
        all_files = sorted(glob.glob(os.path.join(root_dir, "**", "*.nii.gz"), recursive=True))
        
        all_files_rel = [os.path.relpath(p, root_dir) for p in all_files]
        
        n_total = len(all_files_rel)
        if n_total == 0:
            raise ValueError(f"No file found in {root_dir}")

        random.shuffle(all_files_rel)

        n_train = int(n_total * 0.80)
        n_val = int(n_total * 0.10)

        splits = {
            "train": all_files_rel[:n_train],
            "val":   all_files_rel[n_train : n_train + n_val],
            "test":  all_files_rel[n_train + n_val :]
        }

        # Sauvegarde
        with open(json_path, 'w') as f:
            json.dump(splits, f, indent=4)
        print(f"Split saved in : {json_path}")
        print(f"Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])}")

    train_dataset = VerseDataset(
        root_dir=root_dir,
        split='train',
        spatial_size=spatial_size,
        data_list=splits['train']
    )

    val_dataset = VerseDataset(
        root_dir=root_dir,
        split='val',
        spatial_size=spatial_size,
        data_list=splits['val']
    )

    test_dataset = VerseDataset(
        root_dir=root_dir,
        split='test',
        spatial_size=spatial_size,
        data_list=splits['test']
    )

    return train_dataset, val_dataset, test_dataset