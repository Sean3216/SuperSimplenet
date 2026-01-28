import argparse
import yaml
import os
import torch
from pytorch_lightning import seed_everything
from mode import train_and_eval, predict, export_model
from datamodules import SSNDataModule

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default="config.yaml")
    parser.add_argument('--mode', type=str, default='train')
    return parser.parse_args()

def main(config, mode : str):
    """
    Docstring for main
    
    :param config: contains the configuration to run the package
    :param mode: contains the mode to run the model
    """
    
    if mode.lower() == 'train': #important. Supervised or Unsupervised is determined from the data creation process. Need to be careful about this
        seed_everything(config["seed"], workers=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        for cat in config['categories']:
            root_cat = os.path.join(config['datasets_folder'],cat)
            datmod = SSNDataModule(
                root=root_cat,
                config=config,
                normalize=True
            )
            datmod.setup()
            print(f'datamodule inspection!')
            ds = datmod.train_data  # after datamodule.setup()
            print("== DATASET DIAGNOSTIC ==")
            print("num_neg (normal count):", getattr(ds, "num_neg", None))
            print("num_pos (anomalous count):", getattr(ds, "num_pos", None))
            print("generated_num_pos:", getattr(ds, "generated_num_pos", None))
            print("replace flag:", getattr(ds, "replace", None))
            print("neg_imgs_permutation length:", len(getattr(ds, "neg_imgs_permutation", [])) if hasattr(ds, "neg_imgs_permutation") else None)
            print("__len__():", len(ds))
            print("="*800)
            
            # print("Example test dataloader:")
            # for i in range(len(datmod.test_data)):
            #     data_temp = datmod.test_data[i]
            #     if data_temp['label'] == 1:
            #         print(data_temp)
            #         break
            train_and_eval(
                datamodule = datmod,
                config = config, 
                category = cat
            )
    elif mode.lower() == 'predict':
        predict(config)
    elif mode.lower() == 'convert_onnx':
        export_model(config)
    else:
        ValueError("Mode is not defined!")  

def load_config(config_path: str) -> dict:
    """Load and parse a YAML configuration file."""
    try:
        with open(config_path, "r") as f:
            # safe_load() parses YAML into Python dict/list/primitives
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        raise RuntimeError(f"Config file not found at: {config_path}")
    except yaml.YAMLError as e:
        raise RuntimeError(f"Failed to parse YAML: {e}")

if __name__ == "__main__":
    args = parse_arguments()
    config = load_config(args.config)
    main(config, args.mode)