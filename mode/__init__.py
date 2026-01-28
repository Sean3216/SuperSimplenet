from pathlib import Path

import torch

from torchmetrics import AveragePrecision
from anomalib.metrics import AUROC, AUPRO

from .predict import predict
from .test import test
from .train import train
from .export import export_model
from model.supersimplenet import SuperSimpleNet

def train_and_eval(datamodule, config, category):
    device = config['device']
    model = SuperSimpleNet(config = config)

    image_metrics = {
        "I-AUROC": AUROC(fields=('pred_score','gt_label')),
        "AP-det": AveragePrecision(num_classes=1, task='binary'),
    }
    pixel_metrics = {
        "P-AUROC": AUROC(fields=('anomaly_map','gt_mask')),
        "AUPRO": AUPRO(fields=('anomaly_map','gt_mask')),
        "AP-loc": AveragePrecision(num_classes=1, task='binary'),
    }
    
    train(
        model=model,
        epochs=config["epochs"],
        datamodule=datamodule,
        device=device,
        image_metrics=image_metrics,
        pixel_metrics=pixel_metrics,
        clip_grad=config["clip_grad"],
        eval_step_size=config["eval_step_size"],
    )
    
    try:
        model.save_model(
            Path(config["results_save_path"])
            / config["setup_name"]
            / "checkpoints"
            / config["dataset_name"]
            / category
            / str(config["ratio_seg"]),
        )
    except Exception as e:
        print("Error saving checkpoint" + str(e))

    results = test(
        model=model,
        datamodule=datamodule,
        device=device,
        image_metrics=image_metrics,
        pixel_metrics=pixel_metrics,
        normalize=True,
        image_save_path=Path(config["results_save_path"])
        / config["setup_name"]
        / "visual"
        / config["dataset_name"]
        / category
        / str(config["ratio_seg"]),
        score_save_path=Path(config["results_save_path"])
        / config["setup_name"]
        / "scores"
        / config["dataset_name"]
        / category
        / str(config["ratio_seg"]),
    )

    return results