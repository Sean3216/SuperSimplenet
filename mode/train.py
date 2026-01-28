from tqdm import tqdm
import numpy as np

import torch
import torch.nn.functional as F

from torchmetrics import Metric

from datamodules import SSNDataModule
from model.supersimplenet import SuperSimpleNet
from utils.loss import focal_loss

from .test import test

def train(
    model: SuperSimpleNet,
    epochs: int,
    datamodule: SSNDataModule,
    device: str,
    image_metrics: dict[str, Metric],
    pixel_metrics: dict[str, Metric],
    th: float = 0.5,
    clip_grad: bool = True,
    eval_step_size: int = 4,
):
    model.to(device)
    optimizer, scheduler = model.get_optimizers()

    model.train()
    train_loader = datamodule.train_dataloader
    debug = False
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        total_seg_loss = 0
        total_focal_loss = 0
        with tqdm(
            total=len(train_loader),
            desc=str(epoch) + "/" + str(epochs),
            miniters=int(1),
            unit="batch",
        ) as prog_bar:
            for i, batch in enumerate(train_loader):

                # if i < 3:
                #     print("BATCH img: ", batch['image'].shape, batch['image'].dtype, batch['image'].min().item(), batch['image'].max().item())
                #     print("BATCH mask:", batch['mask'].shape, batch['mask'].dtype, torch.unique(batch['mask']))
               
                optimizer.zero_grad()

                image_batch = batch["image"].to(device)

                # best downsampling proposed by DestSeg
                mask = batch["mask"].type(torch.float32).to(device)
                mask = F.interpolate(
                    mask.unsqueeze(1),
                    size=(model.fh, model.fw),
                    mode="bilinear",
                    align_corners=True,
                )
                mask = torch.where(
                    mask < 0.5, torch.zeros_like(mask), torch.ones_like(mask)
                )
                # print(f'|DEBUG|\n Batch preview:\n{batch}')
                label = batch["label"].to(device).type(torch.float32)
                is_segmented = batch["is_segmented"].to(device).type(torch.float32)

                if debug:
                    print("is_segmented before synthetic mask:")
                    print(is_segmented)

                anomaly_map, score, mask, label = model.forward(
                    image_batch, mask, label
                )
                is_segmented = (mask.view(mask.size(0), -1).sum(dim=1) > 0).to(device)

                if debug:
                    print("is_segmented after synthetic mask:")
                    print(is_segmented)

                if debug:
                    synth_mask_cpu = mask.detach().cpu()         # shape [B2, 1, H, W]
                    label_cpu = label.detach().cpu()                   # shape [B2]

                    # useful summaries:
                    print("synth_mask.shape:", synth_mask_cpu.shape)
                    per_sample_counts = synth_mask_cpu.view(synth_mask_cpu.size(0), -1).sum(dim=1).long()
                    print("per-sample anomalous-pixel-counts (first 8):", per_sample_counts[:8].tolist())
                    print("any anomaly in batch?:", (per_sample_counts > 0).any().item())
                    print("num samples with anomalies:", int((per_sample_counts > 0).sum().item()))

                    # Check labels alignment (before/after duplication)
                    print("labels shape, unique:", label_cpu.shape, torch.unique(label_cpu).tolist())
                    print("labels (first 16):", label_cpu[:16].tolist())

                    # Check a couple of maps visually (optional, converts to numpy)
                    first_mask = synth_mask_cpu[0, 0].numpy()
                    print("first mask min/max/mean:", float(first_mask.min()), float(first_mask.max()), float(first_mask.mean()))

                    # If you want booleans instead:
                    has_any = (synth_mask_cpu > 0).any()
                    print("torch.any(synth_mask>0).item():", has_any.item())
                seg_focal = focal_loss(torch.sigmoid(anomaly_map), mask, reduction=None)

                # use this shape to apply weights from distance transform if enabled
                seg_l1 = torch.zeros_like(anomaly_map)

                # adjusted truncated l1: mask + flipped sign (ano->pos, good->neg)
                normal_scores = anomaly_map[mask == 0]
                seg_l1[mask == 0] = torch.clip(normal_scores + th, min=0)

                anomalous_scores = anomaly_map[mask > 0]
                seg_l1[mask > 0] = torch.clip(-anomalous_scores + th, min=0)

                if "loss_mask" in batch:
                    loss_mask = batch["loss_mask"].type(torch.float32).to(device)

                    # resize loss_mask to fit the loss
                    loss_mask = F.interpolate(
                        loss_mask.unsqueeze(1),
                        size=seg_focal.shape[-2:],
                        mode="bilinear",
                        align_corners=True,
                    )

                    # due to feat. duplication stack mask and multiply to get weighted loss
                    loss_mask = torch.cat((loss_mask, loss_mask))
                    seg_focal *= loss_mask
                    seg_l1 *= loss_mask

                # due to feat. duplication
                #is_segmented = torch.cat((is_segmented, is_segmented)).type(torch.bool)

                bad_loss = seg_l1[is_segmented][mask[is_segmented] > 0]
                good_loss = seg_l1[is_segmented][mask[is_segmented] == 0]
                focal_val = seg_focal[is_segmented]

                if debug and i == 0:
                    print("is_segmented:")
                    print(is_segmented)
                    print("bad_loss:")
                    print(bad_loss)
                    print("good_loss:")
                    print(good_loss)
                    print("focal_val:")
                    print(focal_val)
                    debug=False

                if len(good_loss):
                    good_loss = good_loss.mean()
                else:
                    good_loss = 0
                if len(bad_loss):
                    bad_loss = bad_loss.mean()
                else:
                    bad_loss = 0
                if len(focal_val):
                    focal_val = focal_val.mean()
                else:
                    focal_val = 0

                # seg loss is combination of trunc l1 and focal (separately avg each l1 part due to unbalanced pixels)
                seg_loss = good_loss + bad_loss + focal_val
                class_focal_loss = focal_loss(torch.sigmoid(score), label)
                loss = seg_loss + class_focal_loss

                loss.backward()

                if clip_grad:
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                else:
                    norm = None

                optimizer.step()

                total_loss += loss.detach().cpu().item()
                total_seg_loss += seg_loss.detach().cpu().item() if type(seg_loss) == torch.Tensor else seg_loss
                total_focal_loss += class_focal_loss.detach().cpu().item() if type(class_focal_loss) == torch.Tensor else class_focal_loss

                output = {
                    "batch_loss": np.round(loss.data.cpu().detach().numpy(), 5),
                    "avg_focal_loss": np.round(total_focal_loss / (i + 1), 5),
                    "avg_seg_loss": np.round(total_seg_loss / (i + 1), 5),
                    "avg_loss": np.round(total_loss / (i + 1), 5),
                    "norm": norm,
                }

                prog_bar.set_postfix(**output)
                prog_bar.update(1)

            if (epoch + 1) % eval_step_size == 0:
                results = test(
                    model=model,
                    datamodule=datamodule,
                    device=device,
                    image_metrics=image_metrics,
                    pixel_metrics=pixel_metrics,
                    normalize=True,
                )
        scheduler.step()

    return results