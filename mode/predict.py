import os
import cv2

import torch
from tqdm import tqdm

from model.supersimplenet import SuperSimpleNet

@torch.no_grad()
def predict(config):
    model = SuperSimpleNet(config= config)
    model.load_model(config['model_weights_dir'])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    predict_path = config['predict_image_dir']
    result_path = config['results_save_path']
    
    if not os.path.exists(result_path):
        os.makedirs(result_path, exist_ok= True)

    image_files = os.listdir(predict_path)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(3, 1, 1)
    target_h, target_w = config['model_inp_img']
    pbar = tqdm(image_files, desc = "Predicting", unit = "img")
    for image_name in pbar:
        bgr_img = cv2.imread(os.path.join(predict_path,image_name))
        
        ori_h, ori_w = bgr_img.shape[:2]
        img_resized = cv2.resize(bgr_img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        rgb_img = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(rgb_img).float().div(255.0) # H, W, C in [0, 1]
        img_tensor = img_tensor.permute(2, 0, 1).to(device) # C, H, W
        #normalize 
        img_tensor = (img_tensor - mean) / std
        #batch dim
        img_batch = img_tensor.unsqueeze(0) # shape [1, C, H, W]
        
        anomaly_map, anomaly_score = model.forward(img_batch)
        anomaly_map = anomaly_map.detach().cpu()
        anomaly_score = anomaly_score.detach().cpu()

        #normalize the anomaly_map
        if anomaly_map.ndim == 4:
            amap = anomaly_map[0]
            if amap.shape[0]>1:
                #if multiple channels, take max across channels
                amap = amap.max(dim = 0).values
            else:
                amap = amap[0]
        
        elif anomaly_map.ndim == 3:
            # [B, H, W] or [C, H, W]
            amap = anomaly_map[0]

        else:
            amap = anomaly_map.squeeze()

        amap_np = amap.numpy()
        seg_score = float(amap_np.reshape(-1).max())

        # Resize anomaly map back to original image size for visualization
        amap_resized = cv2.resize(amap_np, (ori_w, ori_h), interpolation=cv2.INTER_LINEAR)

        # Normalize for visualization
        vmin = amap_resized.min()
        vmax = amap_resized.max()

        if vmax - vmin < 1e-8:
            norm_map = (amap_resized - vmin) * 0.0  # all zeros
        else:
            norm_map = (amap_resized - vmin) / (vmax - vmin)

        amap_uint8 = (norm_map * 255.0).astype("uint8")
        # apply colormap
        color_map = cv2.applyColorMap(amap_uint8, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(bgr_img, 0.6, color_map, 0.4, 0.0)

        # Prepare score
        try:
            # anomaly_score might be a tensor shape [1] or [1,1]
            score_val = float(torch.sigmoid(anomaly_score).item())
        except Exception:
            # fallback if anomaly_score already in numpy
            try:
                score_val = float(anomaly_score)
            except Exception:
                score_val = 0.0

        # Save outputs
        base_name = os.path.splitext(image_name)[0]
        # 1) save overlay into results_dir
        overlay_out_path = os.path.join(result_path, f"{base_name}_overlay.png")
        cv2.imwrite(overlay_out_path, overlay)

        # 2) optional save original-sized anomaly map (grayscale)
        amap_out_path = os.path.join(result_path, f"{base_name}_amap.png")
        cv2.imwrite(amap_out_path, amap_uint8)

        # 3) optional save image copy to image_save_dir
        img_out_path = os.path.join(result_path, image_name)
        cv2.imwrite(img_out_path, bgr_img)

        # Optionally print/log a short message
        pbar.set_postfix({"score": f"{score_val:.6f}", "seg_score": f"{seg_score:.6f}"}, refresh=True)

    pbar.close()
    print(f"Predictions saved to: {result_path}")
