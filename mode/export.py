import torch
import onnxruntime as ort
import numpy
from model.supersimplenet import SuperSimpleNet
from pathlib import Path

def export_model(config):
    model = SuperSimpleNet(config)
    state_dict = torch.load(config['model_weights_dir'], map_location = config['device'])
    model.to(config['device'])
    model.load_state_dict(state_dict, strict = False)
    model.eval()

    input_h, input_w = config['model_inp_img']
    input_shape = (1, 3, input_h, input_w)
    dummy_input = torch.randn(input_shape, dtype=torch.float32,device=config['device'])

    #make the dir folder
    onnx_path = Path(config['export_path'])
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    # --------------------------
    # EXPORT TO ONNX
    # --------------------------
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["anomaly_map", "anomaly_score"],
        opset_version=config['opset'],
        do_constant_folding=True,
        dynamic_axes={
            "input": {0: "batch_size", 2: "height", 3: "width"},
            "anomaly_map": {0: "batch_size", 2: "height", 3: "width"},
            "anomaly_score": {0: "batch_size"},
        }
    )

    print(f"ONNX model exported to {onnx_path}")

    # --------------------------
    # TEST EXPORTED MODEL
    # --------------------------
    print("TESTING EXPORTED MODEL!!!")
    ort_session = ort.InferenceSession(str(onnx_path))
    dummy_np = dummy_input.detach().cpu().numpy()

    outputs = ort_session.run(None, {"input": dummy_np})
    print("anomaly_map:", outputs[0].shape)
    print("anomaly_score:", outputs[1].shape)
