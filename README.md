# Overview
This repository is a pipeline code to train SuperSimpleNet, predict image with SuperSimpleNet, and convert the trained SuperSimpleNet model to onnx

# Directory Structure
```
supersimplenet-scratch/
├── datamodules/
│   ├── __init__.py
│   └── data.py
├── dataset/ --> Note: The data for train or test. It's important to follow the structure
│   ├── <dataset name>/ 
│   │   ├── <category>/
│   │   │   ├── train/
│   │   │   │   ├── <class>/ --> good or bad
│   │   │   │   │   └── <image files>
│   │   │   ├── test/
│   │   │   │   ├── <class>/ --> good or bad
│   │   │   │   │   └── <image files>
│   │   │   ├── ground_truth/
│   │   │   │   ├── <class>/ --> good or bad
│   │   │   │   │   └── <image files> --> single channel mask
├── mode/
│   ├── __init__.py
│   ├── export.py
│   ├── predict.py
│   ├── test.py
│   └── train.py
├── model/
│   ├── feature_extractor.py
│   └── supersimplenet.py
├── utils/
│   ├── loss.py
│   ├── perlin_noise.py
│   ├── results_writer.py
│   ├── visualizer.py
├── config.yaml
├── main.py
├── requirements.txt
└── README.md
```

# Instructions
1. Create a python virtual environment (Python 3.12), navigate to the folder, and install the packages in the requirements.txt
```
pip install -f requirements.txt
```

2. Modify the provided config.yaml run the main.py depending on purpose:
- Train mode:
```
python main.py --config [config location] --mode train
```
- Predicting images:
```
python main.py --config [config location] --mode predict
```
- Converting to ONNX: 
```
python main.py --config [config location] --mode convert_onnx
```


# Reference
The original SuperSimpleNet code --> https://github.com/blaz-r/SuperSimpleNet/tree/main