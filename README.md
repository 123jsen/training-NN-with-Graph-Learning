# Predicting a neural network’s weights with graph attention

I built a graph neural network to predict the weights and biases a small classifier would learn during training. Each graph describes one classifier, its starting parameters and the classification task. The targets are the parameters I recorded after training that classifier.

The project was part of my 2022 summer research internship at the Chinese University of Hong Kong. I later tried a different way to use the same idea in [Learning to optimize with graphs](https://github.com/123jsen/L2O-with-GNN), where the optimizer predicts an update at each training step.

## From a classifier to a graph

Consider a network with three input neurons, four hidden neurons and two output neurons. With fully connected adjacent layers, it has 9 neurons and 20 connections. Its graph has 9 nodes and 20 directed edges.

| In the classifier | In the graph | Prediction |
| --- | --- | --- |
| Neuron | Node with task data, input and output flags, and the initial bias | Trained bias, with input biases masked out |
| Connection | Directed edge carrying the initial weight | Trained weight |

The [graph builder](datasets/graph_data.py) assembles these features. The [model](models/graph.py) applies two graph attention layers and uses separate outputs for biases and weights. The [conversion functions](utility/graph2model.py) put the predicted values into a dense network so it can classify examples.

## Experiment workflow

The notebooks use Python, Jupyter, NumPy, scikit-learn, Keras, PyTorch and PyTorch Geometric. The repository includes the code to generate the training examples locally.

Run the notebook cells with the repository root as the working directory. The generation notebook also imports modules directly from `data_generation/`. If Jupyter starts in a notebook’s subfolder, run `%cd ..` once to get to the root. Then run this setup cell before the project imports.

```python
from pathlib import Path
import sys

root = Path.cwd()
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "data_generation"))
(root / "trained_model").mkdir(exist_ok=True)
```

1. [Generate the classification tasks](data_generation/generate.ipynb). The [defaults](constants/constants.py) specify nine datasets of 500 examples each and 1,000 classifiers per dataset. A full run trains 9,000 classifiers. Start with an empty `raw/` directory because the generator appends model records to existing files. To inspect the data format at lower cost, reduce `MODELS_PER_SET` before generating a fresh dataset. Keep `SAMPLES_PER_SET` at 500 because the model expects 503 input features per node.
2. [Train the graph network](torch_geo/train.ipynb). The loader reads `raw/dataset_0/` through `raw/dataset_8/` and caches the graphs in `processed/data.pt`. Use a fresh working copy if you change the generated data so the old cache cannot be reused. The training notebook writes `trained_model/gnnmodel`.
3. [Evaluate the predicted classifiers](torch_geo/eval.ipynb). Match the graph indices to the dataset as described below.

## Matching the evaluation data

The loader appends graphs in dataset order. With 1,000 models per dataset, indices 600 through 799 belong to dataset 0. The evaluation notebook currently pairs that slice with dataset 3. With the default counts, you can evaluate dataset 3 by setting `start_num = 3000` and `end_num = 3200` before calculating `num_models`.

Matching the dataset only fixes the pairing. For a held-out evaluation, choose graphs outside the training split as well. With all 9,000 graphs and the notebook’s 95% split, the last 450 graphs belong to dataset 8. Use `dataset_num = 8`, `start_num = 8550` and `end_num = 9000` to select that portion. The underlying classification task still appears in training.

[Data file layout](doc/data_format.md) · [Graph attributes](doc/graph_structure.md)
