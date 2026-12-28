/**
 * Old addresses that must keep working after notes are moved or renamed.
 *
 * They are listed here and not as `aliases` in the notes, because an alias counts
 * as a second note with the same name, and `[[Note]]` links to it stop resolving.
 */
export const redirects: Record<string, string> = {
  "getting-started-with-pytorch/activation-functions":
    "pytorch/getting-started/activation-functions",
  "getting-started-with-pytorch/building-blocks-of-neural-networks":
    "pytorch/getting-started/building-blocks-of-neural-networks",
  "getting-started-with-pytorch/index": "pytorch/getting-started/index",
  "getting-started-with-pytorch/loss-function": "pytorch/getting-started/loss-function",
  "getting-started-with-pytorch/machine-learning-pipelines":
    "pytorch/getting-started/machine-learning-pipelines",
  "getting-started-with-pytorch/omptimizer--and--gradients":
    "pytorch/getting-started/optimizer--and--gradients",
  "getting-started-with-pytorch/pytorch-data-pipeline":
    "pytorch/getting-started/pytorch-data-pipeline",
  "getting-started-with-pytorch/pytorch-model-pipeline":
    "pytorch/getting-started/pytorch-model-pipeline",
  "getting-started-with-pytorch/tensor": "pytorch/getting-started/tensor",
  "getting-started-with-pytorch/why-pytorch": "pytorch/getting-started/why-pytorch",
  "hyperparameter-optimization/flexible-cnn-architecture":
    "pytorch/hyperparameter-optimization/flexible-cnn-architecture",
  "hyperparameter-optimization/hyperparameters/architectural-hyperparameters":
    "pytorch/hyperparameter-optimization/hyperparameters/architectural-hyperparameters",
  "hyperparameter-optimization/hyperparameters/index":
    "pytorch/hyperparameter-optimization/hyperparameters/index",
  "hyperparameter-optimization/hyperparameters/regularization":
    "pytorch/hyperparameter-optimization/hyperparameters/regularization",
  "hyperparameter-optimization/hyperparameters/training-hyperparameters":
    "pytorch/hyperparameter-optimization/hyperparameters/training-hyperparameters",
  "hyperparameter-optimization/hyperparameters/weight-decay":
    "pytorch/hyperparameter-optimization/hyperparameters/weight-decay",
  "hyperparameter-optimization/index": "pytorch/hyperparameter-optimization/index",
  "hyperparameter-optimization/learning-rate-schedulers":
    "pytorch/hyperparameter-optimization/learning-rate-schedulers",
  "hyperparameter-optimization/metrics/accuracy":
    "pytorch/hyperparameter-optimization/metrics/accuracy",
  "hyperparameter-optimization/metrics/f1-score":
    "pytorch/hyperparameter-optimization/metrics/f1-score",
  "hyperparameter-optimization/metrics/index": "pytorch/hyperparameter-optimization/metrics/index",
  "hyperparameter-optimization/metrics/precision":
    "pytorch/hyperparameter-optimization/metrics/precision",
  "hyperparameter-optimization/metrics/recall":
    "pytorch/hyperparameter-optimization/metrics/recall",
  "hyperparameter-optimization/real-world-examples":
    "pytorch/hyperparameter-optimization/real-world-examples",
  "working-with-images/index": "pytorch/working-with-images/index",
  "working-with-images/introduction-to-torchvision":
    "pytorch/working-with-images/introduction-to-torchvision",
  "working-with-images/torchvision-datasets": "pytorch/working-with-images/torchvision-datasets",
  "working-with-images/torchvision-models": "pytorch/working-with-images/torchvision-models",
  "working-with-images/torchvision-transfer-learningand-fine-tuning":
    "pytorch/working-with-images/torchvision-transfer-learning-and-fine-tuning",
  "working-with-images/torchvision-utility-functions":
    "pytorch/working-with-images/torchvision-utility-functions",
}
