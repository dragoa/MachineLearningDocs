Penalizing large weights by adding the squares of the weights to the loss function

$$
Loss = Error(Y - \hat{Y}) + \lambda \sum_{i=1}^{n} w_i^2
$$
```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
```

> [!info] [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (AdamW), Loshchilov and Hutter, 2017 · [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html), PyTorch docs
