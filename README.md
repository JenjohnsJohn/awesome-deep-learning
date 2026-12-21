# Awesome Deep learning

Calculate validation loss with an uneven final batch.

## Decision

Averaging batch means gives a small final batch disproportionate weight. Multiply each mean by its sample count before summing and divide by the total number of samples. Compare this with an unweighted mean of 0.5 in the first fixture. No training or inference is required.

## Reading path

1. [Review the training loop](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
2. [Select evaluation mode](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)
3. [Disable gradient recording](https://docs.pytorch.org/docs/stable/generated/torch.no_grad.html)

## Reproduce the example

Run `python3 example.py` with Python 3.11 or later. Each assertion below runs offline. A successful run prints `All examples passed`.

```python
def loss(batches):
    total = count = 0
    for mean, size in batches:
        if size <= 0:
            return None
        total += mean * size
        count += size
    return total / count if count else None

assert loss([(0,9),(1,1)]) == 0.1
assert loss([(2,4)]) == 2
assert loss([]) is None
```

## Limitations

All examples carry equal weight. For masked language modeling use the number of unmasked targets instead. CI checks the Python reference behavior only. External pages and framework integrations require separate verification.

[Contribute](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT](LICENSE)
