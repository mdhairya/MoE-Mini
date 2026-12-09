# MoE-Mini

A sparse mixture of scalar affine expert networks with learned top-k routing. Only selected experts contribute to each prediction; their logits are normalized over the selected set. The balance penalty encourages average dense router probabilities toward uniform usage. The demo reports measured training MSE and per-expert selection counts.

Use Python 3.11+ with no external dependencies. Run `python moe_mini.py` or `python -m unittest discover -v`.

`moe_mini.py` contains routing, forward propagation, gradient updates, and the absolute-value fitting example. `test_moe_mini.py` verifies routing, shapes, and training. Gradients hold the discrete selection fixed within each update; soft balancing does not guarantee equal hard utilization. There are no capacity constraints, parallel hardware dispatch, or benchmarks against dense models.
