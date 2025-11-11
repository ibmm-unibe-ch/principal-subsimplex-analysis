# PSA
Unofficial implementation of principal-subsimplex-analysis in Python. The current implementation (**not tested**) support the PSA-S method.

The algorithm is designed to perform the agreggation hierarchically, contrary to the official R implementation.

## Getting Started
### Installation
Clone the repository and install it with `pip`.
```bash
pip install -e .
```

### Run PSA
```python
from psa import PSA, plot_psa_tree

psa = PSA(n_components=3)
X_transformed = psa.fit(X)

plot_psa_tree(psa)
```

## References
- [https://arxiv.org/html/2504.09853v1](https://arxiv.org/html/2504.09853v1) (R implementation [github](https://github.com/haneone33/Principal-Subsimplex-Analysis/tree/main))
