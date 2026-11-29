```
MATLAB implementation for the algorithm proposed in:
> Wenxin Zhu, Yunyan Song, Yingyuan Xiao.
> Support vector machine classifier with huberized pinball loss.
> Engineering Applications of Artificial Intelligence, Volume 91, 2020, Article 103635.

This code implements the Nesterov accelerated proximal gradient method for HPSVM.
The huberized pinball loss improves the robustness of standard pinball loss against noise and outliers, while the composite regularization (L1 + L2) yields sparse feature weights.

## File structure
```

©À©¤©¤ main_hpsvm.m                 % Main script: data loading, train/test split, prediction, evaluation and plotting
©À©¤©¤ hpsvm_pg.m                   % Core solver: Nesterov accelerated proximal gradient for HPSVM
©À©¤©¤ huber_pinball_loss.m         % Huberized pinball loss function
©À©¤©¤ huber_pinball_deriv.m        % Derivative of the huberized pinball loss
©À©¤©¤ X.txt                        % Feature matrix, each row corresponds to one sample
©À©¤©¤ Y.txt                        % Label vector with entries +1 / -1

## Requirements
- MATLAB (Statistics and Machine Learning Toolbox required for `cvpartition`)
- `X.txt`: numeric feature matrix
- `Y.txt`: binary labels `+1` / `-1`

## Hyperparameters
| Parameter | Description |
|---|---|
| `lambda1` | L1 regularization coefficient, controls sparsity of weight vector `w` |
| `lambda2` | L2 regularization coefficient for `w` |
| `lambda3` | L2 regularization coefficient for bias `b` |
| `delta` | Huber width, controls the smoothing region of pinball loss |
| `tau` | Quantile parameter of pinball loss, ranging from 0 to 1 |
| `eta` | Increasing factor for adaptive Lipschitz constant in Nesterov acceleration |
| `tol` | Stopping tolerance based on the maximum of relative objective change and relative variable change |
| `max_iter` | Maximum number of iterations |

## How to run
Place all `.m` files and data files in the same MATLAB working directory, then execute:
```matlab
main_hpsvm