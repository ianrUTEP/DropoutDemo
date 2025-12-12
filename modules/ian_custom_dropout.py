# While still largely similar to the original work (mainly because torch still requires the same structure)
# this simplifies the system by removing the mode

import torch
from torch import autograd
import numpy as np

class CustomDropout(autograd.Function):
  @staticmethod
  def forward(ctx, input, p):
    # forward pass, where dropout occurs
    # from the original repo:
    # ctx: function context specific to pytorch
    # input: the input tensor
    # p: the dropout probability
    numpy_input = input.cpu().detach().numpy()
    rows, cols = np.shape(numpy_input)
    mask = np.ones((rows, cols))
    # number of nodes to drop depends on the total node count times the probability of a drop
    nodes_to_drop = np.floor(rows * cols * p).astype(int)
    # https://stackoverflow.com/questions/30577375/have-numpy-argsort-return-an-array-of-2d-indices
    # Sorts the indexes of the nodes to drop based on the value of the node
    drop_indexes = np.dstack(np.unravel_index(np.argsort(numpy_input.ravel()), (rows, cols)))[0][::-1]
    for i in range(nodes_to_drop):
      # drop the highest activating nodes
      drop_coord = drop_indexes[i]
      mask[drop_coord[0], drop_coord[1]] = 0
    ctx.mask = mask
    numpy_input = numpy_input * mask
    numpy_input = numpy_input * 1 / (1 - p)
    return input.new(numpy_input)
  
  def backward(ctx, grad_output):
    grad_input = grad_output.cpu().detach().numpy() * ctx.mask
    return grad_output.new(grad_input), None, None
  
# Modules from pytorch github: https://github.com/pytorch/pytorch/blob/master/torch/nn/modules/dropout.py
class _DropoutNd(torch.nn.Module):
    __constants__ = ["p", "inplace"]
    p: float
    inplace: bool

    def __init__(self, p: float = 0.5, inplace: bool = False) -> None:
        super(_DropoutNd, self).__init__()
        if p < 0 or p > 1:
            raise ValueError(
                "dropout probability has to be between 0 and 1, " "but got {}".format(p)
            )
        self.p = p
        self.inplace = inplace

    def extra_repr(self) -> str:
        return "p={}, inplace={}".format(self.p, self.inplace)
    
class MaxActivationDropout(_DropoutNd):
  def __init__(self, p: float = 0.5, inplace: bool = False):
    super(MaxActivationDropout, self).__init__(p, inplace)
    self.drop = CustomDropout.apply
    
  def forward(self, input: torch.Tensor) -> torch.Tensor:
    if self.training:
      return self.drop(input, self.p)
    else:
      return input