# Custom Autograd Engine
This is a lightweight DAG autograd engine written in python from scratch. Only requires NumPy, and the style and syntax of this autograd engine is highly inspired by PyTorch.

## Autograd Architecture
* **Dynamic DAG construction**:  
The DAG Directed Acyclic Graph (DAG) is constructed dynamically on the fly during forward pass.   
It automatically builds a DAG of all the mathematical operations done on tensors if at least one of the tensors involved in some operation has requires_grad=True.  
For requires_grad=True, any operations trigger a operator overlading method like __add__, __sub__
which saves the parent tensors & operations (ex. OpAdd, OpSub, OpMul...) in the new node's grad_fn attribute. 
Classes that tracks the history of the operation as well as the tensors involved during the operation inherits from Operations abstract class

* **Backprop involving topological sort**:  
Once the backward() method is called, inside the backward() method, it calls a function that topologically sorts the DAG to resolve all the dependencies and traverses each node from start to end while evoking the backward() method of the Operations stored in grad_fn.
In addition, to keep track of all the gradients during backprop, this autograd engine creates a dictionary {Operation: gradient value} to track & accumulate the gradient.
Only for the leaf node(s), they have special Operation called AccumulateGrad (similar to PyTorch) where the gradient is accumulated and saved under .grad  
Detail(s) on how the backpropagation works visually can be examined by simply calling the trace() method before and after the backpropagation.

* **NumPy Backend**:  
This autograd engine uses NumPy and NumPy only for any of the mathematical operations involving tensors. 
* **PyTorch style**:  
Heavily inspired by the implementation of PyTorch. This autograd provides PyTorch-like interface ex. is_leaf, requires_grad, backward(). Similar to PyTorch gradients are only calculated for tensors that have requires_grad enabled and tracked for leaf nodes only.

## Example
The following goes over on how to use tensor and some of the example scripts under test directory
```python
import autograd as ad
import numpy as np

#creating tensors
input = ad.Tensor(data=[[1,2,3],[1,2,3]], requires_grad=True)
weight = ad.Tensor(data=[[1,2,3],[1,2,3]], requires_grad=True)
bias = ad.Tensor(data=[[1,2,3],[1,2,3]], requires_grad=True)

#Forward prop
y = weight.matmul(input) + bias

#Loss function
loss = (1-y).mean()

#Backprop
loss.backward()

#Check the gradient
print(f"input.grad: {input.grad}")
print(f"weight.grad: {input.grad}")
print(f"bias.grad: {input.grad}")
```
## Quick Start
Run the testing script
```bash
python3 -m test.neural_network
```

## Conclusion
This was just a fun project that I worked on to try to implement autograd myself. In the future, I will be updating this repository with a custom "optimizer" for gradient descent & hopefully train/validate my own neural network.
Some of the features in PyTorch are missing in this engine such as sum() or torch.exp()
More features will be added throughout the year!!