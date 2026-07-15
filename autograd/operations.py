import numpy as np
from abc import ABC, abstractmethod

"""Core Logic
Implement custom Tensor datatype
Operator overloading
Each operation is saved and turned into a DAG 
Each operation => each class
Forward pass -> jvp taken care by the Tensor
Backward pass -> vjp taken care by the classes that inherit Operations abstract class
To allow this the forward pass should save tensors
Access through saved_tensors attribute

Tensor should have the follwing
-requires_grad
-grad
-leaf (grad is only saved for leaf nodes)
-grad_fn is none for leaf-nodes 
"""

class Operations(ABC):
    def __init__(self, next_functions: tuple):
        self.saved_tensors = () #Tuple
        self.next_functions = next_functions
    @abstractmethod
    def backward(self, grad):
        """Backprop operations"""

class OpAdd(Operations):
    def backward(self, grad):
        print("OpAdd called")
        return grad, grad
        #Return the correct gradient here

class OpSub(Operations):
    def backward(self, grad):
        print("OpSub called")
        return grad, grad*-1

class OpMul(Operations):
    def backward(self, grad):
        print("OpMul called")
        tensor_a, tensor_b = self.saved_tensors
        #Does this trigger autograd branching as well?
        return tensor_b*grad, tensor_a*grad

class OpDiv(Operations):
    def backward(self, grad):
        print("OpDiv called")
        tensor_a, tensor_b = self.saved_tensors
        return (1/tensor_b)*grad, (-1*tensor_a/tensor_b**2)*grad

#Maybe need to fix this class later    
class OpPow(Operations):
    def backward(self, grad):
        print("OpPow called")
        tensor_a, tensor_b = self.saved_tensors
        return tensor_b*tensor_a**(tensor_b-1)*grad, 

#This is raising error as well
class OpMatmul(Operations):
    def backward(self, grad):
        print("OpMatmul called")
        tensor_a, tensor_b = self.saved_tensors
        tensor_aT = tensor_a.data.T
        tensor_bT = tensor_b.data.T
        print(f"DEBUG SHAPES -> grad: {getattr(grad, 'shape', 'scalar/0D')}, "
              f"aT: {tensor_aT.shape}, bT: {tensor_bT.shape}")
        return grad@(tensor_bT), (tensor_aT)@(grad)

#Fixed!!!
class OpMean(Operations):
    def backward(self, grad):
        print("OpMean called")
        tensor_a = self.saved_tensors[0] #Unpack the tuple here
        return (np.ones_like(tensor_a.data)*(grad/tensor_a.data.size),) #return a tuple

#Not implemented yet
class OpExp(Operations):
    def backward(self, grad):
        pass
    pass

#Fixed for now
class AccumulateGrad(Operations):
    def __init__(self, tensor):
        # A leaf node marks the end of the graph, so its next_functions is empty
        super().__init__(next_functions=())
        self.saved_tensors = tensor

    def backward(self, grad):
        print("AccumulateGrad called")
        leaf_tensor = self.saved_tensors
        print(f"This is the following: {leaf_tensor}")
        #Accumulate grad and save it
        if leaf_tensor.grad is None:
            print("This must be called first")
            leaf_tensor.grad = grad
        else:
            leaf_tensor.grad += grad
            print(leaf_tensor.grad)
        return () #Empty tuple???
