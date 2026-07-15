import numpy as np
from .operations import *

class Tensor():
    def __init__(self, requires_grad=None, data=None):
        self.requires_grad = requires_grad
        self.grad = None
        self.grad_fn = None
        if data is not None:
            self.data = np.asarray(data)
        else:
            self.data = data
        self._accumulategrad_node = AccumulateGrad(self)
    @property
    def is_leaf(self): #Just like pytorch, leaf node has grad_fn None and next_function has reference to AccumulateGrad
        return self.requires_grad and self.grad_fn is None
    @property
    def T(self):
        return Tensor(data=np.transpose(self.data))
    @property
    def shape(self):
        return self.data.shape
    
    @staticmethod
    def get_backward_node(obj):
        if obj.grad_fn is not None:
            return obj.grad_fn
        elif obj.requires_grad:
            return obj._accumulategrad_node
        else:
            return None

    """Basic Operations"""
    def __add__(self, other):
        """Convert to tensor if scalar"""
        if not isinstance(other, Tensor):
            other = Tensor(data=other)
        requires_grad = self.requires_grad or other.requires_grad
        result = self.data + other.data
        new_tensor = Tensor(data=result, requires_grad=requires_grad)
        if requires_grad:
            next_functions = ((Tensor.get_backward_node(self),0), (Tensor.get_backward_node(other),0)) #Index hardcoded to 0 for now
            new_tensor.grad_fn = OpAdd(next_functions=next_functions)
            new_tensor.grad_fn.saved_tensors = (self, other)
        return new_tensor
    def __radd__(self, other):
        return Tensor(data=other) + self

    def __sub__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(data=other)
        requires_grad = self.requires_grad or other.requires_grad
        result = self.data - other.data
        new_tensor = Tensor(data=result, requires_grad=requires_grad)
        if requires_grad:
            next_functions = ((Tensor.get_backward_node(self),0), (Tensor.get_backward_node(other), 0))
            new_tensor.grad_fn = OpSub(next_functions=next_functions)
            new_tensor.grad_fn.saved_tensors = (self, other)
        return new_tensor
    def __rsub__(self, other):
        return Tensor(data=other) - self
    
    def __mul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(data=other)
        requires_grad = self.requires_grad or other.requires_grad
        result = self.data*other.data
        new_tensor = Tensor(data=result, requires_grad=requires_grad)
        if requires_grad:
            next_functions = ((Tensor.get_backward_node(self),0), (Tensor.get_backward_node(other),0))
            new_tensor.grad_fn = OpMul(next_functions=next_functions)
            new_tensor.grad_fn.saved_tensors = (self, other)
        return new_tensor
    
    def __rmul__(self, other):
        return self.__mul__(other)
        
    def __truediv__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(data=other)
        requires_grad = self.requires_grad or other.requires_grad
        result = self.data/other.data
        new_tensor = Tensor(data=result, requires_grad=requires_grad)
        if requires_grad:
            next_functions = ((Tensor.get_backward_node(self),0), (Tensor.get_backward_node(other),0))
            new_tensor.grad_fn = OpDiv(next_functions=next_functions)
            new_tensor.grad_fn.saved_tensors = (self, other)
        return new_tensor
    
    def __rtruediv__(self, other):
        if not isinstance(other,Tensor):
            other = Tensor(data=other)
        return other.__truediv__(self)
    
    def __pow__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(data=other)
        requires_grad = self.requires_grad or other.requires_grad
        result = np.power(self.data, other.data)
        new_tensor = Tensor(data=result, requires_grad=requires_grad)
        if requires_grad:
            next_functions = ((Tensor.get_backward_node(self),0), (Tensor.get_backward_node(other),0))
            new_tensor.grad_fn = OpPow(next_functions=next_functions)
            new_tensor.grad_fn.saved_tensors = (self, other)
        return new_tensor

    """Matrix Operations"""
    def matmul(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(data=other)
        requies_grad = self.requires_grad or other.requires_grad
        result = self.data@other.data
        new_tensor = Tensor(data=result, requires_grad=requies_grad)
        if requies_grad:
            next_functions = ((Tensor.get_backward_node(self), 0), (Tensor.get_backward_node(other), 0))
            new_tensor.grad_fn = OpMatmul(next_functions=next_functions)
            new_tensor.grad_fn.saved_tensors = (self, other)
        return new_tensor

    """Other functionalities"""
    #Double check this method (!!!Causing dtype error)
    def mean(self):
        requires_grad = self.requires_grad
        result = np.mean(self.data)
        new_tensor = Tensor(data=result, requires_grad=requires_grad)
        if requires_grad:
            next_functions = ((Tensor.get_backward_node(self), 0),)
            new_tensor.grad_fn = OpMean(next_functions=next_functions)
            new_tensor.grad_fn.saved_tensors = (self,)
        return new_tensor
    
    def exp(self, other):
        pass

    """For printing the output"""
    def __str__(self):
        return str(self.data)
    
    def __len__(self):
        if self.data is None:
            raise TypeError("len() does not work on type None")
        return self.data.shape[0]
    
    #Build the topological sorted list of nodes which is used for backprop
    def topo_sort(self):
        #find the # of tensors in the chain (DAG)
        topo_list = []
        visited = set()
        def num_nodes(v):
            if v is None or v in visited:
                return
            visited.add(v)
            for parent in v.next_functions:
                if parent is not None:
                    print(f"Parent: {parent}")
                    parent_node, _ = parent
                    num_nodes(parent_node)
            topo_list.append(v)
        num_nodes(self.grad_fn)
        return reversed(topo_list)
    
    def backward(self, grad=None):
        print("Backward Called")
        if self.requires_grad == False:
            return None #For non-grad tracking tensor
        if grad is None:
            #Check scalar
            if self.data.ndim == 0:
                grad = np.array(1.0)
            else:
                grad = np.ones_like(self.data)
        else:
            grad = np.asarray(grad)
        #Topological sort comes here?
        #Topo list is an iterator object
        topo_list = list(self.topo_sort()) #Empty list
        topo_dict = {node: 0.0 for node in topo_list}
        topo_dict[self.grad_fn] = grad
        for node in topo_list:
            print(f"Current function: {node}")
            print(f"Next function: {node.next_functions}")
            print(f"Node: {node} | Grad: {topo_dict[node]}")
            #Here output_grad is .next_function but takes the grad of one layer above which is topo_dict[node]
            output_grads = node.backward(topo_dict[node]) #Output grads could be tuple

            #Check this one later
            # if not isinstance(output_grads, (tuple, list)):
            #     output_grads = (output_grads, )

            for (next_func, _), out_grad in zip(node.next_functions, output_grads):
                if next_func is not None:
                    topo_dict[next_func] += out_grad
            """Grad accumulation occurs here"""
            """Operation nodes other than accumulategrad should just calculate the grad and return it"""

    """For Tracing the Graph"""
    def trace(self, visited=None):
        if visited is None:
            visited = set()
        if self in visited:
            return visited
        visited.add(self)
        print(f"Tensor Node: {id(self)} | Requires Grad: {self.requires_grad} | Operation: {self.grad_fn} | Leaf Node: {self.is_leaf}")
        #Recursively visit the root
        if self.grad_fn is not None:
            for parent in self.grad_fn.saved_tensors:
                if parent is not None:
                    parent.trace(visited)
        return visited

def main():
    
    """Example script"""
    # mat1 = np.random.random(size=(2,2))
    # mat2 = np.random.random(size=(2,3))
    # mat3 = np.random.random(size=(3,2))
    # tens_a = Tensor(data=mat1, requires_grad=True)
    # tens_b = Tensor(data=mat2, requires_grad=True)
    # tens_c = Tensor(data=mat3, requires_grad=True)
    # a = tens_a.matmul(tens_b)
    # b = tens_c.matmul(a)
    # b.backward()
    # b.trace()
    # print(tens_a.grad)
    # print(tens_b.grad)

if __name__ == '__main__':
    main()
    



