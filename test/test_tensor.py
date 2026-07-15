import autograd as ad
import numpy as np

"""Example script"""
mat1 = np.random.random(size=(2,2))
mat2 = np.random.random(size=(2,3))
mat3 = np.random.random(size=(3,2))
tens_a = ad.Tensor(data=mat1, requires_grad=True)
tens_b = ad.Tensor(data=mat2, requires_grad=True)
tens_c = ad.Tensor(data=mat3, requires_grad=True)
a = tens_a.matmul(tens_b)
b = tens_c.matmul(a)
b.backward()
b.trace()
print(tens_a.grad)
print(tens_b.grad)