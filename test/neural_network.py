import autograd as ad
import numpy as np

class Linear():
    def __init__(self, input_dim, hidden_dim, output_dim):
        #Initializing the network
        self.layer_1 = ad.Tensor(data=np.random.random(size=(hidden_dim,input_dim)),
                              requires_grad=True)
        self.bias_1 = ad.Tensor(data=np.random.random(size=(hidden_dim,1)),
                             requires_grad=True)

        self.layer_2 = ad.Tensor(data=np.random.random(size=(hidden_dim, hidden_dim)),
                              requires_grad=True)
        self.layer_3 = ad.Tensor(data=np.random.random(size=(output_dim, hidden_dim)),
                              requires_grad=True)

    def forward(self, x):
        x = self.layer_1.matmul(x) + self.bias_1
        x = self.layer_2.matmul(x)
        x = self.layer_3.matmul(x)
        return x
    
    def __call__(self, x):
        return self.forward(x=x)
        
"""Example of a simple neural network (linear layers)"""
def main():
    #Test input
    input = ad.Tensor(data=[[1],[1]])
    print(input.shape)
    model = Linear(input_dim=2, hidden_dim=8, output_dim=2)
    pred = model(x=input)
    loss = (1-pred)
    loss.mean().backward()
    print(loss)

if __name__ == "__main__":
    main()
        