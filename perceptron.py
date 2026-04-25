import torch 

class  OurDenseLayer(torch.nn.Module):

    def __init__(self,num_inputs,num_outputs):

        super(OurDenseLayer,self).__init__()

        self.W = torch.nn.Parameter(torch.randn(num_inputs,num_outputs))
        self.b = torch.nn.Parameter(torch.randn(num_outputs))

    
    def forward(self,x):

        z = torch.matmul(x,self.W) + self.b 

        y = torch.sigmoid(z)

        return y
    
num_inputs = 2
num_outputs= 3

layer = OurDenseLayer(num_inputs,num_outputs)

x_input = torch.tensor([[1,5.]])

y = layer(x_input)


print(f"input shape: {x_input.shape}")
print(f"output shape: {y.shape}")
print(f"output result: {y}")