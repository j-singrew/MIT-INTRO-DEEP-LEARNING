import torch

x = torch.tensor(3.0,requires_grad=True)
y = x ** 2

y.backward()

dy_dx = x.grad
print("dy_dx of y=x^2 at x=3.0 is: ", dy_dx)
assert dy_dx == 6.0