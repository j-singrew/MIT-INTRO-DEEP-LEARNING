import torch

#filter 
#torch.nn.Conv2d
#RelU - Non linerity 
#torch.nn.ReLU
#Pool
#torch.nn.MaxPool12d


def generate_model():
    model = torch.nn.Sequential([

        torch.nn.Conv2d(in_channels=3,out_channels=32,filter_size=3),
        torch.nn.ReLU(),
        torch.nn.MaxPool2d(kernel_size=2,stride=2),

        torch.nn.Conv2d(in_channels=32,out_channels=64,filter_size=3),
        torch.nn.ReLU(),
        torch.nn.MaxPool2d(kernel_size=2,stride=2),

        torch.nn.Flatten(),
        torch.nn.Linear(64*6*6,1024),
        torch.nn.ReLU(),
        torch.nn.Linear(1024,10),
    ])
    return model