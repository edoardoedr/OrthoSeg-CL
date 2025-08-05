import torch
from tqdm.auto import tqdm
from torch.nn.utils.convert_parameters import _check_param_device, vector_to_parameters
import torch.nn as nn
from collections import defaultdict


def describe_model(model) :
    n_layers = len(list(model.named_parameters()))
    for idx, (name, param) in enumerate(model.named_parameters()) :
        print(n_layers - idx - 1, name, param.size())
    return n_layers


def get_model_parameters(model, start : int, end : int):
    n_layers = len(list(model.named_parameters()))
    #print("il numero di parametri nel modello sono", n_layers)
    return {name : param for idx, (name, param) in enumerate(model.named_parameters())
            if start <= n_layers - idx - 1 < end }

def get_model_n_layers(model, start : int, end : int) :
    params_dict = get_model_parameters(model, start, end)
    return len(list(params_dict.items()))

def orthonormalize(vectors, normalize=True, start_idx=0):
    assert (vectors.size(1) <= vectors.size(0)), 'number of vectors must be smaller or equal to the dimension'
    # TODO : Check if start_idx is correct :)
    # orthonormalized_vectors = torch.zeros_like(vectors)
    if normalize:
        vectors[:, 0] = vectors[:, 0] / torch.norm(vectors[:, 0], p=2)
    else:
        vectors[:, 0] = vectors[:, 0]

    if start_idx == 0 :
        start_idx = 1
    for i in tqdm(range(start_idx, vectors.size(1)), desc="orthonormalizing ..."):
        vector = vectors[:, i]
        V = vectors[:, :i]
        PV_vector = torch.mv(V, torch.mv(V.t(), vector))
        if normalize:
            vectors[:, i] = (vector - PV_vector) / torch.norm(vector - PV_vector, p=2)
        else:
            vectors[:, i] = (vector - PV_vector)

    return vectors

def project_vec(vec, proj_basis):
    if proj_basis.shape[1] > 0:  # param x basis_size
        dots = torch.matmul(vec, proj_basis)  # basis_size
        #print("dots ha dimensione ", dots.size())
        # out = torch.matmul(proj_basis, dots)
        # TODO : Check !!!!
        out = torch.matmul(proj_basis, dots.T)
        #print("out ha dimensione ", out.size())
        return out
    else:
        return torch.zeros_like(vec)


def parameters_to_grad_vector(parameters):
    # Flag for the device where the parameter is located
    param_device = None

    vec = []
    for param in parameters.values():
        # Ensure the parameters are located in the same device
        #param_device = _check_param_device(param, param_device)
        #print(param.device)

        vec.append(param.grad.view(-1))

    return torch.cat(vec)

def parameters_to_vector(parameters):
    # Flag for the device where the parameter is located
    param_device = None

    vec = []
    for param in parameters.values():
        # Ensure the parameters are located in the same device
        #param_device = _check_param_device(param, param_device)
        #print(param.device)

        vec.append(param.data.view(-1))

    return torch.cat(vec)


def grad_vector_to_parameters(vec, parameters):
    # Ensure vec of type Tensor
    if not isinstance(vec, torch.Tensor):
        raise TypeError('expected torch.Tensor, but got: {}'
                        .format(torch.typename(vec)))
    # Flag for the device where the parameter is located
    param_device = None

    # Pointer for slicing the vector for each parameter
    pointer = 0
    for param in parameters.values():
        # Ensure the parameters are located in the same device
        #param_device = _check_param_device(param, param_device)

        # The length of the parameter
        num_param = param.numel()
        # Slice the vector, reshape it, and replace the old data of the parameter
        # param.data = vec[pointer:pointer + num_param].view_as(param).data
        param.grad = vec[pointer:pointer + num_param].view_as(param).clone()

        # Increment the pointer
        pointer += num_param

def vector_to_parameters(vec, parameters):
    # Ensure vec of type Tensor
    if not isinstance(vec, torch.Tensor):
        raise TypeError('expected torch.Tensor, but got: {}'
                        .format(torch.typename(vec)))
    # Flag for the device where the parameter is located
    param_device = None

    # Pointer for slicing the vector for each parameter
    pointer = 0
    for param in parameters.values():
        # Ensure the parameters are located in the same device
        #param_device = _check_param_device(param, param_device)

        # The length of the parameter
        num_param = param.numel()
        # Slice the vector, reshape it, and replace the old data of the parameter
        # param.data = vec[pointer:pointer + num_param].view_as(param).data
        param.data = vec[pointer:pointer + num_param].view_as(param).clone()

        # Increment the pointer
        pointer += num_param

def count_parameter(model, start : int, end : int):
    model_param = get_model_parameters(model, start, end)
    return sum(p.numel() for p in model_param.values())


def get_n_trainable(model):
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return n_trainable