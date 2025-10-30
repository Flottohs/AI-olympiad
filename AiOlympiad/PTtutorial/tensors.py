import torch
import numpy as np



#Tensors can be created directly from data. The data type is automatically inferred.



data = [[1, 2],[3, 4]]
x_data = torch.tensor(data)

#Tensors can be created from a NumPy array


np_array = np.array(data)
x_np = torch.from_numpy(np_array)


x_ones = torch.ones_like(x_data) # retains the properties of x_data
print(f"Ones Tensor: \n {x_ones} \n")

x_rand = torch.rand_like(x_data, dtype=torch.float) # overrides the datatype of x_data
print(f"Random Tensor: \n {x_rand} \n")


#Attributes of a Tensor
#Tensor attributes describe their shape, datatype, and the device on which they are stored.

tensor = torch.rand(3,4)

print(f"Shape of tensor: {tensor.shape}")
print(f"Datatype of tensor: {tensor.dtype}")
print(f"Device tensor is stored on: {tensor.device}")



#Operations on Tensors
#Over 1200 tensor operations, including arithmetic, linear algebra, matrix manipulation (transposing, indexing, slicing), sampling and more are comprehensively described here.

#Each of these operations can be run on the CPU and Accelerator such as CUDA, MPS, MTIA, or XPU. If you’re using Colab, allocate an accelerator by going to Runtime > Change runtime type > GPU.

#By default, tensors are created on the CPU. We need to explicitly move tensors to the accelerator using .to method (after checking for accelerator availability). Keep in mind that copying large tensors across devices can be expensive in terms of time and memory!

# We move our tensor to the current accelerator if available
if torch.accelerator.is_available():
    tensor = tensor.to(torch.accelerator.current_accelerator())
    
    


tensor = torch.ones(4, 4)
print(f"First row: {tensor[0]}")
print(f"First column: {tensor[0:, 0]}")# takes all rows from 0: , and takes the 0 column
print(f"Last column: {tensor[..., -1]}")# ... means all preceding dimensions, here it means all rows, and -1 means last column
tensor[0:,1] = 0. # sets all rows from 0: in column 1 to 0
print(tensor)



t1 = torch.cat([tensor, tensor, tensor], dim=0) # concatenates 3 tensors along dimension 1 (co lumns), if you replace dim=1 with dim=0 it will concatenate along rows
print(t1)



# This computes the matrix multiplication between two tensors. y1, y2, y3 will have the same value
# ``tensor.T`` returns the transpose of a tensor
y1 = tensor @ tensor.T# matrix multiplication
y2 = tensor.matmul(tensor.T)# another way to do matrix multiplication

y3 = torch.rand_like(y1)#random tensor with same shape as y1
torch.matmul(tensor, tensor.T, out=y3)# matrix multiplication with output tensor specified,y3 is overwritten with the result, good to predifine output tensor to save memory, and have correct shape


# This computes the element-wise product. z1, z2, z3 will have the same value
z1 = tensor * tensor #element wise multiplication

z2 = tensor.mul(tensor)# another way to do element wise multiplication

z3 = torch.rand_like(tensor)
torch.mul(tensor, tensor, out=z3)




# Single-element tensors If you have a one-element tensor, for example by aggregating all values of a tensor into one value, you can convert it to a Python numerical value using item():

agg = tensor.sum()# sum of all elements in tensor
agg_item = agg.item()# get the python number from the single-element tensor
print(agg_item, type(agg_item))# prints 30 <class 'int'>


print(f"{tensor} \n")
tensor.add_(5)
print(tensor)# adds 5 to each element of tensor, the _ means that the operation is done in place, modifying the original tensor


#Bridge with NumPy#
#Tensors on the CPU and NumPy arrays can share their underlying memory locations, and changing one will change the other.

#Tensor to NumPy array
t = torch.ones(5)
print(f"t: {t}")
n = t.numpy()
print(f"n: {n}")

t.add_(1)
print(f"t: {t}")
print(f"n: {n}")


#NumPy array to Tensor
n = np.ones(5)
t = torch.from_numpy(n)
print(f"n: {n}")
print(f"t: {t}")


np.add(n, 1, out=n)
print(f"n: {n}")
print(f"t: {t}")