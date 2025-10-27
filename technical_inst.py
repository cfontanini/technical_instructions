import numpy as np
import jax
import jax.numpy as jnp

# Defining X,Y
N, M = 5, 7
X_np = np.random.randn(N, 3)   
Y_np = np.random.randn(M, 3) 

#Converting X, Y

# Defining the nested for loop function
def pairwise_dists_np(X_np, Y_np):
    # X: shape (N, 3), Y: shape (M, 3)
    N, M = X_np.shape[0], Y_np.shape[0]
    D = np.empty((N, M))
    for i in range(N):
        for j in range(M):
            diff = X_np[i] - Y_np[j]
            D[i, j] = np.sqrt((diff * diff).sum())
    return D
 
# Calling the Function 
D = pairwise_dists_np(X_np, Y_np)  
print(D) 

X = jnp.asarray(X_np)
Y = jnp.asarray(Y_np)

def dist_xy(x, y):
    return jnp.linalg.norm(x - y)

# Map one x over all rows of Y -> (M,)
dist_xY = jax.vmap(dist_xy, in_axes=(None, 0))
# Map all rows of X over Y -> (N, M)
pairwise_dists_vmap = jax.vmap(dist_xY, in_axes=(0, None))

D_vmap = pairwise_dists_vmap(X, Y)
print(D_vmap)