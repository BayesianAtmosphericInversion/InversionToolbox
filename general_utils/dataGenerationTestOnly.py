# imports
import numpy as np

# ---

def generate_xTrue(rng, shapeM, positive):
    # TODO comment
    V = np.eye(shapeM[1]) * 1e-1
    xTrue = rng.multivariate_normal([10 for _ in range(shapeM[1])], np.linalg.inv(V))
    if positive:
        xTrue[xTrue < 0] = 0 
    return xTrue, rng


def generate_M(rng, shapeM):
    # TODO comment
    M = 10 * rng.random(shapeM)
    
    return M, rng

def generate_y(rng, xTrue, M, noiseVar):
    # TODO comment
    yTrue = M @ xTrue
    
    if noiseVar == 0:
        return yTrue, rng
    
    output_y = (yTrue + rng.normal(loc=0, scale=np.sqrt(noiseVar), size=yTrue.shape[0]).reshape(-1))
    return output_y, rng


def generateData(shapeM = (200,36), seed=5641891, noiseVar = 0, positive=True):
    # TODO comment
    # init RNG with given seed
    rng = np.random.default_rng(seed=seed)
    
    # generate xTrue
    xTrue, rng = generate_xTrue(rng, shapeM, positive)
    
    # generate M
    M, rng = generate_M(rng, shapeM)
    
    # generate y
    y, rng = generate_y(rng, xTrue, M, noiseVar)
    
    # return
    return y, M, xTrue


def generate_M_bias(rng, shapeM):
    M = 10 * rng.random(shapeM)
    M1 = 10 * rng.random(shapeM)
    M2 = 10 * rng.random(shapeM)
    M3 = 10 * rng.random(shapeM)
    
    return M, M1, M2, M3, rng


def generateData_bias(H1, H2, H3, shapeM = (200,36), seed=5641891, noiseVar = 0, positive=True):
    # TODO comment
    # init RNG with given seed
    rng = np.random.default_rng(seed=seed)
    
    # generate xTrue
    xTrue, rng = generate_xTrue(rng, shapeM, positive)
    
    # generate M
    M, M1, M2, M3, rng = generate_M_bias(rng, shapeM)
    
    # generate y
    y, rng = generate_y(rng, xTrue, M+H1@M1+H2@M2+H3@M3, noiseVar)
    
    # return
    return y, M, M1, M2, M3, xTrue
