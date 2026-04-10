# imports
import numpy as np

# ---

def scaleData(y_in, M_in, *args):
    """
    Scale data by maximum value of y. Default: y and M.
    
    Also takes voluntary args which are scaled as well. 
    """
    
    scalingFactor = np.max(y_in)
    
    y = y_in / scalingFactor
    M = M_in / scalingFactor
    
    # Scale other passed args
    args = list(args)
    for i in range(len(args)):
        args[i] = args[i] / scalingFactor
    
    return y, M, *args

def get_scalingFactor(y_in):
    """
    Scale data by maximum value of y. Default: y and M.
    
    Also takes voluntary args which are scaled as well. 
    """
    
    scalingFactor = np.max(y_in)
    
    return scalingFactor

# ---

def scalarRescaleDataGibbs(y_in, M_in, *args):
    """
    Scale data in such a way, that np.dot(col, col) is 1. Default: y and M.
    
    Also takes voluntary args which are scaled as well. 
    """
    
    scalingFactor = 0
    
    for col in range(M_in.shape[1]):
        dotProduct = np.dot(M_in[:,col],M_in[:,col])
        if scalingFactor < dotProduct:
            scalingFactor = dotProduct
    
    if scalingFactor == 0:
        raise ValueError("M_in passed was full of 0s")
    
    y = y_in / scalingFactor
    M = M_in / scalingFactor
    
    # Scale other passed args
    args = list(args)
    for i in range(len(args)):
        args[i] = args[i] / scalingFactor
    
    return y, M, *args


def get_Gibbs_scalingFactor(y_in, M_in):
    """
    Scale data in such a way, that np.dot(col, col) is 1. Default: y and M.
    
    Also takes voluntary args which are scaled as well. 
    """
    
    scalingFactor = 0
    
    for col in range(M_in.shape[1]):
        dotProduct = np.dot(M_in[:,col],M_in[:,col])
        if scalingFactor < dotProduct:
            scalingFactor = dotProduct
    
    if scalingFactor == 0:
        raise ValueError("M_in passed was full of 0s")
    
    return scalingFactor
