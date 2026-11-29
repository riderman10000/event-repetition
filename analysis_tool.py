import numpy as np 

# Mean absolute error, an average absolute error
def MAE(pred_count,real_count):
    return np.mean(np.abs(real_count - pred_count)/real_count)
# OffBy-One (OBO) count error.
def OBO(pred_count,real_count):
    # Predictive value and real value error
    temp = np.abs(real_count-pred_count)
    # The proportion of the prediction value of the error is less than the same
    return temp[temp<=1].shape[0]/temp.shape[0]