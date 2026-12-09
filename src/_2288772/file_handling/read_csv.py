# imrporting csv file and guagin size
import pandas as pd
import numpy as np

#reading csv file

churn_data = pd.read_csv("data\\raw\\WA_Fn-UseC_-Telco-Customer-Churn.csv")
print(churn_data.shape)
print(churn_data.head) #display data head
