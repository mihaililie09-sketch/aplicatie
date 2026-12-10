import numpy as np, dataset_crst as dc
m = dc.GridModel(dc.Cfg())
print(m.forward(np.empty((0, 4))).shape)