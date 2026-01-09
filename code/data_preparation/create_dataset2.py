
import torch
import torch.nn.functional as F

dataset = torch.load('/root/data/simple_data.pt', weights_only=False, mmap = True)
new_path = '/root/data/simple_data2.pt'
data = dataset["data"]
subjects = dataset["subjects"]
tasks = dataset["tasks"]
runs = dataset["runs"]
labels = dataset["labels"]

fs_old = 256
fs_new = 128

num_samples_new = int(data.shape[2] * fs_new / fs_old)

data = F.interpolate(data, size=num_samples_new, mode='linear', align_corners=False)


subset_ch = [3, 5, 4, 4, 14, 19, 22, 22, 23, 14, 20, 21, 14, 1, 17, 6, 24, 10, 27, 11, 28, 12]
#FP1, F3, F7, FC3, C3, C5, P3, P7, P9, PO7, PO3, O1, Oz, Pz, CPz, FP2, Fz, F4, F8, FC4, FCz, Cz, C4, C6, P4, P8, P10, PO8, PO4, O2
data = data[:, subset_ch, :]
print(data.shape)

####################################
#dev_splits = [4, 7, 27, 33]
#test_splits = [5, 14, 15, 20, 22, 23, 26, 29]
#train_splits = [1, 2, 3, 6, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 21, 24, 25, 28, 30, 31, 32, 34, 35, 36, 37, 38, 39, 40]
# 
# (FP1, F3, F7,


test_subjects = torch.tensor([4, 7, 27, 33, 5, 14, 15, 20, 22, 23, 26, 29])

mask_test = torch.isin(subjects, test_subjects)

data_test = data[mask_test]
subjects_test = subjects[mask_test]
tasks_test = tasks[mask_test]
runs_test = runs[mask_test]

data_train = data[~mask_test]
subjects_train = subjects[~mask_test]
tasks_train = tasks[~mask_test]
runs_train = runs[~mask_test]

print("Train shape:", data_train.shape)
print("Test shape:", data_test.shape)

torch.save(dict(data=data_test, 
                subjects=subjects_test, 
                tasks=tasks_test, 
                runs=runs_test, 
                labels=labels), 'ERPCORE/test_data.pt')

torch.save(dict(data=data_train, 
                subjects=subjects_train, 
                tasks=tasks_train, 
                runs=runs_train, 
                labels=labels), 'ERPCORE/train_data_1.pt')