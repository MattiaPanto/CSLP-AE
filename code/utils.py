from collections import defaultdict
import numpy as np
from torch.utils.data import IterableDataset
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, train_test_split
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
import xgboost as xgb
from sklearn.metrics import cohen_kappa_score, confusion_matrix, accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.manifold import TSNE
import seaborn as sns
import random
from tqdm import tqdm
from collections import Counter, defaultdict
import pandas as pd
import os
from collections import OrderedDict
import gc
import mne



def augment_data(
    data,
    subjects,
    tasks,
    runs,
    sigma,
    scale_range=(0.9, 1.1),
    set_max = None
):

    augmented_data_list = [data]
    augmented_subjects_list = [subjects]
    augmented_tasks_list = [tasks]
    augmented_runs_list = [runs]

    device = data.device
    unique_subjects = subjects.unique()

    for subj in unique_subjects:
        subj_mask = subjects == subj
        subj_data = data[subj_mask]
        subj_tasks = tasks[subj_mask]
        subj_runs = runs[subj_mask]

        unique_classes = subj_tasks.unique()
        counts = {int(cls.item()): int((subj_tasks == cls).sum().item()) for cls in unique_classes}
        max_count = set_max if set_max is not None else max(counts.values())

        for cls, count in counts.items():
            if count < max_count:
                n_to_add = max_count - count

                class_mask = subj_tasks == cls
                class_data = subj_data[class_mask]
                class_runs = subj_runs[class_mask]

                idx = torch.randint(0, len(class_data), (n_to_add,), device=device)
                samples = class_data[idx]
                sampled_runs = class_runs[idx]

                noise = torch.randn_like(samples, device=device) * sigma
                samples = samples + noise

                scale_shape = (n_to_add,) + (1,) * (samples.dim() - 1)
                scale_factors = torch.empty(scale_shape, device=device).uniform_(*scale_range)
                samples = samples * scale_factors

                new_subjects = torch.full((n_to_add,), subj, dtype=subjects.dtype, device=device)
                new_tasks = torch.full((n_to_add,), cls, dtype=tasks.dtype, device=device)
                new_runs = sampled_runs  

                augmented_data_list.append(samples)
                augmented_subjects_list.append(new_subjects)
                augmented_tasks_list.append(new_tasks)
                augmented_runs_list.append(new_runs)

    augmented_data = torch.cat(augmented_data_list, dim=0)
    augmented_subjects = torch.cat(augmented_subjects_list, dim=0)
    augmented_tasks = torch.cat(augmented_tasks_list, dim=0)
    augmented_runs = torch.cat(augmented_runs_list, dim=0)

    return augmented_data, augmented_subjects, augmented_tasks, augmented_runs

def circular_augmentation(data: torch.Tensor, D: int, k: int) -> torch.Tensor:
    N, C, T = data.shape

    augmented_list = []

    for i in range(1, k + 1):
        shift = (i * D) % T
        translated = torch.cat((data[:, :, shift:], data[:, :, :shift]), dim=2)
        augmented_list.append(translated)

    augmented_data = torch.cat(augmented_list, dim=0)

    return augmented_data

def get_model_norms(model):

    weights_norm = 0.0
    for p in model.parameters():
        if p.requires_grad:
            weights_norm += p.data.norm(2).item() ** 2
    weights_norm = weights_norm ** 0.5


    grads_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            grads_norm += p.grad.data.norm(2).item() ** 2
    grads_norm = grads_norm ** 0.5

    return weights_norm, grads_norm

def total_dateset_size(chunk_paths):
    total_size = 0
    for chunk_path in chunk_paths:
        if os.path.exists(chunk_path):
            data = torch.load(chunk_path, weights_only=False, mmap=True)
            total_size += len(data["subjects"])
    return total_size

def get_new_loader(chunk_index, chunk_paths, time_resolution, channels = None, multi_view = 1):
    train_data = torch.load(chunk_paths[chunk_index], weights_only=False)
    if channels is not None:
        train_data['data'] = train_data['data'][:, channels, :]
    train_subjects = train_data["subjects"].unique().tolist()

    loader = CustomLoader(
        train_data,
        split_subjects=train_subjects,
        split='train',
        location=None,
        last_sample=time_resolution,
        multi_view=multi_view
    )
    del train_data

    return loader

def do_tsne(latents):
    tsne_ = TSNE(n_components=2, perplexity=30, n_jobs=-1, random_state=1968125571)
    tsne_latents = tsne_.fit_transform(latents)
    return tsne_latents, tsne_latents

def split_do_tsne(subject_latents, task_latents):
    return do_tsne(subject_latents)[0], do_tsne(task_latents)[0]


def plot_latents(fig, ax, latents, loader, task_to_label, which='subject', size=1, cmap=None):
    which_values = None
    which_values = loader.tasks if which == 'task' else loader.subjects
    which_uniques = loader.unique_tasks if which == 'task' else loader.unique_subjects
    if cmap is None:
        cmap = 'tab20' if which == 'task' else 'nipy_spectral'
    color_palette = sns.color_palette(cmap, len(which_uniques))
    idx_trans = {idx: i for i, idx in enumerate(which_uniques)}
    cluster_colors = [color_palette[x] for x in np.vectorize(idx_trans.get)(which_values)]
    cluster_colors = np.array(cluster_colors)
    for i in which_uniques:
        x, y = latents[which_values == i, 0], latents[which_values == i, 1]
        c = cluster_colors[which_values == i]
        ax.scatter(x, y, color=c[0], s=size if loader.split == 'train' else 2*size, label=f"{task_to_label[i]}" if which == 'task' else f"S{i}", alpha=0.5 if loader.split == 'train' else 1.0)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend().remove()


def plot_reconstructions(fig, axs, x, x_hat, n_samples=3, n_channels=3):
    axs = np.array(axs)
    rows, cols = n_channels, n_samples
    axs = axs.reshape(rows, cols)

    n_samples = min(n_samples, x.shape[0])
    n_channels = min(n_channels, x.shape[1])

    max_abs = 0.0
    for i in range(n_samples):
        for j in range(n_channels):
            sig1 = x[i, j].cpu().detach().numpy()
            sig2 = x_hat[i, j].cpu().detach().numpy()
            m = np.max(np.abs([sig1, sig2]))
            if m > max_abs:
                max_abs = m
    ylim = (-max_abs * 1.05, max_abs * 1.05)

    for i in range(n_samples):
        for j in range(n_channels):
            ax = axs[j, i]
            sig1 = x[i, j].cpu().detach().numpy()
            sig2 = x_hat[i, j].cpu().detach().numpy()
            ax.plot(sig1, label="x")
            ax.plot(sig2, label="x_hat")
            ax.set_title(f"Sample {i}, Channel {j}")
            ax.set_ylim(ylim)
            ax.grid(True)

    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    fig.tight_layout()

@torch.inference_mode(True)
def get_split_latents(model, loader, dataloader):
    model.eval()
    subject_latents = []
    task_latents = []
    subjects = []
    tasks = []
    runs = []
    losses = defaultdict(list)
    
    for idxs, xs, xfreqs, ss, ts, rs in dataloader:
        xs = xs.cuda()
        ss = ss.cuda()
        ts = ts.cuda()
        x_dict = {'x': xs, 'S': ss, 'T': ts}
        
        if not torch.isnan(xfreqs).any():
            x_dict['xfreq'] = xfreqs.cuda()
        
        x_dict, loss_dict, _ = model.losses(x_dict, model.used_losses, loader=loader)
        for l_name, l_val in loss_dict.items():
            losses[l_name].append(l_val)
        x_dict = model.get_s_t(x_dict)
        subject_latents.append(x_dict['s'])
        task_latents.append(x_dict['t'])
        subjects.extend(ss.tolist())
        tasks.extend(ts.tolist())
        runs.extend(rs.tolist())
    subject_latents = torch.cat(subject_latents, dim=0).cpu().numpy()
    task_latents = torch.cat(task_latents, dim=0).cpu().numpy()
    subjects = np.array(subjects)
    tasks = np.array(tasks)
    runs = np.array(runs)
    for l_name, l_val in losses.items():
        losses[l_name] = torch.stack([l.mean() for l in l_val], dim=0).mean().item()
    return subject_latents, task_latents, subjects, tasks, runs, losses


def fit_etc_fn(X, y):
    #max_depth = 60
    clf = ExtraTreesClassifier(n_estimators=200, max_features=60, max_depth=4, min_samples_split=2, bootstrap=False, class_weight="balanced", n_jobs=-1, random_state=1968125571)
    #clf = ExtraTreesClassifier(n_estimators=250, max_depth=20, min_samples_split=150, bootstrap=False, class_weight="balanced", n_jobs=-1, random_state=1968125571)
    clf.fit(X, y)
    return clf

def fit_knn_fn(X, y):
    clf = KNeighborsClassifier(n_neighbors=15, n_jobs=-1, metric='cosine')
    clf.fit(X, y)
    return clf


class XGBWrapper:
    
    def __init__(self, xgb_object):
        self.xgb_object = xgb_object
    
    def fit(self, X, y, eval_set = None):
        self.translation_dict = {l: i for i, l in enumerate(np.unique(y))}
        self.retranslation_dict = {i: l for i, l in enumerate(np.unique(y))}
        y = np.vectorize(self.translation_dict.get)(y)
        class_counts = Counter(y)
        class_weights = {i: min(class_counts.values()) / class_counts[i] for i in class_counts.keys()}
        class_weights_arr = np.vectorize(class_weights.get)(y)

        if eval_set is not None:
            self.xgb_object.fit(X, y, sample_weight=class_weights_arr, 
                                eval_set=eval_set, verbose=False)
        else:
            self.xgb_object.fit(X, y, sample_weight=class_weights_arr)
    
    def predict(self, X):
        y_pred = self.xgb_object.predict(X)
        y_pred = np.vectorize(self.retranslation_dict.get)(y_pred)
        return y_pred
    
    def score(self, X, y):
        y = np.vectorize(self.translation_dict.get)(y)
        score = self.xgb_object.score(X, y)
        return score


def fit_clf_fn(X, y, eval_set=None):

    num_class = len(np.unique(y))

    n_estimators = 300 #300
    lr = 0.05 #0.3
    max_depth=4
    subsample = 0.9
    colsample_bytree = 0.9

    early_s = 20 if eval_set is not None else None
    if num_class == 2:
        clf = XGBWrapper(xgb.XGBClassifier(n_estimators=n_estimators, max_bin=100, learning_rate=lr,  max_depth = max_depth, grow_policy='depthwise', subsample = subsample, colsample_bytree = colsample_bytree,
                                           objective='binary:logistic', tree_method='gpu_hist', n_jobs=-1, early_stopping_rounds=early_s))
    else:
        clf = XGBWrapper(xgb.XGBClassifier(n_estimators=n_estimators, max_bin=100, learning_rate=lr, max_depth = max_depth, grow_policy='depthwise', subsample = subsample, colsample_bytree = colsample_bytree,
                                           objective='multi:softmax', tree_method='gpu_hist', n_jobs=-1, early_stopping_rounds=early_s))
    if eval_set is not None:
        clf.fit(
            X, y,
            eval_set=eval_set
        )
    else:
        clf.fit(X, y)
    return clf

def balanced_sample(which, sampling_method='under'):
    # Creates a balanced sample by either undersampling or oversampling classes.

    #Prepare for undersampling
    which_idxs = defaultdict(list)
    for i, t in enumerate(which):
        which_idxs[t].append(i)
    count_fn = min if sampling_method == 'under' else max
    count = count_fn([len(idxs) for idxs in which_idxs.values()])
    #Create flat index for #count samples from each task
    flat_idxs = []
    for t, idxs in which_idxs.items():
        #random sample #count samples from task t
        flat_idxs.extend(np.random.choice(idxs, size=count, replace=not sampling_method.lower().startswith('u')))
    return flat_idxs

def extract_block_diag(a, n, k=0):
    #credit: pv. from https://stackoverflow.com/a/10862636 12/04/2023
    a = np.asarray(a)
    if a.ndim != 2:
        raise ValueError("Only 2-D arrays handled")
    if not (n > 0):
        raise ValueError("Must have n >= 0")

    if k > 0:
        a = a[:,n*k:] 
    else:
        a = a[-n*k:]

    n_blocks = min(a.shape[0]//n, a.shape[1]//n)

    new_shape = (n_blocks, n, n)
    new_strides = (n*a.strides[0] + n*a.strides[1],
                   a.strides[0], a.strides[1])

    return np.lib.stride_tricks.as_strided(a, new_shape, new_strides)

def get_results(subject_latents, task_latents, subjects, tasks, split='test', clf='XGB', fit_clf=fit_clf_fn, sampling_method='under', off_class_accuracy=False):
    test_results = {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=1968125571)
    subject_splits = cv.split(subject_latents, subjects)
    task_splits = cv.split(task_latents, tasks)
    
    subject_scores = []
    task_scores = []
    
    subject_cms = []
    task_cms = []
    
    task_on_subject_scores = []
    subject_on_task_scores = []

    task_on_subject_kvals = []
    subject_on_task_kvals = []
    
    subject_metrics = defaultdict(list)
    
    task_metrics = defaultdict(list)
    
    for i, (train_idx, test_idx) in enumerate(tqdm(subject_splits)):
        #Get the training and testing data
        X_train, X_test = subject_latents[train_idx], subject_latents[test_idx]
        subjects_train, subjects_test = subjects[train_idx], subjects[test_idx]
        tasks_train, tasks_test = tasks[train_idx], tasks[test_idx]

        flat_idxs = balanced_sample(subjects_train, sampling_method=sampling_method)
        X_train = X_train[flat_idxs]
        subjects_train = subjects_train[flat_idxs]
        tasks_train = tasks_train[flat_idxs]
        
        clf_subject = fit_clf(X_train, subjects_train)
        subject_scores.append(clf_subject.score(X_test, subjects_test))       
        
        subject_cm = confusion_matrix(subjects_test, clf_subject.predict(X_test))
        subject_cms.append(subject_cm)     

        y_true = subjects_test
        y_pred = clf_subject.predict(X_test)
        
        subject_metrics['accuracy'].append(accuracy_score(y_true, y_pred))
        subject_metrics['precision'].append(precision_score(y_true, y_pred, average='weighted'))
        subject_metrics['recall'].append(recall_score(y_true, y_pred, average='weighted'))
        subject_metrics['f1'].append(f1_score(y_true, y_pred, average='weighted'))
        subject_metrics['balanced_accuracy'].append(balanced_accuracy_score(y_true, y_pred))
        subject_metrics['k_score'].append(cohen_kappa_score(y_true, y_pred))
        
        precision_scores = precision_score(y_true, y_pred, average=None, labels=np.unique(y_true))
        recall_scores = recall_score(y_true, y_pred, average=None, labels=np.unique(y_true))
        f1_scores = f1_score(y_true, y_pred, average=None, labels=np.unique(y_true))

        for s, pr, re, f1 in zip(np.unique(y_true), precision_scores, recall_scores, f1_scores):
            subject_metrics['precision_s' + str(s)].append(pr)
            subject_metrics['recall_s' + str(s)].append(re)
            subject_metrics['f1_s' + str(s)].append(f1)

        if off_class_accuracy:
            X_task_train, X_task_test = task_latents[train_idx][flat_idxs], task_latents[test_idx]
            clf_subject = fit_clf(X_task_train, subjects_train)
            y_true = subjects_test
            y_pred = clf_subject.predict(X_task_test)
            subject_on_task_scores.append(balanced_accuracy_score(y_true, y_pred))
            subject_on_task_kvals.append(cohen_kappa_score(y_true, y_pred))

  
    
    for i, (train_idx, test_idx) in enumerate(tqdm(task_splits)):
        #Get the training and testing data
        X_train, X_test = task_latents[train_idx], task_latents[test_idx]
        subjects_train, subjects_test = subjects[train_idx], subjects[test_idx]
        tasks_train, tasks_test = tasks[train_idx], tasks[test_idx]

        flat_idxs = balanced_sample(tasks_train, sampling_method=sampling_method)
        X_train = X_train[flat_idxs]
        subjects_train = subjects_train[flat_idxs]
        tasks_train = tasks_train[flat_idxs]
        
        clf_task = fit_clf(X_train, tasks_train)
        task_scores.append(clf_task.score(X_test, tasks_test))
        
        
        task_cm = confusion_matrix(tasks_test, clf_task.predict(X_test))
        task_cms.append(task_cm)
        
        y_true = tasks_test
        y_pred = clf_task.predict(X_test)
        
        task_metrics['accuracy'].append(accuracy_score(y_true, y_pred))
        task_metrics['precision'].append(precision_score(y_true, y_pred, average='weighted'))
        task_metrics['recall'].append(recall_score(y_true, y_pred, average='weighted'))
        task_metrics['f1'].append(f1_score(y_true, y_pred, average='weighted'))
        task_metrics['balanced_accuracy'].append(balanced_accuracy_score(y_true, y_pred))
        task_metrics['k_score'].append(cohen_kappa_score(y_true, y_pred))
        
        precision_scores = precision_score(y_true, y_pred, average=None, labels=np.unique(y_true))
        recall_scores = recall_score(y_true, y_pred, average=None, labels=np.unique(y_true))
        f1_scores = f1_score(y_true, y_pred, average=None, labels=np.unique(y_true))

        for s, pr, re, f1 in zip(np.unique(y_true), precision_scores, recall_scores, f1_scores):
            task_metrics['precision_t' + str(s)].append(pr)
            task_metrics['recall_t' + str(s)].append(re)
            task_metrics['f1_t' + str(s)].append(f1)
        
        if off_class_accuracy:
            X_subject_train, X_subject_test = subject_latents[train_idx][flat_idxs], subject_latents[test_idx]
            clf_task = fit_clf(X_subject_train, tasks_train)
            y_true = tasks_test
            y_pred = clf_task.predict(X_subject_test)
            task_on_subject_scores.append(balanced_accuracy_score(y_true, y_pred))
            task_on_subject_kvals.append(cohen_kappa_score(y_true, y_pred))
 
    #Summarize the results
    subject_score = np.mean(subject_scores)
    task_score = np.mean(task_scores)
    

    test_results['clf'] = clf
    
    test_results[clf + '/' + split + '/subject/score'] = subject_score
    test_results[clf + '/' + split + '/task/score'] = task_score
    test_results[clf + '/' + split + '/subject/scores'] = subject_scores
    test_results[clf + '/' + split + '/task/scores'] = task_scores
    
    if off_class_accuracy:
        subject_on_task_score = np.mean(subject_on_task_scores)
        task_on_subject_score = np.mean(task_on_subject_scores)
        subject_on_task_kval = np.mean(subject_on_task_kvals)
        task_on_subject_kval = np.mean(task_on_subject_kvals)
        test_results[clf + '/' + split + '/task/subject_on_task_score'] = subject_on_task_score
        test_results[clf + '/' + split + '/subject/task_on_subject_score'] = task_on_subject_score
        test_results[clf + '/' + split + '/task/subject_on_task_scores'] = subject_on_task_scores
        test_results[clf + '/' + split + '/subject/task_on_subject_scores'] = task_on_subject_scores

        test_results[clf + '/' + split + '/task/subject_on_task_kvals'] = subject_on_task_kval
        test_results[clf + '/' + split + '/subject/task_on_subject_kvals'] = task_on_subject_kval
    
    test_results[clf + '/' + split + '/subject/cm'] = np.sum(subject_cms, axis=0) # Confusion matrices for subjects
    test_results[clf + '/' + split + '/task/cm'] = np.sum(task_cms, axis=0) # Confusion matrices for tasks


    for k, v in subject_metrics.items():
        test_results[clf + '/' + split + '/subject/' + k] = np.mean(v)
    for k, v in task_metrics.items():
        test_results[clf + '/' + split + '/task/' + k] = np.mean(v)
    return test_results

def get_eval_results(subject_latents, task_latents, subjects, tasks, split='over', clf='XGB', fit_clf=fit_clf_fn, sampling_method='under'):
    #Same as above, but for a stratified split
    test_results = {}
    test_results['clf'] = clf

    # Tasks eval
    X_task_train, X_task_test, tasks_train, tasks_test = train_test_split(task_latents, tasks, stratify=tasks, test_size=0.2, shuffle=True, random_state=1968125571)
    flat_idxs = balanced_sample(tasks_train, sampling_method=sampling_method)
    X_task_train = X_task_train[flat_idxs]
    tasks_train = tasks_train[flat_idxs]

    task_clf = fit_clf( X_task_train, tasks_train, eval_set = [(X_task_test, tasks_test)])
    #task_clf = fit_clf( X_task_train, tasks_train)
    y_pred = task_clf.predict(X_task_test)
    y_true = tasks_test

    extra_classes = np.setdiff1d(np.unique(y_pred), np.unique(y_true))
    if len(extra_classes) > 0:
        print("Extra:", extra_classes)
        print("task:", tasks)


        

    task_score = balanced_accuracy_score(y_true, y_pred)
    test_results[clf + '/' + split + '/task/score'] = task_score
    #test_results[clf + '/' + split + '/task/score_train'] = balanced_accuracy_score(task_clf.predict(X_task_train), tasks_train)
    
    # Subjects eval
    X_subject_train, X_subject_test, subjects_train, subjects_test = train_test_split(subject_latents, subjects, stratify=subjects, test_size=0.2, shuffle=True, random_state=1968125571)
    flat_idxs = balanced_sample(subjects_train, sampling_method=sampling_method)
    X_subject_train = X_subject_train[flat_idxs]
    subjects_train = subjects_train[flat_idxs]

    subject_clf = fit_clf(X_subject_train, subjects_train)
    y_pred = subject_clf.predict(X_subject_test)
    y_true = subjects_test

    extra_classes = np.setdiff1d(np.unique(y_pred), np.unique(y_true))
    if len(extra_classes) > 0:
        print("Extra:", extra_classes)
        print("subjects:", subjects)

    subject_score = balanced_accuracy_score(y_true, y_pred)
    test_results[clf + '/' + split + '/subject/score'] = subject_score
    

    test_results[clf + '/' + split + '/avg_score'] = np.mean([subject_score, task_score]) 
    return test_results


    

class DelegatedLoader(IterableDataset): 
    def __init__(self, loader, property=None, batch_size=None, length=None):
        self.loader = loader
        self._property = property
        self._batch_size = batch_size
        self._length = length #total_sample
    
    def __len__(self):
        if self._batch_size is not None or self._property is not None:
            if self._length is not None:
                if self._batch_size is not None:
                    return self._length // self._batch_size
                return self._length
            return None
        return self.size
    
    def __iter__(self):
        if self._batch_size is not None or self._property is not None:
            if self._batch_size is not None:
                return self.loader.batch_iterator(self._batch_size, self._length)
            elif self._property is not None:
                return self.loader.property_iterator(self._property, self._length)
        else:
            return self.loader.iterator()



class CustomLoader():
    
    def __init__(self, data_dict, split_subjects, split='train', location = None, last_sample=None, channels = None, multi_view = 1):
        
        if "data_t" in data_dict:
            self.data = data_dict["data_t"]
        else:
            self.data = data_dict["data"]
        self.subjects = data_dict["subjects"]
        self.tasks = data_dict["tasks"]
        self.runs = data_dict["runs"]
        
        means = self.data.mean(axis=(1,2), keepdims=True)   # shape (N,1,1)
        stds = self.data.std(axis=(1,2), keepdims=True)
        self.data = (self.data - means) / (stds + 1e-10)

        if split == 'train' and None:
            self.data, self.subjects, self.tasks, self.runs = augment_data(self.data, self.subjects, self.tasks, self.runs, 0.05, scale_range=(0.9, 1.1), set_max= 10000)
        
        if multi_view == 1 and "data_f" in data_dict:
            self.data_2 = data_dict["data_f"]
            if channels is not None:
                self.data_2 = self.data_2[:, channels, :, :]
            
        else:
            self.data_2 = None
            
        if channels is not None:
            self.data = self.data[:, channels, :]
        
            

        device_type = self.data.device.type
        
        self.split = split

        def to_numpy(tensor):
            return tensor.cpu().numpy() if device_type == 'cuda' else tensor.numpy()

        self.subjects = to_numpy(self.subjects)
        self.tasks = to_numpy(self.tasks)
        self.runs = to_numpy(self.runs)

        self.data_mean = self.data.mean().detach().clone().contiguous().cuda()
        self.data_std = self.data.std().detach().clone().contiguous().cuda()
        
        self.task_to_label = data_dict["labels"]
        #tasks_to_keep = ["l_fist", "r_fist"]
        #self.task_to_label = {k: v for k, v in data_dict["labels"].items() if v in tasks_to_keep}
        self.run_labels = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14']
        #self.run_labels = ['1', '2']

        self.unique_subjects = split_subjects
        self.unique_tasks = list(self.task_to_label.keys())
        self.unique_runs = list(range(1, len(self.run_labels) + 1))

        self.subject_indices = {s: [] for s in self.unique_subjects} #A dict with a list for each subject in splits
        self.task_indices = {t: [] for t in self.unique_tasks}       #A dict with a list for each task in splits
        self.run_indices = {r: [] for r in self.unique_runs}         #A dict with a list for each run in splits
        
        # sample_indices will contain the ids of the samples that are present in the split, based on the selected subjects.
        self.total_samples = 0
        data_indices = []
        for i, (s, t, r) in enumerate(zip(self.subjects, self.tasks, self.runs)):
            if s not in self.subject_indices:
                continue
            if t not in self.task_indices:
                continue
            if r not in self.run_indices:
                continue
            data_indices.append(i)
        #self.data = self.data[data_indices].float().contiguous().detach().clone()
        if location == "cpu":
            self.data = self.data[data_indices].float().contiguous().detach().cpu()
            
            if self.data_2 is not None:
                self.data_2 = self.data_2[data_indices].float().contiguous().detach().cpu()
            
        elif location == "cuda":
            self.data = self.data[data_indices].float().contiguous().detach().cuda() 
            
            if self.data_2 is not None:
                self.data_2 = self.data_2[data_indices].float().contiguous().detach().cuda() 
             
        else:
            self.data = self.data[data_indices, :, :last_sample].float().contiguous().detach()
            
            if self.data_2 is not None:
                self.data_2 = self.data_2[data_indices, :, :last_sample].float().contiguous().detach()
            
        torch.cuda.empty_cache()
        
        # Convert to a contiguous array in memory
        self.subjects = np.ascontiguousarray(self.subjects[data_indices]) 
        self.tasks = np.ascontiguousarray(self.tasks[data_indices])
        self.runs = np.ascontiguousarray(self.runs[data_indices])
        self.size = len(self.data)

        self.full_indices = defaultdict(lambda: defaultdict(list))
        # For each subject, task, or run, the dictionary returns a list of sample ids
        for i, (s, t, r) in enumerate(zip(self.subjects, self.tasks, self.runs)):
            self.subject_indices[s].append(i)
            self.task_indices[t].append(i)
            self.run_indices[r].append(i)
            self.full_indices[s][t].append(i)

        

        

    def reset_sample_counts(self):
        self.total_samples = 0
    
    def set_sample_counts(self, n):
        self.total_samples = n
    
    def get_dataloader(self, num_total_samples=None, batch_size=None, property=None, random_sample=True):
        delegated_loader = DelegatedLoader(self, property=property, batch_size=batch_size if random_sample else None, length=num_total_samples)
        if not random_sample and batch_size is not None:
            return DataLoader(delegated_loader, batch_size=batch_size, pin_memory=False)
        return DataLoader(delegated_loader, batch_size=None, pin_memory=False)
    
    def sample_by_condition(self, subjects, tasks):
        samples = []
        for s, t in zip(subjects, tasks):
            i = np.random.choice(self.full_indices[s][t])
            samples.append(i)
        samples = np.array(samples)
        self.total_samples += len(samples)

        data2_batch = self.data_2[samples] if self.data_2 is not None else torch.tensor(float('nan'))
        return self.data[samples], data2_batch

    
    def sample_by_property(self, property, max_samples = None, seed = None):
        
        property = property.lower()
        if property.startswith("s"):
            property_indices = self.subject_indices
        elif property.startswith("t"):
            property_indices = self.task_indices
        elif property.startswith("r"):
            property_indices = self.run_indices
        else:
            raise ValueError("Invalid property")
        
        groups = [k for k, v in property_indices.items() if len(v) > 0]
        if max_samples is not None and len(groups) > max_samples:
            if seed is not None:
                rng = np.random.default_rng(seed)
                groups = rng.choice(groups, size=max_samples, replace=False)
            else:
                groups = np.random.choice(groups, size=max_samples, replace=False)

        samples = []
        for k in groups:
            indices = property_indices[k]
            i = np.random.choice(indices)
            samples.append(i)
        samples = np.array(samples)
        self.total_samples += len(samples)

        data2_batch = self.data_2[samples] if self.data_2 is not None else torch.tensor(float('nan'))
        return samples, self.data[samples], data2_batch, self.subjects[samples], self.tasks[samples], self.runs[samples]
        



    def sample_batch(self, batch_size):
        samples = np.random.randint(0, self.size, size=batch_size)
        self.total_samples += batch_size

        data2_batch = self.data_2[samples] if self.data_2 is not None else torch.tensor(float('nan'))
        return samples, self.data[samples], data2_batch, self.subjects[samples], self.tasks[samples], self.runs[samples]
        


    def iterator(self):
        for i in range(self.size):
            self.total_samples += 1
            data2_sample = self.data_2[i] if self.data_2 is not None else torch.tensor(float('nan'))
            yield i, self.data[i], data2_sample, self.subjects[i], self.tasks[i], self.runs[i]
            
    
    def batch_iterator(self, batch_size, length):
        # Return batches of size batch_size, until length is reached.
        num_samples = 0
        while True:
            if length is not None and num_samples + batch_size >= length:
                break
            yield self.sample_batch(batch_size)
            num_samples += batch_size
    
    def property_iterator(self, property, length):
        # Return batches with unique property (subject/task/run), until length is reached.
        num_samples = 0
        num_per = 0
        while True:
            if length is not None and num_samples + num_per >= length:
                break
            yield self.sample_by_property(property)
            if length is not None:
                if num_per == 0:
                    property = property.lower()
                    if property.startswith("s"):
                        num_per = len(self.subject_indices)
                    elif property.startswith("t"):
                        num_per = len(self.task_indices)
                    elif property.startswith("r"):
                        num_per = len(self.run_indices)
                    else:
                        raise ValueError("Invalid property")
                num_samples += num_per