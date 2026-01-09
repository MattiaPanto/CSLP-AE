import numpy as np
import torch
import csv
import matplotlib.pyplot as plt
import torch
from scipy.signal import stft
import mne
from mne.preprocessing import ICA
from mne_icalabel import label_components

def remove_artifacts(raw, threshold=0.90, components = 10):
    try:
        if mne.compute_rank(raw)["eeg"] < components:
            return raw, False

        # Fit ICA
        ica = ICA(n_components=components, method='infomax', random_state=1, fit_params={'extended': True})
        ica.fit(raw)

        # Label ICA components
        ic_labels = label_components(raw, ica, method='iclabel')
        bads = []
        is_valid = True

        for i, (label, prob) in enumerate(zip(ic_labels['labels'], ic_labels['y_pred_proba'])):
            if label not in["brain", "other"] and prob > threshold:
                bads.append(i)
               
            if label == 'brain':
                is_valid = True
            

        raw_clean = ica.apply(raw.copy(), exclude=bads)
        return raw_clean, is_valid

    except Exception as e:
        print(f"Error during artifact removal: {e}")
        return raw, False

def remove_artifacts_EOG(raw, components=10, corr_threshold=0.75):

    try:
        if mne.compute_rank(raw)["eeg"] < components:
            return raw, False

        # Fit ICA
        ica = ICA(n_components=components, method='infomax', random_state=1, fit_params={'extended': True})
        ica.fit(raw)

        eog_chs = [ch for ch in raw.ch_names if 'EOG' in ch]
        eog_inds = []
        for ch_name in eog_chs:
            inds, scores = ica.find_bads_eog(raw, ch_name=ch_name, threshold=corr_threshold, measure='correlation')
            eog_inds.extend(inds)

        # Remove
        eog_inds = list(set(eog_inds))

        raw_clean = ica.apply(raw.copy(), exclude=eog_inds)
        return raw_clean, True

    except Exception as e:
        print(f"Error during artifact removal: {e}")
        return raw, False


def compute_spectrogram(epoch_data, step_size=15, segment_size=100, nfft=127, fs=256):

    num_epochs, n_channels, n_samples = epoch_data.shape

    spectrograms = []
    for ep in range(num_epochs):
        ep_spectrograms = []
        for ch in range(n_channels):
            f, t, Zxx = stft(epoch_data[ep, ch, :],
                             fs=fs,
                             nperseg=segment_size,
                             noverlap=segment_size - step_size,
                             nfft=nfft,
                             boundary=None)
            

            ep_spectrograms.append(np.abs(Zxx)**2)
        spectrograms.append(np.array(ep_spectrograms))
    
    spectrograms = np.array(spectrograms) 
    return spectrograms, f, t



def reduce_bands(X_f, f, bands=None, relative=False):
    if bands is None:
        bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'smr': (13, 15),
            'beta': (15, 25),
            'beta_h': (25, 38),
            'gamma': (38, 50)
        }

    X_band_list = []
    for band_name, (f_low, f_high) in bands.items():
        mask = (f >= f_low) & (f < f_high)
        X_band_list.append(np.mean(X_f[:, :, mask, :], axis=2))

    X_band = np.stack(X_band_list, axis=2)

    if relative:
        total_power = X_band.sum(axis=2, keepdims=True) + 1e-12
        X_band = X_band / total_power

    return X_band

def compute_spectra(epoch_data, fs=128, n_fft=None):
    num_epochs, n_channels, n_times = epoch_data.shape
    if n_fft is None:
        n_fft = n_times
    
    n_freq_bins = n_fft // 2 + 1
    spectra = np.zeros((num_epochs, n_channels, n_freq_bins))
    freqs = np.fft.rfftfreq(n_fft, d=1/fs)
    
    for e in range(num_epochs):
        for ch in range(n_channels):
            fft_vals = np.fft.rfft(epoch_data[e, ch, :], n=n_fft)
            spectra[e, ch, :] = np.abs(fft_vals)
    
    return spectra, freqs

def load_participant_ids(tsv_path, task_names=None):
    ids = []
    with open(tsv_path, 'r') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            if task_names is None:
                ids.append(row['participant_id'])
            elif isinstance(task_names, str):
                if row.get(task_names) == "available":
                    ids.append(row['participant_id'])
            else:
                if any(row.get(task) == "available" for task in task_names):
                    ids.append(row['participant_id'])
    return ids


def oversample_minority_classes(epoch_data, subjects, tasks, runs):
    def to_tensor(x):
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x)
        elif not torch.is_tensor(x):
            return torch.tensor(x)
        return x

    epoch_data = to_tensor(epoch_data)
    subjects   = to_tensor(subjects)
    tasks      = to_tensor(tasks)
    runs       = to_tensor(runs)

    unique_tasks, counts = torch.unique(tasks, return_counts=True)
    max_count = counts.max().item()

    epoch_data_list, subjects_list, tasks_list, runs_list = [], [], [], []

    for task in unique_tasks:
        mask = tasks == task
        task_data = epoch_data[mask]
        task_subjects = subjects[mask]
        task_tasks = tasks[mask]
        task_runs = runs[mask]

        n_repeat = max_count // mask.sum().item()
        remainder = max_count % mask.sum().item()

        epoch_data_list.append(task_data.repeat((n_repeat, *[1]*(task_data.dim()-1))))
        subjects_list.append(task_subjects.repeat(n_repeat))
        tasks_list.append(task_tasks.repeat(n_repeat))
        runs_list.append(task_runs.repeat(n_repeat))

        if remainder > 0:
            idxs = torch.randperm(mask.sum().item())[:remainder]
            epoch_data_list.append(task_data[idxs])
            subjects_list.append(task_subjects[idxs])
            tasks_list.append(task_tasks[idxs])
            runs_list.append(task_runs[idxs])

    epoch_data_os = torch.cat(epoch_data_list, dim=0)
    subjects_os = torch.cat(subjects_list, dim=0)
    tasks_os = torch.cat(tasks_list, dim=0)
    runs_os = torch.cat(runs_list, dim=0)

    return epoch_data_os, subjects_os, tasks_os, runs_os


def time_shift(signal, shift_max=10):
    shift = np.random.randint(-shift_max, shift_max+1)
    if signal.ndim == 1:
        return np.roll(signal, shift)
    else:
        return np.roll(signal, shift, axis=1)

def additive_noise(signal, noise_std=0.01):
    noise = np.random.normal(0, noise_std, size=signal.shape)
    return signal + noise

def amplitude_scaling(signal, scale_range=(0.9, 1.1)):
    scale = np.random.uniform(scale_range[0], scale_range[1])
    return signal * scale

def applyAug(epoch_data, shift=10, noise=0.01, scale=0.1):
    data_aug = epoch_data.clone()

    s = torch.randint(-int(shift), int(shift) + 1, (1,)).item()
    epoch_data[:] = torch.roll(epoch_data, shifts=s, dims=2)

    # Additive noise
    data_aug += torch.randn_like(data_aug) * noise

    # Amplitude scaling
    scale_factor = 1 + (torch.rand(1).item() * 2 - 1) * scale
    data_aug = data_aug * scale_factor

    return data_aug
    




