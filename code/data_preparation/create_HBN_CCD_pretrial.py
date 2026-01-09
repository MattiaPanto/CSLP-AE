import os
import csv
import torch
import mne
import numpy as np
import pandas as pd
from math import ceil
from tqdm import tqdm
from scipy.signal import spectrogram
from preparation_utils import applySMOTE
mne.set_log_level('ERROR')

# === CONFIGURATION ===

DATA_ROOT = "/mnt/rita_dati/zips"
RELEASE_NAMES = [
    'ds005509', 'ds005505', 'ds005506', 'ds005507', 'ds005508',
    'ds005510', 'ds005511', 'ds005512', 'ds005514', 'ds005515', 'ds005516'
]
TASK_NAME = "contrastChangeDetection"
OUTPUT_PATH = "/mnt/rita_dati/CCD4_data"

NUM_SUB_TEST_CHUNK = 200
NUM_SUB_TRAIN_CHUNKS = 5


def compute_spectra(epoch_data, sfreq=128, n_fft=None):
    num_epochs, n_channels, n_times = epoch_data.shape
    if n_fft is None:
        n_fft = n_times
    
    n_freq_bins = n_fft // 2 + 1
    spectra = np.zeros((num_epochs, n_channels, n_freq_bins))
    freqs = np.fft.rfftfreq(n_fft, d=1/sfreq)
    
    for e in range(num_epochs):
        for ch in range(n_channels):
            fft_vals = np.fft.rfft(epoch_data[e, ch, :], n=n_fft)
            spectra[e, ch, :] = np.abs(fft_vals)
    
    return spectra, freqs

def compute_spectrogram(epoch_data, fs=256, nperseg=64, noverlap=32):
    
    N_epochs, n_channels, n_samples = epoch_data.shape
    all_specs = []
    
    for i in range(N_epochs):
        specs_epoch = []
        for ch in range(n_channels):
            f, t, Sxx = spectrogram(epoch_data[i, ch, :], fs=fs, nperseg=nperseg, noverlap=noverlap)
            # Sxx shape (n_freq, n_time)
            specs_epoch.append(Sxx)  

        specs_epoch = np.stack(specs_epoch, axis=0)
        # reshape → (n_channels * n_freq, n_time)
        specs_epoch = specs_epoch.reshape(-1, specs_epoch.shape[-1])
        
        all_specs.append(specs_epoch)
    
    specs = np.stack(all_specs, axis=0)  # (N_epochs, n_channels * n_freq, n_time)
    return specs



def create_new_events(events_tsv, fs=256):
    df = pd.read_csv(events_tsv, sep='\t')
    event_id = {}
    events = []

    last_start_sample = 0
    for _, r in df.iterrows():
        if r['value'] in ["right_target", "left_target"]:
            last_start_sample = int(r['onset'] * fs)
        if r['feedback'] in ["smiley_face", "sad_face"]:

            if r['feedback'] not in event_id:
                event_id[r['feedback']] = len(event_id)

            new_event = (last_start_sample, 0, event_id[r['feedback']])
            events.append(new_event)            

    return np.array(events, dtype=int), event_id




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


def save_chunk(epoch_data_t, epoch_data_f, subject_labels, task_labels, run_labels, t_label_to_id, output_path, chunk_index):
    """Save a chunk of processed data to disk."""
    if chunk_index == 0:
        chunk_file = os.path.join(output_path, f"test_data.pt")
    else:
        chunk_file = os.path.join(output_path, f"train_data_{chunk_index}.pt")

    data_tensor_t = torch.from_numpy(np.concatenate(epoch_data_t, axis=0))
    data_tensor_f = torch.from_numpy(np.concatenate(epoch_data_f, axis=0))
    
    subject_tensor = torch.from_numpy(np.concatenate(subject_labels, axis=0))
    task_tensor = torch.from_numpy(np.concatenate(task_labels, axis=0))
    run_tensor = torch.from_numpy(np.concatenate(run_labels, axis=0))
    
    torch.save({
        "data_t": data_tensor_t,
        "data_f": data_tensor_f,
        "subjects": subject_tensor,
        "tasks": task_tensor,
        "runs": run_tensor,
        "labels": t_label_to_id
    }, chunk_file)

    epoch_data_t.clear()
    epoch_data_f.clear()
    subject_labels.clear()
    task_labels.clear()
    run_labels.clear() 
    tqdm.write(f"Chunk saved: {chunk_file}")

    


# === INITIALIZATION ===

epoch_data_t = []
epoch_data_f = []

subjects = []
tasks = []
runs = []

s_id_to_label = {}
participant_counter = 0
participants_by_release = {}

# Assign numeric ID to each participant across all releases
for release in RELEASE_NAMES:
    tsv_path = os.path.join(DATA_ROOT, release, "participants.tsv")
    participant_ids = load_participant_ids(tsv_path, task_names=['contrastChangeDetection_1', 'contrastChangeDetection_2', 'contrastChangeDetection_3'])
    participants_by_release[release] = participant_ids

    for pid in participant_ids:
        if pid not in s_id_to_label:
            s_id_to_label[pid] = participant_counter
            participant_counter += 1


PARTICIPANTS_PER_CHUNK = max(1, ceil((participant_counter-NUM_SUB_TEST_CHUNK) / NUM_SUB_TRAIN_CHUNKS))
print(f"Number of subjects: {participant_counter}")
print(f"Number of subjects in each chunk: {PARTICIPANTS_PER_CHUNK}")

# Task encoding maps
t_event_to_label = {"smiley_face": 1, "sad_face": 0}
t_label_to_event = {1: "smiley_face", 0: "sad_face"}

test_created = False
processed_participants = 0
current_chunk_index = 0

# === PROCESSING ===

for release_name, participant_ids in participants_by_release.items():
    for pid in tqdm(participant_ids, desc=f"Release: {release_name}"):
        pid_processed = False
        
        for run in range(1, 4):
            eeg_file_path = os.path.join(
                DATA_ROOT, release_name, pid, "eeg",
                f"{pid}_task-{TASK_NAME}_run-{run}_eeg.set"
            )
            if not os.path.exists(eeg_file_path):
                continue       

            raw = mne.io.read_raw_eeglab(eeg_file_path, preload=True)


            if raw.info['nchan'] != 129:
                continue
            
            fs = 128
            raw.filter(l_freq=0.5, h_freq=None)
            raw.notch_filter(freqs=60)
            raw.resample(fs)   

            events_tsv = os.path.join(
                DATA_ROOT, release_name, pid, "eeg",
                f"{pid}_task-{TASK_NAME}_run-{run}_events.tsv"
            )
            
            events, event_to_cod = create_new_events(events_tsv, fs=fs)
            cod_to_event = {v: k for k, v in event_to_cod.items()}
            if not event_to_cod:
                continue
            
            epochs = mne.Epochs(
                raw, events, event_id=event_to_cod,
                tmin=-2, tmax=0,
                baseline=(-1, -0.5),
                reject_by_annotation=True,
                preload=True
            )

            channels_subset = np.array([
                22, 9, 26, 23, 3, 2, 
                36, 40, 104, 109,
                28, 6, 117, 55,
                62, 11, 75, 60, 85, 51, 50, 97, 101,
                71, 76, 65, 90, 70, 83, 129
            ]) - 1
            

            x_t = epochs.get_data()[:, channels_subset, :-1]
            subject_labels = np.array([s_id_to_label[pid]] * x_t.shape[0])
            task_labels = np.array([t_event_to_label[cod_to_event[e]] for e in epochs.events[:, 2]])
            run_labels = np.array([run] * x_t.shape[0])

            applySMOTE(x_t, subject_labels, task_labels, run_labels, 0, "/root/Projects/CSLP-AE/AE_semplice.pt")
            X_f = compute_spectrogram(x_t, fs=fs, nperseg = fs, noverlap = fs // 2)


            if len(task_labels) != len(epochs.events):
                raise ValueError(f"Warning: Mismatch in number of events for participant {pid} run {run}. Skipping this run.")
            
            epoch_data_t.append(x_t)
            epoch_data_f.append(X_f)
            subjects.append(subject_labels)
            tasks.append(task_labels)
            runs.append(run_labels)

            pid_processed = True

        if pid_processed:
            processed_participants += 1


        if test_created and (processed_participants % PARTICIPANTS_PER_CHUNK == 0):
            if epoch_data_t:
                save_chunk(epoch_data_t, epoch_data_f, subjects, tasks, runs, t_label_to_event, OUTPUT_PATH, current_chunk_index)          
                current_chunk_index += 1

        elif not test_created and (processed_participants == NUM_SUB_TEST_CHUNK):
            if epoch_data_t:
                save_chunk(epoch_data_t, epoch_data_f, subjects, tasks, runs, t_label_to_event, OUTPUT_PATH, current_chunk_index)
                current_chunk_index += 1
            processed_participants = 0
            test_created = True


if epoch_data_t:
    save_chunk(epoch_data_t, epoch_data_f, subjects, tasks, runs, t_label_to_event, OUTPUT_PATH, current_chunk_index)
