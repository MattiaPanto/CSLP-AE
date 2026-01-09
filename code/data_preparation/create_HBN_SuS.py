import os
import csv
import torch
import mne
import numpy as np
import pandas as pd
from math import ceil
from tqdm import tqdm

mne.set_log_level('ERROR')

# === CONFIGURATION ===

DATA_ROOT = "/mnt/rita_dati/zips"
RELEASE_NAMES = [
    'ds005509', 'ds005505', 'ds005506', 'ds005507', 'ds005508',
    'ds005510', 'ds005511', 'ds005512', 'ds005514', 'ds005515', 'ds005516'
]
TASK_NAME = "surroundSupp"
OUTPUT_PATH = "/mnt/rita_dati/SuS_data"

NUM_SUB_TEST_CHUNK = 200
NUM_SUB_TRAIN_CHUNKS = 10




def load_events_and_labels_from_tsv(events_tsv, fs=256):
    df = pd.read_csv(events_tsv, sep='\t')
    event_id = {"stim_ON": 1}
    events = []

    labels_dict = {
        'background': [],
        'foreground': [],
        'stimulus_cond': []
    }

    for _, r in df.iterrows():
        if r['value'] == "stim_ON":
            if np.isnan(r['background']) or np.isnan(r['foreground_contrast']) or np.isnan(r['stimulus_cond']):
                continue
            labels_dict ['background'].append(r['background'])
            labels_dict ['foreground'].append(r['foreground_contrast'])
            labels_dict ['stimulus_cond'].append(r['stimulus_cond'])

            new_event = (int(r['onset'] * fs), 0, event_id['stim_ON'])
            events.append(new_event)

    return np.array(events, dtype=int), event_id, labels_dict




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

    if chunk_index == 0:
        chunk_file = os.path.join(output_path, "test_data.pt")
    else:
        chunk_file = os.path.join(output_path, f"train_data_{chunk_index}.pt")

    # Data and subject
    data_tensor_t = torch.from_numpy(np.concatenate(epoch_data_t, axis=0))
    data_tensor_f = torch.from_numpy(np.concatenate(epoch_data_f, axis=0))
    subject_tensor = torch.from_numpy(np.concatenate(subject_labels, axis=0))
    run_tensor = torch.from_numpy(np.concatenate(run_labels, axis=0))

    save_dict = {
        "data_t": data_tensor_t,
        "data_f": data_tensor_f,
        "subjects": subject_tensor,
        "runs": run_tensor,
        "tasks_bg": torch.from_numpy(np.concatenate(task_labels[0], axis=0)),
        "tasks_fg": torch.from_numpy(np.concatenate(task_labels[1], axis=0)),
        "tasks_sc": torch.from_numpy(np.concatenate(task_labels[2], axis=0)),
        "labels_bg": t_label_to_id[0],
        "labels_fg": t_label_to_id[1],
        "labels_sc": t_label_to_id[2]
    }
    
    # Save to disk
    torch.save(save_dict, chunk_file)

    # Clear buffers
    epoch_data_t.clear()
    epoch_data_f.clear()
    subject_labels.clear()
    for tl in task_labels:
        tl.clear()
    run_labels.clear()

    tqdm.write(f"Chunk saved: {chunk_file}")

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


# === INITIALIZATION === 

epoch_data_t = []
epoch_data_f = []
subjects = []
tasks_bg = []
tasks_fg = []
tasks_sc = []
runs = []

s_id_to_label = {}
participant_counter = 0
participants_by_release = {}

# Assign numeric ID to each participant across all releases
for release in RELEASE_NAMES:
    tsv_path = os.path.join(DATA_ROOT, release, "participants.tsv")
    participant_ids = load_participant_ids(tsv_path, task_names=['surroundSupp_1', 'surroundSupp_2'])
    participants_by_release[release] = participant_ids

    for pid in participant_ids:
        if pid not in s_id_to_label:
            s_id_to_label[pid] = participant_counter
            participant_counter += 1


PARTICIPANTS_PER_CHUNK = max(1, ceil((participant_counter-NUM_SUB_TEST_CHUNK) / NUM_SUB_TRAIN_CHUNKS))
print(f"Number of subjects: {participant_counter}")
print(f"Number of subjects in each chunk: {PARTICIPANTS_PER_CHUNK}")

# Task encoding maps
t_label_to_event_bg = {1: "max", 0: "zero"}
t_label_to_event_fg = {0: "zero", 1: "0.33", 2: "0.66", 3: "max"}
t_label_to_event_st = {1: "type1", 2: "type2", 3: "type3"}

t_cod_to_label_fg = {0: 0, 0.3: 1, 0.6: 2, 1: 3}




test_created = False
processed_participants = 0
current_chunk_index = 0

# === PROCESSING ===

for release_name, participant_ids in participants_by_release.items():
    
    for pid in tqdm(participant_ids, desc=f"Release: {release_name}"):
        pid_processed = False

        for run in range(1, 3):
            eeg_file_path = os.path.join(
                DATA_ROOT, release_name, pid, "eeg",
                f"{pid}_task-{TASK_NAME}_run-{run}_eeg.set"
            )
            if not os.path.exists(eeg_file_path):
                continue       

            raw = mne.io.read_raw_eeglab(eeg_file_path, preload=True)


            if raw.info['nchan'] != 129:
                continue


            #raw.filter(l_freq=0.5, h_freq=50)   # band-pass 0.5–50 Hz
            raw = raw.notch_filter(freqs=60)
            raw.resample(128)  

            events_tsv = os.path.join(
                DATA_ROOT, release_name, pid, "eeg",
                f"{pid}_task-{TASK_NAME}_run-{run}_events.tsv"
            )
            
            events, event_to_cod, labels_dict = load_events_and_labels_from_tsv(events_tsv, fs=raw.info['sfreq'])
            if events.size == 0:
                continue
            cod_to_event = {v: k for k, v in event_to_cod.items()}
            
            epochs = mne.Epochs(
                raw, events, event_id=event_to_cod,
                tmin=-0.2, tmax=2.2,
                baseline=(-0.2, 0),
                reject_by_annotation=True,
                preload=True
            )
            epochs = epochs.crop(tmin=0.2, tmax=2.2)
            channels_subset = np.array([
                22, 9, 26, 23, 3, 2, 
                36, 40, 104, 109,
                28, 6, 117, 55,
                62, 11, 75, 60, 85, 51, 50, 97, 101,
                71, 76, 65, 90, 70, 83, 129
            ]) - 1
            
            x_t = epochs.get_data()[:, channels_subset, :-1]
            X_f = compute_spectra(x_t)[0][:, :, :-1]

            subject_labels = np.array([s_id_to_label[pid]] * x_t.shape[0])

            task_labels_bg = np.array([int(l) for l in labels_dict['background']])
            task_labels_fg = np.array([t_cod_to_label_fg[l] for l in labels_dict['foreground']])
            task_labels_sc = np.array([int(l) for l in labels_dict['stimulus_cond']])

            run_labels = np.array([run] * x_t.shape[0])

            if len(task_labels_bg) != len(epochs.events):
                print(f"Warning: Mismatch in number of events for participant {pid} run {run}. Skipping this run.")
                continue
            
            epoch_data_t.append(x_t)
            epoch_data_f.append(X_f)
            subjects.append(subject_labels)

            tasks_bg.append(task_labels_bg)
            tasks_fg.append(task_labels_fg)
            tasks_sc.append(task_labels_sc)

            runs.append(run_labels)

            pid_processed = True

        if pid_processed:
            processed_participants += 1

        tasks = [tasks_bg, tasks_fg, tasks_sc]
        t_label_to_event = [t_label_to_event_bg, t_label_to_event_fg, t_label_to_event_st]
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
