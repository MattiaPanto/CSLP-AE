import os
import torch
import mne
import numpy as np
import pandas as pd
from pathlib import Path
from math import ceil
from tqdm import tqdm
from preparation_utils import compute_spectrogram, load_participant_ids, reduce_bands, remove_artifacts
import librosa
import re
mne.set_log_level('ERROR')

def load_participant_ids(path):
    subjects = [f[3:4] for f in os.listdir(path) if os.path.isfile(os.path.join(path, f)) and f.endswith("PSG.edf")]

    return np.array(set(sub))




def save_chunk(output_path, epoch_data_t, epoch_data_f, subject_labels, task_labels, run_labels, chunk_index, label_to_event):
    if chunk_index == 0:
        file_path = os.path.join(output_path, f"test_data.pt")
    else:
        file_path = os.path.join(output_path, f"train_data_{chunk_index}.pt")
    
    data_tensor_t = torch.from_numpy(np.concatenate(epoch_data_t, axis=0))
    if len(epoch_data_f) > 0:
        data_tensor_f = torch.from_numpy(np.concatenate(epoch_data_f, axis=0))
    else:
        data_tensor_f = torch.from_numpy(np.array([]))

    subject_tensor = torch.from_numpy(np.concatenate(subject_labels, axis=0))
    task_tensor = torch.from_numpy(np.concatenate(task_labels, axis=0))
    run_tensor = torch.from_numpy(np.concatenate(run_labels, axis=0))

    torch.save({
        "data_t": data_tensor_t,
        "data_f": data_tensor_f,
        "subjects": subject_tensor,
        "tasks": task_tensor,
        "runs": run_tensor,
        "labels": label_to_event
    }, file_path)

    epoch_data_t.clear()
    epoch_data_f.clear()
    subject_labels.clear()
    task_labels.clear()
    run_labels.clear() 
    tqdm.write(f"Chunk saved: {file_path}")

NUM_SUB_TEST = 20
PARTICIPANTS_PER_CHUNK = 34


SAMPLING_RATE = 100
DATA_DIR = '/root/data/physionet-sleep-data/'
OUTPUT_DIR = '/mnt/rita_dati/sleep_data2/'
EEG_PICK = ['Fpz-Cz', 'Pz-Oz']





annotation_desc_2_event_id = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}
# create a new event_id that unifies stages 3 and 4
event_id = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3/4": 3,
    "Sleep stage R": 4,
}
label_to_event = {v: k for k, v in event_id.items()}


test_created = False
processed_participants = 0
current_chunk_index = 0

epoch_data_t = []
epoch_data_f = []

subject_data = []
task_data = []
run_data = []


subjects = [f[3:5] for f in os.listdir(DATA_DIR) if os.path.isfile(os.path.join(DATA_DIR, f)) and f.endswith("PSG.edf")]
runs = [1, 2]
for s_idx, sub in enumerate(tqdm(subjects)):
    if test_created and (processed_participants % PARTICIPANTS_PER_CHUNK == 0):
        save_chunk(OUTPUT_DIR, epoch_data_t, epoch_data_f, subject_data, task_data, run_data, current_chunk_index, label_to_event)          
        current_chunk_index += 1

    elif not test_created and processed_participants % NUM_SUB_TEST == 0 and processed_participants > 0:
        # Create test chunk
        save_chunk(OUTPUT_DIR, epoch_data_t, epoch_data_f, subject_data, task_data, run_data, current_chunk_index, label_to_event) 
        current_chunk_index += 1
        processed_participants = 0
        test_created = True


    for r in runs:
        edf_path = os.path.join(DATA_DIR, f'SC4{sub}{r}E0-PSG.edf')
        hyp_path = list(Path(DATA_DIR).glob(f'SC4{sub}{r}*-Hypnogram.edf'))
        hyp_path = hyp_path[0] if hyp_path else None

        if not os.path.exists(edf_path) or not os.path.exists(edf_path):
            continue

        raw = mne.io.read_raw_edf(edf_path, stim_channel="Event marker", preload = True, infer_types=True)
        annot = mne.read_annotations(hyp_path)
        raw.set_annotations(annot, emit_warning=False)

        # keep last 30-min wake events before sleep and first 30-min wake events after
        # sleep and redefine annotations on raw data
        first_wake = [i for i, x in enumerate(annot.description) if x == "Sleep stage W"][0]
        last_wake = [i for i, x in enumerate(annot.description) if x == "Sleep stage W"][-1]
        if first_wake is not None and last_wake is not None:
            annot.crop(annot[first_wake + 1]["onset"] - 30 * 60, annot[last_wake]["onset"] + 30 * 60)
        else:
            ...
            # continue
        raw.set_annotations(annot, emit_warning=False)
        events, _ = mne.events_from_annotations(raw, event_id=annotation_desc_2_event_id, chunk_duration=30.0)

        raw.filter(l_freq = 0.5, h_freq = 50)

        raw.resample(SAMPLING_RATE, events=events, npad="auto")
        tmax = 30.0 - 1.0 / SAMPLING_RATE

        # epochs shape: (n_epochs, n_channels, n_times) (841, 7, 3000)
        epochs = mne.Epochs(
            raw=raw, events=events, event_id=event_id, tmin=0.0, tmax=tmax, preload=True, baseline=None, on_missing="warn"
        )
        x_t = epochs.pick(EEG_PICK).get_data()

        # spectrogram
        X_f, f, _ = compute_spectrogram(x_t, nfft= 64,  step_size=10, segment_size=64, fs = raw.info["sfreq"])
        X_f = reduce_bands(X_f, f)
        N, C, F, T = X_f.shape
        X_f = np.log(X_f + 1e-8)

        X_f = (X_f - np.mean(X_f, axis=(2,3), keepdims = True)) / (np.std(X_f, axis=(2,3), keepdims = True) + 1e-10)
        

        # append data
        epoch_data_t.append(x_t)
        epoch_data_f.append(X_f)
        subject_data.append(np.array([s_idx] * x_t.shape[0]))
        task_data.append(epochs.events[:, -1].tolist())
        run_data.append(np.array([r-1] * x_t.shape[0]))

    processed_participants += 1

if epoch_data_t:
    save_chunk(OUTPUT_DIR, epoch_data_t, epoch_data_f, subject_data, task_data, run_data, current_chunk_index, label_to_event)
