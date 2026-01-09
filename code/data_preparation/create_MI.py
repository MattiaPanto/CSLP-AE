import os
import torch
import mne
import numpy as np
import pandas as pd
from math import ceil
from tqdm import tqdm
from preparation_utils import compute_spectrogram, load_participant_ids, reduce_bands, remove_artifacts
mne.set_log_level('ERROR')



def get_participant_id(record):
    pid = record.split('/')[0][3:6]
    return int(pid)-1 

def get_run_number(record):
    num = record.split('/')[1][5:7]
    return int(num)

def get_event_ids(run):
    label_dict = {
        'l_fist' : 0,
        'r_fist' : 1,
        'both_fists' : 2,
        'both_feet' : 3,
    }
    if run in [3, 4, 7, 8, 11, 12]:
        event_ids = {
            'T1' : label_dict['l_fist'],
            'T2' : label_dict['r_fist'],
        }
    elif run in [5, 6, 9, 10, 13, 14]:
        event_ids = {
            'T1' : label_dict['both_fists'],
            'T2' : label_dict['both_feet'],
        }
    return event_ids

def split_epochs(epochs, labels, segment_length=2.0):
    sfreq = epochs.info['sfreq']            
    samples_per_segment = int(segment_length * sfreq)
    
    new_data_list = []
    new_labels_list = []
    
    for ep, label in zip(epochs.get_data(), labels):
        n_times = ep.shape[1]
        n_segments = n_times // samples_per_segment
        
        for i in range(n_segments):
            start = i * samples_per_segment
            stop = start + samples_per_segment
            new_data_list.append(ep[:, start:stop])
            new_labels_list.append(label)
    
    new_data = np.array(new_data_list)       # (n_epochs_new, n_channels, n_times_segment)
    new_labels = np.array(new_labels_list)

    new_epochs = mne.EpochsArray(new_data, info=epochs.info)
    
    return new_epochs, new_labels


def save_chunk(output_path, epoch_data_t, epoch_data_f, subject_labels, task_labels, run_labels, chunk_index):
    if chunk_index == 0:
        file_path = os.path.join(output_path, f"test_data.pt")
    else:
        file_path = os.path.join(output_path, f"train_data_{chunk_index}.pt")

    label_to_event = {
        0: 'l_fist',
        1: 'r_fist',
        2: 'both_fists',
        3: 'both_feet'
    }
    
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

OUTPUT_PATH = "/mnt/rita_dati/MI_data/data22ch/"
root = "/root/data/physionet.org/files/eegmmidb/1.0.0" 
NUM_SUB_TEST = 15
PARTICIPANTS_PER_CHUNK = 33


test_created = False
processed_participants = 0
current_chunk_index = 0

epoch_data_t = []
epoch_data_f = []

subject_data = []
task_data = []
run_data = []



subjects = [f"S{str(i).zfill(3)}" for i in range(1, 110)]
runs = [f"R{str(i).zfill(2)}" for i in range(1, 15)]


for s_idx, sub in enumerate(tqdm(subjects)): 
    if test_created and (processed_participants % PARTICIPANTS_PER_CHUNK == 0):
        save_chunk(OUTPUT_PATH, epoch_data_t, epoch_data_f, subject_data, task_data, run_data, current_chunk_index)          
        current_chunk_index += 1

    elif not test_created and processed_participants % NUM_SUB_TEST == 0 and processed_participants > 0:
        # Create test chunk
        save_chunk(OUTPUT_PATH, epoch_data_t, epoch_data_f, subject_data, task_data, run_data, current_chunk_index) 
        current_chunk_index += 1
        processed_participants = 0
        test_created = True
        

    # ============== Process subject ============== #
    for r_idx, run in enumerate(runs, start=1):
        edf_path = f"{root}/{sub}/{sub}{run}.edf"

        if r_idx < 3 or not os.path.exists(edf_path):
            continue

        raw = mne.io.read_raw_edf(edf_path, preload=True, stim_channel="Event marker")
        raw.rename_channels({ch: ch.rstrip('.').capitalize() for ch in raw.ch_names})
        
        raw.set_montage('standard_1020', match_case=False, match_alias=True, on_missing='raise')
        # ========== Pre-processing =============
        ch_selection = ['Fz', 'Fc3', 'Fc1', 'Fcz', 'Fc2', 'Fc4', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'Cp3', 'Cp1', 'Cpz', 'Cp2', 'Cp4', 'P1', 'Pz', 'P2', 'Poz']
        raw.set_eeg_reference(ref_channels=['T9', 'T10'], projection=False)
        raw.filter(l_freq = 0.5, h_freq = 50)
        raw.notch_filter(freqs=[60])
        raw.resample(128)    

        raw, valid = remove_artifacts(raw, 0.90)

        if not valid:
            continue
        
        raw.pick_channels(ch_selection, ordered = True)
        # ========== Events =============
        event_id = get_event_ids(r_idx)
        events, event_id = mne.events_from_annotations(raw, event_id)

        # ========== Epoching =============
        epochs = mne.Epochs(
            raw, events, event_id=event_id,
            tmin=0, tmax=4,
            baseline=None,
            reject_by_annotation=True,
            preload=True
        )

        epochs, t_labels = split_epochs(epochs, np.array(events[:, 2]), segment_length=1)
        x_t = epochs.get_data()

        
        # spectrogram
        X_f, f, _ = compute_spectrogram(x_t, nfft= 127,  step_size=10, segment_size=64, fs = raw.info["sfreq"])
        X_f = reduce_bands(X_f, f, relative=True)
        N, C, F, T = X_f.shape
        X_f = np.log(X_f + 1e-8)

        X_f = (X_f - np.mean(X_f, axis=(2,3), keepdims = True)) / (np.std(X_f, axis=(2,3), keepdims = True) + 1e-10)
        
        # append data
        epoch_data_t.append(x_t)
        epoch_data_f.append(X_f)
        subject_data.append(np.array([s_idx] * x_t.shape[0]))
        task_data.append(t_labels)
        run_data.append(np.array([r_idx] * x_t.shape[0]))

    processed_participants += 1

        
if epoch_data_t:
    save_chunk(OUTPUT_PATH, epoch_data_t, epoch_data_f, subject_data, task_data, run_data, current_chunk_index)
