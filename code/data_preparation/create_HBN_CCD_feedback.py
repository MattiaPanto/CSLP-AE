import os
import torch
import mne
import numpy as np
import pandas as pd
from math import ceil
from tqdm import tqdm
from preparation_utils import compute_spectrogram, load_participant_ids, reduce_bands, remove_artifacts
mne.set_log_level('ERROR')

# === CONFIGURATION ===

DATA_ROOT = "/mnt/rita_dati/zips"
RELEASE_NAMES = [
    'ds005509', 'ds005505', 'ds005506', 'ds005507', 'ds005508',
    'ds005510', 'ds005511', 'ds005512', 'ds005514', 'ds005515', 'ds005516'
]
TASK_NAME = "contrastChangeDetection"
OUTPUT_PATH = "/mnt/rita_dati/CCD3_22ch"

NUM_SUB_TEST_CHUNK = 10
NUM_SUB_TRAIN_CHUNKS = 4



def create_new_events(events_tsv, fs=256):
    df = pd.read_csv(events_tsv, sep='\t')
    event_id = {}
    events = []

    last_feedback = None
    for _, r in df.iterrows():
        if r['feedback'] in ["smiley_face", "sad_face"]:
            last_feedback = r['feedback']
            if last_feedback not in event_id:
                event_id[last_feedback] = len(event_id)

        if r['value'] == "contrastTrial_start" and last_feedback is not None:
            new_event = (int(r['onset'] * fs), 0, event_id[last_feedback])
            events.append(new_event) 
                       
    return np.array(events, dtype=int), event_id


def save_chunk(epoch_data_t, epoch_data_f, subject_labels, task_labels, run_labels, t_label_to_id, output_path, chunk_index):
    """Save a chunk of processed data to disk."""
    if chunk_index == 0:
        chunk_file = os.path.join(output_path, f"ctest_data.pt")
    else:
        chunk_file = os.path.join(output_path, f"ctrain_data_{chunk_index}.pt")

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

EPS = 1e-10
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
            #raw.interpolate_bads(reset_bads=False)                  
            channels_subset = ['E2', 'E6', 'E9', 'E11', 'E22', 'E24', 'E26', 'E34', 'E36', 
                   'E40', 'E45', 'E52', 'E58', 'E62', 'E66', 'E70', 
                   'E72', 'E75', 'E83', 'E84', 'E92', 'E96', 'E104', 
                   'E108', 'E109', 'E116', 'E124', 'E57', 'E100', 'Cz']

            channels_subset = ['E11', 'E28', 'E20', 'E6', 'E118', 'E117', 'E40', 'E36', 'E37', 'Cz', 'E87', 'E104', 'E109', 'E42',
                            'E54', 'E55', 'E79', 'E93', 'E61', 'E62', 'E78', 'E72']

            missing_channels = [ch for ch in channels_subset if ch not in raw.info['ch_names']]
            if len(missing_channels) > 0:
                continue

            
            raw.set_eeg_reference(ref_channels=['E57', 'E100'], projection=False)
            raw = raw.pick_channels(ch_names = channels_subset)

            raw.filter(l_freq = 0.5, h_freq = 50)
            raw.notch_filter(freqs=[60])

            fs = 128
            raw.resample(fs)
            
            raw, valid = remove_artifacts(raw, 0.90)
            if not valid:
                continue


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
                tmin=-0.2, tmax=0.8,
                baseline=(-0.2, 0.8),
                reject_by_annotation=True,
                preload=True
            )



            # Time data and norm
            x_t = epochs.get_data()[:, :, :-1]

            subject_labels = np.array([s_id_to_label[pid]] * x_t.shape[0])
            task_labels = np.array([t_event_to_label[cod_to_event[e]] for e in epochs.events[:, 2]])
            run_labels = np.array([run] * x_t.shape[0])

            if len(task_labels) != len(epochs.events):
                raise ValueError(f"Warning: Mismatch in number of events for participant {pid} run {run}.")

            X_f, f, _ = compute_spectrogram(x_t, nfft= 127,  step_size=10, segment_size=64, fs = raw.info["sfreq"])

            X_f = reduce_bands(X_f, f)
            N, C, F, T = X_f.shape
            X_f = torch.from_numpy(X_f)

            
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
