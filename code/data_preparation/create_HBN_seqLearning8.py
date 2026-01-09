import os
import csv
import torch
import mne
import numpy as np
from math import ceil
from tqdm import tqdm

mne.set_log_level('ERROR')

# === CONFIGURATION ===

DATA_ROOT = "/mnt/rita_dati/zips"
RELEASE_NAMES = [
    'ds005505', 'ds005506', 'ds005507', 'ds005508', 'ds005509',
    'ds005510', 'ds005511', 'ds005512', 'ds005514', 'ds005515', 'ds005516'
]
TASK_NAME = "seqLearning8target"
OUTPUT_PATH = "/mnt/rita_dati/seqLearning_data"

NUM_SUB_TEST_CHUNK = 25
NUM_SUB_TRAIN_CHUNKS = 3

ID_TO_EVENT = {
    "dot_no1_ON": 3, "dot_no2_ON": 5, "dot_no3_ON": 7, "dot_no4_ON": 9,
    "dot_no5_ON": 11, "dot_no6_ON": 13, "dot_no7_ON": 15, "dot_no8_ON": 17
}

EVENT_TO_ID = {v: k for k, v in ID_TO_EVENT.items()}


def load_participant_ids(tsv_path, task_name=None):
    """Extract participant IDs from a TSV file."""
    ids = []
    with open(tsv_path, 'r') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            if task_name is None or row.get(task_name) == "available":
                ids.append(row['participant_id'])
    return ids


def save_chunk(epoch_data, subject_labels, task_labels, run_labels, t_label_to_id, output_path, chunk_index):
    """Save a chunk of processed data to disk."""
    if chunk_index == 0:
        chunk_file = os.path.join(output_path, f"test_data.pt")
    else:
        chunk_file = os.path.join(output_path, f"train_data_{chunk_index}.pt")

    data_tensor = torch.from_numpy(np.concatenate(epoch_data, axis=0))
    subject_tensor = torch.from_numpy(np.concatenate(subject_labels, axis=0))
    task_tensor = torch.from_numpy(np.concatenate(task_labels, axis=0))
    run_tensor = torch.from_numpy(np.concatenate(run_labels, axis=0))

    torch.save({
        "data": data_tensor,
        "subjects": subject_tensor,
        "tasks": task_tensor,
        "runs": run_tensor,
        "labels": t_label_to_id
    }, chunk_file)

    epoch_data.clear()
    subject_labels.clear()
    task_labels.clear()
    run_labels.clear() 
    tqdm.write(f"Chunk saved: /mnt/rita_dati/{chunk_file}")

    


# === INITIALIZATION ===

epoch_data = []
subjects = []
tasks = []
runs = []

s_id_to_label = {}
participant_counter = 0
participants_by_release = {}

# Assign numeric ID to each participant across all releases
for release in RELEASE_NAMES:
    tsv_path = os.path.join(DATA_ROOT, release, "participants.tsv")
    participant_ids = load_participant_ids(tsv_path, task_name=TASK_NAME)
    participants_by_release[release] = participant_ids

    for pid in participant_ids:
        if pid not in s_id_to_label:
            s_id_to_label[pid] = participant_counter
            participant_counter += 1

PARTICIPANTS_PER_CHUNK = max(1, ceil((participant_counter-NUM_SUB_TEST_CHUNK) / NUM_SUB_TRAIN_CHUNKS))

# Task encoding maps
t_id_to_label = {}
t_label_to_id = {}
t_counter = 0

test_created = False
processed_participants = 0
current_chunk_index = 0

# === PROCESSING ===

for release_name, participant_ids in participants_by_release.items():
    for pid in tqdm(participant_ids, desc=f"Release: {release_name}"):

        eeg_file_path = os.path.join(
            DATA_ROOT, release_name, pid, "eeg",
            f"{pid}_task-{TASK_NAME}_eeg.set"
        )

        if not os.path.exists(eeg_file_path):
            continue

        raw = mne.io.read_raw_eeglab(eeg_file_path, preload=True)

        if raw.info['nchan'] != 129:
            continue
        
        raw.notch_filter(freqs=60).resample(250)
        events, _ = mne.events_from_annotations(raw)

        epochs = mne.Epochs(
            raw, events, event_id=ID_TO_EVENT,
            tmin=-0.44, tmax=0.58,
            baseline=(-0.44, 0.0),
            reject_by_annotation=True,
            preload=True
        )

        event_codes = epochs.events[:, -1]
        unique_event_codes = sorted(set(event_codes))

        # Assign numeric labels to the tasks
        for code in unique_event_codes:
            if EVENT_TO_ID[code] not in t_id_to_label:            
                t_id_to_label[EVENT_TO_ID[code]] = t_counter
                t_label_to_id[t_counter] = EVENT_TO_ID[code]
                t_counter += 1

        task_labels = [t_id_to_label[EVENT_TO_ID[cod]] for cod in event_codes]

        epoch_array = epochs.get_data()
        subject_labels = np.array([s_id_to_label[pid]] * epoch_array.shape[0])

        epoch_data.append(epoch_array)
        subjects.append(np.array(subject_labels))
        tasks.append(np.array(task_labels))
        runs.append(np.array([1] * epoch_array.shape[0]))

        processed_participants += 1

        
        if test_created and (processed_participants % PARTICIPANTS_PER_CHUNK == 0):
            save_chunk(epoch_data, subjects, tasks, runs, t_label_to_id, OUTPUT_PATH, current_chunk_index)    
                     
            current_chunk_index += 1
        elif not test_created and (processed_participants == NUM_SUB_TEST_CHUNK):
            save_chunk(epoch_data, subjects, tasks, runs, t_label_to_id, OUTPUT_PATH, current_chunk_index)
            current_chunk_index += 1
            processed_participants = 0
            test_created = True

        

        


        
        

# === FINAL SAVE (if remaining data exists) ===

if epoch_data:
    save_chunk(epoch_data, subjects, tasks, runs, t_label_to_id, OUTPUT_PATH, current_chunk_index)
