import os
import csv
import torch
import mne
import numpy as np
from math import ceil
from tqdm import tqdm
import matplotlib.pyplot as plt

mne.set_log_level('ERROR')

# List of all available tasks in the dataset:
# - "RestingState": Baseline resting-state recording
# - "surroundSupp_run-1" and "surroundSupp_run-2": Surround suppression visual tasks
# - "DespicableMe": Movie-watching task (Despicable Me)
# - "DiaryOfAWimpyKid": Movie-watching task (Diary of a Wimpy Kid)
# - "FunwithFractals": Visual fractal exploration
# - "ThePresent": Short film viewing task (The Present)
# - "contrastChangeDetection_run-1", "run-2", "run-3": Contrast change detection tasks
# - "seqLearning8target": Sequential visual learning task with 8 target classes
# - "symbolSearch": Visual symbol search task (attention and processing speed)

# === CONFIGURATION ===

DATA_ROOT = "/mnt/rita_dati/zips"
RELEASE_NAMES = [
    'ds005505', 'ds005506', 'ds005507', 'ds005508', 'ds005509',
    'ds005510', 'ds005511', 'ds005512', 'ds005514', 'ds005515', 'ds005516'
]
TASK_NAMES = ["DespicableMe", "DiaryOfAWimpyKid", "FunwithFractals", "ThePresent"] #"RestingState", 
KEY_MOMENTS_BY_MOVIE = {
    "DespicableMe": [(55, 75), (80, 160)], # Relaxation, serenity
    "DiaryOfAWimpyKid": [(10, 30), (32, 42), (50, 60), (70, 80), (82, 110)], # Embarrassment, anxiety
    "FunwithFractals": [(100, 170), (180, 250), (260, 280)], # Attention, geometrical visualization
    "ThePresent": [(55, 85), (100, 120), (175, 195)], # Interpersonal empathy functioning
}
OUTPUT_PATH = "/mnt/rita_dati/movieWatching_data"

NUM_SUB_TEST_CHUNK = 25
NUM_SUB_TRAIN_CHUNKS = 5



def load_participant_ids(tsv_path, task_name=None):
    """Extract participant IDs from a TSV file."""
    ids = []
    with open(tsv_path, 'r') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            if task_name is None or row.get(task_name) == "available":
                ids.append(row['participant_id'])
    return ids

def add_annotations_from_intervals(raw, intervals, window_size=10.0, new_label="custom_event"):
    raw_copy = raw.copy()
    ann = raw_copy.annotations

    video_start_time = ann.onset[np.array(ann.description) == "video_start"]
    if len(video_start_time) == 0:
        raise ValueError("Nessuna annotazione 'video_start' trovata.")
    video_start_time = video_start_time[0] 

    new_onsets = []
    for start, end in intervals:
        t = video_start_time + start
        while t + window_size <= video_start_time + end:
            new_onsets.append(t)
            t += window_size

    new_annot = mne.Annotations(
        onset=new_onsets,
        duration=[0.0] * len(new_onsets), 
        description=[new_label] * len(new_onsets)
    )

    raw_copy.set_annotations(raw_copy.annotations + new_annot)
    return raw_copy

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
    participant_ids = load_participant_ids(tsv_path, task_name=None)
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
        task_labels = []
        for t_name in TASK_NAMES:

            eeg_file_path = os.path.join(
                DATA_ROOT, release_name, pid, "eeg",
                f"{pid}_task-{t_name}_eeg.set"
            )

            if not os.path.exists(eeg_file_path):
                continue

            raw = mne.io.read_raw_eeglab(eeg_file_path, preload=True)
            if raw.info['nchan'] != 129:
                continue

            intervals = KEY_MOMENTS_BY_MOVIE[t_name]
            raw = add_annotations_from_intervals(raw, intervals, 10, "clip_start")            

            events, event_id = mne.events_from_annotations(raw)
            epochs = mne.Epochs(
                raw, events, event_id={'clip_start': event_id['clip_start']},
                tmin=0, tmax=10,
                baseline=None,
                reject_by_annotation=True,
                preload=True
            )
            
            # Assign numeric labels to the tasks
            tasks_ids = [f"{t_name}/{i}" for i in range(len(epochs.events))]
            for id in tasks_ids:
                if id not in t_id_to_label:            
                    t_id_to_label[id] = t_counter
                    t_label_to_id[t_counter] = id
                    t_counter += 1

            task_labels = [t_id_to_label[id] for id in tasks_ids]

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
    save_chunk(epoch_data, subjects, tasks, t_label_to_id, OUTPUT_PATH, current_chunk_index)