import os
import torch
import mne
import numpy as np
from tqdm import tqdm
from preparation_utils import compute_spectrogram, reduce_bands, remove_artifacts_EOG

mne.set_log_level("ERROR")

# ==========================
# CONFIGURAZIONE
# ==========================
ROOT = "/mnt/rita_dati/MI_data2a/"
OUTPUT_PATH = "/mnt/rita_dati/MI2a_preprocessed_full/"
SUBJECTS = [f"A0{i}" for i in range(1, 10)]  # A01–A09
FILES = ["T"]  # Training / Evaluation
PARTICIPANTS_PER_CHUNK = 7 
SEGMENT_LENGTH = 1.0  
TEST_SUBJECTS = 2  
FS_TARGET = 128 

# ==========================
# MAPPATURA EVENTI
# ==========================
EVENT_ID_MAP = {
    '769': 0,  # left hand
    '770': 1,  # right hand
    '771': 2,  # feet
    '772': 3,  # tongue
}

LABEL_TO_EVENT = {
    0: "left_hand",
    1: "right_hand",
    2: "feet",
    3: "tongue"
}

'''
LABEL_TO_EVENT = {
    0: "left_hand",
    1: "right_hand"
}
'''
# ==========================
# FUNZIONI DI SUPPORTO
# ==========================
def split_epochs(epochs, labels, segment_length=2.0):
    sfreq = epochs.info["sfreq"]
    samples_per_segment = int(segment_length * sfreq)

    new_data, new_labels = [], []
    for ep, label in zip(epochs.get_data(), labels):
        n_times = ep.shape[1]
        n_segments = n_times // samples_per_segment
        for i in range(n_segments):
            start = i * samples_per_segment
            stop = start + samples_per_segment
            new_data.append(ep[:, start:stop])
            new_labels.append(label)
    new_data = np.array(new_data)
    new_labels = np.array(new_labels)
    return new_data, new_labels


def save_chunk(output_path, epoch_data_t, epoch_data_f, subj_labels, task_labels, run_labels, chunk_index, test=False):
    file_name = "test_data.pt" if test else f"train_data_{chunk_index}.pt"
    file_path = os.path.join(output_path, file_name)

    data_tensor_t = torch.from_numpy(np.concatenate(epoch_data_t, axis=0))
    data_tensor_f = torch.from_numpy(np.concatenate(epoch_data_f, axis=0)) if len(epoch_data_f) > 0 else torch.tensor([])

    subject_tensor = torch.from_numpy(np.concatenate(subj_labels, axis=0))
    task_tensor = torch.from_numpy(np.concatenate(task_labels, axis=0))
    run_tensor = torch.from_numpy(np.concatenate(run_labels, axis=0))

    torch.save({
        "data_t": data_tensor_t,
        "data_f": data_tensor_f,
        "subjects": subject_tensor,
        "tasks": task_tensor,
        "runs": run_tensor,
        "labels": LABEL_TO_EVENT
    }, file_path)
    tqdm.write(f"Saved: {file_path}")

    epoch_data_t.clear()
    epoch_data_f.clear()
    subj_labels.clear()
    task_labels.clear()
    run_labels.clear()


os.makedirs(OUTPUT_PATH, exist_ok=True)

epoch_data_t, epoch_data_f = [], []
subject_data, task_data, run_data = [], [], []
current_chunk_index = 0
processed_subjects = 0
test_created = False

for s_idx, subj in enumerate(tqdm(SUBJECTS, desc="Processing subjects")):
    for session in FILES:
        file_path = os.path.join(ROOT, f"{subj}{session}.gdf")
        if not os.path.exists(file_path):
            tqdm.write(f"Missing file: {file_path}")
            continue

        raw = mne.io.read_raw_gdf(file_path, preload=True)

        raw.filter(0.5, 50)
        raw.notch_filter(50)
        raw.resample(FS_TARGET)
        raw, valid = remove_artifacts_EOG(raw)
        valid = True
        if not valid:
            continue
        
        eog_chs = ['EOG-left', 'EOG-central', 'EOG-right']
        raw.drop_channels(eog_chs)
        
        events, ev_id = mne.events_from_annotations(raw, event_id = EVENT_ID_MAP)
        labels = np.array([e[2] for e in events])

        epochs = mne.Epochs(raw, events, event_id=None, tmin=1, tmax=4, baseline=None, preload=True)
        x_t, t_labels = split_epochs(epochs, labels, segment_length=SEGMENT_LENGTH)

        # Spettrogramma
        X_f, f, _ = compute_spectrogram(x_t, nfft=127, step_size=10, segment_size=64, fs=raw.info["sfreq"])
        X_f = reduce_bands(X_f, f)
        X_f = np.log(X_f + 1e-8)
        X_f = (X_f - np.mean(X_f, axis=(2, 3), keepdims=True)) / (np.std(X_f, axis=(2, 3), keepdims=True) + 1e-10)

        epoch_data_t.append(x_t)
        epoch_data_f.append(X_f)
        subject_data.append(np.array([s_idx] * x_t.shape[0]))
        task_data.append(t_labels)
        run_data.append(np.array([1 if session == "T" else 2] * x_t.shape[0]))

    processed_subjects += 1


    if not test_created and processed_subjects == TEST_SUBJECTS:
        save_chunk(OUTPUT_PATH, epoch_data_t, epoch_data_f, subject_data, task_data, run_data, current_chunk_index, test=True)
        test_created = True
        processed_subjects = 0
    elif processed_subjects % PARTICIPANTS_PER_CHUNK == 0:
        current_chunk_index += 1
        save_chunk(OUTPUT_PATH, epoch_data_t, epoch_data_f, subject_data, task_data, run_data, current_chunk_index)

if epoch_data_t:
    save_chunk(OUTPUT_PATH, epoch_data_t, epoch_data_f, subject_data, task_data, run_data, current_chunk_index)
