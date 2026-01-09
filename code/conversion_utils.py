import numpy as np
import torch
from torch.nn import functional as F

@torch.inference_mode(True)
def sample_latents(loader, subject_latents, task_latents, target_subject, target_task, 
                   n=2000, specific_task='all', specific_subject='all'):

    if isinstance(specific_subject, int):
        convert_task_latents = task_latents[(loader.subjects == specific_subject) & (loader.tasks == target_task)]
    elif specific_subject == 'all':
        convert_task_latents = task_latents[loader.tasks == target_task]
    elif specific_subject == 'same':
        convert_task_latents = task_latents[(loader.subjects == target_subject) & (loader.tasks == target_task)]
    elif specific_subject == 'different':
        convert_task_latents = task_latents[(loader.subjects != target_subject) & (loader.tasks == target_task)]
    else:
        raise ValueError('specific_subject must be one of [#subject_class_label#, all, same, different]')

    if isinstance(specific_task, int):
        convert_subject_latents = subject_latents[(loader.subjects == target_subject) & (loader.tasks == specific_task)]
    elif specific_task == 'all':
        convert_subject_latents = subject_latents[loader.subjects == target_subject]
    elif specific_task == 'same':
        convert_subject_latents = subject_latents[(loader.subjects == target_subject) & (loader.tasks == target_task)]
    elif specific_task == 'different':
        convert_subject_latents = subject_latents[(loader.subjects == target_subject) & (loader.tasks != target_task)]
    else:
        raise ValueError('specific_task must be one of [#task_class_label#, all, same, different]')

    # Conta
    num_task_latents = convert_task_latents.shape[0]
    num_subject_latents = convert_subject_latents.shape[0]

    if num_task_latents == 0 or num_subject_latents == 0:
        return None, None


    if num_task_latents < n:
        task_permute_idxs = np.random.randint(0, num_task_latents, size=n)
    else:
        task_permute_idxs = np.random.permutation(num_task_latents)[:n]
    convert_task_latents = convert_task_latents[task_permute_idxs]


    if num_subject_latents < n:
        subject_permute_idxs = np.random.randint(0, num_subject_latents, size=n)
    else:
        subject_permute_idxs = np.random.permutation(num_subject_latents)[:n]
    convert_subject_latents = convert_subject_latents[subject_permute_idxs]

    return convert_subject_latents, convert_task_latents


@torch.inference_mode(True)
def reconstruct(model, convert_subject_latents, convert_task_latents, batch_size=2048):
    num_latents = convert_subject_latents.shape[0]
    num_batches = int(np.ceil(num_latents / batch_size))
    convert_subject_latents = torch.unflatten(torch.tensor(convert_subject_latents, device='cuda'), 1, (model.sub_latent_dim, model.latent_seqs))
    convert_task_latents = torch.unflatten(torch.tensor(convert_task_latents, device='cuda'), 1, (model.task_latent_dim, model.latent_seqs))
    reconstructions = []
    for i in range(num_batches):
        start_idx = i * batch_size
        end_idx = (i+1) * batch_size
        x_dict = {'s': convert_subject_latents[start_idx:end_idx], 't': convert_task_latents[start_idx:end_idx]}
        x_dict = model.get_x_hat(x_dict)
        reconstructions.append(x_dict['x_hat'])
    return torch.cat(reconstructions, dim=0)

@torch.inference_mode(True)
def get_reconstructed_erps(model, loader, subject_latents, task_latents, t_spec, s_spec, target_subject, target_task, n):

    baseline = (-0.2, 0)
    epoch_window = (-0.2, 0.8)
    
    baseline_start, baseline_end = baseline
    
    baseline_start = baseline_start - epoch_window[0]
    baseline_end = baseline_end - epoch_window[0]
    
    baseline_start = int(baseline_start * model.time_resolution)
    baseline_end = int(baseline_end * model.time_resolution)

    
    convert_subject_latents, convert_task_latents = sample_latents(loader, subject_latents, task_latents, target_subject, target_task, n=n, specific_task=t_spec, specific_subject=s_spec)
    if convert_subject_latents is None or convert_task_latents is None:
        return None
    
    reconstructions = reconstruct(model, convert_subject_latents, convert_task_latents)
    reconstructions = reconstructions*loader.data_std + loader.data_mean
    baseline = reconstructions[:, :, baseline_start:baseline_end].mean(2, keepdim=True)
    reconstructions = reconstructions - baseline
    reconstructed_erp = reconstructions.mean(0)

    return reconstructed_erp

@torch.inference_mode(True)
def get_conversion_results(model, loader, subject_latents, task_latents, target_subject, target_task, channel, n):
    real_erp = loader.data[(loader.subjects == target_subject) & (loader.tasks == target_task)]
    real_erp = real_erp.cuda() * loader.data_std + loader.data_mean
    real_erp = real_erp.mean(0)

    recon_erp_ss = get_reconstructed_erps(model, loader, subject_latents, task_latents, 'same', 'same', target_subject, target_task, n)
    recon_erp_sd = get_reconstructed_erps(model, loader, subject_latents, task_latents, 'same', 'different', target_subject, target_task, n)
    recon_erp_ds = get_reconstructed_erps(model, loader, subject_latents, task_latents, 'different', 'same', target_subject, target_task, n)
    recon_erp_dd = get_reconstructed_erps(model, loader, subject_latents, task_latents, 'different', 'different', target_subject, target_task, n)

    if recon_erp_ss is not None:
        ss_mse = F.mse_loss(recon_erp_ss[channel], real_erp[channel])
    else:
        ss_mse = torch.tensor(-1.0, device=real_erp.device)

    if recon_erp_sd is not None:
        sd_mse = F.mse_loss(recon_erp_sd[channel], real_erp[channel])
    else:
        sd_mse = torch.tensor(-1.0, device=real_erp.device)

    if recon_erp_ds is not None:
        ds_mse = F.mse_loss(recon_erp_ds[channel], real_erp[channel])
    else:
        ds_mse = torch.tensor(-1.0, device=real_erp.device)

    if recon_erp_dd is not None:
        dd_mse = F.mse_loss(recon_erp_dd[channel], real_erp[channel])
    else:
        dd_mse = torch.tensor(-1.0, device=real_erp.device)
    
    return ss_mse, sd_mse, ds_mse, dd_mse

@torch.inference_mode(True)
def get_full_conversion_results(model, test_loader, subject_latents, task_latents, N):
    channel_names = [f'E{i}' for i in range(1, 129)] + ['Cz']
    channel = 3

    ss_mses, sd_mses, ds_mses, dd_mses = [], [], [], []
    mse_results = {}

    for target_subject in test_loader.unique_subjects:
        for target_task in test_loader.unique_tasks:
            

            ss_mse, sd_mse, ds_mse, dd_mse = get_conversion_results(
                model, test_loader, subject_latents, task_latents,
                target_subject, target_task, channel, N
            )

            paradigm_name = test_loader.task_to_label[target_task]


            mse_results[f'MSE/test/{paradigm_name}/{target_subject}/ss'] = ss_mse
            mse_results[f'MSE/test/{paradigm_name}/{target_subject}/sd'] = sd_mse
            mse_results[f'MSE/test/{paradigm_name}/{target_subject}/ds'] = ds_mse
            mse_results[f'MSE/test/{paradigm_name}/{target_subject}/dd'] = dd_mse
            ss_mses.append(ss_mse)
            sd_mses.append(sd_mse)
            ds_mses.append(ds_mse)
            dd_mses.append(dd_mse)



    for target_subject in test_loader.unique_subjects:
        ss_results, sd_results, ds_results, dd_results = [], [], [], []
        for target_task in test_loader.unique_tasks:
            paradigm_name = test_loader.task_to_label[target_task].split('/')[0]
            ss_results.append(mse_results[f'MSE/test/{paradigm_name}/{target_subject}/ss'])
            sd_results.append(mse_results[f'MSE/test/{paradigm_name}/{target_subject}/sd'])
            ds_results.append(mse_results[f'MSE/test/{paradigm_name}/{target_subject}/ds'])
            dd_results.append(mse_results[f'MSE/test/{paradigm_name}/{target_subject}/dd'])

        mse_results[f'MSE/test/mean/{target_subject}/ss'] = torch.mean(torch.stack(ss_results))
        mse_results[f'MSE/test/mean/{target_subject}/sd'] = torch.mean(torch.stack(sd_results))
        mse_results[f'MSE/test/mean/{target_subject}/ds'] = torch.mean(torch.stack(ds_results))
        mse_results[f'MSE/test/mean/{target_subject}/dd'] = torch.mean(torch.stack(dd_results))

    # Calcolo media per paradigma
    for target_task in test_loader.unique_tasks:
        paradigm_name = test_loader.task_to_label[target_task].split('/')[0]
        ss_results, sd_results, ds_results, dd_results = [], [], [], []
        for target_subject in test_loader.unique_subjects:
            ss_results.append(mse_results[f'MSE/test/{paradigm_name}/{target_subject}/ss'])
            sd_results.append(mse_results[f'MSE/test/{paradigm_name}/{target_subject}/sd'])
            ds_results.append(mse_results[f'MSE/test/{paradigm_name}/{target_subject}/ds'])
            dd_results.append(mse_results[f'MSE/test/{paradigm_name}/{target_subject}/dd'])

        mse_results[f'MSE/test/mean/{paradigm_name}/ss'] = torch.mean(torch.stack(ss_results))
        mse_results[f'MSE/test/mean/{paradigm_name}/sd'] = torch.mean(torch.stack(sd_results))
        mse_results[f'MSE/test/mean/{paradigm_name}/ds'] = torch.mean(torch.stack(ds_results))
        mse_results[f'MSE/test/mean/{paradigm_name}/dd'] = torch.mean(torch.stack(dd_results))


    mse_results['MSE/test/mean/ss'] = torch.mean(torch.stack(ss_mses))
    mse_results['MSE/test/mean/sd'] = torch.mean(torch.stack(sd_mses))
    mse_results['MSE/test/mean/ds'] = torch.mean(torch.stack(ds_mses))
    mse_results['MSE/test/mean/dd'] = torch.mean(torch.stack(dd_mses))

    return mse_results