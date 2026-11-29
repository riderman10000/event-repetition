import os 
import torch
import time
import glob
import numpy as np
import pandas as pd 
import itertools 

import cv2 

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt 

# your existing imports
from repnet.model import RepNet
from repnet import plots
import event_tools.tools as tl
import event_tools.e2v as e2v  # only if you still want to use vectorized 

# --------------------- Configs (tune these) --------------------- #
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WIDTH = HEIGHT = 128
FPS = 120
FRAME_INTERVAL_US = int(1e6 / FPS)  # microseconds per frame
LIF_TAU = 20e-3           # seconds; used to compute decay per frame
PIXEL_LIF_THRESHOLD = 0.1 # threshold for pixel-LIF (tune)
PROJ_THRESHOLD = None     # adaptive if None (set below)
STDP_TRAIN = True        # set True to train weights with STDP over dataset (separate stage)
STDP_PARAMS = dict(
    decay=0.1, tau_pre=20.0, tau_post=20.0,
    A_plus=1.0, A_minus=0.8, lr=1e-4, 
    w_init=0.2, w_max=0.8, w_min=0.001,
    normalize=False, refractory=1, debug_interval=10
)
WEIGHTS_PATH = './ssn.pth'  # your RepNet weights
OUT_VISUALIZATIONS_DIR = "./plots-stdp-wts/"

# ---------------- Save/Load STDP weights ---------------- #
def save_projection_weights(path, w_horiz, w_vert):
    torch.save({
        'w_h': w_horiz.detach().cpu(),
        'w_v': w_vert.detach().cpu()
    }, path)
    print(f"[+] Saved projection weights -> {path}")


def load_projection_weights(path, device=device):
    ckpt = torch.load(path, map_location=device)
    print(f"[+] Loaded projection weights <- {path}")
    return ckpt['w_h'].to(device), ckpt['w_v'].to(device)


# ----------------------- Model loader --------------------------- #
def load_model(path, device):
    model = RepNet(encoder=False)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model.to(device)


# ---------------- pixel-level LIF: events -> binary spikes frames ---- #
def get_event_frames_lif(
    events, width=WIDTH, height=HEIGHT, 
    frame_interval_us=FRAME_INTERVAL_US,
    decay_tau=20e-3, pixel_lif_threshold = 0.1, # threshold for pixel-LIF (tune)
    device=device, visualize=False):
    """
    Convert event stream to per-pixel LIF spike frames.
    events: Tensor [N,3] (timestamp [µs], x, y)
    returns: spikes [T, H, W] (binary)
    """
    # events assumed torch tensor on cpu or device
    if not isinstance(events, torch.Tensor):
        events = torch.tensor(events, device=device)
    else:
        events = events.to(device)

    timestamps = events[:, 0]
    xs = events[:, 1].long()
    ys = events[:, 2].long()

    # compute frame indices
    min_time = timestamps[0]
    relative_times = timestamps - min_time
    frame_indices = (relative_times // frame_interval_us).long()
    num_frames = int(frame_indices.max().item()) + 1 # capture the maximum frame indicies 

    # membrane potentials (pixel-level) and output spikes
    V = torch.zeros((height, width), device=device)
    spikes = torch.zeros((num_frames, height, width), device=device)

    dt = frame_interval_us * 1e-6  # frame dt in seconds
    decay = torch.exp(torch.tensor(-dt / decay_tau, device=device))

    # process events binned by frame index (vectorized index_put)
    # create per-frame coordinate lists
    frames_index = frame_indices
    # accumulate counts per frame pixel
    frames_pixels = torch.zeros((num_frames, height, width), device=device)
    frames_pixels.index_put_((frames_index, ys, xs), torch.ones_like(xs, dtype=torch.float, device=device), accumulate=True)

    # now iterate over frames and run LIF per pixel (vectorized)
    for t in range(num_frames):
        I_t = frames_pixels[t]           # input current per pixel (counts)
        # integrate + leak
        V = V * decay + I_t
        # spike when potential crosses threshold
        spk_mask = (V >= pixel_lif_threshold)
        spikes[t][spk_mask] = 1.0
        # reset potentials where spiked
        V[spk_mask] = 0.0

        if visualize and (t % 10 == 0 or t == num_frames-1):
            import matplotlib.pyplot as plt
            plt.imshow(spikes[t].cpu().numpy(), cmap='gray')
            plt.title(f"Pixel LIF spikes t={t}")
            plt.pause(0.01)

    return spikes  # [T, H, W]

import matplotlib.pyplot as plt
import torch

def plot_raster_and_rate(spikes, avg_spike_list=None, title="Spiking Activity"):
    """
    Plot raster (top) and firing rate curve (bottom).

    Args:
        spikes: torch.Tensor [T, N] (time × neurons), with 0/1 spikes
        avg_spike_list: list of average firing rates over time intervals
        title: figure title
    """
    if isinstance(spikes, torch.Tensor):
        spikes = spikes.cpu()

    T, N = spikes.shape  # time steps, neurons

    # Raster data
    times, neuron_ids = spikes.nonzero(as_tuple=True)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                             gridspec_kw={'height_ratios': [3, 1]})

    # --- Raster Plot ---
    axes[0].scatter(times, neuron_ids, s=2, c="black")
    axes[0].set_ylabel("Neuron index")
    axes[0].set_title(f"{title} - Raster Plot")

    # --- Firing Rate ---
    if avg_spike_list is None:
        # Compute simple firing rate over time (spikes per timestep, averaged across neurons)
        firing_rate = spikes.mean(dim=1)
        axes[1].plot(firing_rate.numpy(), color="tab:blue")
        axes[1].set_ylabel("Firing rate")
    else:
        axes[1].plot(avg_spike_list, color="tab:red")
        axes[1].set_ylabel("Avg firing rate (per interval)")

    axes[1].set_xlabel("Time (frames)")
    axes[1].set_title("Firing Rate Over Time")

    plt.tight_layout()
    raster_plot = title+"/raster" #+ ".png"
    plt.title(raster_plot)
    plt.savefig(raster_plot)
    plt.show()


# -------------- projection LIF + vectorized STDP (horizontal + vertical) -------------- #
def encode_spikes_lif_stdp_vectorized(frames, train=False, params=STDP_PARAMS, device=device,
                                      w_h_init=None, w_v_init=None, proj_threshold=PROJ_THRESHOLD, file_name = None):
    """
    frames: [T, H, W] binary spikes (pixel-level) as returned by get_event_frames_lif
    Returns:
      spikes_proj: [T, W+H] (concat horizontal W then vertical H)
      w_horiz, w_vert: final weight matrices [H, W]
    If train==False, no STDP updates are applied (weights remain either init or w_init).
    """
    T, H, W = frames.shape
    frames = frames.to(device).float()

    # Unpack params with sane defaults if missing
    decay = params.get("decay", 0.95)
    tau_pre = params.get("tau_pre", 20.0)
    tau_post = params.get("tau_post", 20.0)
    A_plus = params.get("A_plus", 1.0)
    A_minus = params.get("A_minus", 1.1)
    lr = params.get("lr", 1e-4)
    w_init = params.get("w_init", 0.01)
    w_max = params.get("w_max", 0.2)
    w_min = params.get("w_min", 0.001)
    normalize = params.get("normalize", True)
    refractory = params.get("refractory", 1)
    debug_interval = params.get("debug_interval", 200)
    eps = 1e-12
    K = params.get("K", 5)

    # Initialize weights if not provided
    if w_h_init is None:
        w_horiz = torch.rand((H, W), device=device) * w_init
        # w_horiz = torch.ones((H, W), device=device) * w_init
    else:
        w_horiz = w_h_init.to(device).clone()

    if w_v_init is None:
        w_vert = torch.rand((H, W), device=device) * w_init
        # w_vert = torch.ones((H, W), device=device) * w_init
    else:
        w_vert = w_v_init.to(device).clone()

    # Membrane potentials for projection neurons
    Vh = torch.zeros((1, W), device=device)  # horizontal neurons (one per column)
    Vv = torch.zeros((1, H), device=device)  # vertical neurons (one per row)

    # refractory counters
    ref_h = torch.zeros_like(Vh, dtype=torch.int32)
    ref_v = torch.zeros_like(Vv, dtype=torch.int32)

    # STDP traces
    pre_trace = torch.zeros((H, W), device=device)
    post_trace_h = torch.zeros((1, W), device=device)
    post_trace_v = torch.zeros((1, H), device=device)

    pre_decay = torch.exp(torch.tensor(-1.0 / tau_pre, device=device))
    post_decay = torch.exp(torch.tensor(-1.0 / tau_post, device=device))

    # Adaptive proj threshold if None
    if proj_threshold is None:
        avg_frame = frames.mean().item()  # average spikes per pixel across whole clip
        # estimate reasonable threshold: scale with H and init weights
        # proj_threshold = max(0.5, avg_frame * H * w_init * 5.0)
        proj_threshold = max(0.5, avg_frame * H * w_init * K)
        print(f"proj_threshold: {proj_threshold}, avg_frame: {avg_frame} ")

    spikes_out = []
    running_spk_rate_h = 0.0
    running_spk_rate_v = 0.0


    avg_spike_list = []
    for t in range(T):
        x = frames[t]  # [H, W]

        # compute inputs: elementwise multiply + sum over pooling axis
        horiz_input = (w_horiz * x).sum(dim=0, keepdim=True)      # [1, W]
        vert_input  = (w_vert  * x).sum(dim=1, keepdim=True).T    # [1, H]

        # membrane update
        Vh = Vh * decay + horiz_input
        Vv = Vv * decay + vert_input

        # refractory gating
        can_spike_h = (ref_h <= 0)
        can_spike_v = (ref_v <= 0)

        # spike generation
        spk_h = ((Vh > proj_threshold) & can_spike_h).float()  # [1,W]
        spk_v = ((Vv > proj_threshold) & can_spike_v).float()  # [1,H]

        spikes_out.append(torch.cat([spk_h, spk_v], dim=-1))

        # update refractory counters
        if refractory > 0:
            ref_h = torch.clamp(ref_h - 1, min=0)
            ref_v = torch.clamp(ref_v - 1, min=0)
            if spk_h.any():
                ref_h = ref_h.masked_fill(spk_h.bool(), refractory)
            if spk_v.any():
                ref_v = ref_v.masked_fill(spk_v.bool(), refractory)

        # update traces (vectorized)
        pre_trace.mul_(pre_decay).add_(x)           # [H, W]
        post_trace_h.mul_(post_decay).add_(spk_h)   # [1, W]
        post_trace_v.mul_(post_decay).add_(spk_v)   # [1, H]

        # STDP updates (vectorized)
        if train:
            # horizontal: LTP (pre_trace * post_spk) and LTD (x * post_trace_h)
            LTP_h = A_plus * (pre_trace * spk_h)      # [H,W] (post broadcast along rows)
            LTD_h = A_minus * (x * post_trace_h)      # [H,W]
            dw_h = lr * (LTP_h - LTD_h)
            w_horiz.add_(dw_h)

            # vertical
            LTP_v = A_plus * (pre_trace * spk_v.T)    # [H,W]
            LTD_v = A_minus * (x * post_trace_v.T)    # [H,W]
            dw_v = lr * (LTP_v - LTD_v)
            w_vert.add_(dw_v)

            # clamp & normalization
            w_horiz.clamp_(0.0, w_max)
            w_vert.clamp_(0.0, w_max)
            if normalize:
                col_sum = w_horiz.sum(dim=0, keepdim=True).clamp(min=eps)
                w_horiz /= col_sum
                row_sum = w_vert.sum(dim=1, keepdim=True).clamp(min=eps)
                w_vert /= row_sum

        # reset after spike
        Vh.masked_fill_(spk_h.bool(), 0.0)
        Vv.masked_fill_(spk_v.bool(), 0.0)

        # diagnostics
        running_spk_rate_h += spk_h.mean().item()
        running_spk_rate_v += spk_v.mean().item()
        if (t + 1) % STDP_PARAMS.get("debug_interval", 200) == 0 or t == T - 1:
            avg_h = running_spk_rate_h / STDP_PARAMS.get("debug_interval", 200)
            avg_v = running_spk_rate_v / STDP_PARAMS.get("debug_interval", 200)
            running_spk_rate_h = 0.0
            running_spk_rate_v = 0.0
            
            print(type(avg_h), avg_h)
            avg_spike_list.append(avg_h)
            print(f"[t={t+1}/{T}] spike-rate horiz={avg_h:.4f}, vert={avg_v:.4f}, w_h mean={w_horiz.mean():.4e}, std={w_horiz.std():.4e}")

    print(avg_spike_list)
    # plt.plot(avg_spike_list)
    # plt.title(file_name)
    # plt.show() 
    spikes = torch.cat(spikes_out, dim=0)  # [T, W+H]
    plot_raster_and_rate(spikes, title= f"{file_name}")
    
    # edited from here -- 
    # s is [T, W+H], reduce across neurons
    s = spikes.float().sum(dim=1)  # [T]
    s = s - s.mean()               # remove DC bias

    T = len(s)
    fps = 120  # or your true frame rate

    # FFT
    freqs = torch.fft.rfftfreq(T, d=1.0/fps).to(s.device)   # [T/2]
    fft_magnitude = torch.abs(torch.fft.rfft(s))           # [T/2]

    # ignore DC
    fft_magnitude[0] = 0
    peak_idx = torch.argmax(fft_magnitude)
    peak_freq = freqs[peak_idx].item()

    if peak_freq > 0:
        period_length = int(round(fps / peak_freq))  # frames per cycle
        count = T / period_length
    else:
        period_length, count = None, None

    count = T / period_length
    
    
    # return count, w_horiz, w_vert, avg_h, avg_v
    
    return spikes, w_horiz, w_vert, avg_h, avg_v


# ------------------ RepNet inference (no change) ------------------ #
def run_stride_inference(spikes, model, stride):
    # spikes: tensor [T, D] (D = W+H = 256)
    stride_frames = spikes[::stride]
    stride_frames = stride_frames[:(len(stride_frames) // 64) * 64]
    if len(stride_frames) < 64:
        return None

    period_lengths, periodicities, embeddings = [], [], []
    for i in range(0, len(stride_frames) - 63, 64):
        chunk = stride_frames[i:i+64].view(-1, 64, spikes.shape[1]).to(device)
        with torch.no_grad():
            p_len, p_score, emb = model(chunk)
            period_lengths.append(p_len[0].cpu())
            periodicities.append(p_score[0].cpu())
            embeddings.append(emb[0].cpu())

    period_lengths = torch.cat(period_lengths)
    periodicities = torch.cat(periodicities)
    embeddings = torch.cat(embeddings)

    confidence, period_length, period_count, periodicity_score = model.get_counts(
        period_lengths, periodicities, stride
    )
    return confidence, period_length, period_count, periodicity_score, embeddings


# -------------------------- Main --------------------------------- #
def main(model, event_csv_file, train_stdp=False, configs = None, train_iteration =None):
    start_time = time.time()
    events = tl.load_event_data(event_csv_file)  # returns numpy or list
    events_tensor = torch.tensor(events, dtype=torch.float32, device=device)

    # pixel-level LIF -> binary spikes [T, H, W]
    pixel_spikes = get_event_frames_lif(
        # events_tensor, width=WIDTH, height=HEIGHT,
        # frame_interval_us=FRAME_INTERVAL_US, 
        # decay_tau=LIF_TAU, pixel_lif_threshold = PIXEL_LIF_THRESHOLD,
        events_tensor, width=configs["width"], height=configs["height"],
        frame_interval_us=FRAME_INTERVAL_US, 
        decay_tau=configs["lif_tau"], 
        pixel_lif_threshold = configs["pixel_threshold"],
        device=device, visualize=False)
    # pixel_spikes = e2v.get_event_frames_vectorized_mod(events_tensor)

    save_dir = os.path.dirname(event_csv_file)
    _file_name = os.path.basename(event_csv_file).split(".")[0]
    save_file_dir = OUT_VISUALIZATIONS_DIR +"/"+ save_dir + "/"+_file_name 
    os.makedirs(save_file_dir, exist_ok=True)
    
    weights_file = "./spike_wt.pth"
    if train_iteration:
        weights_file = f"./spike_wt-{train_iteration}.pth"
        
    # Load initial weights if file exists
    # w_h_init, w_v_init = (None, None)
    w_h_init, w_v_init = (None, None)
    STDP_PARAMS["w_init"] = configs["w_init"]
    STDP_PARAMS["K"] = configs["K"]
    
    # if not train_stdp:
    # if train_stdp:
    try:
        w_h_init, w_v_init = load_projection_weights(weights_file, device=device)
        ...
    except FileNotFoundError:
        print("[!] No saved projection weights found, using random init")

    # projection LIF + STDP (horizontal + vertical)
    spikes_proj, w_h_final, w_v_final, avg_h, avg_v = encode_spikes_lif_stdp_vectorized(
        pixel_spikes, train=train_stdp,
        w_h_init=w_h_init, w_v_init=w_v_init,
        proj_threshold= configs["proj_threshold"],
        params=STDP_PARAMS, device=device, 
        file_name=save_file_dir)

    # Save weights if training
    if train_stdp:
        save_projection_weights(weights_file, w_h_final, w_v_final)

    # count = spikes_proj
    # _ = 0 
    
    # configs["count"] = round(count)
    # file_id = "train" if STDP_TRAIN else "test"
    # kfold_id = f"-k-{train_iteration}" if train_iteration else "" 
    # file_name = f"test-fixed-{file_id}{kfold_id}.csv"
    # df = pd.DataFrame(configs, index=[0])
    # if not os.path.exists(file_name):
    #     df.to_csv(file_name,index=False, na_rep= 0)
    # else: 
    #     pd.concat([pd.read_csv(file_name), df]).to_csv(file_name, na_rep= 0, index=False)
      
    
    # Smooth the projection spikes before feeding to RepNet
    # spikes_proj = torch.nn.functional.avg_pool1d(
    #     spikes_proj.T.unsqueeze(0), kernel_size=5, stride=1
    # ).squeeze().T   # shape stays [T, 256]

    # Use spikes_proj (T, 256) as embeddings to RepNet
    best_result = None
    strides = [1,2,3,4] #,8]
    for stride in strides:
        result = run_stride_inference(spikes_proj, model, stride)
        if result:
            confidence, period_length, period_count, periodicity_score, embeddings = result
            if not best_result or confidence > best_result[0]:
                best_result = (confidence, period_length, period_count, stride, periodicity_score, embeddings)

    if not best_result:
        print("No valid 64-frame window found. Try smaller stride values.")
        return None

    confidence, period_length, period_count, best_stride, periodicity_score, best_embeddings = best_result
    print(f"Predicted count: {round(period_count.tolist()[-1])} (confidence={confidence:.3f}, stride={best_stride})")
    # print("Total time: {:.2f} s".format(time.time() - start_time))
    
    
    configs["count"] =  round(period_count.tolist()[-1])
    # configs["avg_spk_h"] = avg_h 
    # configs["avg_spk_v"] = avg_v
    
    # print(f"{configs}")
    
    
    
    file_id = "train" if STDP_TRAIN else "test"
    kfold_id = f"-k-{train_iteration}" if train_iteration else "" 
    file_name = f"test-fixed-{file_id}{kfold_id}.csv"
    df = pd.DataFrame(configs, index=[0])
    if not os.path.exists(file_name):
        df.to_csv(file_name,index=False, na_rep= 0)
    else: 
        pd.concat([pd.read_csv(file_name), df]).to_csv(file_name, na_rep= 0, index=False)
        
    
    count = round(period_count.tolist()[-1])
     
    # Generate plots and videos
    print(f'Save plots and video with counts to {save_file_dir}...')
   
    dist = torch.cdist(best_embeddings, best_embeddings, p=2)**2
    tsm_img = plots.plot_heatmap_with_colorbar(
        dist.numpy(), log_scale=True, 
        save_path= os.path.join(save_file_dir, 'tsm.png'))
    
   
    # tsm_img = plots.plot_heatmap(dist.numpy(), log_scale=True)
    pca_img = plots.plot_pca(best_embeddings.numpy())
    # cv2.imwrite(os.path.join(save_file_dir, 'tsm.png'), tsm_img)
    cv2.imwrite(os.path.join(save_file_dir, 'pca.png'), pca_img)
    
    
    return count, period_count, w_h_final, w_v_final


if __name__ == "__main__":
    model = load_model(WEIGHTS_PATH, device)
    PARAMETER_GRID = {
        'pixel_threshold': [0.05], #, 0.1, 0.2, 0.3],  # 0.8], #   0.05, 0.1, 0.2],
        'lif_tau': [50e-3], #, 100e-3], #, 0.1, 0.2, 9e-3], # 50e-3],
        'w_init': [0.5], #, 0.2, 0.5],  # [0.1, 0.2, 0.5, 1],
        'proj_threshold': [None], # , 0.5, 1.0, 2.0], # ---all tested so do the adaptive testing thus none
        "K" : [5],  # 3, 5, 7] - tested it is the best performer 
    }
    param_names = list(PARAMETER_GRID.keys())
    all_combination = list(itertools.product(*PARAMETER_GRID.values()))
    
    from sklearn.model_selection import KFold
    data = ["class2", "class3", "class4", "class5", "class6", "class7"]
    # generate all combination of parameters 
    
    kfold = KFold(n_splits=2, shuffle=True, random_state=1)
    for id, (train, test) in enumerate(kfold.split(data)):
        files = []
        STDP_TRAIN = True
        for test_id in train:
            print(data[test_id])
            files.extend(
                sorted(glob.glob(f"./event_csv/split_data/{data[test_id]}/*.csv"))
            )
            
        for file in files:
            print("Processing:", file)
            a = file.split("/")
            # a = a[-2] + "-" + a[-1]
            configs = {
                # "id": str(1),
                "class": a[-2],
                "condition": a[-1].split(".")[0],
                "width": WIDTH,
                "height": HEIGHT,
            }
            train_iteration = id 
            for combo in all_combination:
                for i,param_name in enumerate(param_names):
                    configs[param_name] = combo[i]
            
                count, _, _, _ = main(model, file, 
                    train_stdp=STDP_TRAIN, configs=configs, train_iteration = train_iteration)

        # test the datas 
        files = []
        STDP_TRAIN = False
        for test_id in test:
            files.extend(
                sorted(glob.glob(f"./event_csv/split_data/{data[test_id]}/*.csv"))
            )
        for file in files:
            print("Processing:", file)
            a = file.split("/")
            # a = a[-2] + "-" + a[-1]
            configs = {
                # "id": str(1),
                "class": a[-2],
                "condition": a[-1].split(".")[0],
                "width": WIDTH,
                "height": HEIGHT,
            }
            test_iteration = id 
            for combo in all_combination:
                for i,param_name in enumerate(param_names):
                    configs[param_name] = combo[i]
            
                count, _, _, _ = main(model, file, 
                    train_stdp=STDP_TRAIN, configs=configs, train_iteration = test_iteration)