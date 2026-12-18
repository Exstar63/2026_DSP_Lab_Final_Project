"""MFCC features, ported from our Lab 9 code (pre-emphasis -> framing + Hamming ->
FFT magnitude -> Mel filter banks -> log -> DCT), plus CMVN per utterance.

Changes from Lab 9: 25 ms / 10 ms frames at 16 kHz instead of 512 / 256 samples,
26 Mel bands and 13 coefficients, the filter banks are built once and cached,
and the frames are not zero-padded past the end of the signal."""
import functools

import numpy as np
from scipy.fftpack import dct

import config as C


def pre_emphasis(x, coeff=C.PRE_EMPH):
    """y[n] = x[n] - a x[n-1]: boosts the high frequencies (same as Lab 9)."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return x
    return np.append(x[0], x[1:] - coeff * x[:-1])


def hz2mel(hz):
    return 2595 * np.log10(1 + np.asarray(hz, float) / 700)


def mel2hz(mel):
    return 700 * (10 ** (np.asarray(mel, float) / 2595) - 1)


@functools.lru_cache(maxsize=8)
def filter_banks(n_filt=C.N_MEL, nfft=C.NFFT_SPEECH, fs=C.AUDIO_FS,
                 fmin=C.MEL_FMIN, fmax=C.MEL_FMAX):
    """Triangular Mel filter banks, shape (n_filt, nfft/2+1) (Lab 9 get_filter_banks)."""
    fmax = min(fmax, fs / 2)
    mel_pts = np.linspace(hz2mel(fmin), hz2mel(fmax), n_filt + 2)
    bins = np.floor((nfft + 1) * mel2hz(mel_pts) / fs).astype(int)
    fb = np.zeros((n_filt, nfft // 2 + 1))
    for m in range(1, n_filt + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, center):                 # rising edge
            fb[m - 1, k] = (k - left) / (center - left)
        for k in range(center, right):                # falling edge
            fb[m - 1, k] = (right - k) / (right - center)
    return fb


def frame_signal(x, fs=C.AUDIO_FS, frame_s=C.FRAME_LEN_S, hop_s=C.FRAME_HOP_S):
    """Split x into overlapping frames, shape (n_frames, frame_len).
    Frame i starts at sample i * hop."""
    flen = int(round(frame_s * fs))
    hop = int(round(hop_s * fs))
    if len(x) < flen:
        x = np.concatenate([x, np.zeros(flen - len(x))])
    n = 1 + (len(x) - flen) // hop
    idx = np.arange(flen)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def log_mel(x, fs=C.AUDIO_FS):
    """Log Mel filter-bank energies, shape (n_frames, N_MEL)."""
    frames = frame_signal(pre_emphasis(x), fs) * np.hamming(int(round(C.FRAME_LEN_S * fs)))
    mag = np.abs(np.fft.rfft(frames, C.NFFT_SPEECH))          # (n_frames, nfft/2+1)
    fb = filter_banks(fs=fs)
    e = mag @ fb.T
    return np.log(np.maximum(e, np.finfo(float).eps))


def mfcc(x, fs=C.AUDIO_FS, n_coef=C.N_MFCC):
    """MFCC matrix, shape (n_frames, n_coef): DCT of the log Mel energies (Lab 9)."""
    return dct(log_mel(x, fs), type=2, axis=1, norm="ortho")[:, :n_coef]


def cmvn(feat, eps=1e-8):
    """Cepstral mean and variance normalisation over one utterance: each coefficient
    gets zero mean and unit variance, which removes the microphone / speaker
    loudness and channel colouring (TA feedback: templates from several people)."""
    feat = np.asarray(feat, float)
    return (feat - feat.mean(axis=0)) / (feat.std(axis=0) + eps)


def features(x, fs=C.AUDIO_FS):
    """What the recogniser uses: MFCC + CMVN (CMVN can be switched off for the report)."""
    f = mfcc(x, fs)
    return cmvn(f) if C.USE_CMVN else f
