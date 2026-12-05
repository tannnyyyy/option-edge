"""Generate synchronized studio neural narration (edge-tts) + modern upbeat tech background music for OptionEdge video."""
from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import edge_tts
import imageio_ffmpeg
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = ROOT / "video_assets" / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SR = 44100
VOICE = "en-US-AndrewNeural"

SCENES = [
    {
        "id": "scene1_hook",
        "lead_pad": 0.45,
        "tail_pad": 0.50,
        "rate": "+7%",
        "text": (
            "India's NIFTY 50 and BANKNIFTY form the world's largest equity index options market. "
            "Yet most AI trading models rely on raw candlestick charts alone, blind to implied volatility skew, "
            "dealer gamma, and open interest. Worse, published Vision Transformer studies shuffle overlapping chart windows, "
            "leaking twenty-nine of thirty bars into training, while ignoring option theta decay, crash drawdowns, and heavy GPU latency."
        ),
    },
    {
        "id": "scene2_reveal",
        "lead_pad": 0.35,
        "tail_pad": 0.70,
        "rate": "+5%",
        "text": (
            "Is there a better way? "
            "Introducing OptionEdge: a strictly causal, zero-leakage multi-modal options analytics and edge AI platform "
            "built for NIFTY 50 and BANKNIFTY."
        ),
    },
    {
        "id": "scene3_terminal",
        "lead_pad": 0.35,
        "tail_pad": 0.55,
        "rate": "+6%",
        "text": (
            "Meet the OptionEdge Research Terminal: a minimalist five-tab institutional dashboard switching seamlessly "
            "between NIFTY 50 and BANKNIFTY, uniting historical out-of-sample replay with live Yahoo Finance session scoring "
            "and interactive what-if stress testing in under ten milliseconds."
        ),
    },
    {
        "id": "scene4_black76",
        "lead_pad": 0.35,
        "tail_pad": 0.50,
        "rate": "+6%",
        "text": (
            "Under the hood, OptionEdge solves five years of real NSE options chains using Black-76 put-call parity "
            "and sixty-four-step bisection, eliminating dividend-yield assumptions. "
            "We also uncovered and fixed a critical upstream spot-join bug on BANKNIFTY, restoring liquidity from zero percent "
            "to forty-one point five percent with just two point three basis points of forward error."
        ),
    },
    {
        "id": "scene5_fusion",
        "lead_pad": 0.35,
        "tail_pad": 0.50,
        "rate": "+6%",
        "text": (
            "OptionEdge fuses four strictly causal modalities: price technicals, Black-76 options microstructure, "
            "one-day-lagged global macro indicators, and thirty-bar candlestick charts encoded by a frozen Vision Transformer and HOG. "
            "Evaluated across five expanding purged walk-forward folds covering seven hundred unseen trading days, "
            "v4 simplex late fusion eliminates overfitting, while our controlled leakage audit proves random splits inflate AUC by over ten percentage points."
        ),
    },
    {
        "id": "scene6_explain_stats",
        "lead_pad": 0.35,
        "tail_pad": 0.50,
        "rate": "+6%",
        "text": (
            "On weekly options trend regimes, OptionEdge reaches ninety-five point one four percent accuracy "
            "and zero point nine eight two one ROC-AUC, beating persistence under exact McNemar and Diebold-Mariano tests "
            "while anticipating turning-point reversals. Dual explainability pairs live ViT self-attention with exact native TreeSHAP, "
            "proving that volatility skew, put-call ratio, and dealer gamma drive predictions across both indices."
        ),
    },
    {
        "id": "scene7_backtest",
        "lead_pad": 0.35,
        "tail_pad": 0.50,
        "rate": "+6%",
        "text": (
            "Instead of noisy daily spot flipping, OptionEdge trades actual fifteen-to-thirty-five DTE NSE vertical debit spreads "
            "with India VIX volatility targeting and a causal high-water-mark drawdown throttle. "
            "Across seven hundred unseen days, this delivers plus fifty-five point eight three percent return, zero point eight seven Sharpe, "
            "one point one three Calmar, and only fifteen point two six percent max drawdown, beating NIFTY Buy and Hold on every metric. "
            "During the June fourth election shock, our throttle cut risk from ten percent down to two point one percent, "
            "and all thirty stress-grid configurations stayed strongly profitable even at thirty-five basis points of slippage."
        ),
    },
    {
        "id": "scene8_cross_onnx",
        "lead_pad": 0.35,
        "tail_pad": 0.50,
        "rate": "+6%",
        "text": (
            "Frozen-rule transfer to BANKNIFTY validates genuine generalization: ninety-two point one four percent trend accuracy, "
            "a thirty-nine point nine percentage-point drawdown cut under VIX throttling, and honest reporting where unretuned short spreads need asset-specific calibration. "
            "Finally, after discovering our GTX 1650 lacks FP16 Tensor Cores, ONNX Dynamic INT8 shrinks the neural model three point four seven times "
            "to six point one one megabytes, hitting six point seven five milliseconds on a standard CPU."
        ),
    },
    {
        "id": "scene9_finale",
        "lead_pad": 0.40,
        "tail_pad": 1.60,
        "rate": "+4%",
        "text": (
            "Zero leakage. Dual explainability. Institutional risk control. Edge-ready speed. "
            "OptionEdge: verified by fifteen automated causality audits, built at Vishwakarma Institute of Technology, Pune."
        ),
    },
]


async def _synth_all_tts():
    for sc in SCENES:
        mp3_path = AUDIO_DIR / f"{sc['id']}.mp3"
        wav_path = AUDIO_DIR / f"{sc['id']}.wav"
        if wav_path.exists() and wav_path.stat().st_size > 10000:
            print(f"Cached {sc['id']}")
            continue
        comm = edge_tts.Communicate(sc["text"], voice=VOICE, rate=sc["rate"])
        await comm.save(str(mp3_path))
        subprocess.run(
            [FFMPEG, "-y", "-i", str(mp3_path), "-ar", str(SR), "-ac", "1", "-f", "wav", str(wav_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        print(f"Synthesized {sc['id']}")


def _build_upbeat_music(total_sec: float) -> np.ndarray:
    """Synthesize a clean, modern, subtle upbeat tech/SaaS stereo synth groove (118 BPM)."""
    n_samples = int(np.ceil(total_sec * SR))
    t = np.arange(n_samples, dtype=np.float64) / SR
    bpm = 118.0
    beat_dur = 60.0 / bpm
    bar_dur = 4.0 * beat_dur

    # Warm uplifting progression in Eb major / C minor: Cm9 -> AbMaj7 -> EbMaj7 -> Bbadd9
    chords = [
        [130.81, 155.56, 196.00, 233.08, 293.66],  # Cm9
        [103.83, 155.56, 196.00, 246.94, 311.13],  # AbMaj7-ish
        [155.56, 196.00, 233.08, 293.66, 349.23],  # EbMaj9
        [116.54, 174.61, 233.08, 261.63, 349.23],  # Bbadd9
    ]
    bass_roots = [65.41, 51.91, 77.78, 58.27]  # C2, Ab1, Eb2, Bb1

    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)

    n_bars = int(np.ceil(total_sec / bar_dur)) + 1
    for bar_idx in range(n_bars):
        ci = bar_idx % 4
        t0 = bar_idx * bar_dur
        i0 = int(t0 * SR)
        i1 = min(n_samples, int((t0 + bar_dur) * SR))
        if i0 >= n_samples:
            break
        lt = np.arange(i1 - i0, dtype=np.float64) / SR
        # Smooth pad envelope per bar
        env = np.minimum(lt / 0.12, 1.0) * np.minimum((bar_dur - lt) / 0.18, 1.0)
        env = np.clip(env, 0.0, 1.0)
        # Subtle pumping sidechain on quarter-note beats
        beat_phase = (lt % beat_dur) / beat_dur
        sidechain = 0.72 + 0.28 * np.minimum(beat_phase / 0.35, 1.0)

        pad_l = np.zeros_like(lt)
        pad_r = np.zeros_like(lt)
        for k, f in enumerate(chords[ci]):
            # Slight stereo detune for lush modern sound
            pad_l += np.sin(2 * np.pi * (f * 0.9985) * lt + k) * 0.11
            pad_r += np.sin(2 * np.pi * (f * 1.0015) * lt + k * 0.7) * 0.11
            pad_l += np.sin(2 * np.pi * (f * 2.0) * lt) * 0.025
            pad_r += np.sin(2 * np.pi * (f * 2.0) * lt + 0.5) * 0.025

        left[i0:i1] += pad_l * env * sidechain * 0.55
        right[i0:i1] += pad_r * env * sidechain * 0.55

        # Plucky synth arpeggio (eighth notes)
        step = beat_dur / 2.0
        arp_notes = chords[ci]
        for s in range(8):
            st0 = t0 + s * step
            si0 = int(st0 * SR)
            si1 = min(n_samples, int((st0 + step * 0.95) * SR))
            if si0 >= n_samples:
                break
            alt = np.arange(si1 - si0, dtype=np.float64) / SR
            f_arp = arp_notes[(s + bar_idx) % len(arp_notes)] * 2.0
            aenv = np.exp(-alt * 11.0) * np.minimum(alt / 0.008, 1.0)
            tone = (np.sin(2 * np.pi * f_arp * alt) + 0.25 * np.sin(4 * np.pi * f_arp * alt)) * aenv * 0.085
            pan = 0.35 if s % 2 == 0 else 0.65
            left[si0:si1] += tone * (1.0 - pan) * 1.4
            right[si0:si1] += tone * pan * 1.4

        # Clean rhythmic bass pulse (quarter notes)
        f_bass = bass_roots[ci]
        for b in range(4):
            bt0 = t0 + b * beat_dur
            bi0 = int(bt0 * SR)
            bi1 = min(n_samples, int((bt0 + beat_dur * 0.85) * SR))
            if bi0 >= n_samples:
                break
            blt = np.arange(bi1 - bi0, dtype=np.float64) / SR
            benv = np.exp(-blt * 4.5) * np.minimum(blt / 0.01, 1.0)
            bass = (np.sin(2 * np.pi * f_bass * blt) + 0.3 * np.sin(4 * np.pi * f_bass * blt)) * benv * 0.20
            left[bi0:bi1] += bass
            right[bi0:bi1] += bass

            # Soft modern kick on beats 0 & 2
            if b in (0, 2):
                ki1 = min(n_samples, int((bt0 + 0.14) * SR))
                klt = np.arange(ki1 - bi0, dtype=np.float64) / SR
                kfreq = 125.0 * np.exp(-klt * 28.0) + 46.0
                kphase = np.cumsum(2 * np.pi * kfreq / SR)
                kick = np.sin(kphase) * np.exp(-klt * 22.0) * 0.24
                left[bi0:ki1] += kick
                right[bi0:ki1] += kick

            # Crisp soft shaker on off-beats
            ht0 = bt0 + beat_dur * 0.5
            hi0 = int(ht0 * SR)
            hi1 = min(n_samples, int((ht0 + 0.045) * SR))
            if hi0 < n_samples:
                hlt = np.arange(hi1 - hi0, dtype=np.float64) / SR
                rng = np.random.default_rng(bar_idx * 17 + b)
                hat = rng.standard_normal(hi1 - hi0) * np.exp(-hlt * 70.0) * 0.028
                left[hi0:hi1] += hat
                right[hi0:hi1] += hat

    # Low-pass warm filter so music stays velvet-smooth behind narration
    b_lp, a_lp = butter(3, 5200.0 / (0.5 * SR), btype="low")
    left = filtfilt(b_lp, a_lp, left)
    right = filtfilt(b_lp, a_lp, right)

    # Smooth 0.6s fade-in and 2.0s fade-out
    fi = min(int(0.6 * SR), n_samples)
    fo = min(int(2.0 * SR), n_samples)
    left[:fi] *= np.linspace(0, 1, fi)
    right[:fi] *= np.linspace(0, 1, fi)
    left[-fo:] *= np.linspace(1, 0, fo)
    right[-fo:] *= np.linspace(1, 0, fo)

    stereo = np.stack([left, right], axis=1)
    peak = np.max(np.abs(stereo)) + 1e-9
    return stereo / peak


def main():
    asyncio.run(_synth_all_tts())

    timings = []
    voice_chunks = []
    cur_t = 0.0
    for sc in SCENES:
        wav_path = AUDIO_DIR / f"{sc['id']}.wav"
        sr_in, data = wavfile.read(str(wav_path))
        assert sr_in == SR
        f32 = data.astype(np.float64) / 32768.0
        # Trim tiny trailing silence > -48dB? Keep natural ending
        speech_dur = len(f32) / SR
        lead_n = int(round(sc["lead_pad"] * SR))
        tail_n = int(round(sc["tail_pad"] * SR))
        seg = np.concatenate([np.zeros(lead_n), f32, np.zeros(tail_n)])
        seg_dur = len(seg) / SR
        timings.append({
            "id": sc["id"],
            "start": round(cur_t, 4),
            "end": round(cur_t + seg_dur, 4),
            "duration": round(seg_dur, 4),
            "speech_start": round(cur_t + sc["lead_pad"], 4),
            "speech_dur": round(speech_dur, 4),
        })
        voice_chunks.append(seg)
        cur_t += seg_dur

    voice_mono = np.concatenate(voice_chunks)
    total_sec = len(voice_mono) / SR

    # Normalize voice cleanly to -1.5 dBFS peak
    v_peak = np.max(np.abs(voice_mono)) + 1e-9
    voice_mono = (voice_mono / v_peak) * 0.84

    # Build upbeat synth soundtrack & duck smoothly wherever voice is speaking
    music = _build_upbeat_music(total_sec)
    music = music[: len(voice_mono)]

    # O(N) cumsum envelope follower on voice for instant studio ducking
    abs_v = np.abs(voice_mono)
    win = int(0.18 * SR)
    pad = np.pad(abs_v, (win // 2, win - 1 - win // 2), mode="edge")
    cs = np.concatenate([[0.0], np.cumsum(pad)])
    v_env = (cs[win:] - cs[:-win]) / win
    # Duck music to 0.14 during narration, swell to 0.34 during transitions/finale
    duck = np.clip(1.0 - (v_env / 0.06), 0.0, 1.0)
    music_gain = 0.13 + 0.19 * duck

    mix_l = voice_mono + music[:, 0] * music_gain
    mix_r = voice_mono + music[:, 1] * music_gain
    stereo_mix = np.stack([mix_l, mix_r], axis=1)
    # Soft limiter to prevent any clipping
    stereo_mix = np.tanh(stereo_mix * 0.96) / np.tanh(0.96) * 0.94

    master_wav = AUDIO_DIR / "master_audio.wav"
    wavfile.write(str(master_wav), SR, (stereo_mix * 32767.0).astype(np.int16))

    meta_path = ROOT / "video_assets" / "scene_timings.json"
    meta_path.write_text(json.dumps({"total_sec": round(total_sec, 4), "scenes": timings}, indent=2), encoding="utf-8")

    print(f"Master audio written: {master_wav} ({total_sec:.2f}s)")
    for t_item in timings:
        print(f"  {t_item['id']:22s} {t_item['start']:6.2f}s -> {t_item['end']:6.2f}s ({t_item['duration']:5.2f}s)")


if __name__ == "__main__":
    main()
