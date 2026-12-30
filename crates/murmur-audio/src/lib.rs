//! Zero-dependency audio utilities for Murmur:
//! - Streaming arbitrary-rate / multi-channel -> 16 kHz mono f32 resampler
//! - Real-time RMS / dBFS / normalized UI waveform metering
//! - Bounded PCM buffer for progressive language-ID replay
//! - Minimal PCM16 / IEEE-float WAV reader and writer

use std::io::{self, Read, Write};
use std::path::Path;

/// Target ASR sample rate required by `tinyasr` and `tinylid`.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Instantaneous audio level reading for UI waveform visualizations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioLevel {
    /// Root-mean-square amplitude in `[0.0, 1.0]`.
    pub rms: f32,
    /// Peak absolute amplitude in `[0.0, 1.0]`.
    pub peak: f32,
    /// RMS in decibels full-scale (clamped to `[-96.0, 0.0]`).
    pub dbfs: f32,
    /// Perceptually smoothed UI level in `[0.0, 1.0]`.
    pub normalized: f32,
}

/// Computes smoothed real-time RMS/dBFS levels from incoming mono f32 chunks.
#[derive(Clone, Debug)]
pub struct AudioMeter {
    smoothed: f32,
    attack: f32,
    release: f32,
    noise_floor_db: f32,
}

impl Default for AudioMeter {
    fn default() -> Self {
        Self {
            smoothed: 0.0,
            attack: 0.45,
            release: 0.15,
            noise_floor_db: -55.0,
        }
    }
}

impl AudioMeter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.smoothed = 0.0;
    }

    /// Analyze a chunk of mono `f32` audio in `[-1.0, 1.0]`.
    pub fn update(&mut self, samples: &[f32]) -> AudioLevel {
        if samples.is_empty() {
            return AudioLevel {
                rms: 0.0,
                peak: 0.0,
                dbfs: -96.0,
                normalized: self.smoothed,
            };
        }
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        for &s in samples {
            let clamped = s.clamp(-1.0, 1.0);
            let a = clamped.abs();
            if a > peak {
                peak = a;
            }
            sum_sq += (clamped as f64) * (clamped as f64);
        }
        let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
        let dbfs = if rms > 1e-5 {
            (20.0 * rms.log10()).clamp(-96.0, 0.0)
        } else {
            -96.0
        };
        let raw_norm = ((dbfs - self.noise_floor_db) / (0.0 - self.noise_floor_db)).clamp(0.0, 1.0);
        let coeff = if raw_norm > self.smoothed { self.attack } else { self.release };
        self.smoothed += coeff * (raw_norm - self.smoothed);
        AudioLevel {
            rms,
            peak,
            dbfs,
            normalized: self.smoothed.clamp(0.0, 1.0),
        }
    }
}

/// Mixes interleaved multi-channel PCM into mono `f32` samples.
pub fn downmix_to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.iter().map(|&s| s.clamp(-1.0, 1.0)).collect();
    }
    let frames = interleaved.len() / channels;
    let inv = 1.0 / channels as f32;
    let mut out = Vec::with_capacity(frames);
    for frame in interleaved.chunks_exact(channels) {
        let sum: f32 = frame.iter().copied().sum();
        out.push((sum * inv).clamp(-1.0, 1.0));
    }
    out
}

/// Converts signed 16-bit PCM into normalized `f32` in `[-1.0, 1.0]`.
pub fn i16_to_f32(samples: &[i16]) -> Vec<f32> {
    samples.iter().map(|&s| (s as f32 / 32768.0).clamp(-1.0, 1.0)).collect()
}

/// Streaming mono resampler (Catmull-Rom cubic interpolation + lightweight anti-alias prefilter when downsampling).
///
/// Designed for low-latency live microphone streams (e.g. 48 kHz / 44.1 kHz / 24 kHz -> 16 kHz)
/// with zero allocations per sample and exact phase continuity across arbitrary chunk sizes.
#[derive(Clone, Debug)]
pub struct AudioResampler {
    in_rate: u32,
    out_rate: u32,
    step: f64,
    pos: f64,
    /// Small history buffer holding unprocessed samples + 3 samples of lookback for cubic interpolation.
    buf: Vec<f32>,
    /// One-pole low-pass state for simple anti-aliasing when downsampling > 1.25x.
    lp_alpha: Option<f32>,
    lp_state: f32,
}

impl AudioResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        let in_rate = in_rate.max(1);
        let out_rate = out_rate.max(1);
        let ratio = in_rate as f64 / out_rate as f64;
        // Cutoff slightly below Nyquist of output rate (0.45 * out_rate) when downsampling.
        let lp_alpha = if ratio > 1.25 {
            let fc = 0.45 * out_rate as f64;
            let rc = 1.0 / (2.0 * std::f64::consts::PI * fc);
            let dt = 1.0 / in_rate as f64;
            Some((dt / (rc + dt)) as f32)
        } else {
            None
        };
        Self {
            in_rate,
            out_rate,
            step: ratio,
            pos: 1.0, // start at index 1 so index 0 is valid left context
            buf: vec![0.0; 2],
            lp_alpha,
            lp_state: 0.0,
        }
    }

    pub fn to_16khz(in_rate: u32) -> Self {
        Self::new(in_rate, TARGET_SAMPLE_RATE)
    }

    pub fn in_rate(&self) -> u32 {
        self.in_rate
    }

    pub fn out_rate(&self) -> u32 {
        self.out_rate
    }

    pub fn reset(&mut self) {
        self.pos = 1.0;
        self.buf.clear();
        self.buf.resize(2, 0.0);
        self.lp_state = 0.0;
    }

    /// Push mono `f32` samples at `in_rate` and produce resampled `f32` samples at `out_rate`.
    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if self.in_rate == self.out_rate {
            return input.iter().map(|&s| s.clamp(-1.0, 1.0)).collect();
        }

        self.buf.reserve(input.len());
        if let Some(alpha) = self.lp_alpha {
            for &x in input {
                self.lp_state += alpha * (x - self.lp_state);
                self.buf.push(self.lp_state);
            }
        } else {
            self.buf.extend_from_slice(input);
        }

        let estimated = ((input.len() as f64 / self.step).ceil() as usize).saturating_add(4);
        let mut out = Vec::with_capacity(estimated);

        // Need i-1, i, i+1, i+2 to exist in `buf`.
        while (self.pos.floor() as usize) + 2 < self.buf.len() {
            let i = self.pos.floor() as usize;
            let t = (self.pos - i as f64) as f32;
            let y0 = self.buf[i - 1];
            let y1 = self.buf[i];
            let y2 = self.buf[i + 1];
            let y3 = self.buf[i + 2];
            out.push(catmull_rom(y0, y1, y2, y3, t).clamp(-1.0, 1.0));
            self.pos += self.step;
        }

        // Compact consumed samples while keeping 1 sample before `floor(pos)`.
        let keep_from = (self.pos.floor() as usize).saturating_sub(1);
        if keep_from > 0 {
            self.buf.drain(..keep_from);
            self.pos -= keep_from as f64;
        }

        out
    }

    /// Push interleaved multi-channel `f32` audio and resample to `out_rate` mono.
    pub fn process_interleaved(&mut self, interleaved: &[f32], channels: usize) -> Vec<f32> {
        if channels <= 1 {
            return self.process(interleaved);
        }
        let mono = downmix_to_mono(interleaved, channels);
        self.process(&mono)
    }
}

#[inline]
fn catmull_rom(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * y1)
        + (-y0 + y2) * t
        + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
        + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3)
}

/// Bounded PCM history buffer used to replay live audio into a newly switched ASR session
/// when `tinylid` changes the detected language mid-utterance.
#[derive(Clone, Debug)]
pub struct ReplayBuffer {
    max_samples: usize,
    samples: Vec<f32>,
    total_received: u64,
    truncated: bool,
}

impl ReplayBuffer {
    /// Create a replay buffer retaining up to `max_seconds` of 16 kHz mono audio.
    pub fn with_max_seconds(max_seconds: u32) -> Self {
        let max_samples = (max_seconds as usize).saturating_mul(TARGET_SAMPLE_RATE as usize);
        Self {
            max_samples,
            samples: Vec::new(),
            total_received: 0,
            truncated: false,
        }
    }

    pub fn push(&mut self, chunk: &[f32]) {
        self.total_received = self.total_received.saturating_add(chunk.len() as u64);
        if self.max_samples == 0 || chunk.is_empty() {
            return;
        }
        if chunk.len() >= self.max_samples {
            self.samples.clear();
            self.samples.extend_from_slice(&chunk[chunk.len() - self.max_samples..]);
            self.truncated = true;
            return;
        }
        let overflow = (self.samples.len() + chunk.len()).saturating_sub(self.max_samples);
        if overflow > 0 {
            self.samples.drain(..overflow);
            self.truncated = true;
        }
        self.samples.extend_from_slice(chunk);
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.samples
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn total_received_samples(&self) -> u64 {
        self.total_received
    }

    pub fn duration_ms(&self) -> u64 {
        self.total_received.saturating_mul(1000) / TARGET_SAMPLE_RATE as u64
    }

    pub fn was_truncated(&self) -> bool {
        self.truncated
    }

    pub fn clear(&mut self) {
        self.samples.clear();
        self.total_received = 0;
        self.truncated = false;
    }
}

/// Decoded WAV file container.
#[derive(Clone, Debug)]
pub struct WavAudio {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

impl WavAudio {
    /// Convert to 16 kHz mono `f32` audio ready for `tinyasr` / `tinylid`.
    pub fn to_16khz_mono(&self) -> Vec<f32> {
        let mut resampler = AudioResampler::to_16khz(self.sample_rate);
        resampler.process_interleaved(&self.samples, self.channels as usize)
    }
}

/// Read an uncompressed PCM (16-bit/24-bit/32-bit int) or IEEE 32-bit float WAV file.
pub fn read_wav_file(path: impl AsRef<Path>) -> io::Result<WavAudio> {
    let bytes = std::fs::read(path)?;
    read_wav_bytes(&bytes)
}

pub fn read_wav_bytes(mut data: &[u8]) -> io::Result<WavAudio> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a RIFF WAVE file"));
    }
    data = &data[12..];

    let mut audio_format: Option<u16> = None;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut raw_audio: Option<&[u8]> = None;

    while data.len() >= 8 {
        let id = &data[0..4];
        let size = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        data = &data[8..];
        let chunk_len = size.min(data.len());
        let chunk = &data[..chunk_len];
        let advance = chunk_len + (size & 1);
        data = if advance <= data.len() { &data[advance..] } else { &[] };

        if id == b"fmt " && chunk.len() >= 16 {
            let fmt = u16::from_le_bytes(chunk[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(chunk[2..4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(chunk[14..16].try_into().unwrap());
            // Handle WAVE_FORMAT_EXTENSIBLE (0xFFFE) subformat GUID
            if fmt == 0xFFFE && chunk.len() >= 40 {
                audio_format = Some(u16::from_le_bytes(chunk[24..26].try_into().unwrap()));
            } else {
                audio_format = Some(fmt);
            }
        } else if id == b"data" {
            raw_audio = Some(chunk);
            break;
        }
    }

    let fmt = audio_format.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing WAV fmt chunk"))?;
    let raw = raw_audio.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing WAV data chunk"))?;
    if channels == 0 || sample_rate == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid WAV header"));
    }

    let samples = match (fmt, bits_per_sample) {
        (1, 16) => raw
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect(),
        (1, 24) => raw
            .chunks_exact(3)
            .map(|c| {
                let sign = if c[2] & 0x80 != 0 { 0xFF } else { 0x00 };
                let v = i32::from_le_bytes([c[0], c[1], c[2], sign]);
                v as f32 / 8_388_608.0
            })
            .collect(),
        (1, 32) => raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0)
            .collect(),
        (3, 32) => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).clamp(-1.0, 1.0))
            .collect(),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("unsupported WAV format={fmt} bits={bits_per_sample}"),
            ));
        }
    };

    Ok(WavAudio {
        sample_rate,
        channels,
        samples,
    })
}

/// Write mono 16-bit PCM WAV bytes (e.g., for saving dictation clips or generating test fixtures).
pub fn write_wav_mono_16bit(path: impl AsRef<Path>, sample_rate: u32, samples: &[f32]) -> io::Result<()> {
    let mut f = std::fs::File::create(path)?;
    write_wav_mono_16bit_to_writer(&mut f, sample_rate, samples)
}

pub fn write_wav_mono_16bit_to_writer<W: Write>(w: &mut W, sample_rate: u32, samples: &[f32]) -> io::Result<()> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?; // PCM fmt chunk size
    w.write_all(&1u16.to_le_bytes())?; // PCM format
    w.write_all(&1u16.to_le_bytes())?; // mono
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&(sample_rate * 2).to_le_bytes())?; // byte rate
    w.write_all(&2u16.to_le_bytes())?; // block align
    w.write_all(&16u16.to_le_bytes())?; // bits per sample
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        w.write_all(&q.to_le_bytes())?;
    }
    Ok(())
}

/// Read raw 16-bit signed little-endian PCM from any reader.
pub fn read_raw_pcm_i16<R: Read>(r: &mut R) -> io::Result<Vec<f32>> {
    let mut raw = Vec::new();
    r.read_to_end(&mut raw)?;
    Ok(raw
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampler_48k_to_16k_preserves_length_and_sine_frequency() {
        let sr_in = 48_000u32;
        let freq = 440.0f32;
        let n_in = sr_in as usize; // 1.0 second
        let input: Vec<f32> = (0..n_in)
            .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / sr_in as f32).sin() * 0.8)
            .collect();

        let mut rs = AudioResampler::to_16khz(sr_in);
        let mut out = Vec::new();
        for chunk in input.chunks(960) {
            out.extend_from_slice(&rs.process(chunk));
        }

        // Expect ~16,000 samples (within a tiny edge margin)
        assert!((out.len() as isize - 16_000).abs() <= 4, "got {} samples", out.len());

        // Count positive-going zero crossings in the steady middle 0.5 s -> ~220 crossings for 440 Hz
        let slice = &out[4000..12000];
        let crossings = slice.windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count();
        assert!((crossings as isize - 220).abs() <= 2, "expected ~220 crossings, got {crossings}");
    }

    #[test]
    fn downmix_stereo_averages_channels() {
        let stereo = [1.0, -1.0, 0.5, 0.5, -0.4, 0.0];
        let mono = downmix_to_mono(&stereo, 2);
        assert_eq!(mono.len(), 3);
        assert!((mono[0] - 0.0).abs() < 1e-6);
        assert!((mono[1] - 0.5).abs() < 1e-6);
        assert!((mono[2] + 0.2).abs() < 1e-6);
    }

    #[test]
    fn wav_roundtrip_16bit() {
        let orig: Vec<f32> = (0..1600)
            .map(|i| ((i as f32 / 1600.0) * std::f32::consts::TAU * 5.0).sin() * 0.5)
            .collect();
        let mut buf = Vec::new();
        write_wav_mono_16bit_to_writer(&mut buf, 16_000, &orig).unwrap();
        let decoded = read_wav_bytes(&buf).unwrap();
        assert_eq!(decoded.sample_rate, 16_000);
        assert_eq!(decoded.channels, 1);
        assert_eq!(decoded.samples.len(), orig.len());
        for (a, b) in orig.iter().zip(&decoded.samples) {
            assert!((a - b).abs() < 1e-3);
        }
    }

    #[test]
    fn replay_buffer_enforces_bound() {
        let mut rb = ReplayBuffer::with_max_seconds(1); // 16_000 samples
        rb.push(&vec![0.1; 10_000]);
        assert!(!rb.was_truncated());
        rb.push(&vec![0.2; 10_000]);
        assert!(rb.was_truncated());
        assert_eq!(rb.len(), 16_000);
        assert_eq!(rb.total_received_samples(), 20_000);
        assert!((rb.as_slice()[0] - 0.1).abs() < 1e-6);
        assert!((rb.as_slice()[15_999] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn audio_meter_tracks_silence_and_loud_signal() {
        let mut m = AudioMeter::new();
        let silent = m.update(&vec![0.0; 640]);
        assert_eq!(silent.normalized, 0.0);
        assert!(silent.dbfs <= -90.0);

        let loud = m.update(&vec![0.5; 640]);
        assert!(loud.rms > 0.49);
        assert!(loud.dbfs > -7.0);
        assert!(loud.normalized > 0.3);
    }
}
