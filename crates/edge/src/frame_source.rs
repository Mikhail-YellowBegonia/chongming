//! FrameSource abstraction and virtual V-Switch video packet decoder.

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::bus::{BusClientError, OnlineBusClient};
use crate::framing::{read_length_prefixed_async, FramingError, MAX_FRAME_BYTES};
use crate::proto::{
    bus_message, CameraRole, CaptureTime, FramedVideoPacket, PixelFormat, StationConfig, VideoCodec,
};

#[derive(Debug, Error)]
pub enum FrameSourceError {
    #[error("bus error: {0}")]
    Bus(#[from] BusClientError),
    #[error("framing error: {0}")]
    Framing(#[from] FramingError),
    #[error("invalid video packet: {0}")]
    InvalidPacket(String),
    #[error("H.264 decode failed: {0}")]
    DecodeFailed(String),
    #[error("unexpected BusMessage on Edge input stream: {0}")]
    UnexpectedMessage(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LocalPixelFormat {
    Gray8,
    Rgb8,
    Bgr8,
}

impl LocalPixelFormat {
    pub fn channels(self) -> usize {
        match self {
            Self::Gray8 => 1,
            Self::Rgb8 | Self::Bgr8 => 3,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ImagePlane {
    pub width_px: u32,
    pub height_px: u32,
    pub pixel_format: LocalPixelFormat,
    pub row_stride_bytes: usize,
    pub pixels: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct CameraFrame {
    pub station_id: String,
    pub station_session_id: String,
    pub camera_role: CameraRole,
    pub frame_id: String,
    pub capture_time: CaptureTime,
    pub image: ImagePlane,
    pub camera_config_ref: String,
}

#[derive(Debug, Clone)]
pub struct DecodedFrame {
    pub frame: CameraFrame,
    pub frame_index: u64,
    pub decode_duration_ns: u64,
    pub decoded_pixel_sha256: String,
}

#[allow(async_fn_in_trait)]
pub trait FrameSource {
    fn take_station_configs(&mut self) -> Vec<StationConfig>;
    async fn next_frame(&mut self) -> Result<Option<DecodedFrame>, FrameSourceError>;
    fn close(&mut self);
}

pub fn resolve_ffmpeg_bin(override_bin: Option<&str>) -> PathBuf {
    if let Some(bin) = override_bin {
        let trimmed = bin.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(val) = std::env::var("CHONGMING_FFMPEG") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    PathBuf::from("ffmpeg")
}

/// Split an Annex-B byte stream into individual NAL units without start codes.
pub fn split_annex_b_nals(payload: &[u8]) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let len = payload.len();
    let mut pos = 0usize;
    let mut current_start: Option<usize> = None;

    while pos + 2 < len {
        if let Some(rel) = payload[pos..].windows(3).position(|w| w == [0, 0, 1]) {
            let idx = pos + rel;
            let code_start = if idx > 0 && payload[idx - 1] == 0 {
                idx - 1
            } else {
                idx
            };
            if let Some(start) = current_start {
                if code_start > start {
                    nals.push(&payload[start..code_start]);
                }
            }
            current_start = Some(idx + 3);
            pos = idx + 3;
        } else {
            break;
        }
    }
    if let Some(start) = current_start {
        if start < len {
            nals.push(&payload[start..]);
        }
    }
    nals
}

struct PendingH264Meta {
    station_id: String,
    station_session_id: String,
    camera_role: CameraRole,
    frame_id: String,
    capture_time: CaptureTime,
    camera_config_ref: String,
    frame_index: u64,
    enqueued_at: Instant,
}

struct FfmpegPipe {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<Result<Vec<u8>, FrameSourceError>>,
    reader_thread: Option<JoinHandle<()>>,
    stderr_thread: Option<JoinHandle<String>>,
}

impl FfmpegPipe {
    fn spawn(
        ffmpeg_bin: &Path,
        width_px: u32,
        height_px: u32,
        frame_bytes: usize,
        first_au_bytes: usize,
    ) -> Result<Self, FrameSourceError> {
        let width_u16 = u16::try_from(width_px).map_err(|_| {
            FrameSourceError::InvalidPacket(format!("H.264 width {width_px} exceeds IVF u16 limit"))
        })?;
        let height_u16 = u16::try_from(height_px).map_err(|_| {
            FrameSourceError::InvalidPacket(format!(
                "H.264 height {height_px} exceeds IVF u16 limit"
            ))
        })?;
        // 32-byte IVF header + 12-byte first frame header + first access unit payload.
        let probesize = (32usize + 12 + first_au_bytes).max(32);

        let mut cmd = Command::new(ffmpeg_bin);
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-flags",
            "low_delay",
            "-probesize",
            &probesize.to_string(),
            "-analyzeduration",
            "0",
            "-fpsprobesize",
            "0",
            "-threads",
            "1",
            "-f",
            "ivf",
            "-i",
            "pipe:0",
            "-fps_mode",
            "passthrough",
            "-flush_packets",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|err| {
            FrameSourceError::DecodeFailed(format!(
                "failed to spawn ffmpeg ({}): {err}",
                ffmpeg_bin.display()
            ))
        })?;

        let mut stdin = child.stdin.take().ok_or_else(|| {
            FrameSourceError::DecodeFailed("failed to capture ffmpeg stdin".to_string())
        })?;
        let mut stdout = child.stdout.take().ok_or_else(|| {
            FrameSourceError::DecodeFailed("failed to capture ffmpeg stdout".to_string())
        })?;
        let mut stderr = child.stderr.take().ok_or_else(|| {
            FrameSourceError::DecodeFailed("failed to capture ffmpeg stderr".to_string())
        })?;

        let mut ivf_header = [0u8; 32];
        ivf_header[0..4].copy_from_slice(b"DKIF");
        ivf_header[4..6].copy_from_slice(&0u16.to_le_bytes());
        ivf_header[6..8].copy_from_slice(&32u16.to_le_bytes());
        ivf_header[8..12].copy_from_slice(b"H264");
        ivf_header[12..14].copy_from_slice(&width_u16.to_le_bytes());
        ivf_header[14..16].copy_from_slice(&height_u16.to_le_bytes());
        ivf_header[16..20].copy_from_slice(&30u32.to_le_bytes());
        ivf_header[20..24].copy_from_slice(&1u32.to_le_bytes());
        ivf_header[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        ivf_header[28..32].copy_from_slice(&0u32.to_le_bytes());
        stdin.write_all(&ivf_header)?;

        let (tx, rx) = mpsc::channel();
        let reader_thread = thread::spawn(move || loop {
            let mut buf = vec![0u8; frame_bytes];
            let mut read_total = 0usize;
            while read_total < frame_bytes {
                match stdout.read(&mut buf[read_total..]) {
                    Ok(0) => {
                        if read_total > 0 {
                            let _ = tx.send(Err(FrameSourceError::DecodeFailed(format!(
                                "FFmpeg stdout truncated at {read_total} bytes, expected {frame_bytes}"
                            ))));
                        }
                        return;
                    }
                    Ok(n) => read_total += n,
                    Err(err) => {
                        let _ = tx.send(Err(FrameSourceError::Io(err)));
                        return;
                    }
                }
            }
            if tx.send(Ok(buf)).is_err() {
                return;
            }
        });

        let stderr_thread = thread::spawn(move || {
            let mut err_buf = String::new();
            let _ = stderr.read_to_string(&mut err_buf);
            err_buf
        });

        Ok(Self {
            child,
            stdin: Some(stdin),
            rx,
            reader_thread: Some(reader_thread),
            stderr_thread: Some(stderr_thread),
        })
    }

    fn write_frame(&mut self, au: &[u8], pts: u64) -> Result<(), FrameSourceError> {
        let au_len = u32::try_from(au.len()).map_err(|_| {
            FrameSourceError::InvalidPacket(format!("H.264 access unit too large: {}", au.len()))
        })?;
        let stdin = self.stdin.as_mut().ok_or_else(|| {
            FrameSourceError::DecodeFailed("FFmpeg pipe stdin already closed".to_string())
        })?;
        let mut frame_hdr = [0u8; 12];
        frame_hdr[0..4].copy_from_slice(&au_len.to_le_bytes());
        frame_hdr[4..12].copy_from_slice(&pts.to_le_bytes());
        stdin.write_all(&frame_hdr)?;
        stdin.write_all(au)?;
        stdin.flush()?;
        Ok(())
    }

    fn recv_frame(&self) -> Result<Vec<u8>, FrameSourceError> {
        match self.rx.recv() {
            Ok(res) => res,
            Err(_) => Err(FrameSourceError::DecodeFailed(
                "FFmpeg stdout closed before producing expected frame".to_string(),
            )),
        }
    }

    fn finish_and_check(&mut self) -> Result<(), FrameSourceError> {
        self.stdin.take();
        if let Some(handle) = self.reader_thread.take() {
            let _ = handle.join();
        }
        let status = self.child.wait()?;
        let stderr_text = self
            .stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if !status.success() {
            return Err(FrameSourceError::DecodeFailed(format!(
                "FFmpeg H.264 decode failed ({status}): {}",
                stderr_text.trim()
            )));
        }
        Ok(())
    }
}

impl Drop for FfmpegPipe {
    fn drop(&mut self) {
        self.stdin.take();
        if let Ok(None) = self.child.try_wait() {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
        if let Some(handle) = self.reader_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
    }
}

/// Persistent `ffmpeg` pipe Annex-B H.264 decoder yielding RGB8 frames with 1-frame pipeline lag.
pub struct H264StreamDecoder {
    width_px: u32,
    height_px: u32,
    frame_bytes: usize,
    ffmpeg_bin: PathBuf,
    sps: Option<Vec<u8>>,
    pps: Option<Vec<u8>>,
    pipe: Option<FfmpegPipe>,
    pending: VecDeque<PendingH264Meta>,
    frame_seq: u64,
}

impl H264StreamDecoder {
    pub fn new(
        width_px: u32,
        height_px: u32,
        ffmpeg_bin: Option<&str>,
    ) -> Result<Self, FrameSourceError> {
        if width_px == 0 || height_px == 0 {
            return Err(FrameSourceError::InvalidPacket(
                "H.264 stream dimensions must be positive".to_string(),
            ));
        }
        let frame_bytes = (width_px as usize)
            .checked_mul(height_px as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| FrameSourceError::InvalidPacket("image byte count overflow".into()))?;
        Ok(Self {
            width_px,
            height_px,
            frame_bytes,
            ffmpeg_bin: resolve_ffmpeg_bin(ffmpeg_bin),
            sps: None,
            pps: None,
            pipe: None,
            pending: VecDeque::new(),
            frame_seq: 0,
        })
    }

    fn build_access_unit(
        &mut self,
        payload: &[u8],
        is_keyframe: bool,
    ) -> Result<Vec<u8>, FrameSourceError> {
        let nals = split_annex_b_nals(payload);
        if nals.is_empty() {
            return Err(FrameSourceError::DecodeFailed(
                "H.264 FramedVideoPacket contains no Annex-B NAL units".to_string(),
            ));
        }

        let mut saw_idr = false;
        let mut saw_param_update = false;
        let mut picture_nals: Vec<Vec<u8>> = Vec::new();

        for nal in nals {
            if nal.is_empty() {
                continue;
            }
            let nal_type = nal[0] & 0x1F;
            let mut prefixed = Vec::with_capacity(4 + nal.len());
            prefixed.extend_from_slice(&[0, 0, 0, 1]);
            prefixed.extend_from_slice(nal);
            match nal_type {
                7 => {
                    self.sps = Some(prefixed);
                    saw_param_update = true;
                }
                8 => {
                    self.pps = Some(prefixed);
                    saw_param_update = true;
                }
                9 => continue,
                5 => {
                    saw_idr = true;
                    picture_nals.push(prefixed);
                }
                _ => picture_nals.push(prefixed),
            }
        }

        if picture_nals.is_empty() {
            return Err(FrameSourceError::DecodeFailed(
                "H.264 FramedVideoPacket contains no video slice NAL units".to_string(),
            ));
        }
        let sps = self.sps.as_ref().ok_or_else(|| {
            FrameSourceError::DecodeFailed(
                "H.264 stream missing SPS before coded picture".to_string(),
            )
        })?;
        let pps = self.pps.as_ref().ok_or_else(|| {
            FrameSourceError::DecodeFailed(
                "H.264 stream missing PPS before coded picture".to_string(),
            )
        })?;

        let mut au = Vec::new();
        if self.pipe.is_none() || saw_idr || is_keyframe || saw_param_update {
            au.extend_from_slice(sps);
            au.extend_from_slice(pps);
        }
        for nal in picture_nals {
            au.extend_from_slice(&nal);
        }
        Ok(au)
    }

    fn assemble_decoded_frame(&self, meta: PendingH264Meta, pixels: Vec<u8>) -> DecodedFrame {
        let decode_ns = u64::try_from(meta.enqueued_at.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let digest = hex::encode(Sha256::digest(&pixels));
        DecodedFrame {
            frame: CameraFrame {
                station_id: meta.station_id,
                station_session_id: meta.station_session_id,
                camera_role: meta.camera_role,
                frame_id: meta.frame_id,
                capture_time: meta.capture_time,
                image: ImagePlane {
                    width_px: self.width_px,
                    height_px: self.height_px,
                    pixel_format: LocalPixelFormat::Rgb8,
                    row_stride_bytes: (self.width_px as usize) * 3,
                    pixels,
                },
                camera_config_ref: meta.camera_config_ref,
            },
            frame_index: meta.frame_index,
            decode_duration_ns: decode_ns,
            decoded_pixel_sha256: digest,
        }
    }

    fn push_packet(
        &mut self,
        meta: PendingH264Meta,
        payload: &[u8],
        is_keyframe: bool,
    ) -> Result<Option<DecodedFrame>, FrameSourceError> {
        let au = self.build_access_unit(payload, is_keyframe)?;
        if self.pipe.is_none() {
            self.pipe = Some(FfmpegPipe::spawn(
                &self.ffmpeg_bin,
                self.width_px,
                self.height_px,
                self.frame_bytes,
                au.len(),
            )?);
        }
        let pts = self.frame_seq;
        self.frame_seq += 1;
        if let Some(pipe) = self.pipe.as_mut() {
            pipe.write_frame(&au, pts)?;
        }
        self.pending.push_back(meta);

        if self.pending.len() >= 2 {
            let pixels = match self.pipe.as_ref() {
                Some(pipe) => pipe.recv_frame(),
                None => Err(FrameSourceError::DecodeFailed(
                    "FFmpeg pipe not initialized".to_string(),
                )),
            };
            let pixels = match pixels {
                Ok(p) => p,
                Err(err) => {
                    if let Some(mut pipe) = self.pipe.take() {
                        pipe.finish_and_check()?;
                    }
                    return Err(err);
                }
            };
            let ready_meta = self.pending.pop_front().ok_or_else(|| {
                FrameSourceError::DecodeFailed("pending metadata queue underflow".to_string())
            })?;
            return Ok(Some(self.assemble_decoded_frame(ready_meta, pixels)));
        }
        Ok(None)
    }

    fn flush(&mut self) -> Result<Vec<DecodedFrame>, FrameSourceError> {
        let Some(mut pipe) = self.pipe.take() else {
            return Ok(Vec::new());
        };
        // Closing stdin signals EOF to ffmpeg so it flushes the final buffered frame.
        pipe.stdin.take();
        let mut flushed = Vec::with_capacity(self.pending.len());
        while let Some(meta) = self.pending.pop_front() {
            let pixels = match pipe.recv_frame() {
                Ok(p) => p,
                Err(err) => {
                    pipe.finish_and_check()?;
                    return Err(err);
                }
            };
            flushed.push(self.assemble_decoded_frame(meta, pixels));
        }
        pipe.finish_and_check()?;
        Ok(flushed)
    }
}

pub fn decode_video_packet(
    packet: FramedVideoPacket,
    h264_decoders: &mut HashMap<(String, i32), H264StreamDecoder>,
    ffmpeg_bin: Option<&str>,
) -> Result<Option<DecodedFrame>, FrameSourceError> {
    if packet.station_id.is_empty()
        || packet.station_session_id.is_empty()
        || packet.frame_id.is_empty()
    {
        return Err(FrameSourceError::InvalidPacket(
            "FramedVideoPacket requires station_id, station_session_id, and frame_id".to_string(),
        ));
    }
    if packet.station_config_digest.is_empty() {
        return Err(FrameSourceError::InvalidPacket(
            "FramedVideoPacket requires station_config_digest".to_string(),
        ));
    }
    if packet.width_px == 0 || packet.height_px == 0 {
        return Err(FrameSourceError::InvalidPacket(
            "FramedVideoPacket dimensions must be positive".to_string(),
        ));
    }

    let role = CameraRole::try_from(packet.camera_role).unwrap_or(CameraRole::Unspecified);
    if role == CameraRole::Unspecified {
        return Err(FrameSourceError::InvalidPacket(
            "FramedVideoPacket requires CAMERA_ROLE_MAIN or CAMERA_ROLE_AUXILIARY".to_string(),
        ));
    }
    let capture_time = packet.capture_time.ok_or_else(|| {
        FrameSourceError::InvalidPacket("FramedVideoPacket missing capture_time".to_string())
    })?;
    if capture_time.clock_domain_id.trim().is_empty()
        || capture_time.exposure_end_ns < capture_time.exposure_start_ns
        || capture_time.clock_uncertainty_ns < 0
        || capture_time.rolling_shutter_model.trim().is_empty()
    {
        return Err(FrameSourceError::InvalidPacket(
            "FramedVideoPacket contains invalid CaptureTime".to_string(),
        ));
    }

    let width = packet.width_px;
    let height = packet.height_px;
    let codec = VideoCodec::try_from(packet.codec).unwrap_or(VideoCodec::Unspecified);

    match codec {
        VideoCodec::Raw => {
            let pb_fmt =
                PixelFormat::try_from(packet.pixel_format).unwrap_or(PixelFormat::Unspecified);
            let fmt = match pb_fmt {
                PixelFormat::Gray8 => LocalPixelFormat::Gray8,
                PixelFormat::Rgb8 => LocalPixelFormat::Rgb8,
                PixelFormat::Bgr8 => LocalPixelFormat::Bgr8,
                other => {
                    return Err(FrameSourceError::InvalidPacket(format!(
                        "unsupported RAW pixel format: {other:?}"
                    )));
                }
            };
            let t0 = Instant::now();
            let stride = packet.row_stride_bytes as usize;
            let min_stride = (width as usize) * fmt.channels();
            if stride < min_stride {
                return Err(FrameSourceError::InvalidPacket(format!(
                    "RAW row_stride_bytes {stride} smaller than {min_stride}"
                )));
            }
            let expected_bytes = stride * (height as usize);
            if packet.payload.len() != expected_bytes {
                return Err(FrameSourceError::InvalidPacket(format!(
                    "RAW payload size {} != expected {expected_bytes}",
                    packet.payload.len()
                )));
            }
            let elapsed = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let digest = hex::encode(Sha256::digest(&packet.payload));
            Ok(Some(DecodedFrame {
                frame: CameraFrame {
                    station_id: packet.station_id,
                    station_session_id: packet.station_session_id,
                    camera_role: role,
                    frame_id: packet.frame_id,
                    capture_time,
                    image: ImagePlane {
                        width_px: width,
                        height_px: height,
                        pixel_format: fmt,
                        row_stride_bytes: stride,
                        pixels: packet.payload,
                    },
                    camera_config_ref: packet.station_config_digest,
                },
                frame_index: packet.frame_index,
                decode_duration_ns: elapsed,
                decoded_pixel_sha256: digest,
            }))
        }
        VideoCodec::H264 => {
            let key = (packet.station_id.clone(), role as i32);
            let decoder = match h264_decoders.entry(key) {
                std::collections::hash_map::Entry::Occupied(entry) => {
                    let dec = entry.into_mut();
                    if (dec.width_px, dec.height_px) != (width, height) {
                        return Err(FrameSourceError::InvalidPacket(
                            "H.264 stream dimensions changed mid-session".to_string(),
                        ));
                    }
                    dec
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(H264StreamDecoder::new(width, height, ffmpeg_bin)?)
                }
            };
            let meta = PendingH264Meta {
                station_id: packet.station_id,
                station_session_id: packet.station_session_id,
                camera_role: role,
                frame_id: packet.frame_id,
                capture_time,
                camera_config_ref: packet.station_config_digest,
                frame_index: packet.frame_index,
                enqueued_at: Instant::now(),
            };
            decoder.push_packet(meta, &packet.payload, packet.is_keyframe)
        }
        other => Err(FrameSourceError::InvalidPacket(format!(
            "unsupported FramedVideoPacket codec: {other:?}"
        ))),
    }
}

/// FrameSource reading `StationConfig`, `FramedVideoPacket`, and `ProgressReport` from V-Switch.
pub struct VirtualBusFrameSource<R> {
    reader: R,
    timeout: std::time::Duration,
    ffmpeg_bin: Option<String>,
    h264_decoders: HashMap<(String, i32), H264StreamDecoder>,
    pending_configs: Vec<StationConfig>,
    ready_frames: VecDeque<DecodedFrame>,
    eof_reached: bool,
}

impl<R: tokio::io::AsyncRead + Unpin> VirtualBusFrameSource<R> {
    pub fn new(reader: R, timeout: std::time::Duration, ffmpeg_bin: Option<String>) -> Self {
        Self {
            reader,
            timeout,
            ffmpeg_bin,
            h264_decoders: HashMap::new(),
            pending_configs: Vec::new(),
            ready_frames: VecDeque::new(),
            eof_reached: false,
        }
    }

    fn flush_h264_decoders(&mut self) -> Result<(), FrameSourceError> {
        let mut keys: Vec<(String, i32)> = self.h264_decoders.keys().cloned().collect();
        keys.sort();
        for key in keys {
            if let Some(decoder) = self.h264_decoders.get_mut(&key) {
                for frame in decoder.flush()? {
                    self.ready_frames.push_back(frame);
                }
            }
        }
        Ok(())
    }
}

impl<R: tokio::io::AsyncRead + Unpin> FrameSource for VirtualBusFrameSource<R> {
    fn take_station_configs(&mut self) -> Vec<StationConfig> {
        std::mem::take(&mut self.pending_configs)
    }

    async fn next_frame(&mut self) -> Result<Option<DecodedFrame>, FrameSourceError> {
        if let Some(frame) = self.ready_frames.pop_front() {
            return Ok(Some(frame));
        }
        if self.eof_reached {
            return Ok(None);
        }
        loop {
            let msg: Option<crate::proto::BusMessage> = tokio::time::timeout(
                self.timeout,
                read_length_prefixed_async(&mut self.reader, MAX_FRAME_BYTES),
            )
            .await
            .map_err(|_| BusClientError::Timeout(self.timeout))??;
            let Some(msg) = msg else {
                self.eof_reached = true;
                self.flush_h264_decoders()?;
                return Ok(self.ready_frames.pop_front());
            };
            match msg.payload {
                Some(bus_message::Payload::StationConfig(cfg)) => {
                    self.pending_configs.push(cfg);
                }
                Some(bus_message::Payload::VideoPacket(packet)) => {
                    if let Some(decoded) = decode_video_packet(
                        packet,
                        &mut self.h264_decoders,
                        self.ffmpeg_bin.as_deref(),
                    )? {
                        return Ok(Some(decoded));
                    }
                }
                Some(bus_message::Payload::ProgressReport(report)) if report.finite_end_reached => {
                    self.eof_reached = true;
                    self.flush_h264_decoders()?;
                    return Ok(self.ready_frames.pop_front());
                }
                other => {
                    return Err(FrameSourceError::UnexpectedMessage(format!("{other:?}")));
                }
            }
        }
    }

    fn close(&mut self) {
        self.h264_decoders.clear();
        self.ready_frames.clear();
        self.eof_reached = true;
    }
}

/// Split `OnlineBusClient` into a reader handle for `VirtualBusFrameSource` and a writer handle for `EdgeProcess`.
pub struct BusHandle {
    pub reader: tokio::net::tcp::OwnedReadHalf,
    pub writer: tokio::net::tcp::OwnedWriteHalf,
    pub timeout: std::time::Duration,
    pub next_seq: u64,
}

impl OnlineBusClient {
    pub fn into_split(self) -> (tokio::net::tcp::OwnedReadHalf, BusWriter) {
        // Expose reader/writer split after handshake.
        let (reader, writer, timeout, next_seq) = self.into_parts();
        (
            reader,
            BusWriter {
                writer,
                timeout,
                next_seq,
            },
        )
    }
}

pub struct BusWriter {
    writer: tokio::net::tcp::OwnedWriteHalf,
    timeout: std::time::Duration,
    next_seq: u64,
}

impl BusWriter {
    pub async fn send_payload(
        &mut self,
        payload: bus_message::Payload,
    ) -> Result<(), BusClientError> {
        let seq = self.next_seq;
        self.next_seq += 1;
        let msg = crate::proto::BusMessage {
            bus_sequence_no: seq,
            sent_wall_time_ns: crate::proto::now_wall_time_ns(),
            payload: Some(payload),
        };
        tokio::time::timeout(
            self.timeout,
            crate::framing::write_length_prefixed_async(&mut self.writer, &msg, MAX_FRAME_BYTES),
        )
        .await
        .map_err(|_| BusClientError::Timeout(self.timeout))??;
        Ok(())
    }

    pub async fn shutdown(&mut self) {
        use tokio::io::AsyncWriteExt;
        let _ = self.writer.shutdown().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_h264_aus(
        width: u32,
        height: u32,
        frame_count: usize,
        gop: usize,
    ) -> (Vec<Vec<u8>>, Vec<u8>) {
        let ffmpeg = resolve_ffmpeg_bin(None);
        let h264_out = Command::new(&ffmpeg)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                &format!("testsrc2=size={width}x{height}:rate=25"),
                "-frames:v",
                &frame_count.to_string(),
                "-c:v",
                "libx264",
                "-profile:v",
                "baseline",
                "-g",
                &gop.to_string(),
                "-bf",
                "0",
                "-pix_fmt",
                "yuv420p",
                "-f",
                "h264",
                "pipe:1",
            ])
            .output()
            .expect("ffmpeg must encode synthetic h264");
        assert!(
            h264_out.status.success(),
            "ffmpeg encode failed: {}",
            String::from_utf8_lossy(&h264_out.stderr)
        );
        let h264 = h264_out.stdout;

        let mut ref_cmd = Command::new(&ffmpeg)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "h264",
                "-i",
                "pipe:0",
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("ffmpeg ref decode spawn");
        ref_cmd.stdin.take().unwrap().write_all(&h264).unwrap();
        let ref_out = ref_cmd.wait_with_output().unwrap();
        assert!(ref_out.status.success());

        let mut aus = Vec::new();
        let mut cur = Vec::new();
        for nal in split_annex_b_nals(&h264) {
            if nal.is_empty() {
                continue;
            }
            let nt = nal[0] & 0x1F;
            if nt == 9 {
                continue;
            }
            cur.extend_from_slice(&[0, 0, 0, 1]);
            cur.extend_from_slice(nal);
            if nt == 1 || nt == 5 {
                aus.push(std::mem::take(&mut cur));
            }
        }
        assert_eq!(aus.len(), frame_count);
        (aus, ref_out.stdout)
    }

    fn test_meta(idx: usize) -> PendingH264Meta {
        PendingH264Meta {
            station_id: "st-1".to_string(),
            station_session_id: "sess-1".to_string(),
            camera_role: CameraRole::Main,
            frame_id: format!("f-{idx}"),
            capture_time: CaptureTime {
                clock_domain_id: "sim".to_string(),
                exposure_start_ns: (idx as i64) * 40_000_000,
                exposure_end_ns: (idx as i64) * 40_000_000 + 1_000_000,
                clock_uncertainty_ns: 1000,
                rolling_shutter_model: "global".to_string(),
            },
            camera_config_ref: "cfg-digest".to_string(),
            frame_index: idx as u64,
            enqueued_at: Instant::now(),
        }
    }

    #[test]
    fn persistent_h264_pipe_decodes_multi_gop_bit_exact() {
        let (width, height, count) = (64u32, 64u32, 10usize);
        let frame_bytes = (width as usize) * (height as usize) * 3;
        let (aus, ref_rgb) = synthetic_h264_aus(width, height, count, 4);
        assert_eq!(ref_rgb.len(), count * frame_bytes);

        let mut dec = H264StreamDecoder::new(width, height, None).unwrap();
        let mut decoded = Vec::new();
        for (i, au) in aus.iter().enumerate() {
            if let Some(frame) = dec.push_packet(test_meta(i), au, i % 4 == 0).unwrap() {
                decoded.push(frame);
            }
        }
        decoded.extend(dec.flush().unwrap());

        assert_eq!(decoded.len(), count);
        for (i, frame) in decoded.iter().enumerate() {
            assert_eq!(frame.frame_index, i as u64);
            assert_eq!(frame.frame.frame_id, format!("f-{i}"));
            let expected = &ref_rgb[i * frame_bytes..(i + 1) * frame_bytes];
            assert_eq!(
                frame.frame.image.pixels.as_slice(),
                expected,
                "frame {i} mismatch"
            );
        }
    }

    #[test]
    fn persistent_h264_pipe_decodes_single_frame_on_flush() {
        let (width, height) = (64u32, 64u32);
        let (aus, ref_rgb) = synthetic_h264_aus(width, height, 1, 1);

        let mut dec = H264StreamDecoder::new(width, height, None).unwrap();
        assert!(dec
            .push_packet(test_meta(0), &aus[0], true)
            .unwrap()
            .is_none());
        let flushed = dec.flush().unwrap();
        assert_eq!(flushed.len(), 1);
        assert_eq!(flushed[0].frame.frame_id, "f-0");
        assert_eq!(flushed[0].frame.image.pixels, ref_rgb);
    }

    #[test]
    fn persistent_h264_pipe_rejects_missing_sps_pps() {
        let mut dec = H264StreamDecoder::new(64, 64, None).unwrap();
        let fake_slice = [0u8, 0, 0, 1, 0x41, 0x9A];
        let err = dec
            .push_packet(test_meta(0), &fake_slice, false)
            .unwrap_err();
        assert!(matches!(err, FrameSourceError::DecodeFailed(_)));
    }
}
