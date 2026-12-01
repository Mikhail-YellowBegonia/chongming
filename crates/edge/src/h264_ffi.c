#include <libavcodec/avcodec.h>
#include <libavutil/error.h>
#include <libavutil/imgutils.h>
#include <libavutil/log.h>
#include <libswscale/swscale.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int width;
    int height;
    AVCodecContext *ctx;
    AVPacket *pkt;
    AVFrame *frame;
    struct SwsContext *sws;
    uint8_t *in_buf;
    size_t in_cap;
} CmH264Decoder;

static void write_err(char *err_buf, size_t err_cap, const char *msg) {
    if (!err_buf || err_cap == 0) {
        return;
    }
    snprintf(err_buf, err_cap, "%s", msg ? msg : "unknown error");
}

static void write_av_err(char *err_buf, size_t err_cap, const char *prefix, int errnum) {
    if (!err_buf || err_cap == 0) {
        return;
    }
    char av_msg[128];
    av_strerror(errnum, av_msg, sizeof(av_msg));
    snprintf(err_buf, err_cap, "%s: %s", prefix, av_msg);
}

void cm_h264_free(void *handle) {
    if (!handle) {
        return;
    }
    CmH264Decoder *h = (CmH264Decoder *)handle;
    if (h->sws) {
        sws_freeContext(h->sws);
    }
    if (h->frame) {
        av_frame_free(&h->frame);
    }
    if (h->pkt) {
        av_packet_free(&h->pkt);
    }
    if (h->ctx) {
        avcodec_free_context(&h->ctx);
    }
    free(h->in_buf);
    free(h);
}

void *cm_h264_new(int width, int height, char *err_buf, size_t err_cap) {
    if (width <= 0 || height <= 0) {
        write_err(err_buf, err_cap, "H.264 decoder dimensions must be positive");
        return NULL;
    }
    av_log_set_level(AV_LOG_ERROR);

    const AVCodec *codec = avcodec_find_decoder(AV_CODEC_ID_H264);
    if (!codec) {
        write_err(err_buf, err_cap, "libavcodec H.264 decoder not found");
        return NULL;
    }

    CmH264Decoder *h = (CmH264Decoder *)calloc(1, sizeof(CmH264Decoder));
    if (!h) {
        write_err(err_buf, err_cap, "out of memory allocating CmH264Decoder");
        return NULL;
    }
    h->width = width;
    h->height = height;

    h->ctx = avcodec_alloc_context3(codec);
    h->pkt = av_packet_alloc();
    h->frame = av_frame_alloc();
    if (!h->ctx || !h->pkt || !h->frame) {
        write_err(err_buf, err_cap, "failed to allocate libavcodec decoder structures");
        cm_h264_free(h);
        return NULL;
    }

    h->ctx->thread_count = 1;
    h->ctx->flags |= AV_CODEC_FLAG_LOW_DELAY;

    int ret = avcodec_open2(h->ctx, codec, NULL);
    if (ret < 0) {
        write_av_err(err_buf, err_cap, "avcodec_open2 failed", ret);
        cm_h264_free(h);
        return NULL;
    }
    return h;
}

int cm_h264_decode_rgb24(
    void *handle,
    const uint8_t *data,
    size_t len,
    uint8_t *out_rgb,
    size_t out_cap,
    char *err_buf,
    size_t err_cap
) {
    if (!handle || !data || len == 0 || !out_rgb) {
        write_err(err_buf, err_cap, "invalid arguments to cm_h264_decode_rgb24");
        return -1;
    }
    CmH264Decoder *h = (CmH264Decoder *)handle;
    size_t needed_out = (size_t)h->width * (size_t)h->height * 3u;
    if (out_cap < needed_out) {
        write_err(err_buf, err_cap, "output RGB24 buffer too small");
        return -1;
    }

    size_t padded_len = len + AV_INPUT_BUFFER_PADDING_SIZE;
    if (padded_len > h->in_cap) {
        uint8_t *grown = (uint8_t *)realloc(h->in_buf, padded_len);
        if (!grown) {
            write_err(err_buf, err_cap, "out of memory growing H.264 packet buffer");
            return -1;
        }
        h->in_buf = grown;
        h->in_cap = padded_len;
    }
    memcpy(h->in_buf, data, len);
    memset(h->in_buf + len, 0, AV_INPUT_BUFFER_PADDING_SIZE);

    av_packet_unref(h->pkt);
    h->pkt->data = h->in_buf;
    h->pkt->size = (int)len;

    int ret = avcodec_send_packet(h->ctx, h->pkt);
    if (ret < 0) {
        write_av_err(err_buf, err_cap, "avcodec_send_packet failed", ret);
        return -1;
    }

    ret = avcodec_receive_frame(h->ctx, h->frame);
    if (ret < 0) {
        write_av_err(err_buf, err_cap, "avcodec_receive_frame failed", ret);
        return -1;
    }

    if (h->frame->width != h->width || h->frame->height != h->height) {
        char msg[128];
        snprintf(
            msg,
            sizeof(msg),
            "decoded frame dimensions %dx%d != expected %dx%d",
            h->frame->width,
            h->frame->height,
            h->width,
            h->height
        );
        av_frame_unref(h->frame);
        write_err(err_buf, err_cap, msg);
        return -1;
    }

    h->sws = sws_getCachedContext(
        h->sws,
        h->width,
        h->height,
        (enum AVPixelFormat)h->frame->format,
        h->width,
        h->height,
        AV_PIX_FMT_RGB24,
        SWS_BICUBIC,
        NULL,
        NULL,
        NULL
    );
    if (!h->sws) {
        av_frame_unref(h->frame);
        write_err(err_buf, err_cap, "sws_getCachedContext failed");
        return -1;
    }

    uint8_t *dst_data[4] = {out_rgb, NULL, NULL, NULL};
    int dst_linesize[4] = {h->width * 3, 0, 0, 0};
    sws_scale(
        h->sws,
        (const uint8_t *const *)h->frame->data,
        h->frame->linesize,
        0,
        h->height,
        dst_data,
        dst_linesize
    );
    av_frame_unref(h->frame);
    return 0;
}
