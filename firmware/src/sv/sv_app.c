/*
 * Speaker verification application layer, see sv_app.h.
 *
 * Threading: everything runs in the audio thread (the one calling ww_process), so no locking is needed.
 * The synchronous NPU inference blocks that thread for about 70 ms; make the DMIC memory slab big
 * enough to buffer that time (dmic.c: use at least 12 blocks of 10 ms, 20 recommended).
 */
#include <assert.h> /* the Axon model header uses static_assert */
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <zephyr/drivers/gpio.h>
#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>
#include <zephyr/logging/log_ctrl.h>
#include <zephyr/sys/crc.h>
#include <zephyr/sys/atomic.h>
#include <zephyr/sys/printk.h>

#include <axon/nrf_axon_platform.h>
#include <drivers/axon/nrf_axon_driver.h>
#include <drivers/axon/nrf_axon_nn_infer.h>

/* ---- model selection: change these two lines when the model is recompiled ---- */
#include "generated/nrf_axon_model_axon_user_instance_97788_.h"
#define SV_MODEL model_axon_user_instance_97788

#include "sv_app.h"
#include "sv_bank.h"
#include "sv_frontend.h"
#include "sv_store.h"
#include "sv_tables.h"
#include "sv_nap.h"

LOG_MODULE_REGISTER(sv, LOG_LEVEL_INF);

/* ---- tunables (override in prj.conf if the Kconfig entries are added) ---- */
#ifndef CONFIG_SV_ENROLL_COUNT
#define CONFIG_SV_ENROLL_COUNT 5
#endif
#ifndef CONFIG_SV_ACCEPT_THRESHOLD
#define CONFIG_SV_ACCEPT_THRESHOLD 600 /* cosine x 1000; a starting point, calibrate on the device */
#endif
#ifndef CONFIG_SV_ENROLL_MIN_COSINE
#define CONFIG_SV_ENROLL_MIN_COSINE 500 /* a new sample must be at least this similar to the previous ones */
#endif
/* Enrollment quality: a sample whose speech level is below this (dBFS, see SVLEVEL in the log) is rejected
 * with "please come closer". -100 = disabled: first collect SVLEVEL values at near / far distances. */
#ifndef CONFIG_SV_ENROLL_MIN_LEVEL_DB
#define CONFIG_SV_ENROLL_MIN_LEVEL_DB -100
#endif
/* Noise gate for verification: when the speech is less than this many dB above the background (the two SVLEVEL
 * values), the voice is not reliable enough to decide and the result is "too noisy, please try again" (not
 * accepted). -100 = disabled. Choose the value with dump_eval.py --min-snr. */
#ifndef CONFIG_SV_VERIFY_MIN_SNR_DB
#define CONFIG_SV_VERIFY_MIN_SNR_DB -100
#endif

/*
 * Voiceprint bank (sv_bank.h): accepted verifications in different places are kept in RRAM (up to SV_BANK_MAX = 40)
 * and help the enrolled voiceprint (the anchor, never changed) in places that look like them. Plain macros.
 *   stored only if: the ANCHOR ALONE scored >= SV_BANK_STORE_MIN_SCORE (and accepted it), speech >= SV_BANK_STORE_MIN_SNR_DB above the background,
 *                   and no entry is already more similar than SV_BANK_NOVELTY (a new place / condition).
 *   scoring:        max(anchor score, score against normalize(anchor + SV_BANK_WEIGHT * mean of the SV_BANK_TOPK
 *                   entries most similar to this utterance)).
 * A new enrollment or Button 2 empties the bank. SV_BANK_ENABLE 0 = the plain anchor, as before.
 */
#ifndef SV_BANK_ENABLE
#define SV_BANK_ENABLE 1
#endif
#ifndef SV_BANK_STORE_MIN_SCORE
#define SV_BANK_STORE_MIN_SCORE 800      /* anchor score x 1000 needed to store (at least the accept threshold) */
#endif
#ifndef SV_BANK_STORE_MIN_SNR_DB
#define SV_BANK_STORE_MIN_SNR_DB 15
#endif
#ifndef SV_BANK_NOVELTY
#define SV_BANK_NOVELTY 0.85f
#endif
#ifndef SV_BANK_TOPK
#define SV_BANK_TOPK 3
#endif
#ifndef SV_BANK_WEIGHT
#define SV_BANK_WEIGHT 1.0f
#endif
#ifndef CONFIG_SV_REFRACTORY_MS
#define CONFIG_SV_REFRACTORY_MS 1500 /* ignore wake word detections this soon after the previous one */
#endif

/* Log verbosity: 0 = key messages only (default), 1 = also details useful while tuning. Plain macro, no Kconfig. */
#ifndef SV_VERBOSE
#define SV_VERBOSE 0
#endif
#if SV_VERBOSE
#define LOG_VERBOSE(...) LOG_INF(__VA_ARGS__)
#else
#define LOG_VERBOSE(...) do { } while (0)
#endif

/* debug output switches (plain macros, no Kconfig needed) */
#ifndef SV_LOG_ENERGY
#define SV_LOG_ENERGY SV_VERBOSE /* print the energy profile of the 1.6 s window at every detection */
#endif
#ifndef SV_LOG_EMBEDDING
#define SV_LOG_EMBEDDING 0 /* hexdump the int8 embedding (for offline analysis; it is biometric data) */
#endif

/* NAP (sv_nap.h, made by make_sv_nap.py for THIS model): remove the embedding directions in which the same person
 * moves between a near and a far microphone, before the L2 normalization. Applies to enrollment, verification and
 * the voiceprint bank alike (all go through embed_latest()). After changing this or sv_nap.h: re-enroll. */
#ifndef SV_USE_NAP
#define SV_USE_NAP 1
#endif

/*
 * Button-confirmed learning (needs SV_BANK_ENABLE). A verification that is REJECTED but close (final score in
 * [SV_CONFIRM_GREY_LO, threshold)) is kept for SV_CONFIRM_WINDOW_S seconds; if the enrolled user presses
 * Button 1 in that time, it is stored in the voiceprint bank as a CONFIRMED entry. The attempt itself stays
 * rejected: the user says the wake word again, now with the help of the bank. Guards (the mouse may be shared,
 * so assume an impostor can press the button too):
 *   - the ENROLLED voiceprint alone (anchor, without the bank) must score >= SV_CONFIRM_ANCHOR_MIN, so confirmed
 *     entries can never walk the bank away from the enrolled voice,
 *   - speech >= SV_BANK_STORE_MIN_SNR_DB above the background,
 *   - at most SV_BANK_MAX_CONFIRMED confirmed entries (sv_bank.h); more replace the oldest confirmed one,
 *   - at most one confirmation every SV_CONFIRM_MIN_INTERVAL_S seconds.
 * Log lines (for sv_demo.py): SVCONFIRM,offer|skip|stored|denied|expired,...
 */
#ifdef CONFIG_SV_CONFIRM_GREY_LO      /* the Kconfig entries exist (Kconfig.sv_confirm): prj.conf decides */
#define SV_CONFIRM_ENABLE IS_ENABLED(CONFIG_SV_CONFIRM)
#define SV_CONFIRM_GREY_LO CONFIG_SV_CONFIRM_GREY_LO
#define SV_CONFIRM_ANCHOR_MIN CONFIG_SV_CONFIRM_ANCHOR_MIN
#define SV_CONFIRM_WINDOW_S CONFIG_SV_CONFIRM_WINDOW_S
#define SV_CONFIRM_MIN_INTERVAL_S CONFIG_SV_CONFIRM_MIN_INTERVAL_S
#endif
#ifndef SV_CONFIRM_ENABLE
#define SV_CONFIRM_ENABLE 1
#endif
#ifndef SV_CONFIRM_GREY_LO
#define SV_CONFIRM_GREY_LO 700           /* final score x 1000: lower end of the grey zone */
#endif
#ifndef SV_CONFIRM_ANCHOR_MIN
#define SV_CONFIRM_ANCHOR_MIN 700        /* anchor score x 1000 needed to learn a confirmed attempt */
#endif
#ifndef SV_CONFIRM_WINDOW_S
#define SV_CONFIRM_WINDOW_S 10           /* seconds to press Button 1 after the rejection */
#endif
#ifndef SV_CONFIRM_MIN_INTERVAL_S
#define SV_CONFIRM_MIN_INTERVAL_S 60     /* at most one confirmation per this many seconds */
#endif
#if SV_CONFIRM_ENABLE && !SV_BANK_ENABLE
#error "SV_CONFIRM_ENABLE needs SV_BANK_ENABLE"
#endif

/* Use only the frames of the spoken word (repeated to fill the 1.6 s window) to compute the voiceprint.
 * The word lasts ~0.7 s, so otherwise more than half of the window is room background, which then becomes
 * part of the voiceprint. Offline replay of the meeting-room recordings: EER 36.8% -> 26.3%.
 * Changing this makes stored voiceprints invalid (they are ignored and the user registers again). */
#ifndef SV_SPEECH_ONLY
#define SV_SPEECH_ONLY 0
#endif
#define SV_SPEECH_RISE 2.0f      /* a frame is speech if its mean log-mel is this much (natural log, ~9 dB) above the floor */
#define SV_SPEECH_PAD 3          /* frames kept before / after the speech */
#define SV_SPEECH_MIN_FRAMES 20  /* fewer speech frames than this: use the whole window */
#define SV_FE_VERSION (SV_SPEECH_ONLY ? 2u : 1u)

/*
 * Audio dump for data collection. After every analysed detection, the SV_DUMP_SAMPLES samples ending at the
 * detection are sent to the PC as "SVD" log lines (base64, 96 bytes per line) from a low-priority thread;
 * the analysed 1.6 s window is the last SV_WINDOW_SAMPLES of them. sv_demo.py saves each one as a .wav.
 * While a dump is being sent, later detections are still verified but not dumped.
 * prj.conf: CONFIG_LOG_BUFFER_SIZE=8192 (the base64 encoder is built in, no CONFIG_BASE64 needed).
 * Flow control: a line is queued only when the log queue is nearly empty (log_buffered_cnt), so the
 * transfer adapts to the real UART speed; the SVAUDIO / SVSTATE lines pause while a dump is being sent.
 * Voice recordings are personal data: collect only with consent, and set SV_DUMP_AUDIO 0 for customer demos.
 */
#ifndef SV_DUMP_AUDIO
#define SV_DUMP_AUDIO 1
#endif
#define SV_DUMP_MAX_QUEUED 2       /* queue a new line only when at most this many log messages are waiting */
#define SV_DUMP_WAIT_MS 500        /* give up waiting for the log queue after this long (then send anyway) */
#define SV_DUMP_SAMPLES 32000      /* 2.0 s */
#define SV_DUMP_CHUNK 96           /* bytes per line -> 128 base64 characters */

#ifndef SV_LOG_AUDIO
#define SV_LOG_AUDIO 1        /* print "SVAUDIO,<min>,<max>,<rms>" for the PC demo app (waveform animation) */
#endif
#ifndef SV_AUDIO_LOG_BLOCKS
#define SV_AUDIO_LOG_BLOCKS 5 /* 5 blocks of 10 ms = 50 ms -> 20 lines per second */
#endif

/* Button 3 (devicetree alias sw3, if the board has it) toggles CAPTURE mode for data collection: the board then
 * sends 2.0 s of audio after every finished transfer, without needing the wake word (ids from 1000000).
 * dmic_record.py plays files and stores what the board heard. Without sw3, set SV_CAPTURE_AT_BOOT 1. */
#if DT_NODE_HAS_STATUS(DT_ALIAS(sw3), okay)
#define NUM_BTN 4
#else
#define NUM_BTN 3
#endif
#ifndef SV_CAPTURE_AT_BOOT
#define SV_CAPTURE_AT_BOOT 0
#endif
#define SV_CAPTURE_ID_BASE 1000000u
#define BTN_DEBOUNCE_MS 250
#define BTN_ALL_MASK (BIT(NUM_BTN) - 1)
#define BLOCK_SAMPLES SV_FE_HOP /* 160 samples = 10 ms */
#define SV_WINDOW_SAMPLES ((SV_FRAMES - 1) * BLOCK_SAMPLES + SV_FE_WIN) /* 25840: audio behind one 1.6 s window */

#if !DT_NODE_HAS_STATUS(DT_ALIAS(sw0), okay) || !DT_NODE_HAS_STATUS(DT_ALIAS(sw1), okay) || \
	!DT_NODE_HAS_STATUS(DT_ALIAS(sw2), okay)
#error "devicetree aliases sw0, sw1 and sw2 are required"
#endif

/* ------------------------------------------------------------------------- state */
enum sv_mode { SV_MODE_REGISTER, SV_MODE_NORMAL };

static struct {
	enum sv_mode mode;
	bool have_voiceprint;
	float voiceprint[SV_EMB];   /* L2-normalized */
	int enroll_n;
	float enroll_sum[SV_EMB];   /* sum of L2-normalized embeddings */
	int64_t last_detect_ms;
	uint32_t tag;               /* identifies model + front-end, stored with the voiceprint */
} g;

#if SV_CONFIRM_ENABLE
/* a rejected attempt waiting for Button 1 (see SV_CONFIRM_ENABLE) */
static struct {
	bool valid;
	int64_t t_ms;
	uint32_t id;
	float score, anchor;
	float emb[SV_EMB];
} g_conf;
static int64_t g_conf_last_ms;          /* last successful confirmation, 0 = never */
#endif

/* ------------------------------------------------------------------------- audio / features */
static int16_t g_hist[SV_FE_WIN];             /* last 400 samples */
static int g_hist_n;                          /* valid samples in g_hist (saturates at 400) */
static float g_ring[SV_FRAMES][SV_MELS];      /* newest 160 log-mel frames */
static int g_head;                            /* next slot to write = oldest frame */
static uint32_t g_frames_total;
static float g_win[SV_FRAMES][SV_MELS];       /* chronological copy used for one inference */
static float g_lvl[SV_FRAMES];                /* mean square (int16 units) of the newest 10 ms of each frame */
static float g_level_db, g_floor_db;          /* speech / background level of the last analysed window, dBFS */
static uint32_t g_det_id;                     /* analysed detections since boot (SVLEVEL id = audio dump id) */

#if SV_DUMP_AUDIO
BUILD_ASSERT(SV_DUMP_SAMPLES % BLOCK_SAMPLES == 0, "dump buffer must hold whole 10 ms blocks");
BUILD_ASSERT(SV_DUMP_SAMPLES >= SV_WINDOW_SAMPLES, "dump buffer must cover the analysed window");
static int16_t g_pcm[SV_DUMP_SAMPLES];        /* raw audio ring, frozen while a dump is being sent */
static int g_pcm_head;                        /* next write position = oldest sample */
static uint32_t g_pcm_n;                      /* samples written so far (saturates) */
static atomic_t g_dump_busy;
static atomic_t g_capture;                    /* 1 = capture mode (continuous 2 s chunks) */
static uint32_t g_cap_seq;
static uint32_t g_dump_id;
static K_SEM_DEFINE(g_dump_sem, 0, 1);

/* Standard base64 (RFC 4648, with '=' padding); dst must hold 4 * ((n + 2) / 3) + 1 bytes. */
static size_t sv_b64(char *dst, const uint8_t *src, size_t n)
{
	static const char tab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	size_t j = 0;

	for (size_t i = 0; i < n; i += 3) {
		const uint32_t v = ((uint32_t)src[i] << 16) | ((i + 1 < n) ? ((uint32_t)src[i + 1] << 8) : 0u) |
				   ((i + 2 < n) ? (uint32_t)src[i + 2] : 0u);

		dst[j++] = tab[(v >> 18) & 63u];
		dst[j++] = tab[(v >> 12) & 63u];
		dst[j++] = (i + 1 < n) ? tab[(v >> 6) & 63u] : '=';
		dst[j++] = (i + 2 < n) ? tab[v & 63u] : '=';
	}
	dst[j] = '\0';
	return j;
}

static void dump_thread(void *p1, void *p2, void *p3)
{
	ARG_UNUSED(p1);
	ARG_UNUSED(p2);
	ARG_UNUSED(p3);
	static char b64[((SV_DUMP_CHUNK + 2) / 3) * 4 + 1];
	const size_t total = sizeof(g_pcm);
	const uint8_t *p = (const uint8_t *)g_pcm;

	for (;;) {
		k_sem_take(&g_dump_sem, K_FOREVER);
		const size_t start = (size_t)g_pcm_head * sizeof(int16_t);   /* chronological: oldest first */
		uint32_t crc = 0;
		unsigned int seq = 0;

		LOG_INF("SVDUMP,BEGIN,id=%u,samples=%u,rate=16000,window=%u", (unsigned)g_dump_id,
			(unsigned)SV_DUMP_SAMPLES, (unsigned)SV_WINDOW_SAMPLES);
		for (size_t off = 0; off < total; off += SV_DUMP_CHUNK, seq++) {
			uint8_t chunk[SV_DUMP_CHUNK];
			const size_t n = (total - off < SV_DUMP_CHUNK) ? (total - off) : SV_DUMP_CHUNK;

			for (size_t i = 0; i < n; i++) {
				chunk[i] = p[(start + off + i) % total];
			}
			crc = crc32_ieee_update(crc, chunk, n);
			(void)sv_b64(b64, chunk, n);
			for (int w = 0; w < SV_DUMP_WAIT_MS && log_buffered_cnt() > SV_DUMP_MAX_QUEUED; w++) {
				k_msleep(1);           /* wait until the UART has sent what is queued */
			}
			LOG_INF("SVD,%u,%u,%s", (unsigned)g_dump_id, seq, b64);
		}
		LOG_INF("SVDUMP,END,id=%u,crc=%08x", (unsigned)g_dump_id, (unsigned)crc);
		if (atomic_get(&g_capture)) {
			g_pcm_n = 0;                    /* capture: the next chunk is entirely new audio */
		}
		atomic_set(&g_dump_busy, 0);
	}
}
K_THREAD_DEFINE(sv_dump_tid, 1536, dump_thread, NULL, NULL, NULL, 12, 0, 0);
#endif
static int8_t g_in[SV_FRAMES][SV_MELS];
static int8_t g_out[SV_EMB] __aligned(4);
static uint32_t g_npu_us_last, g_npu_us_max, g_npu_runs; /* NPU inference time statistics */
static bool g_ready; /* set at the end of sv_app_init(); the entry points do nothing before that */

#if SV_LOG_AUDIO
/* Min / max / RMS of the audio, summarized every SV_AUDIO_LOG_BLOCKS blocks. */
static void audio_level_log(const int16_t *pcm)
{
#if SV_DUMP_AUDIO
	if (atomic_get(&g_dump_busy)) {
		return;                        /* keep the UART free for the audio dump */
	}
#endif
	static int blocks, state_div, cfg_div;
	static int mn = 32767, mx = -32768;
	static uint64_t sumsq;

	for (int i = 0; i < BLOCK_SAMPLES; i++) {
		const int v = pcm[i];

		if (v < mn) {
			mn = v;
		}
		if (v > mx) {
			mx = v;
		}
		sumsq += (uint64_t)((int32_t)v * (int32_t)v);
	}
	if (++blocks >= SV_AUDIO_LOG_BLOCKS) {
		LOG_INF("SVAUDIO,%d,%d,%u", mn, mx,
			(unsigned)sqrtf((float)sumsq / (float)(blocks * BLOCK_SAMPLES)));
		blocks = 0;
		mn = 32767;
		mx = -32768;
		sumsq = 0;
		/* once per second: current state, so a PC app that connects later knows where we are */
		if (++state_div >= 1000 / (SV_AUDIO_LOG_BLOCKS * 10)) {
			state_div = 0;
			LOG_INF("SVSTATE,%s,%d,%d,%d", g.mode == SV_MODE_REGISTER ? "REGISTER" : "NORMAL", g.enroll_n,
				CONFIG_SV_ENROLL_COUNT, g.have_voiceprint ? 1 : 0);
			if (++cfg_div >= 10) {
				cfg_div = 0;
				LOG_INF("SVCONFIG,thr=%d,speech_only=%d,min_level=%d,min_snr=%d,bank=%d/%d,confirm=%d,confirmed=%d/%d",
					CONFIG_SV_ACCEPT_THRESHOLD, SV_SPEECH_ONLY, CONFIG_SV_ENROLL_MIN_LEVEL_DB,
					CONFIG_SV_VERIFY_MIN_SNR_DB, SV_BANK_ENABLE ? sv_bank_count() : 0,
					SV_BANK_ENABLE ? SV_BANK_MAX : 0, SV_CONFIRM_ENABLE ? SV_CONFIRM_GREY_LO : 0,
					SV_CONFIRM_ENABLE ? sv_bank_count_confirmed() : 0,
					SV_CONFIRM_ENABLE ? SV_BANK_MAX_CONFIRMED : 0);
			}
		}
	}
}
#endif
void sv_audio_feed(const int16_t *pcm160)
{
	if (!g_ready) {
		return;
	}
#if SV_LOG_AUDIO
	audio_level_log(pcm160);
#endif
#if SV_DUMP_AUDIO
	if (!atomic_get(&g_dump_busy)) {
		memcpy(&g_pcm[g_pcm_head], pcm160, BLOCK_SAMPLES * sizeof(int16_t));
		g_pcm_head = (g_pcm_head + BLOCK_SAMPLES) % SV_DUMP_SAMPLES;
		if (g_pcm_n < SV_DUMP_SAMPLES) {
			g_pcm_n += BLOCK_SAMPLES;
		}
		if (atomic_get(&g_capture) && g_pcm_n >= SV_DUMP_SAMPLES && atomic_cas(&g_dump_busy, 0, 1)) {
			g_dump_id = SV_CAPTURE_ID_BASE + (++g_cap_seq);
			k_sem_give(&g_dump_sem);
		}
	}
#endif
	/* slide the 400-sample window by 160 samples */
	memmove(g_hist, g_hist + BLOCK_SAMPLES, (SV_FE_WIN - BLOCK_SAMPLES) * sizeof(int16_t));
	memcpy(g_hist + (SV_FE_WIN - BLOCK_SAMPLES), pcm160, BLOCK_SAMPLES * sizeof(int16_t));
	if (g_hist_n < SV_FE_WIN) {
		g_hist_n += BLOCK_SAMPLES;
		if (g_hist_n < SV_FE_WIN) {
			return;
		}
	}
	sv_fe_frame(g_hist, g_ring[g_head]);
	{
		float acc = 0.0f;

		for (int i = 0; i < BLOCK_SAMPLES; i++) {
			acc += (float)pcm160[i] * (float)pcm160[i];
		}
		g_lvl[g_head] = acc / (float)BLOCK_SAMPLES;
	}
	g_head = (g_head + 1) % SV_FRAMES;
	g_frames_total++;
}

static float input_mult(void)
{
	const nrf_axon_nn_compiled_model_input_s *in = &SV_MODEL.inputs[0];

	return (float)in->quant_mult / (float)(1u << in->quant_round);
}

static float output_scale(void)
{
	const nrf_axon_compiled_model_output_s *o = &SV_MODEL.outputs[0];

	return (float)o->dequant_mult / (float)(1u << o->dequant_round);
}

static float dot(const float *a, const float *b)
{
	float s = 0.0f;

	for (int i = 0; i < SV_EMB; i++) {
		s += a[i] * b[i];
	}
	return s;
}

static bool l2_normalize(float *v)
{
	const float n2 = dot(v, v);

	if (n2 <= 1e-12f) {
		return false;
	}
	const float inv = 1.0f / sqrtf(n2);

	for (int i = 0; i < SV_EMB; i++) {
		v[i] *= inv;
	}
	return true;
}

#if SV_LOG_ENERGY
/* Mean log-mel of every 100 ms of the 1.6 s window, oldest first: shows where the word sits in the window. */
static void log_energy_profile(void)
{
	char line[16 * 6 + 1];
	int pos = 0;

	for (int s = 0; s < SV_FRAMES / 10; s++) {
		float acc = 0.0f;

		for (int t = s * 10; t < s * 10 + 10; t++) {
			for (int m = 0; m < SV_MELS; m++) {
				acc += g_win[t][m];
			}
		}
		pos += snprintk(line + pos, sizeof(line) - pos, "%d ", (int)lrintf(acc / (10.0f * SV_MELS)));
	}
	LOG_INF("window energy (100 ms steps, oldest->newest): %s", line);
}
#endif

#if SV_SPEECH_ONLY
static float g_seg[SV_FRAMES][SV_MELS];

/*
 * Keep only the speech frames of the window and repeat them to fill it, in place.
 * Same algorithm as speech_only() in room_eval.py: floor = 10th percentile (linear interpolation, like
 * numpy.percentile) of the per-frame mean log-mel; speech = frames above floor + SV_SPEECH_RISE; keep
 * the span from the first to the last speech frame (+/- SV_SPEECH_PAD) and tile it to SV_FRAMES frames.
 */
static void speech_only_window(float (*w)[SV_MELS])
{
	float e[SV_FRAMES], s[SV_FRAMES];

	for (int t = 0; t < SV_FRAMES; t++) {
		float acc = 0.0f;

		for (int m = 0; m < SV_MELS; m++) {
			acc += w[t][m];
		}
		e[t] = acc / (float)SV_MELS;
		s[t] = e[t];
	}
	for (int i = 1; i < SV_FRAMES; i++) {          /* insertion sort, 160 values */
		const float v = s[i];
		int j = i - 1;

		while (j >= 0 && s[j] > v) {
			s[j + 1] = s[j];
			j--;
		}
		s[j + 1] = v;
	}
	const float pos = 0.10f * (float)(SV_FRAMES - 1);
	const int i0 = (int)pos;
	const float floor_level = s[i0] + (pos - (float)i0) * (s[i0 + 1] - s[i0]);

	int first = -1, last = -1, count = 0;

	for (int t = 0; t < SV_FRAMES; t++) {
		if (e[t] > floor_level + SV_SPEECH_RISE) {
			if (first < 0) {
				first = t;
			}
			last = t;
			count++;
		}
	}
	if (count < SV_SPEECH_MIN_FRAMES) {
		return;                                 /* no clear word: keep the whole window */
	}
	const int a = (first - SV_SPEECH_PAD < 0) ? 0 : first - SV_SPEECH_PAD;
	const int b = (last + 1 + SV_SPEECH_PAD > SV_FRAMES) ? SV_FRAMES : last + 1 + SV_SPEECH_PAD;
	const int n = b - a;

	memcpy(g_seg, &w[a], (size_t)n * sizeof(w[0]));
	for (int t = 0; t < SV_FRAMES; t++) {
		memcpy(w[t], g_seg[t % n], sizeof(w[0]));
	}
}
#endif

/*
 * Speech and background level of the 1.6 s window, in dBFS (0 dBFS = full-scale square wave).
 * speech = energy average of the 40 loudest 10 ms frames (about the word); background = 10th percentile.
 * The farther the speaker is from the microphone, the lower the speech level and the smaller the gap.
 */
static void measure_level(void)
{
	float v[SV_FRAMES];

	for (int t = 0; t < SV_FRAMES; t++) {
		v[t] = g_lvl[(g_head + t) % SV_FRAMES];
	}
	for (int i = 1; i < SV_FRAMES; i++) {          /* insertion sort, 160 values */
		const float x = v[i];
		int j = i - 1;

		while (j >= 0 && v[j] > x) {
			v[j + 1] = v[j];
			j--;
		}
		v[j + 1] = x;
	}
	float top = 0.0f;

	for (int t = SV_FRAMES - 40; t < SV_FRAMES; t++) {
		top += v[t];
	}
	top /= 40.0f;
	const float fs = 32768.0f * 32768.0f;

	g_level_db = 10.0f * log10f(top / fs + 1e-12f);
	g_floor_db = 10.0f * log10f(v[SV_FRAMES / 10] / fs + 1e-12f);
}

/* Computes the L2-normalized embedding of the newest 1.6 s of audio. */
static int embed_latest(float *emb)
{
	if (g_frames_total < SV_FRAMES) {
		return -EAGAIN;
	}
	for (int t = 0; t < SV_FRAMES; t++) {
		memcpy(g_win[t], g_ring[(g_head + t) % SV_FRAMES], sizeof(g_win[t]));
	}
	measure_level();
#if SV_LOG_ENERGY
	log_energy_profile();
#endif
#if SV_SPEECH_ONLY
	speech_only_window(g_win);
#endif
	sv_fe_quantize((const float (*)[SV_MELS])g_win, SV_FRAMES, input_mult() / SV_NORM_SCALE,
		       SV_MODEL.inputs[0].quant_zp, g_in);

	const uint32_t t0 = k_cycle_get_32();
	nrf_axon_result_e r = nrf_axon_nn_model_infer_sync(&SV_MODEL, &g_in[0][0], g_out);

	g_npu_us_last = k_cyc_to_us_floor32(k_cycle_get_32() - t0);
	g_npu_us_max = (g_npu_us_last > g_npu_us_max) ? g_npu_us_last : g_npu_us_max;
	g_npu_runs++;

	if (r != NRF_AXON_RESULT_SUCCESS) {
		LOG_ERR("NPU inference failed (err %d)", r);
		return -EIO;
	}
#if SV_LOG_EMBEDDING
	LOG_HEXDUMP_INF(g_out, SV_EMB, "embedding (int8)");
#endif
	const float sc = output_scale();
	const int zp = SV_MODEL.outputs[0].dequant_zp;

	for (int i = 0; i < SV_EMB; i++) {
		emb[i] = (float)((int)g_out[i] - zp) * sc;
	}
#if SV_USE_NAP
	sv_nap_project(emb);
#endif
	return l2_normalize(emb) ? 0 : -EINVAL;
}

/* ------------------------------------------------------------------------- buttons */
static const struct gpio_dt_spec g_btn[NUM_BTN] = {
	GPIO_DT_SPEC_GET(DT_ALIAS(sw0), gpios),
	GPIO_DT_SPEC_GET(DT_ALIAS(sw1), gpios),
	GPIO_DT_SPEC_GET(DT_ALIAS(sw2), gpios),
#if NUM_BTN > 3
	GPIO_DT_SPEC_GET(DT_ALIAS(sw3), gpios),
#endif
};
static struct gpio_callback g_btn_cb[NUM_BTN];
static int64_t g_btn_last[NUM_BTN];

K_EVENT_DEFINE(g_btn_events);

static void button_isr(const struct device *dev, struct gpio_callback *cb, uint32_t pins)
{
	ARG_UNUSED(dev);
	ARG_UNUSED(pins);

	const int64_t now = k_uptime_get();

	for (int i = 0; i < NUM_BTN; i++) {
		if (cb == &g_btn_cb[i] && (now - g_btn_last[i]) > BTN_DEBOUNCE_MS) {
			g_btn_last[i] = now;
			k_event_post(&g_btn_events, BIT(i));
		}
	}
}

static int buttons_init(void)
{
	for (int i = 0; i < NUM_BTN; i++) {
		if (!gpio_is_ready_dt(&g_btn[i])) {
			LOG_ERR("button %d GPIO not ready", i);
			return -ENODEV;
		}
		int err = gpio_pin_configure_dt(&g_btn[i], GPIO_INPUT);

		if (err) {
			return err;
		}
		err = gpio_pin_interrupt_configure_dt(&g_btn[i], GPIO_INT_EDGE_TO_ACTIVE);
		if (err) {
			return err;
		}
		gpio_init_callback(&g_btn_cb[i], button_isr, BIT(g_btn[i].pin));
		err = gpio_add_callback(g_btn[i].port, &g_btn_cb[i]);
		if (err) {
			return err;
		}
	}
	return 0;
}

/* ------------------------------------------------------------------------- modes */
static void enter_register(const char *why)
{
	g.mode = SV_MODE_REGISTER;
	g.enroll_n = 0;
	memset(g.enroll_sum, 0, sizeof(g.enroll_sum));
	LOG_INF("%s", why);
	LOG_INF("REGISTER mode: say the wake word %d times, about 2 s apart (0/%d)", CONFIG_SV_ENROLL_COUNT,
		CONFIG_SV_ENROLL_COUNT);
}

static void enter_normal(void)
{
	g.mode = SV_MODE_NORMAL;
	LOG_INF("NORMAL mode: waiting for the wake word");
}

#if SV_CONFIRM_ENABLE
static void confirm_drop(const char *why)
{
	if (g_conf.valid) {
		g_conf.valid = false;
		LOG_INF("SVCONFIRM,expired,id=%u,reason=%s", (unsigned)g_conf.id, why);
	}
}

/* Button 1 while an attempt is waiting: learn it (see SV_CONFIRM_ENABLE) */
static void confirm_pending(void)
{
	const int64_t now = k_uptime_get();
	const uint32_t id = g_conf.id;

	g_conf.valid = false;
	if (g_conf_last_ms != 0 && (now - g_conf_last_ms) < (int64_t)SV_CONFIRM_MIN_INTERVAL_S * 1000) {
		LOG_INF("SVCONFIRM,denied,id=%u,reason=rate", (unsigned)id);
		LOG_INF("Not learned: only one confirmation per %d s, please wait", SV_CONFIRM_MIN_INTERVAL_S);
		return;
	}
	const int slot = sv_bank_add_confirmed(g_conf.emb);

	if (slot < 0) {
		LOG_INF("SVCONFIRM,denied,id=%u,reason=store", (unsigned)id);
		LOG_ERR("Could not store the confirmed voice (err %d)", slot);
		return;
	}
	g_conf_last_ms = now;
	LOG_INF("SVCONFIRM,stored,id=%u,slot=%d,n=%d,confirmed=%d", (unsigned)id, slot, sv_bank_count(),
		sv_bank_count_confirmed());
	LOG_INF("Voice learned (confirmed with Button 1): please say the wake word again");
}
#endif

void sv_app_poll(void)
{
	if (!g_ready) {
		return;
	}
#if SV_CONFIRM_ENABLE
	if (g_conf.valid && (k_uptime_get() - g_conf.t_ms) > (int64_t)SV_CONFIRM_WINDOW_S * 1000) {
		confirm_drop("timeout");
	}
#endif

	const uint32_t ev = k_event_clear(&g_btn_events, BTN_ALL_MASK);

	if (!ev) {
		return;
	}
#if SV_DUMP_AUDIO
	if (ev & BIT(3)) {
		const bool on = !atomic_get(&g_capture);

		g_pcm_n = 0;
		atomic_set(&g_capture, on ? 1 : 0);
		LOG_INF("SVCAPTURE,%d (Button 3: capture mode %s)", on ? 1 : 0, on ? "ON" : "OFF");
		return;
	}
#endif
	if (ev & BIT(2)) {
		(void)sv_store_clear();
#if SV_BANK_ENABLE
		(void)sv_bank_clear();
#endif
		g.have_voiceprint = false;
		memset(g.voiceprint, 0, sizeof(g.voiceprint));
#if SV_CONFIRM_ENABLE
		confirm_drop("cleared");
#endif
		LOG_INF("Button 2: enrolled voiceprint cleared");
		enter_register("No enrolled user, entering register mode");
	} else if (ev & BIT(0)) {
#if SV_CONFIRM_ENABLE
		confirm_drop("register");
#endif
		enter_register("Button 0: register mode");
	} else if (ev & BIT(1)) {
#if SV_CONFIRM_ENABLE
		if (g.mode == SV_MODE_NORMAL && g.have_voiceprint && g_conf.valid) {
			confirm_pending();
			return;
		}
#endif
		if (g.have_voiceprint) {
			LOG_INF("Button 1: normal mode");
			enter_normal();
		} else {
			enter_register("Button 1: no enrolled voiceprint, entering register mode");
		}
	}
}

static void enroll_step(const float *emb)
{
	if (g_level_db < (float)CONFIG_SV_ENROLL_MIN_LEVEL_DB) {
		LOG_WRN("Sample rejected: too quiet (speech %.1f dBFS < %d dBFS), please come closer to the microphone",
			(double)g_level_db, CONFIG_SV_ENROLL_MIN_LEVEL_DB);
		return;
	}
	if (g.have_voiceprint) {
		/* re-registration: how close is this voice to the voiceprint that is currently stored? */
		LOG_INF("Similarity to the stored voiceprint: %.2f", (double)dot(emb, g.voiceprint));
	}
	if (g.enroll_n > 0) {
		float mean[SV_EMB];

		memcpy(mean, g.enroll_sum, sizeof(mean));
		(void)l2_normalize(mean);

		const float c = dot(emb, mean);

		if (c * 1000.0f < (float)CONFIG_SV_ENROLL_MIN_COSINE) {
			LOG_WRN("Sample rejected: too different from the previous samples (cosine %.2f < %.2f), please try again",
				(double)c, (double)CONFIG_SV_ENROLL_MIN_COSINE / 1000.0);
			return;
		}
		LOG_INF("Consistency with previous samples: %.2f", (double)c);
	}
	for (int i = 0; i < SV_EMB; i++) {
		g.enroll_sum[i] += emb[i];
	}
	g.enroll_n++;
	LOG_INF("Enrollment sample saved (%d/%d)", g.enroll_n, CONFIG_SV_ENROLL_COUNT);

	if (g.enroll_n < CONFIG_SV_ENROLL_COUNT) {
		return;
	}
	float vp[SV_EMB];

	memcpy(vp, g.enroll_sum, sizeof(vp));
	if (!l2_normalize(vp)) {
		LOG_ERR("Enrollment failed: degenerate voiceprint, starting over");
		enter_register("Register mode restarted");
		return;
	}
	if (sv_store_save(g.tag, vp) != 0) {
		LOG_ERR("Could not write the voiceprint to RRAM; it will be lost at reset");
	} else {
		LOG_INF("Voiceprint stored in RRAM");
	}
	memcpy(g.voiceprint, vp, sizeof(vp));
	g.have_voiceprint = true;
#if SV_BANK_ENABLE
	if (sv_bank_count() > 0) {
		(void)sv_bank_clear();                 /* the bank belonged to the previous enrollment */
		LOG_INF("Voiceprint bank cleared (new enrollment)");
	}
#endif
	LOG_INF("Enrollment complete (%d/%d)", CONFIG_SV_ENROLL_COUNT, CONFIG_SV_ENROLL_COUNT);
	enter_normal();
}

void sv_app_on_wakeword(void)
{
	if (!g_ready) {
		LOG_WRN("Wake word detected, but sv_app_init() has not completed (is it called from main() before the audio loop?)");
		return;
	}
	LOG_INF("Wake word detected");

	const int64_t now = k_uptime_get();

	if (g.last_detect_ms != 0 && (now - g.last_detect_ms) < CONFIG_SV_REFRACTORY_MS) {
		LOG_INF("Ignored (too soon after the previous detection)");
		return;
	}

	float emb[SV_EMB];
	int err = embed_latest(emb);

	if (err == -EAGAIN) {
		LOG_WRN("Not enough audio history yet, try again");
		return;
	} else if (err) {
		LOG_ERR("Voiceprint extraction failed (err %d)", err);
		return;
	}
	g.last_detect_ms = now;
	g_det_id++;
	LOG_INF("SVLEVEL,%.1f,%.1f,id=%u (speech dBFS, background dBFS)", (double)g_level_db, (double)g_floor_db,
		(unsigned)g_det_id);
#if SV_DUMP_AUDIO
	if (atomic_get(&g_capture)) {
		/* capture mode sends its own chunks */
	} else if (g_pcm_n >= SV_DUMP_SAMPLES && atomic_cas(&g_dump_busy, 0, 1)) {
		g_dump_id = g_det_id;
		k_sem_give(&g_dump_sem);
	} else {
		LOG_INF("Audio dump skipped (previous dump still being sent)");
	}
#endif
	LOG_VERBOSE("SV timing: NPU %u us (max %u us over %u runs), detection to embedding %d ms",
		    (unsigned)g_npu_us_last, (unsigned)g_npu_us_max, (unsigned)g_npu_runs,
		    (int)(k_uptime_get() - now));

	if (g.mode == SV_MODE_REGISTER) {
		enroll_step(emb);
		return;
	}
	if (!g.have_voiceprint) {
		enter_register("No enrolled user, entering register mode");
		return;
	}
#if SV_CONFIRM_ENABLE
	confirm_drop("new attempt");             /* only the latest rejected attempt can be confirmed */
#endif
	const float s_anchor = dot(emb, g.voiceprint);
	float score = s_anchor;
	int n_bank = 0;
#if SV_BANK_ENABLE
	{
		static float m[SV_EMB];          /* static: keeps 1 KB off the caller's stack */
		const int used = sv_bank_topk_mean(emb, SV_BANK_TOPK, m);

		n_bank = sv_bank_count();
		if (used > 0) {
			static float t[SV_EMB];

			for (int i = 0; i < SV_EMB; i++) {
				t[i] = g.voiceprint[i] + SV_BANK_WEIGHT * m[i];
			}
			if (l2_normalize(t)) {
				const float sb = dot(emb, t);

				if (sb > score) {
					score = sb;
				}
			}
		}
		LOG_INF("SVBANK,anchor=%.3f,final=%.3f,n=%d", (double)s_anchor, (double)score, n_bank);
	}
#endif
	const float snr = g_level_db - g_floor_db;     /* speech above background, dB (SVLEVEL) */
	const bool noisy = snr < (float)CONFIG_SV_VERIFY_MIN_SNR_DB;
	const bool ok = !noisy && (score * 1000.0f) >= (float)CONFIG_SV_ACCEPT_THRESHOLD;

	LOG_INF("SVLOG,%u,%.3f,%d", (unsigned)k_uptime_get(), (double)score, ok ? 1 : 0);
	if (noisy) {
		/* the score is still logged (for tuning), but no decision is made on it */
		LOG_INF("Speaker check: score %.3f, threshold %.3f -> REJECTED (too noisy: speech %.1f dB above background < %d dB, please try again)",
			(double)score, (double)CONFIG_SV_ACCEPT_THRESHOLD / 1000.0, (double)snr, CONFIG_SV_VERIFY_MIN_SNR_DB);
		return;
	}
	LOG_INF("Speaker check: score %.3f, threshold %.3f -> %s", (double)score,
		(double)CONFIG_SV_ACCEPT_THRESHOLD / 1000.0, ok ? "ACCEPTED (enrolled user)" : "REJECTED (not the enrolled user)");
#if SV_BANK_ENABLE
	/* learn this place: only what the enrolled voiceprint alone accepts, clean, and not yet in the bank */
	if (ok && (s_anchor * 1000.0f) >= (float)CONFIG_SV_ACCEPT_THRESHOLD &&
	    (s_anchor * 1000.0f) >= (float)SV_BANK_STORE_MIN_SCORE && snr >= (float)SV_BANK_STORE_MIN_SNR_DB) {
		const float near = sv_bank_max_sim(emb);

		if (near < SV_BANK_NOVELTY) {
			const int slot = sv_bank_add(emb);

			if (slot >= 0) {
				LOG_INF("SVBANK,stored,slot=%d,n=%d,nearest=%.3f", slot, sv_bank_count(), (double)near);
			}
		}
	}
#else
	ARG_UNUSED(n_bank);
#endif
#if SV_CONFIRM_ENABLE
	/* rejected but close: offer button confirmation (the guards are explained at SV_CONFIRM_ENABLE) */
	if (!ok && (score * 1000.0f) >= (float)SV_CONFIRM_GREY_LO) {
		if ((s_anchor * 1000.0f) < (float)SV_CONFIRM_ANCHOR_MIN) {
			LOG_INF("SVCONFIRM,skip,id=%u,reason=anchor,anchor=%.3f", (unsigned)g_det_id, (double)s_anchor);
		} else if (snr < (float)SV_BANK_STORE_MIN_SNR_DB) {
			LOG_INF("SVCONFIRM,skip,id=%u,reason=snr,snr=%.1f", (unsigned)g_det_id, (double)snr);
		} else {
			memcpy(g_conf.emb, emb, sizeof(g_conf.emb));
			g_conf.id = g_det_id;
			g_conf.score = score;
			g_conf.anchor = s_anchor;
			g_conf.t_ms = k_uptime_get();
			g_conf.valid = true;
			LOG_INF("SVCONFIRM,offer,id=%u,score=%.3f,anchor=%.3f,window=%d", (unsigned)g_det_id,
				(double)score, (double)s_anchor, SV_CONFIRM_WINDOW_S);
			LOG_INF("If this was the enrolled user, press Button 1 within %d s to learn this voice", SV_CONFIRM_WINDOW_S);
		}
	}
#endif
}
/* ------------------------------------------------------------------------- init */
int sv_app_init(void)
{
	static int s_calls;

	if (s_calls++ > 0) {
		/* Called again: do nothing (a second init would register the button callbacks twice). */
		if (s_calls == 2) {
			LOG_ERR("sv_app_init() was called more than once; it must be called exactly once from main()");
		}
		return 0;
	}

	nrf_axon_result_e r = nrf_axon_nn_model_validate(&SV_MODEL);

	if (r != NRF_AXON_RESULT_SUCCESS) {
		/* The Axon platform is normally brought up by the wake word model; if not, do it here. */
		LOG_WRN("Model validation failed (err %d), trying nrf_axon_platform_init()", r);
		r = nrf_axon_platform_init();
		if (r == NRF_AXON_RESULT_SUCCESS) {
			r = nrf_axon_nn_model_validate(&SV_MODEL);
		}
		if (r != NRF_AXON_RESULT_SUCCESS) {
			LOG_ERR("Speaker model unusable (err %d); check CONFIG_NRF_AXON_INTERLAYER_BUFFER_SIZE >= 83200", r);
			return -EIO;
		}
	}
	(void)nrf_axon_nn_model_init_vars(&SV_MODEL);

	sv_fe_init(sv_hann, (const float (*)[SV_FE_BINS])sv_mel_fb);

	/* tag = model name + normalization constant: a voiceprint is only valid for the model that made it */
	uint32_t scale_bits;
	const float ns = SV_NORM_SCALE;

	memcpy(&scale_bits, &ns, sizeof(scale_bits));
	g.tag = crc32_ieee((const uint8_t *)SV_MODEL.model_name, strlen(SV_MODEL.model_name)) ^ scale_bits ^
		(SV_FE_VERSION * 0x9E3779B9u);   /* front-end version: a voiceprint made with another front-end is ignored */
	{
		/* the log offset of the front-end (SV_FE_LOG_EPS, i.e. the input gain) changes the voiceprint too */
		const float eps = SV_FE_LOG_EPS;
		uint32_t eps_bits;

		memcpy(&eps_bits, &eps, sizeof(eps_bits));
		if (eps_bits != 0x358637BDu) {           /* 1e-6f, the original value: keep old voiceprints valid */
			g.tag ^= eps_bits;
		}
	}
#if SV_USE_NAP
	/* NAP changes every embedding: a voiceprint enrolled without it (or with another sv_nap.h) is not valid */
	g.tag ^= crc32_ieee((const uint8_t *)sv_nap_u, sizeof(sv_nap_u));
#endif

	int err = buttons_init();

	if (err) {
		LOG_ERR("Buttons init failed (err %d)", err);
		return err;
	}
	err = sv_store_init();
	if (err) {
		return err;
	}

	err = sv_store_load(g.tag, g.voiceprint);
	if (err == 0) {
		g.have_voiceprint = true;
		LOG_INF("Enrolled voiceprint loaded from RRAM");
#if SV_BANK_ENABLE
		LOG_INF("Voiceprint bank: %d of %d entries loaded", sv_bank_init(g.tag), SV_BANK_MAX);
#endif
	} else if (err == -EINVAL) {
		LOG_WRN("Stored voiceprint was made by a different model and was ignored");
	} else if (err != -ENOENT) {
		LOG_WRN("Stored voiceprint unusable (err %d)", err);
	}
#if SV_BANK_ENABLE
	if (!g.have_voiceprint && sv_bank_init(g.tag) > 0) {
		(void)sv_bank_clear();                 /* entries without their enrolled voiceprint are useless */
	}
#endif

	LOG_VERBOSE("Speaker verification ready: SW0 register, SW1 normal, SW2 clear");
#if SV_DUMP_AUDIO
	if (SV_CAPTURE_AT_BOOT) {
		atomic_set(&g_capture, 1);
		LOG_INF("SVCAPTURE,1 (capture mode ON at boot)");
	}
#endif
	if (g.have_voiceprint) {
		enter_normal();
	} else {
		enter_register("No enrolled user, entering register mode");
	}
	g_ready = true;
	return 0;
}