/*
 * log-mel front-end for the speaker verification model, see sv_frontend.h.
 *
 * Speed-optimized version (same results as the plain version, verified on a PC):
 *  - real-input FFT computed with one 256-point complex FFT (even/odd packing)
 *  - sparse mel filterbank (only the non-zero part of each triangular filter is summed)
 *  - float-only arithmetic (no double), so it runs on the Cortex-M33 FPU
 * Requires CONFIG_FPU=y in prj.conf, otherwise floats are emulated in software and everything is slow.
 */
#include "sv_frontend.h"

#include <math.h>
#include <string.h>

#define M (SV_FE_NFFT / 2) /* complex FFT size = 256 */

static const float *s_hann;
static const float (*s_mel_fb)[SV_FE_BINS];

static float s_zr[M];
static float s_zi[M];
static float s_c256[M / 2]; /* cos(2*pi*k/256), k = 0..127 */
static float s_s256[M / 2]; /* -sin(2*pi*k/256) */
static float s_c512[M + 1]; /* cos(2*pi*k/512), k = 0..256 */
static float s_s512[M + 1]; /* -sin(2*pi*k/512) */
static uint8_t s_rev[M];
static uint16_t s_lo[SV_FE_MELS];
static uint16_t s_hi[SV_FE_MELS]; /* inclusive; lo > hi means an all-zero filter */

void sv_fe_init(const float *hann, const float (*mel_fb)[SV_FE_BINS])
{
	s_hann = hann;
	s_mel_fb = mel_fb;

	const double two_pi = 6.283185307179586476925286766559;

	for (int k = 0; k < M / 2; k++) {
		const double a = two_pi * (double)k / (double)M;

		s_c256[k] = (float)cos(a);
		s_s256[k] = (float)-sin(a);
	}
	for (int k = 0; k <= M; k++) {
		const double a = two_pi * (double)k / (double)SV_FE_NFFT;

		s_c512[k] = (float)cos(a);
		s_s512[k] = (float)-sin(a);
	}
	for (int i = 0; i < M; i++) {
		unsigned int r = 0, v = (unsigned int)i;

		for (int b = 0; b < 8; b++) { /* 256 points -> 8 bits */
			r = (r << 1) | (v & 1u);
			v >>= 1;
		}
		s_rev[i] = (uint8_t)r;
	}
	for (int m = 0; m < SV_FE_MELS; m++) {
		int lo = SV_FE_BINS, hi = -1;

		for (int k = 0; k < SV_FE_BINS; k++) {
			if (mel_fb[m][k] != 0.0f) {
				if (k < lo) {
					lo = k;
				}
				hi = k;
			}
		}
		s_lo[m] = (uint16_t)((hi < 0) ? 1 : lo);
		s_hi[m] = (uint16_t)((hi < 0) ? 0 : hi);
	}
}

/* in-place radix-2 DIT complex FFT, 256 points, input already in bit-reversed order */
static void fft256(void)
{
	for (int len = 2; len <= M; len <<= 1) {
		const int half = len >> 1;
		const int step = M / len;

		for (int base = 0; base < M; base += len) {
			for (int j = 0; j < half; j++) {
				const float wr = s_c256[j * step];
				const float wi = s_s256[j * step];
				const int a = base + j;
				const int b = a + half;
				const float tr = s_zr[b] * wr - s_zi[b] * wi;
				const float ti = s_zr[b] * wi + s_zi[b] * wr;

				s_zr[b] = s_zr[a] - tr;
				s_zi[b] = s_zi[a] - ti;
				s_zr[a] += tr;
				s_zi[a] += ti;
			}
		}
	}
}

void sv_fe_frame(const int16_t *pcm400, float out[SV_FE_MELS])
{
	/* z[i] = x[2i] + j*x[2i+1], windowed, zero padded after sample 400 */
	for (int i = 0; i < M; i++) {
		float re = 0.0f, im = 0.0f;
		const int n = 2 * i;

		if (n < SV_FE_WIN) {
			re = (float)pcm400[n] * (1.0f / 32768.0f) * s_hann[n];
			im = (float)pcm400[n + 1] * (1.0f / 32768.0f) * s_hann[n + 1];
		}
		s_zr[s_rev[i]] = re;
		s_zi[s_rev[i]] = im;
	}

	fft256();

	/* split the packed spectrum into the 512-point real-input spectrum, bins 0..256 */
	float power[SV_FE_BINS];

	for (int k = 0; k <= M; k++) {
		const int ka = k & (M - 1);
		const int kb = (M - k) & (M - 1);
		const float ar = s_zr[ka], ai = s_zi[ka];
		const float br = s_zr[kb], bi = -s_zi[kb]; /* conj(Z[M-k]) */
		const float fer = 0.5f * (ar + br), fei = 0.5f * (ai + bi);
		/* Fo = -j * (Zk - conj(Z[M-k])) / 2 */
		const float dr = 0.5f * (ar - br), di = 0.5f * (ai - bi);
		const float for_ = di, foi = -dr;
		const float wr = s_c512[k], wi = s_s512[k];
		const float xr = fer + (wr * for_ - wi * foi);
		const float xi = fei + (wr * foi + wi * for_);

		power[k] = xr * xr + xi * xi;
	}

	for (int m = 0; m < SV_FE_MELS; m++) {
		float acc = 0.0f;
		const float *fb = s_mel_fb[m];

		for (int k = s_lo[m]; k <= (int)s_hi[m]; k++) {
			acc += fb[k] * power[k];
		}
		out[m] = logf(acc + SV_FE_LOG_EPS);
	}
}

void sv_fe_window(const int16_t *pcm, int frames, float (*out)[SV_FE_MELS])
{
	for (int t = 0; t < frames; t++) {
		sv_fe_frame(pcm + (size_t)t * SV_FE_HOP, out[t]);
	}
}

void sv_fe_quantize(const float (*logmel)[SV_FE_MELS], int frames, float mult, int zp,
		    int8_t (*out)[SV_FE_MELS])
{
	float mean[SV_FE_MELS];

	for (int m = 0; m < SV_FE_MELS; m++) {
		float s = 0.0f;

		for (int t = 0; t < frames; t++) {
			s += logmel[t][m];
		}
		mean[m] = s / (float)frames;
	}
	for (int t = 0; t < frames; t++) {
		for (int m = 0; m < SV_FE_MELS; m++) {
			const float v = (logmel[t][m] - mean[m]) * mult;
			int q = (int)lrintf(v) + zp;

			if (q > 127) {
				q = 127;
			} else if (q < -128) {
				q = -128;
			}
			out[t][m] = (int8_t)q;
		}
	}
}