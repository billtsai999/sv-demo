#include "sv_bank.h"

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <zephyr/logging/log.h>
#include <zephyr/settings/settings.h>
#include <zephyr/sys/crc.h>

LOG_MODULE_REGISTER(sv_bank, LOG_LEVEL_INF);

#define SV_BANK_MAGIC 0x53564232u     /* "SVB2" (SVB1 had no flags) */
#define REC_CONFIRMED 0x01u

struct rec {                         /* one slot in RRAM: 148 bytes */
	uint32_t magic;
	uint32_t tag;
	uint32_t seq;                     /* insertion order (oldest = smallest) */
	uint8_t flags;                    /* REC_CONFIRMED: stored by button confirmation */
	uint8_t pad[3];
	int8_t v[SV_BANK_DIM];            /* round(127 * x), x L2-normalized */
	uint32_t crc;
};

static int8_t s_v[SV_BANK_MAX][SV_BANK_DIM];
static uint32_t s_seq[SV_BANK_MAX];
static bool s_used[SV_BANK_MAX];
static bool s_conf[SV_BANK_MAX];
static uint32_t s_tag;
static uint32_t s_next_seq = 1;
static int s_stale;                   /* records of another tag found while loading */
static bool s_stale_slot[SV_BANK_MAX];

static uint32_t rec_crc(const struct rec *r)
{
	return crc32_ieee((const uint8_t *)r, offsetof(struct rec, crc));
}

static int slot_from_name(const char *name)
{
	char *end;
	const long i = strtol(name, &end, 10);

	return (end != name && *end == '\0' && i >= 0 && i < SV_BANK_MAX) ? (int)i : -1;
}

static int bank_set(const char *name, size_t len, settings_read_cb read_cb, void *cb_arg)
{
	const int i = slot_from_name(name);
	struct rec r;

	if (i < 0) {
		return 0;                         /* unknown key: ignored */
	}
	if (len != sizeof(r)) {
		s_stale++;                         /* older record format: deleted after loading */
		s_stale_slot[i] = true;
		return 0;
	}
	if (read_cb(cb_arg, &r, sizeof(r)) != (ssize_t)sizeof(r)) {
		return 0;
	}
	if (r.magic != SV_BANK_MAGIC || r.crc != rec_crc(&r)) {
		return 0;
	}
	if (r.tag != s_tag) {
		s_stale++;                         /* made by another model: deleted after loading */
		s_stale_slot[i] = true;
		return 0;
	}
	memcpy(s_v[i], r.v, sizeof(r.v));
	s_seq[i] = r.seq;
	s_used[i] = true;
	s_conf[i] = (r.flags & REC_CONFIRMED) != 0;
	if (r.seq >= s_next_seq) {
		s_next_seq = r.seq + 1;
	}
	return 0;
}

SETTINGS_STATIC_HANDLER_DEFINE(sv_bank, "svb", NULL, bank_set, NULL, NULL);

static void key_of(int i, char *buf, size_t n)
{
	snprintf(buf, n, "svb/%02d", i);
}

int sv_bank_init(uint32_t tag)
{
	s_tag = tag;
	memset(s_used, 0, sizeof(s_used));
	memset(s_conf, 0, sizeof(s_conf));
	memset(s_stale_slot, 0, sizeof(s_stale_slot));
	s_stale = 0;
	s_next_seq = 1;

	int err = settings_subsys_init();

	if (err) {
		LOG_ERR("settings_subsys_init failed (err %d)", err);
		return err;
	}
	err = settings_load_subtree("svb");
	if (err) {
		LOG_ERR("settings_load_subtree(svb) failed (err %d)", err);
		return err;
	}
	if (s_stale) {
		char key[16];

		for (int i = 0; i < SV_BANK_MAX; i++) {
			if (s_stale_slot[i] && !s_used[i]) {
				key_of(i, key, sizeof(key));
				(void)settings_delete(key);
			}
		}
		LOG_INF("Voiceprint bank: %d entries of another model / format removed", s_stale);
	}
	return sv_bank_count();
}

int sv_bank_count(void)
{
	int n = 0;

	for (int i = 0; i < SV_BANK_MAX; i++) {
		n += s_used[i] ? 1 : 0;
	}
	return n;
}

static float sim(const float *v, int i)
{
	float s = 0.0f;

	for (int d = 0; d < SV_BANK_DIM; d++) {
		s += v[d] * (float)s_v[i][d];
	}
	return s / 127.0f;
}

float sv_bank_max_sim(const float *v)
{
	float best = -1.0f;

	for (int i = 0; i < SV_BANK_MAX; i++) {
		if (s_used[i]) {
			const float s = sim(v, i);

			if (s > best) {
				best = s;
			}
		}
	}
	return best;
}

int sv_bank_topk_mean(const float *v, int k, float *out)
{
	int idx[SV_BANK_MAX];
	float sc[SV_BANK_MAX];
	int n = 0;

	for (int i = 0; i < SV_BANK_MAX; i++) {
		if (s_used[i]) {
			idx[n] = i;
			sc[n] = sim(v, i);
			n++;
		}
	}
	if (n == 0) {
		return 0;
	}
	if (k > n) {
		k = n;
	}
	for (int a = 0; a < k; a++) {                 /* partial selection sort: k largest first */
		int b = a;

		for (int j = a + 1; j < n; j++) {
			if (sc[j] > sc[b]) {
				b = j;
			}
		}
		const float ts = sc[a];
		const int ti = idx[a];

		sc[a] = sc[b];
		idx[a] = idx[b];
		sc[b] = ts;
		idx[b] = ti;
	}
	memset(out, 0, sizeof(float) * SV_BANK_DIM);
	for (int a = 0; a < k; a++) {
		for (int d = 0; d < SV_BANK_DIM; d++) {
			out[d] += (float)s_v[idx[a]][d];
		}
	}
	float n2 = 0.0f;

	for (int d = 0; d < SV_BANK_DIM; d++) {
		n2 += out[d] * out[d];
	}
	if (n2 <= 1e-12f) {
		return 0;
	}
	const float inv = 1.0f / sqrtf(n2);

	for (int d = 0; d < SV_BANK_DIM; d++) {
		out[d] *= inv;
	}
	return k;
}

int sv_bank_count_confirmed(void)
{
	int n = 0;

	for (int i = 0; i < SV_BANK_MAX; i++) {
		n += (s_used[i] && s_conf[i]) ? 1 : 0;
	}
	return n;
}

static int add_impl(const float *v, bool confirmed)
{
	int slot = -1;

	if (confirmed && sv_bank_count_confirmed() >= SV_BANK_MAX_CONFIRMED) {
		for (int i = 0; i < SV_BANK_MAX; i++) {    /* limit reached: replace the oldest confirmed entry */
			if (s_used[i] && s_conf[i] && (slot < 0 || s_seq[i] < s_seq[slot])) {
				slot = i;
			}
		}
	}
	for (int i = 0; slot < 0 && i < SV_BANK_MAX; i++) {
		if (!s_used[i]) {
			slot = i;
		}
	}
	if (slot < 0) {                                /* full: replace the oldest */
		slot = 0;
		for (int i = 1; i < SV_BANK_MAX; i++) {
			if (s_seq[i] < s_seq[slot]) {
				slot = i;
			}
		}
	}
	struct rec r;

	memset(&r, 0, sizeof(r));
	r.magic = SV_BANK_MAGIC;
	r.tag = s_tag;
	r.seq = s_next_seq++;
	r.flags = confirmed ? REC_CONFIRMED : 0u;
	for (int d = 0; d < SV_BANK_DIM; d++) {
		float q = roundf(v[d] * 127.0f);

		r.v[d] = (int8_t)(q > 127.0f ? 127 : (q < -127.0f ? -127 : q));
	}
	r.crc = rec_crc(&r);

	char key[16];

	key_of(slot, key, sizeof(key));
	const int err = settings_save_one(key, &r, sizeof(r));

	if (err) {
		LOG_ERR("settings_save_one(%s) failed (err %d)", key, err);
		return err;
	}
	memcpy(s_v[slot], r.v, sizeof(r.v));
	s_seq[slot] = r.seq;
	s_used[slot] = true;
	s_conf[slot] = confirmed;
	return slot;
}

int sv_bank_add(const float *v)
{
	return add_impl(v, false);
}

int sv_bank_add_confirmed(const float *v)
{
	return add_impl(v, true);
}

int sv_bank_clear(void)
{
	char key[16];
	int ret = 0;

	for (int i = 0; i < SV_BANK_MAX; i++) {
		if (s_used[i]) {
			key_of(i, key, sizeof(key));
			const int err = settings_delete(key);

			if (err) {
				ret = err;
			}
		}
		s_used[i] = false;
		s_conf[i] = false;
	}
	s_next_seq = 1;
	return ret;
}
