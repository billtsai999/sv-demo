#if !defined(CONFIG_SETTINGS_ZMS) && !defined(CONFIG_SETTINGS_NVS) && !defined(CONFIG_SETTINGS_FCB) && \
	!defined(CONFIG_SETTINGS_FILE)
#warning "No persistent Settings backend selected: add CONFIG_ZMS=y and CONFIG_SETTINGS_ZMS=y to prj.conf"
#endif

#include "sv_store.h"

#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include <zephyr/logging/log.h>
#include <zephyr/settings/settings.h>
#include <zephyr/sys/crc.h>

LOG_MODULE_REGISTER(sv_store, LOG_LEVEL_INF);

#define SV_STORE_MAGIC 0x53564D31u /* "SVM1" */

struct blob {
	uint32_t magic;
	uint32_t tag;
	float emb[SV_STORE_DIM];
	uint32_t crc;
};

static struct blob s_loaded;
static bool s_loaded_valid;

static int sv_settings_set(const char *name, size_t len, settings_read_cb read_cb, void *cb_arg)
{
	if (strcmp(name, "tmpl") != 0) {
		return -ENOENT;
	}
	if (len != sizeof(s_loaded)) {
		return -EINVAL;
	}
	ssize_t n = read_cb(cb_arg, &s_loaded, sizeof(s_loaded));

	s_loaded_valid = (n == (ssize_t)sizeof(s_loaded));
	return 0;
}

SETTINGS_STATIC_HANDLER_DEFINE(sv_store, "sv", NULL, sv_settings_set, NULL, NULL);

static uint32_t blob_crc(const struct blob *b)
{
	return crc32_ieee((const uint8_t *)b, offsetof(struct blob, crc));
}

int sv_store_init(void)
{
	int err = settings_subsys_init();

	if (err) {
		LOG_ERR("settings_subsys_init failed (err %d)", err);
	}
	return err;
}

int sv_store_load(uint32_t tag, float *emb)
{
	s_loaded_valid = false;

	int err = settings_load_subtree("sv");

	if (err) {
		LOG_ERR("settings_load_subtree failed (err %d)", err);
		return err;
	}
	if (!s_loaded_valid) {
		return -ENOENT;
	}
	if (s_loaded.magic != SV_STORE_MAGIC || s_loaded.crc != blob_crc(&s_loaded)) {
		return -EBADMSG;
	}
	if (s_loaded.tag != tag) {
		return -EINVAL;
	}
	memcpy(emb, s_loaded.emb, sizeof(s_loaded.emb));
	return 0;
}

int sv_store_save(uint32_t tag, const float *emb)
{
	struct blob b;

	b.magic = SV_STORE_MAGIC;
	b.tag = tag;
	memcpy(b.emb, emb, sizeof(b.emb));
	b.crc = blob_crc(&b);

	int err = settings_save_one("sv/tmpl", &b, sizeof(b));

	if (err) {
		LOG_ERR("settings_save_one failed (err %d)", err);
	}
	return err;
}

int sv_store_clear(void)
{
	int err = settings_delete("sv/tmpl");

	if (err) {
		LOG_ERR("settings_delete failed (err %d)", err);
	}
	return err;
}