/*
 * Persistent storage of the enrolled voiceprint (one L2-normalized embedding) using the Zephyr
 * Settings subsystem. On nRF54L devices the settings backend lives in RRAM.
 */
#ifndef SV_STORE_H_
#define SV_STORE_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SV_STORE_DIM 128

/* Initialize the settings subsystem (safe to call if something else already did). */
int sv_store_init(void);

/*
 * Load the stored voiceprint.
 * tag identifies the model + front-end that produced it; a voiceprint made by a different model is
 * not usable and is reported as -EINVAL.
 * Returns 0 on success, -ENOENT if nothing is stored, -EBADMSG if the record is corrupt.
 */
int sv_store_load(uint32_t tag, float *emb);

int sv_store_save(uint32_t tag, const float *emb);
int sv_store_clear(void);

#ifdef __cplusplus
}
#endif

#endif /* SV_STORE_H_ */