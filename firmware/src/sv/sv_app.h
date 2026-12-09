/*
 * Speaker verification application layer for the wake word app:
 *  - taps the PDM audio, computes log-mel frames continuously
 *  - when the Nordic wake word model fires, computes a voiceprint embedding on the Axon NPU
 *  - register mode: collects CONFIG_SV_ENROLL_COUNT embeddings, stores the average in RRAM
 *  - normal mode:   compares with the stored voiceprint and logs ACCEPTED / REJECTED
 *  - buttons: SW0 = register mode, SW1 = normal mode, SW2 = clear voiceprint
 */
#ifndef SV_APP_H_
#define SV_APP_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Call once after ww_init() (the Axon platform is brought up by the wake word model). */
int sv_app_init(void);

/* Call for every 10 ms audio block (160 int16 samples) BEFORE the block is handed to the wake word model. */
void sv_audio_feed(const int16_t *pcm160);

/* Call regularly from the audio loop: handles button events. */
void sv_app_poll(void);

/* Call when the wake word model reports a detection. Runs the NPU inference (about 70 ms). */
void sv_app_on_wakeword(void);

#ifdef __cplusplus
}
#endif

#endif /* SV_APP_H_ */