/*
 * sdl3_poly_synth.c — Sub-200ms Build Real-Time 48kHz Polyphonic Synthesizer & Wayland Visualizer
 *
 * Links system SDL3 (PipeWire low-latency audio + Wayland/Vulkan 2D renderer) directly with
 * `erminea emit-bundle` artifacts (`poly_synth_cpu.o` + `poly_synth_bundle.h`) via C11 C ABI.
 *
 * Interactive Controls:
 *   [1]..[6]  Switch active polyphony: 64 / 256 / 1,024 / 4,096 / 16,384 / 65,536 voices
 *   [B]       Cycle backend: AUTO (Break-Even Router) -> CPU (AVX2) -> GPU (RTX 3080 Ti Vulkan)
 *   [SPACE]   Pluck next harmonic chord (Cmaj9 -> Am11 -> Fmaj9#11 -> G13sus4)
 *   [UP/DOWN] Master volume +/-
 *   [M]       Mute / Unmute audio output
 *   [Q / ESC] Quit
 */

#include "poly_synth_bundle.h"

#include <SDL3/SDL_audio.h>
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_keycode.h>
#include <SDL3/SDL_render.h>
#include <SDL3/SDL_timer.h>
#include <SDL3/SDL_video.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SAMPLE_RATE       48000
#define TILE_FRAMES       128
#define MAX_VOICES        65536u
#define SCOPE_HISTORY     1024u
#define SPECTRUM_BANDS    64u
#define TARGET_QUEUE_FRAMES 3072
#define WIN_W             1120
#define WIN_H             640

/* Chebyshev deg-7 FMA render_step executes 15 FP32 ops per voice per sample on silicon */
#define FLOPS_PER_VOICE_SAMPLE 15.0
/* 128 samples @ 48,000 Hz = 2,666,666.67 ns real-time audio deadline */
#define TILE_DEADLINE_NS       (1e9 * (double)TILE_FRAMES / (double)SAMPLE_RATE)

typedef struct ChordDef {
    const char *name;
    float       base_hz[6];
} ChordDef;

static const ChordDef CHORDS[4] = {
    { "Cmaj9",    {  65.41f, 130.81f, 164.81f, 196.00f, 246.94f, 293.66f } },
    { "Am11",     {  55.00f, 110.00f, 130.81f, 164.81f, 196.00f, 293.66f } },
    { "Fmaj9#11", {  43.65f,  87.31f, 130.81f, 164.81f, 196.00f, 246.94f } },
    { "G13sus4",  {  49.00f,  98.00f, 130.81f, 174.61f, 220.00f, 329.63f } }
};

static const size_t VOICE_TIERS[6] = { 64u, 256u, 1024u, 4096u, 16384u, 65536u };

/* Populates `n` voices strictly within Bitwuzla-certified Spec ranges:
 *   phase in [0.0, 1.0), phase_inc in [0.0005, 0.04], env in [0.0, 1.0], decay in [0.995, 0.9999]
 */
static void trigger_chord(
    size_t n,
    unsigned chord_idx,
    float *phase_inc,
    float *env,
    float *decay,
    bool reset_phase,
    float *phase
) {
    const ChordDef *ch = &CHORDS[chord_idx & 3u];
    for (size_t i = 0; i < n; ++i) {
        const float root = ch->base_hz[i % 6u];
        const unsigned harmonic = 1u + (unsigned)((i / 6u) % 10u);
        /* Deterministic golden-ratio unison detune (-0.35% .. +0.35%) for lush chorus */
        const uint32_t h = (uint32_t)(i * 2654435761u);
        const float detune = 1.0f + (((float)(h & 1023u) / 511.5f) - 1.0f) * 0.0035f;
        float inc = (root * (float)harmonic * detune) / (float)SAMPLE_RATE;
        if (inc < 0.0005f) inc = 0.0005f;
        if (inc > 0.0395f) inc = 0.0395f;

        phase_inc[i] = inc;
        /* Higher harmonics start softer and decay slightly faster like acoustic strings */
        env[i]   = 1.0f / (1.0f + 0.35f * (float)(harmonic - 1u));
        decay[i] = 0.99988f - 0.00003f * (float)(harmonic - 1u);
        if (reset_phase) {
            phase[i] = (float)((h >> 10) & 1023u) / 1024.0f;
        }
    }
}

static const char *policy_label(ErmineaBackendPolicy p) {
    switch (p) {
        case ERMINEA_BACKEND_CPU: return "FORCE CPU (AVX2)";
        case ERMINEA_BACKEND_GPU: return "FORCE GPU (Vulkan)";
        default:                 return "AUTO (Break-Even)";
    }
}

int main(int argc, char **argv) {
    bool sweep_demo = false;
    bool muted      = false;
    bool headless   = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--sweep-demo") == 0) sweep_demo = true;
        else if (strcmp(argv[i], "--mute") == 0)  muted = true;
        else if (strcmp(argv[i], "--headless") == 0) headless = true;
    }

    ErmineaRuntime rt;
    if (poly_synth_init_static(&rt) != 0) {
        fprintf(stderr, "Failed to initialize Erminea poly_synth bundle runtime\n");
        return 1;
    }

    uint32_t sdl_flags = SDL_INIT_AUDIO | (headless ? 0u : SDL_INIT_VIDEO);
    if (!SDL_Init(sdl_flags)) {
        /* Fallback to audio-only if running without a display server */
        headless = true;
        if (!SDL_Init(SDL_INIT_AUDIO)) {
            fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
            erminea_rt_destroy(&rt);
            return 1;
        }
    }

    SDL_Window   *window   = NULL;
    SDL_Renderer *renderer = NULL;
    if (!headless) {
        if (!SDL_CreateWindowAndRenderer(
                "Erminea Real-Time PolySynth | SDL3 + PipeWire 48kHz + AVX2 / RTX 3080 Ti",
                WIN_W, WIN_H, 0, &window, &renderer)) {
            headless = true;
        }
    }

    SDL_AudioSpec audio_spec = {
        .format   = SDL_AUDIO_F32,
        .channels = 2,
        .freq     = SAMPLE_RATE
    };
    SDL_AudioStream *stream = SDL_OpenAudioDeviceStream(
        SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &audio_spec, NULL, NULL);
    if (stream != NULL) {
        SDL_ResumeAudioStreamDevice(stream);
    }

    float *phase     = (float *)aligned_alloc(64, MAX_VOICES * sizeof(float));
    float *phase_inc = (float *)aligned_alloc(64, MAX_VOICES * sizeof(float));
    float *env       = (float *)aligned_alloc(64, MAX_VOICES * sizeof(float));
    float *decay     = (float *)aligned_alloc(64, MAX_VOICES * sizeof(float));
    poly_synth_columns cols = { phase, phase_inc, env, decay };

    size_t              tier_idx = 2; /* Start at 1,024 voices in interactive mode */
    if (sweep_demo)     tier_idx = 0;
    size_t              active_voices = VOICE_TIERS[tier_idx];
    ErmineaBackendPolicy policy = ERMINEA_BACKEND_AUTO;
    unsigned            chord_idx = 0;
    float               master_gain = 0.08f; /* Gentle -22 dBFS pad */

    trigger_chord(MAX_VOICES, chord_idx, phase_inc, env, decay, true, phase);

    float scope_ring[SCOPE_HISTORY];
    memset(scope_ring, 0, sizeof(scope_ring));
    size_t scope_write = 0;

    float    raw_tile[TILE_FRAMES];
    float    stereo_tile[TILE_FRAMES * 2];
    float    chorus_delay[64];
    memset(chorus_delay, 0, sizeof(chorus_delay));
    size_t   chorus_idx = 0;

    ErmineaDispatchStats last_stats;
    memset(&last_stats, 0, sizeof(last_stats));
    double smooth_kernel_ns = 0.0;
    double smooth_e2e_ns    = 0.0;

    /* Per-tier accumulators for `--sweep-demo` telemetry */
    double   tier_kernel_ns_sum[6] = {0};
    double   tier_e2e_ns_sum[6]    = {0};
    double   tier_peak_amp[6]      = {0};
    uint32_t tier_blocks[6]        = {0};
    int      tier_backend[6]       = {0};
    uint32_t underrun_count        = 0;

    uint64_t start_ms      = SDL_GetTicks();
    uint64_t last_chord_ms = start_ms;
    uint64_t last_tier_ms  = start_ms;
    bool     running       = true;
    uint64_t total_frames_rendered = 0;

    printf("[Erminea SDL3 Real-Time Synth] video=%s audio=%s gpu=\"%s\" (PCIe break-even N=%zu)\n",
           headless ? "headless" : (SDL_GetCurrentVideoDriver() ? SDL_GetCurrentVideoDriver() : "unknown"),
           SDL_GetCurrentAudioDriver() ? SDL_GetCurrentAudioDriver() : "none",
           rt.gpu_ready ? rt.gpu_device_name : "CPU-only",
           rt.spec.pcie_break_even_capacity);

    /* Warmup initial tier GPU buffer cache before entering real-time loop */
    if (sweep_demo) {
        for (int ti = 0; ti < 6; ++ti) {
            poly_synth_dispatch(&rt, &cols, VOICE_TIERS[ti], false, policy, raw_tile, &last_stats);
        }
        trigger_chord(MAX_VOICES, chord_idx, phase_inc, env, decay, true, phase);
        start_ms = last_chord_ms = last_tier_ms = SDL_GetTicks();
    } else {
        poly_synth_dispatch(&rt, &cols, active_voices, false, policy, raw_tile, &last_stats);
    }

    while (running) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (ev.type == SDL_EVENT_KEY_DOWN) {
                const SDL_Keycode k = ev.key.key;
                if (k == SDLK_ESCAPE || k == SDLK_Q) {
                    running = false;
                } else if (k >= SDLK_1 && k <= (SDLK_1 + 5)) {
                    tier_idx = (size_t)(k - SDLK_1);
                    active_voices = VOICE_TIERS[tier_idx];
                    trigger_chord(active_voices, chord_idx, phase_inc, env, decay, false, phase);
                } else if (k == SDLK_B) {
                    policy = (ErmineaBackendPolicy)(((int)policy + 1) % 3);
                } else if (k == SDLK_SPACE) {
                    chord_idx = (chord_idx + 1u) & 3u;
                    trigger_chord(active_voices, chord_idx, phase_inc, env, decay, false, phase);
                    last_chord_ms = SDL_GetTicks();
                } else if (k == SDLK_M) {
                    muted = !muted;
                } else if (k == SDLK_UP && master_gain < 0.35f) {
                    master_gain += 0.02f;
                } else if (k == SDLK_DOWN && master_gain > 0.01f) {
                    master_gain -= 0.02f;
                }
            }
        }

        const uint64_t now_ms = SDL_GetTicks();

        if (sweep_demo) {
            /* Step through all 6 voice counts (250 ms each = 1.5s live real-time run) */
            if (now_ms - last_tier_ms >= 250u) {
                last_tier_ms = now_ms;
                if (tier_idx + 1u < 6u) {
                    tier_idx++;
                    active_voices = VOICE_TIERS[tier_idx];
                    chord_idx = (chord_idx + 1u) & 3u;
                    trigger_chord(active_voices, chord_idx, phase_inc, env, decay, false, phase);
                } else {
                    running = false;
                    break;
                }
            }
        } else if (now_ms - last_chord_ms >= 1800u) {
            chord_idx = (chord_idx + 1u) & 3u;
            trigger_chord(active_voices, chord_idx, phase_inc, env, decay, false, phase);
            last_chord_ms = now_ms;
        }

        /* Top up SDL3 PipeWire audio stream in 128-frame tiles */
        const int target_bytes = TARGET_QUEUE_FRAMES * 2 * (int)sizeof(float);
        int queued_bytes = stream ? SDL_GetAudioStreamQueued(stream) : 0;
        if (stream && total_frames_rendered > TARGET_QUEUE_FRAMES && queued_bytes == 0) {
            underrun_count++;
        }

        int tiles_this_tick = 0;
        while ((stream ? queued_bytes < target_bytes : tiles_this_tick < 4) && tiles_this_tick < 28) {
            if (poly_synth_dispatch(&rt, &cols, active_voices, false, policy, raw_tile, &last_stats) != 0) {
                break;
            }

            const double block_kernel_ns = (last_stats.executed_backend == ERMINEA_BACKEND_GPU && last_stats.gpu_kernel_ns > 0.0)
                ? last_stats.gpu_kernel_ns
                : (double)last_stats.host_wall_ns;
            const double block_e2e_ns = (last_stats.executed_backend == ERMINEA_BACKEND_GPU && last_stats.gpu_e2e_dma_ns > 0.0)
                ? last_stats.gpu_e2e_dma_ns
                : (double)last_stats.host_wall_ns;

            smooth_kernel_ns = (smooth_kernel_ns == 0.0) ? block_kernel_ns : (0.85 * smooth_kernel_ns + 0.15 * block_kernel_ns);
            smooth_e2e_ns    = (smooth_e2e_ns == 0.0)    ? block_e2e_ns    : (0.85 * smooth_e2e_ns + 0.15 * block_e2e_ns);

            const float norm_scale = 2.2f / sqrtf((float)active_voices);
            const float out_gain   = muted ? 0.0f : master_gain;

            for (int s = 0; s < TILE_FRAMES; ++s) {
                const float dry = tanhf(raw_tile[s] * norm_scale);
                scope_ring[scope_write] = dry;
                scope_write = (scope_write + 1u) & (SCOPE_HISTORY - 1u);

                const float delayed = chorus_delay[chorus_idx];
                chorus_delay[chorus_idx] = dry;
                chorus_idx = (chorus_idx + 1u) & 63u;

                stereo_tile[s * 2 + 0] = (0.85f * dry + 0.15f * delayed) * out_gain;
                stereo_tile[s * 2 + 1] = (0.85f * dry - 0.15f * delayed) * out_gain;

                const double a = fabs((double)dry);
                if (a > tier_peak_amp[tier_idx]) tier_peak_amp[tier_idx] = a;
            }

            tier_kernel_ns_sum[tier_idx] += block_kernel_ns;
            tier_e2e_ns_sum[tier_idx]    += block_e2e_ns;
            tier_blocks[tier_idx]++;
            tier_backend[tier_idx] = (int)last_stats.executed_backend;

            if (stream) {
                SDL_PutAudioStreamData(stream, stereo_tile, (int)sizeof(stereo_tile));
                queued_bytes = SDL_GetAudioStreamQueued(stream);
            }
            total_frames_rendered += TILE_FRAMES;
            tiles_this_tick++;
        }

        if (!headless && renderer) {
            const bool on_gpu = (last_stats.executed_backend == ERMINEA_BACKEND_GPU);
            SDL_SetRenderDrawColor(renderer, 11, 15, 24, 255);
            SDL_RenderClear(renderer);

            /* Card backgrounds */
            SDL_FRect scope_box = { 28.0f, 118.0f, (float)(WIN_W - 56), 270.0f };
            SDL_FRect bars_box  = { 28.0f, 406.0f, (float)(WIN_W - 56), 152.0f };
            SDL_FRect meter_bg  = { 28.0f, 578.0f, (float)(WIN_W - 56),  28.0f };
            SDL_SetRenderDrawColor(renderer, 20, 27, 42, 255);
            SDL_RenderFillRect(renderer, &scope_box);
            SDL_RenderFillRect(renderer, &bars_box);
            SDL_RenderFillRect(renderer, &meter_bg);

            /* Center line in oscilloscope */
            SDL_SetRenderDrawColor(renderer, 42, 55, 82, 255);
            SDL_RenderLine(renderer, scope_box.x, scope_box.y + scope_box.h * 0.5f,
                           scope_box.x + scope_box.w, scope_box.y + scope_box.h * 0.5f);

            /* Oscilloscope waveform trace (Emerald = RTX 3080 Ti GPU, Cyan = Ryzen AVX2 CPU) */
            SDL_FPoint pts[SCOPE_HISTORY];
            for (size_t i = 0; i < SCOPE_HISTORY; ++i) {
                const float v = scope_ring[(scope_write + i) & (SCOPE_HISTORY - 1u)];
                pts[i].x = scope_box.x + ((float)i / (float)(SCOPE_HISTORY - 1u)) * scope_box.w;
                pts[i].y = (scope_box.y + scope_box.h * 0.5f) - v * (scope_box.h * 0.42f);
            }
            if (on_gpu) {
                SDL_SetRenderDrawColor(renderer, 52, 211, 153, 255);
            } else {
                SDL_SetRenderDrawColor(renderer, 56, 189, 248, 255);
            }
            SDL_RenderLines(renderer, pts, (int)SCOPE_HISTORY);

            /* 64-band active voice envelope bars */
            const float band_w = (bars_box.w - 16.0f) / (float)SPECTRUM_BANDS;
            for (size_t b = 0; b < SPECTRUM_BANDS; ++b) {
                const size_t vi = (b * active_voices) / SPECTRUM_BANDS;
                float e = env[vi < active_voices ? vi : 0];
                if (e > 1.0f) e = 1.0f;
                const float bh = e * (bars_box.h - 24.0f);
                SDL_FRect br = {
                    bars_box.x + 8.0f + (float)b * band_w + 1.5f,
                    bars_box.y + bars_box.h - 8.0f - bh,
                    band_w - 3.0f,
                    bh
                };
                if (on_gpu) {
                    SDL_SetRenderDrawColor(renderer, 16, 185, 129, 220);
                } else {
                    SDL_SetRenderDrawColor(renderer, 14, 165, 233, 220);
                }
                SDL_RenderFillRect(renderer, &br);
            }

            /* 48 kHz Real-Time DSP Budget utilization bar */
            const double budget_pct = (smooth_e2e_ns / TILE_DEADLINE_NS) * 100.0;
            float fill_frac = (float)(budget_pct / 100.0);
            if (fill_frac > 1.0f) fill_frac = 1.0f;
            if (fill_frac < 0.004f) fill_frac = 0.004f;
            SDL_FRect meter_fg = { meter_bg.x + 2.0f, meter_bg.y + 2.0f, (meter_bg.w - 4.0f) * fill_frac, meter_bg.h - 4.0f };
            SDL_SetRenderDrawColor(renderer, budget_pct > 70.0 ? 248 : 52, budget_pct > 70.0 ? 113 : 211, 113, 255);
            SDL_RenderFillRect(renderer, &meter_fg);

            /* Crisp SDL3 built-in debug text HUD */
            const double gflops = (smooth_kernel_ns > 0.0)
                ? (FLOPS_PER_VOICE_SAMPLE * (double)active_voices * (double)TILE_FRAMES) / smooth_kernel_ns
                : 0.0;
            SDL_SetRenderScale(renderer, 1.5f, 1.5f);
            SDL_SetRenderDrawColor(renderer, 241, 245, 249, 255);
            SDL_RenderDebugTextFormat(renderer, 20.0f, 14.0f,
                "ERMINEA REAL-TIME POLYSYNTH  |  Chord: %-8s |  Voices: %5zu  |  Policy: %s",
                CHORDS[chord_idx & 3u].name, active_voices, policy_label(policy));

            if (on_gpu) SDL_SetRenderDrawColor(renderer, 110, 231, 183, 255);
            else        SDL_SetRenderDrawColor(renderer, 125, 211, 252, 255);
            SDL_RenderDebugTextFormat(renderer, 20.0f, 32.0f,
                "Active Target: %-28s |  Kernel: %6.2f us  |  Throughput: %7.2f GFLOPS",
                on_gpu ? rt.gpu_device_name : "AMD Ryzen AVX2+FMA (.o)",
                smooth_kernel_ns / 1000.0, gflops);

            SDL_SetRenderDrawColor(renderer, 148, 163, 184, 255);
            SDL_RenderDebugTextFormat(renderer, 20.0f, 50.0f,
                "Keys: [1-6] 64..65536 Voices   [B] Switch CPU/GPU   [SPACE] Pluck   [M] Mute (%s)   [Q] Quit",
                muted ? "ON" : "OFF");

            SDL_RenderDebugTextFormat(renderer, 24.0f, 389.0f,
                "48kHz Audio Deadline Usage (128 frames = 2666.7 us): E2E %.2f%% (Kernel-only %.3f%%) | Underruns: %u",
                budget_pct, (smooth_kernel_ns / TILE_DEADLINE_NS) * 100.0, underrun_count);
            SDL_SetRenderScale(renderer, 1.0f, 1.0f);

            SDL_RenderPresent(renderer);
        }

        SDL_Delay(8);
    }

    if (sweep_demo) {
        printf("\n  Voices | Active Backend | Tiles | Kernel (us/128) | E2E+DMA (us) | 48kHz Budget (Kernel / E2E) | Throughput  | Peak Amp\n");
        for (int ti = 0; ti < 6; ++ti) {
            const uint32_t blks = tier_blocks[ti] ? tier_blocks[ti] : 1u;
            const double avg_k_ns = tier_kernel_ns_sum[ti] / (double)blks;
            const double avg_e_ns = tier_e2e_ns_sum[ti] / (double)blks;
            const double gflops = (avg_k_ns > 0.0)
                ? (FLOPS_PER_VOICE_SAMPLE * (double)VOICE_TIERS[ti] * (double)TILE_FRAMES) / avg_k_ns
                : 0.0;
            printf("  %6zu | %-14s | %5u | %15.2f | %12.2f | %10.3f%% / %9.2f%%   | %7.1f GF/s | %.4f\n",
                   VOICE_TIERS[ti],
                   tier_backend[ti] == (int)ERMINEA_BACKEND_GPU ? "GPU (3080 Ti)" : "CPU (AVX2)",
                   tier_blocks[ti],
                   avg_k_ns / 1000.0,
                   avg_e_ns / 1000.0,
                   (avg_k_ns / TILE_DEADLINE_NS) * 100.0,
                   (avg_e_ns / TILE_DEADLINE_NS) * 100.0,
                   gflops,
                   tier_peak_amp[ti]);
        }
        printf("  Total 48kHz frames streamed: %llu | Audio buffer underruns: %u\n",
               (unsigned long long)total_frames_rendered, underrun_count);
    }

    free(phase);
    free(phase_inc);
    free(env);
    free(decay);
    if (stream)   SDL_DestroyAudioStream(stream);
    if (renderer) SDL_DestroyRenderer(renderer);
    if (window)   SDL_DestroyWindow(window);
    SDL_Quit();
    erminea_rt_destroy(&rt);
    return 0;
}
