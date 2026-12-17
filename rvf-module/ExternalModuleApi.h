/*
 * NOTE (this repository): this file is a verbatim copy from robot-vision-framework-cpp
 * (RVF). RVF is not public yet; its release is planned. Until then this copy is the
 * reference for the plugin ABI, and the RVF-internal paths named below
 * (docs/external-modules.md, "the RVF source tree") are not available.
 */
/*
 * ExternalModuleApi.h - The RVF external-module plugin ABI (pure C).
 *
 * This header is the ENTIRE contract between RVF and an externally-built
 * processing module. An external project (depth estimator, segmentation net,
 * any frames-in/frames-out compute) implements the rvf_xmod_* symbols below in
 * a shared library, deploys it as a self-contained bundle (see
 * docs/external-modules.md), and RVF dlopens it at runtime — RVF links no
 * inference runtime and needs no per-module code. Copy this header verbatim
 * into the external project (or include it from the RVF source tree).
 *
 * ---- Versioning -------------------------------------------------------------
 * RVF loads a plugin only when rvf_xmod_abi_version() returns exactly
 * RVF_XMOD_ABI_VERSION (major-only versioning; a bump means incompatible).
 * Within a version the structs may grow additively: every struct starts with a
 * caller-stamped struct_size. A plugin must not read past struct_size on
 * structs it receives, and must not write past struct_size on structs it
 * fills. New fields are appended only, with "absent" semantics of zero.
 *
 * ---- Buffer ownership -------------------------------------------------------
 * Input: RvfXmodFrameIn.data is caller-owned and valid ONLY for the duration
 * of the rvf_xmod_process() call.
 * Output: every buffer/string the plugin hands back (RvfXmodFrameOut.data, the
 * output-metadata KV array, rvf_xmod_last_error() strings) is PLUGIN-owned and
 * must stay valid until the next rvf_xmod_process()/rvf_xmod_destroy() call on
 * the same context. RVF copies what it needs before the next call. This lets
 * the plugin reuse persistent output tensors with zero per-frame allocation.
 *
 * ---- Threading --------------------------------------------------------------
 * A context is thread-confined: rvf_xmod_create() may run on any thread, but
 * calls on one context (process/describe/last_error/destroy) are externally
 * serialized by RVF (one context per worker thread). DISTINCT contexts may run
 * concurrently — a plugin must support several live contexts per process.
 * rvf_xmod_last_error(NULL) reports create/get_info failures and must use
 * thread-local storage so concurrent creates don't race.
 *
 * ---- Error convention -------------------------------------------------------
 * int32_t-returning functions return 0 on success, non-zero on failure, with a
 * human-readable message retrievable via rvf_xmod_last_error(ctx) (or
 * rvf_xmod_last_error(NULL) when no context exists yet).
 */

#ifndef RVF_EXTERNAL_MODULE_API_H
#define RVF_EXTERNAL_MODULE_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RVF_XMOD_ABI_VERSION 1u

/* Symbol visibility helper for plugin implementations built with
 * -fvisibility=hidden. RVF itself only reads these symbols via dlsym. */
#if defined(_WIN32)
#define RVF_XMOD_EXPORT __declspec(dllexport)
#else
#define RVF_XMOD_EXPORT __attribute__((visibility("default")))
#endif

/* Opaque per-worker inference context, created by rvf_xmod_create(). */
typedef struct RvfXmodContext RvfXmodContext;

/* Generic string key/value pair — used for configuration (RVF -> plugin) and
 * per-frame output metadata (plugin -> RVF). */
typedef struct RvfXmodKV {
    const char* key;
    const char* value;
} RvfXmodKV;

/* Pixel formats crossing the ABI. RVF converts its channel payloads to the
 * plugin's requested input format, and maps output formats back onto its own
 * PixelFormat tags (F32_METRIC -> metric float depth recorded as .exr, F32 ->
 * non-metric scalar map recorded as .exr, ...). */
typedef enum RvfXmodPixelFormat {
    RVF_XMOD_FMT_MONO8      = 0, /* 8-bit, 1 channel                          */
    RVF_XMOD_FMT_BGR8       = 1, /* 8-bit, 3 channels, BGR interleaved        */
    RVF_XMOD_FMT_RGB8       = 2, /* 8-bit, 3 channels, RGB interleaved        */
    RVF_XMOD_FMT_MONO16     = 3, /* 16-bit, 1 channel                         */
    RVF_XMOD_FMT_F32        = 4, /* float32, 1 channel, non-metric scalar map */
    RVF_XMOD_FMT_F32_METRIC = 5, /* float32, 1 channel, metric depth (metres) */
    RVF_XMOD_FMT_F32C3      = 6, /* float32, 3 channels (e.g. XYZ per pixel)  */
    RVF_XMOD_FMT_RAW8       = 7  /* 8-bit, 1 channel, the sensor image as
                                    captured: a Bayer mosaic is passed through
                                    NOT demosaiced; RvfXmodFrameIn.cfa names its
                                    pattern (input only, see below)           */
} RvfXmodPixelFormat;

/* Static module identity (strings are plugin-owned, valid for the library
 * lifetime). id: stable machine id, e.g. "depth_pro". */
typedef struct RvfXmodInfo {
    uint32_t struct_size;
    const char* id;
    const char* name;    /* human label, e.g. "DepthPro"        */
    const char* version; /* plugin + model version string        */
} RvfXmodInfo;

typedef struct RvfXmodCreateParams {
    uint32_t struct_size;
    const char* bundle_root;  /* bundle directory; the plugin resolves its
                                 weights/assets relative to this path        */
    int32_t device_index;     /* GPU ordinal; -1 = plugin default / CPU      */
    const RvfXmodKV* config;  /* configuration key/values (manifest defaults
                                 merged with GUI edits); may be NULL         */
    uint32_t num_config;
} RvfXmodCreateParams;

#define RVF_XMOD_MAX_OUTPUTS 8u
#define RVF_XMOD_OUTPUT_NAME_MAX 64u

/* One declared output stream. `name` becomes part of the RVF channel /
 * recording-folder name (keep it short, lowercase, e.g. "depth"). */
typedef struct RvfXmodOutputDesc {
    char name[RVF_XMOD_OUTPUT_NAME_MAX]; /* NUL-terminated, written by plugin */
    int32_t format;                      /* RvfXmodPixelFormat                */
} RvfXmodOutputDesc;

#define RVF_XMOD_MAX_AUX_INPUTS 8u

/* One declared auxiliary input (multi-input extension, see below). `name` is
 * the role ("depth", "variance"); the bundle manifest's `inputs:` list must
 * declare the same names so the GUI can offer a channel per input. */
typedef struct RvfXmodInputDesc {
    char name[RVF_XMOD_OUTPUT_NAME_MAX]; /* NUL-terminated, written by plugin  */
    int32_t format;                      /* RvfXmodPixelFormat, any value     */
    int32_t required;                    /* 0 = may be left unbound           */
} RvfXmodInputDesc;

/* Filled by rvf_xmod_describe() AFTER create, so configuration can affect the
 * I/O shape (e.g. a config switch that enables a confidence output). */
typedef struct RvfXmodIoDesc {
    uint32_t struct_size;
    int32_t input_format;  /* requested input format: MONO8/BGR8/RGB8/MONO16
                              or RAW8                                        */
    uint32_t num_outputs;  /* 1..RVF_XMOD_MAX_OUTPUTS                        */
    RvfXmodOutputDesc outputs[RVF_XMOD_MAX_OUTPUTS];
    /* ---- multi-input extension (appended; absent = 0 auxiliary inputs) ---- */
    uint32_t num_aux_inputs; /* 0..RVF_XMOD_MAX_AUX_INPUTS                   */
    RvfXmodInputDesc aux_inputs[RVF_XMOD_MAX_AUX_INPUTS];
} RvfXmodIoDesc;

/* Input frame: image plus the source-frame metadata RVF carries per frame. */
typedef struct RvfXmodFrameIn {
    uint32_t struct_size;
    const uint8_t* data;   /* caller-owned, valid for this call only */
    int32_t width;
    int32_t height;
    int32_t stride_bytes;  /* row stride in bytes                    */
    int32_t format;        /* == RvfXmodIoDesc.input_format          */
    uint64_t timestamp_us; /* host epoch microseconds                */
    uint64_t frame_number;
    float exposure_us;     /* 0 if the source doesn't report it      */
    const char* source_id; /* source camera/stream id; may be NULL   */
    /* ---- multi-input extension (appended; primary frame only) ------------ */
    const struct RvfXmodFrameIn* aux; /* num_aux entries, parallel to
                                         RvfXmodIoDesc.aux_inputs; NULL if 0 */
    uint32_t num_aux;
    /* ---- raw-input extension (appended) ----------------------------------- */
    const char* cfa;       /* RAW8 only: colour filter array of `data`, GenICam
                              naming "RG"/"GR"/"GB"/"BG" (the 2x2 pattern at
                              the top-left pixel), or "none" for a Mono8 stream
                              (no pattern known: a colour sensor recorded as
                              Mono8 looks the same). NULL for other formats. */
} RvfXmodFrameIn;

/* ==== Raw input (RVF_XMOD_FMT_RAW8) ========================================
 *
 * For modules that must see the sensor values before any demosaic — e.g. a
 * flat-field/vignetting correction defined per mosaic pixel. With every other
 * format RVF demosaics Bayer streams itself (MONO8 of a Bayer stream is
 * demosaic -> gray, not the mosaic). With RAW8, 8-bit Bayer and Mono8 streams
 * pass through untouched (zero-copy) and `cfa` names the pattern; a stream that
 * carries no 8-bit sensor image (BGR8, Mono16, ...) stops the module with a
 * readable error instead of being converted.
 *
 * Old hosts: an RVF that predates RAW8 cannot convert into it, never calls
 * process() and logs "unsupported input pixel format". A plugin requesting
 * RAW8 should still check in process() that in->struct_size covers `cfa`.
 */

/* One output frame, written by the plugin. Buffer is plugin-owned (see
 * ownership contract above). Dimensions are per-output and per-frame — they
 * may differ between outputs and from the input. valid == 0 means this output
 * was not produced for this frame (RVF publishes nothing on that channel). */
typedef struct RvfXmodFrameOut {
    uint32_t struct_size;
    const void* data;
    int32_t width;
    int32_t height;
    int32_t stride_bytes;
    int32_t valid;
} RvfXmodFrameOut;

/* ---- Exported symbols (all required) ------------------------------------- */

/* Must return RVF_XMOD_ABI_VERSION of the header the plugin was built with. */
RVF_XMOD_EXPORT uint32_t rvf_xmod_abi_version(void);

/* Fill static identity. May be called before any context exists. */
RVF_XMOD_EXPORT int32_t rvf_xmod_get_info(RvfXmodInfo* info);

/* Create an inference context (load weights, allocate device state). */
RVF_XMOD_EXPORT int32_t rvf_xmod_create(const RvfXmodCreateParams* params,
                                        RvfXmodContext** out_ctx);

/* Describe the context's I/O: requested input format + declared outputs.
 * RVF calls this once on EVERY context it creates (one per worker thread)
 * before the first process() on it, so a plugin may latch the shape it
 * reported per context and reject a process() call that disagrees. All
 * contexts of one processor are created with the same configuration and
 * must describe the same shape. */
RVF_XMOD_EXPORT int32_t rvf_xmod_describe(RvfXmodContext* ctx,
                                          RvfXmodIoDesc* desc);

/*
 * Process one frame. `outs` is a caller-allocated array of `num_outs`
 * (== RvfXmodIoDesc.num_outputs) structs with struct_size stamped; the plugin
 * fills them. Optionally, the plugin reports per-frame output metadata (e.g.
 * an estimated focal length) by setting *out_meta / *out_meta_count to a
 * plugin-owned KV array; RVF may pass NULL for either when uninterested.
 */
RVF_XMOD_EXPORT int32_t rvf_xmod_process(RvfXmodContext* ctx,
                                         const RvfXmodFrameIn* in,
                                         RvfXmodFrameOut* outs,
                                         uint32_t num_outs,
                                         const RvfXmodKV** out_meta,
                                         uint32_t* out_meta_count);

RVF_XMOD_EXPORT void rvf_xmod_destroy(RvfXmodContext* ctx);

/* Human-readable message for the most recent failure on `ctx`, or — with
 * ctx == NULL — the thread-local message from a failed create/get_info. */
RVF_XMOD_EXPORT const char* rvf_xmod_last_error(const RvfXmodContext* ctx);

/* ==== Optional extension: multi-input (several channels per frame) ========
 *
 * For modules that need more than one image per frame — e.g. a VO consuming
 * a light-field depth estimator's focused image + depth + variance. The
 * primary input stays RvfXmodFrameIn itself (input_format, converted as
 * always); the plugin declares further inputs in RvfXmodIoDesc.aux_inputs,
 * and RVF delivers them per frame in RvfXmodFrameIn.aux. No new symbol: the
 * extension lives in the appended tails of the two structs, so
 * RVF_XMOD_ABI_VERSION stays 1.
 *
 * Pairing: RVF delivers aux[i] from the channel bound to aux_inputs[i] with
 * the SAME frame_number as the primary frame (streams derived from one source
 * frame keep its number). A primary frame whose required aux frames do not
 * arrive in time is not passed to the plugin at all (RVF counts it as
 * unpaired) — process() never sees a partial set.
 *
 * Formats: an aux input may request any RvfXmodPixelFormat, including the
 * F32 ones. 8/16-bit formats are converted like the primary input; float
 * formats are passed through and must match the channel's payload type.
 * aux[i].format is the declared format; dimensions may differ from the
 * primary frame (and from each other).
 *
 * Optional inputs (required == 0) the operator left unbound arrive with
 * aux[i].data == NULL. Ownership is the primary input's: valid for the
 * duration of the process() call.
 *
 * Old hosts: a plugin that needs aux inputs must check, in describe(), that
 * desc->struct_size covers aux_inputs — and in process(), that in->struct_size
 * covers num_aux and num_aux matches what it declared — and fail with a
 * readable error otherwise (an older RVF would never deliver them).
 */

/* ==== Optional extension: geometry (camera poses + keyframed points) ======
 *
 * For modules whose result is 3D geometry rather than (only) images — visual
 * odometry / SLAM, reconstruction. A plugin opts in by ALSO exporting
 * rvf_xmod_take_geometry; RVF looks the symbol up with dlsym after load and
 * treats a plugin without it as image-only. Hosts that predate the extension
 * ignore the extra symbol, so this is additive: RVF_XMOD_ABI_VERSION stays 1.
 * The image outputs of describe()/process() are unchanged and still required
 * (at least one — e.g. a tracking-overlay or depth image).
 *
 * Call contract: when the symbol exists, RVF calls it exactly once after every
 * successful rvf_xmod_process() on the same context and thread. The plugin
 * reports what changed with THAT frame: the frame's tracked pose, and every
 * keyframe that was created, moved (re-optimised), frozen or removed since the
 * previous call. Nothing is re-sent by RVF; a plugin must not drop updates.
 *
 * Geometry is stateful and sequential: RVF runs a geometry plugin with exactly
 * one worker (one context, frames in order). With a live source frames can
 * still be skipped (latest-only input QoS); frame_number tells the gaps.
 *
 * Conventions:
 *  - camera_to_world is a row-major 4x4 rigid transform mapping the camera's
 *    coordinates into the world: x_world = R * x_cam + t. Camera axes are
 *    OpenCV's: +x right, +y down, +z forward (into the scene).
 *  - Lengths are metres when `metric` != 0, otherwise one arbitrary global
 *    scale (monocular VO). RVF stores metric geometry in millimetres.
 *  - A keyframe's points are expressed in THAT keyframe's camera frame, so a
 *    re-optimised keyframe moves its whole cloud with a pose-only update.
 *
 * Ownership: everything reachable from the filled RvfXmodGeometry is
 * plugin-owned and must stay valid until the next rvf_xmod_process(),
 * rvf_xmod_take_geometry() or rvf_xmod_destroy() on the context. RVF copies it.
 *
 * Struct evolution: RvfXmodGeometry is stamped by RVF (struct_size, as every
 * caller-provided struct). RvfXmodKeyframe arrays are plugin-provided: each
 * element starts with its own struct_size and RVF uses keyframes[0].struct_size
 * as the ARRAY STRIDE, so a plugin built against a newer header (larger
 * struct) stays readable by an older RVF.
 */

/* RvfXmodGeometry.tracking_state */
#define RVF_XMOD_TRACK_UNKNOWN      0
#define RVF_XMOD_TRACK_INITIALIZING 1
#define RVF_XMOD_TRACK_OK           2
#define RVF_XMOD_TRACK_LOST         3

/* RvfXmodKeyframe.flags */
#define RVF_XMOD_KF_FINAL   1u  /* left the optimisation window; no more updates */
#define RVF_XMOD_KF_REMOVED 2u  /* drop this keyframe and its points            */

typedef struct RvfXmodKeyframe {
    uint32_t struct_size;
    uint32_t flags;               /* RVF_XMOD_KF_*                              */
    int64_t keyframe_id;          /* stable, unique per map                     */
    int64_t frame_number;         /* source frame the keyframe was made from    */
    double camera_to_world[16];   /* row-major 4x4, current estimate            */
    const float* points;          /* num_points x (x,y,z), keyframe camera frame;
                                     NULL = pose-only update (keep old points)  */
    const uint8_t* colors;        /* num_points x (r,g,b), or NULL              */
    const float* intensity;       /* num_points, or NULL                        */
    uint32_t num_points;
} RvfXmodKeyframe;

typedef struct RvfXmodGeometry {
    uint32_t struct_size;         /* stamped by RVF                             */
    int32_t metric;               /* 1 = metres, 0 = arbitrary scale            */
    int32_t tracking_state;       /* RVF_XMOD_TRACK_*                           */
    int32_t reset;                /* map discarded before this frame (re-init)  */
    int32_t has_pose;             /* camera_to_world below is valid             */
    double camera_to_world[16];   /* this frame's tracked pose, row-major 4x4   */
    const RvfXmodKeyframe* keyframes;   /* updates since the previous call      */
    uint32_t num_keyframes;
} RvfXmodGeometry;

/* OPTIONAL. Report the geometry produced by the preceding process() call.
 * `out` arrives zeroed with struct_size stamped. Return 0 on success. */
RVF_XMOD_EXPORT int32_t rvf_xmod_take_geometry(RvfXmodContext* ctx,
                                               RvfXmodGeometry* out);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* RVF_EXTERNAL_MODULE_API_H */
