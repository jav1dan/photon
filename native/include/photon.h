typedef struct photon_context photon_context;
typedef unsigned long long photon_id;
int photon_abi_version(void);
const char *photon_last_error(void);
int photon_context_create(photon_context **out);
int photon_context_destroy(photon_context *ctx);
int photon_upload(photon_context *ctx, const char *bytes, photon_id count,
                  photon_id *out);
int photon_download(photon_context *ctx, photon_id buffer, char *bytes,
                    photon_id count);
int photon_release(photon_context *ctx, photon_id buffer);
int photon_map(photon_context *ctx, const char *source, photon_id a,
               photon_id b, photon_id *out);
